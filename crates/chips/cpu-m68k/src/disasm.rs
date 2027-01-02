// SPDX-License-Identifier: MIT
//! Complete side-effect-free Motorola 68000 / MC68030 (+ On-Chip PMMU & MC68881/68882 FPU)
//! disassembler for TUI and M68k GDB RSP.

use core::fmt::{self, Write};

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::alu::ShiftKind;
use crate::cpu::CpuM68k;
use crate::decode::{Condition, OpKind, Size, OPCODE_TABLE, OPCODE_TABLE_68030};
use crate::{BusM68k, M68kArch, M68kModel};

/// Maximum encoded instruction length in 16-bit words (12 words = 24 bytes for MC68030 full EAs).
pub const MAX_INSTRUCTION_WORDS: usize = 12;

/// Decoded Motorola 68000 / MC68030 instruction produced by [`disassemble_at`],
/// [`disassemble_at_68030`], [`disassemble_at_model`], or [`disassemble`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Start address of the instruction.
    pub addr: u32,
    /// Primary 16-bit opcode word.
    pub opcode: u16,
    /// Raw 16-bit instruction words (unused trailing slots are 0).
    pub words: [u16; MAX_INSTRUCTION_WORDS],
    /// Instruction length in bytes (`2..=24`).
    pub len: u8,
    /// Decoded opcode family.
    pub kind: OpKind,
    /// True when decoded using MC68030 (+ PMMU + MC68881/68882 FPU) rules.
    pub is_68030: bool,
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
    disassemble_at_internal(bus, addr, false, false, false)
}

/// Disassemble one Motorola MC68020 instruction at `addr` (32-bit 68020 ISA, no PMMU/FPU:
/// Line-F opcodes disassemble as `LINEF`).
pub fn disassemble_at_68020<B: BusM68k>(bus: &B, addr: u32) -> DisassembledInstruction {
    disassemble_at_internal(bus, addr, true, false, false)
}

/// Disassemble one Motorola MC68030 (+ PMMU + MC68881/68882 FPU) instruction at `addr`.
pub fn disassemble_at_68030<B: BusM68k>(bus: &B, addr: u32) -> DisassembledInstruction {
    disassemble_at_internal(bus, addr, true, true, true)
}

/// Disassemble one instruction at `addr` using the specified [`M68kModel`].
pub fn disassemble_at_model<B: BusM68k>(
    bus: &B,
    addr: u32,
    model: M68kModel,
) -> DisassembledInstruction {
    let is_030 = matches!(model, M68kModel::Mc68030);
    disassemble_at_internal(bus, addr, is_030, is_030, is_030)
}

fn disassemble_at_internal<B: BusM68k>(
    bus: &B,
    addr: u32,
    is_68030: bool,
    has_pmmu: bool,
    has_fpu: bool,
) -> DisassembledInstruction {
    let mut words = [0u16; MAX_INSTRUCTION_WORDS];
    let opcode = bus.peek16(addr);
    words[0] = opcode;
    let raw_kind = if is_68030 {
        OPCODE_TABLE_68030[usize::from(opcode)]
    } else {
        OPCODE_TABLE[usize::from(opcode)]
    };
    let kind = match raw_kind {
        OpKind::Pmmu if !has_pmmu => OpKind::LineF,
        OpKind::Fpu if !has_fpu => OpKind::LineF,
        other => other,
    };

    let mut cursor = WordCursor {
        bus,
        addr,
        words: &mut words,
        count: 1,
        is_68030,
    };
    measure_extension_words(&mut cursor, kind, opcode);

    let word_len = cursor.count;
    DisassembledInstruction {
        addr,
        opcode,
        words,
        len: (word_len * 2) as u8,
        kind,
        is_68030,
    }
}

/// Disassemble the instruction at `cpu.pc` using side-effect-free [`BusM68k::peek16`].
pub fn disassemble<B: BusM68k, A: M68kArch>(cpu: &CpuM68k<A>, bus: &B) -> DisassembledInstruction {
    disassemble_at_internal(
        bus,
        cpu.pc & A::ADDR_MASK,
        A::IS_68030,
        A::HAS_PMMU,
        A::HAS_FPU,
    )
}

struct WordCursor<'a, B: BusM68k> {
    bus: &'a B,
    addr: u32,
    words: &'a mut [u16; MAX_INSTRUCTION_WORDS],
    count: usize,
    is_68030: bool,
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

    fn consume_indexed_ext(&mut self) {
        let ext = self.next_word();
        if self.is_68030 && (ext & 0x0100) != 0 {
            let bd_size = (ext >> 4) & 3;
            if bd_size == 2 {
                let _ = self.next_word();
            } else if bd_size == 3 {
                let _ = self.next_word();
                let _ = self.next_word();
            }
            let iis = ext & 7;
            let od_code = if (ext & 0x0040) != 0 {
                if iis <= 3 {
                    iis
                } else {
                    0
                }
            } else if iis == 0 || iis == 4 {
                0
            } else {
                iis & 3
            };
            if od_code == 2 {
                let _ = self.next_word();
            } else if od_code == 3 {
                let _ = self.next_word();
                let _ = self.next_word();
            }
        }
    }

    fn consume_ea(&mut self, mode: u16, reg: u16, size: Size) {
        match mode & 7 {
            5 => {
                let _ = self.next_word();
            }
            6 => self.consume_indexed_ext(),
            7 => match reg & 7 {
                0 | 2 => {
                    let _ = self.next_word();
                }
                1 => {
                    let _ = self.next_word();
                    let _ = self.next_word();
                }
                3 => self.consume_indexed_ext(),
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

    fn consume_ea_fpu_fmt(&mut self, mode: u16, reg: u16, fmt: u16) {
        if mode == 7 && reg == 4 {
            let words = match fmt {
                0 | 1 => 2, // .L / .S
                2 | 3 => 6, // .X / .P
                5 => 4,     // .D
                _ => 1,     // .W / .B
            };
            for _ in 0..words {
                let _ = self.next_word();
            }
        } else {
            self.consume_ea(mode, reg, Size::Long);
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
        | OpKind::Extb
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
        | OpKind::Bkpt
        | OpKind::Rtm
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
        | OpKind::Dbcc
        | OpKind::Rtd
        | OpKind::Movec
        | OpKind::Pack
        | OpKind::Unpk => {
            let _ = c.next_word();
        }

        OpKind::LinkLong | OpKind::Cas2 => {
            let _ = c.next_word();
            let _ = c.next_word();
        }

        OpKind::Callm => {
            let _ = c.next_word();
            c.consume_ea(mode, reg, Size::Long);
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

        OpKind::Chk2Cmp2 | OpKind::Cas | OpKind::Moves | OpKind::Bitfield => {
            let _ = c.next_word();
            c.consume_ea(mode, reg, Size::Long);
        }
        OpKind::MulLong | OpKind::DivLong => {
            let _ = c.next_word();
            c.consume_ea(mode, reg, Size::Long);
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
        | OpKind::MoveFromCcr
        | OpKind::MoveToCcr
        | OpKind::MoveToSr
        | OpKind::Mulu
        | OpKind::Muls
        | OpKind::Divu
        | OpKind::Divs
        | OpKind::ShiftMem => {
            c.consume_ea(mode, reg, Size::Word);
        }
        OpKind::Chk => {
            let size = if c.is_68030 && ((op >> 6) & 7) == 4 {
                Size::Long
            } else {
                Size::Word
            };
            c.consume_ea(mode, reg, size);
        }
        OpKind::Nbcd | OpKind::Tas | OpKind::Scc => {
            c.consume_ea(mode, reg, Size::Byte);
        }
        OpKind::Trapcc => {
            if reg == 2 {
                let _ = c.next_word();
            } else if reg == 3 {
                let _ = c.next_word();
                let _ = c.next_word();
            }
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
            let disp8 = (op & 0x00FF) as u8;
            if disp8 == 0 {
                let _ = c.next_word();
            } else if c.is_68030 && disp8 == 0xFF {
                let _ = c.next_word();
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
        OpKind::Pmmu => {
            let cp_type = (op >> 6) & 7;
            match cp_type {
                0 => {
                    let cmd = c.next_word();
                    let opclass = (cmd >> 13) & 7;
                    let sub = (cmd >> 10) & 7;
                    if opclass == 1 && (sub == 1 || sub == 4) {
                        // PFLUSHA / PFLUSH fc,#mask have no EA words.
                    } else if opclass == 2
                        && (sub == 2 || sub == 3)
                        && (cmd & 0x0200) == 0
                        && mode == 7
                        && reg == 4
                    {
                        // PMOVE #imm64, SRP/CRP consumes 4 extension words.
                        for _ in 0..4 {
                            let _ = c.next_word();
                        }
                    } else if opclass == 3 {
                        c.consume_ea(mode, reg, Size::Word);
                    } else {
                        c.consume_ea(mode, reg, Size::Long);
                    }
                }
                1 => {
                    let _ = c.next_word(); // condition word
                    if mode == 1 {
                        let _ = c.next_word(); // PDBcc disp16
                    } else if mode == 7 && reg == 2 {
                        let _ = c.next_word();
                    } else if mode == 7 && reg == 3 {
                        let _ = c.next_word();
                        let _ = c.next_word();
                    } else if !(mode == 7 && reg == 4) {
                        c.consume_ea(mode, reg, Size::Byte);
                    }
                }
                2 => {
                    let _ = c.next_word();
                }
                3 => {
                    let _ = c.next_word();
                    let _ = c.next_word();
                }
                _ => {}
            }
        }
        OpKind::Fpu => {
            let cp_type = (op >> 6) & 7;
            match cp_type {
                0 => {
                    let cmd = c.next_word();
                    let opclass = (cmd >> 13) & 7;
                    match opclass {
                        0 => {} // reg-to-reg
                        2 => {
                            let fmt = (cmd >> 10) & 7;
                            if fmt != 7 {
                                c.consume_ea_fpu_fmt(mode, reg, fmt);
                            }
                        }
                        3 | 6 | 7 => c.consume_ea(mode, reg, Size::Long),
                        4 | 5 => {
                            let reg_mask = (cmd >> 10) & 7;
                            if opclass == 4 && mode == 7 && reg == 4 {
                                for _ in 0..(reg_mask.count_ones() * 2) {
                                    let _ = c.next_word();
                                }
                            } else {
                                c.consume_ea(mode, reg, Size::Long);
                            }
                        }
                        _ => {}
                    }
                }
                1 => {
                    let _ = c.next_word(); // predicate word
                    if mode == 1 {
                        let _ = c.next_word(); // FDBcc disp16
                    } else if mode == 7 && reg == 2 {
                        let _ = c.next_word();
                    } else if mode == 7 && reg == 3 {
                        let _ = c.next_word();
                        let _ = c.next_word();
                    } else if !(mode == 7 && reg == 4) {
                        c.consume_ea(mode, reg, Size::Byte);
                    }
                }
                2 => {
                    let _ = c.next_word();
                }
                3 => {
                    let _ = c.next_word();
                    let _ = c.next_word();
                }
                4 | 5 => c.consume_ea(mode, reg, Size::Long),
                _ => {}
            }
        }
    }
}

struct SliceCursor<'a> {
    addr: u32,
    words: &'a [u16; MAX_INSTRUCTION_WORDS],
    idx: usize,
    is_68030: bool,
}

impl SliceCursor<'_> {
    fn next_word(&mut self) -> u16 {
        let w = if self.idx < MAX_INSTRUCTION_WORDS {
            self.words[self.idx]
        } else {
            0
        };
        self.idx += 1;
        w
    }

    fn next_long(&mut self) -> u32 {
        let hi = self.next_word();
        let lo = self.next_word();
        (u32::from(hi) << 16) | u32::from(lo)
    }

    fn ext_pc(&self) -> u32 {
        self.addr.wrapping_add((self.idx * 2) as u32)
    }

    fn next_imm(&mut self, size: Size) -> u32 {
        match size {
            Size::Byte => u32::from(self.next_word() & 0x00FF),
            Size::Word => u32::from(self.next_word()),
            Size::Long => self.next_long(),
        }
    }

    fn fmt_indexed_full(
        &mut self,
        f: &mut fmt::Formatter<'_>,
        ext: u16,
        is_pc: bool,
        base_reg: u16,
    ) -> fmt::Result {
        if !self.is_68030 || (ext & 0x0100) == 0 {
            return fmt_brief_indexed(f, ext, is_pc, base_reg, self.is_68030);
        }
        let bs = (ext & 0x0080) != 0;
        let is = (ext & 0x0040) != 0;
        let bd_size = (ext >> 4) & 3;
        let iis = ext & 7;

        let bd: Option<i32> = match bd_size {
            2 => Some(i32::from(self.next_word() as i16)),
            3 => Some(self.next_long() as i32),
            _ => None,
        };
        let od_code = if is {
            if iis <= 3 {
                iis
            } else {
                0
            }
        } else if iis == 0 || iis == 4 {
            0
        } else {
            iis & 3
        };
        let od: Option<i32> = match od_code {
            2 => Some(i32::from(self.next_word() as i16)),
            3 => Some(self.next_long() as i32),
            _ => None,
        };

        let is_indirect = iis != 0 && (!is || iis <= 3);
        let is_post = !is && iis >= 5;

        f.write_char('(')?;
        if is_indirect {
            f.write_char('[')?;
        }
        let mut need_comma = false;
        if let Some(d) = bd {
            fmt_signed_i32(f, d)?;
            need_comma = true;
        }
        if !bs {
            if need_comma {
                f.write_char(',')?;
            }
            if is_pc {
                f.write_str("PC")?;
            } else {
                write!(f, "A{}", base_reg)?;
            }
            need_comma = true;
        }
        if !is && !is_post {
            if need_comma {
                f.write_char(',')?;
            }
            fmt_index_reg(f, ext, true)?;
        }
        if is_indirect {
            f.write_char(']')?;
        }
        if !is && is_post {
            f.write_char(',')?;
            fmt_index_reg(f, ext, true)?;
        }
        if let Some(d) = od {
            f.write_char(',')?;
            fmt_signed_i32(f, d)?;
        }
        f.write_char(')')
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
                self.fmt_indexed_full(f, ext, false, reg)
            }
            _ => match reg & 7 {
                0 => {
                    let a = self.next_word();
                    write!(f, "(${:04X}).W", a)
                }
                1 => {
                    let a = self.next_long();
                    write!(f, "(${:08X}).L", a)
                }
                2 => {
                    let pc = self.ext_pc();
                    let d = self.next_word() as i16;
                    let target = pc.wrapping_add(i32::from(d) as u32);
                    if self.is_68030 {
                        write!(f, "${:08X}(PC)", target)
                    } else {
                        write!(f, "${:06X}(PC)", target & 0x00FF_FFFF)
                    }
                }
                3 => {
                    let ext = self.next_word();
                    self.fmt_indexed_full(f, ext, true, 0)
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

fn fmt_signed_i32(f: &mut fmt::Formatter<'_>, d: i32) -> fmt::Result {
    if d < 0 {
        write!(f, "-${:X}", d.unsigned_abs())
    } else {
        write!(f, "${:X}", d)
    }
}

fn fmt_index_reg(f: &mut fmt::Formatter<'_>, ext: u16, allow_scale: bool) -> fmt::Result {
    let idx_prefix = if (ext & 0x8000) != 0 { 'A' } else { 'D' };
    let idx_reg = (ext >> 12) & 7;
    let idx_size = if (ext & 0x0800) != 0 { 'L' } else { 'W' };
    write!(f, "{}{}.{}", idx_prefix, idx_reg, idx_size)?;
    if allow_scale {
        let scale = 1u8 << ((ext >> 9) & 3);
        if scale > 1 {
            write!(f, "*{}", scale)?;
        }
    }
    Ok(())
}

fn fmt_brief_indexed(
    f: &mut fmt::Formatter<'_>,
    ext: u16,
    is_pc: bool,
    base_reg: u16,
    allow_scale: bool,
) -> fmt::Result {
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
    fmt_index_reg(f, ext, allow_scale)?;
    f.write_char(')')
}

fn fmt_reg_list(f: &mut fmt::Formatter<'_>, mask: u16, predec: bool) -> fmt::Result {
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

fn fmt_ctrl_reg(rc: u16) -> &'static str {
    match rc {
        0x000 => "SFC",
        0x001 => "DFC",
        0x002 => "CACR",
        0x800 => "USP",
        0x801 => "VBR",
        0x802 => "CAAR",
        0x803 => "MSP",
        0x804 => "ISP",
        _ => "?",
    }
}

fn fmt_pmmu_cond(cond: u16) -> &'static str {
    match cond & 0xF {
        0 => "BS",
        1 => "BC",
        2 => "LS",
        3 => "LC",
        4 => "SS",
        5 => "SC",
        6 => "AS",
        7 => "AC",
        8 => "WS",
        9 => "WC",
        10 => "IS",
        11 => "IC",
        12 => "GS",
        13 => "GC",
        14 => "CS",
        _ => "CC",
    }
}

fn fmt_fpu_cond(pred: u16) -> &'static str {
    match pred & 0x1F {
        0x00 => "F",
        0x01 => "EQ",
        0x02 => "OGT",
        0x03 => "OGE",
        0x04 => "OLT",
        0x05 => "OLE",
        0x06 => "OGL",
        0x07 => "OR",
        0x08 => "UN",
        0x09 => "UEQ",
        0x0A => "UGT",
        0x0B => "UGE",
        0x0C => "ULT",
        0x0D => "ULE",
        0x0E => "NE",
        0x0F => "T",
        0x10 => "SF",
        0x11 => "SEQ",
        0x12 => "GT",
        0x13 => "GE",
        0x14 => "LT",
        0x15 => "LE",
        0x16 => "GL",
        0x17 => "GLE",
        0x18 => "NGLE",
        0x19 => "NGL",
        0x1A => "NLE",
        0x1B => "NLT",
        0x1C => "NGE",
        0x1D => "NGT",
        0x1E => "SNE",
        _ => "ST",
    }
}

fn fmt_fpu_op(fop: u16) -> &'static str {
    match fop & 0x7F {
        0x00 => "FMOVE",
        0x01 => "FINT",
        0x02 => "FSINH",
        0x03 => "FINTRZ",
        0x04 => "FSQRT",
        0x06 => "FLOGNP1",
        0x08 => "FETOXM1",
        0x09 => "FTANH",
        0x0A => "FATAN",
        0x0C => "FASIN",
        0x0D => "FATANH",
        0x0E => "FSIN",
        0x0F => "FTAN",
        0x10 => "FETOX",
        0x11 => "FTWOTOX",
        0x12 => "FTENTOX",
        0x14 => "FLOGN",
        0x15 => "FLOG10",
        0x16 => "FLOG2",
        0x18 => "FABS",
        0x19 => "FCOSH",
        0x1A => "FNEG",
        0x1C => "FACOS",
        0x1D => "FCOS",
        0x1E => "FGETEXP",
        0x1F => "FGETMAN",
        0x20 => "FDIV",
        0x21 => "FMOD",
        0x22 => "FADD",
        0x23 => "FMUL",
        0x24 => "FSGLDIV",
        0x25 => "FREM",
        0x26 => "FSCALE",
        0x27 => "FSGLMUL",
        0x28 => "FSUB",
        0x30..=0x37 => "FSINCOS",
        0x38 => "FCMP",
        0x3A => "FTST",
        _ => "FOP?",
    }
}

fn fmt_fpu_fmt_suffix(fmt_code: u16) -> &'static str {
    match fmt_code & 7 {
        0 => "L",
        1 => "S",
        2 => "X",
        3 | 7 => "P",
        4 => "W",
        5 => "D",
        _ => "B",
    }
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
            is_68030: self.is_68030,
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
            OpKind::Chk2Cmp2 => {
                let size = Size::from_bits(op >> 9).unwrap_or(Size::Word);
                let ext = c.next_word();
                let mnem = if (ext & 0x0800) != 0 { "CHK2" } else { "CMP2" };
                let rpref = if (ext & 0x8000) != 0 { 'A' } else { 'D' };
                let rn = (ext >> 12) & 7;
                write!(f, "{}.{} ", mnem, size.suffix())?;
                c.fmt_ea(f, mode, reg, size)?;
                write!(f, ",{}{}", rpref, rn)
            }
            OpKind::Cas => {
                let size = match (op >> 9) & 3 {
                    1 => Size::Byte,
                    2 => Size::Word,
                    _ => Size::Long,
                };
                let ext = c.next_word();
                let du = (ext >> 6) & 7;
                let dc = ext & 7;
                write!(f, "CAS.{} D{},D{},", size.suffix(), dc, du)?;
                c.fmt_ea(f, mode, reg, size)
            }
            OpKind::Cas2 => {
                let suffix = if (op & 0x0200) != 0 { "L" } else { "W" };
                let e1 = c.next_word();
                let e2 = c.next_word();
                let p1 = if (e1 & 0x8000) != 0 { 'A' } else { 'D' };
                let p2 = if (e2 & 0x8000) != 0 { 'A' } else { 'D' };
                write!(
                    f,
                    "CAS2.{} D{}:D{},D{}:D{},({}{}):({}{})",
                    suffix,
                    e1 & 7,
                    e2 & 7,
                    (e1 >> 6) & 7,
                    (e2 >> 6) & 7,
                    p1,
                    (e1 >> 12) & 7,
                    p2,
                    (e2 >> 12) & 7
                )
            }
            OpKind::Moves => {
                let size = Size::from_bits(op >> 6).unwrap_or(Size::Word);
                let ext = c.next_word();
                let p = if (ext & 0x8000) != 0 { 'A' } else { 'D' };
                let rn = (ext >> 12) & 7;
                write!(f, "MOVES.{} ", size.suffix())?;
                if (ext & 0x0800) != 0 {
                    write!(f, "{}{},", p, rn)?;
                    c.fmt_ea(f, mode, reg, size)
                } else {
                    c.fmt_ea(f, mode, reg, size)?;
                    write!(f, ",{}{}", p, rn)
                }
            }
            OpKind::Callm => {
                let arg = c.next_word() & 0xFF;
                write!(f, "CALLM #${:02X},", arg)?;
                c.fmt_ea(f, mode, reg, Size::Long)
            }
            OpKind::Rtm => {
                let p = if (op & 0x0008) != 0 { 'A' } else { 'D' };
                write!(f, "RTM {}{}", p, reg)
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
            OpKind::MoveFromCcr => {
                f.write_str("MOVE.W CCR,")?;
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
            OpKind::Bkpt => write!(f, "BKPT #{}", reg),
            OpKind::Pea => {
                f.write_str("PEA ")?;
                c.fmt_ea(f, mode, reg, Size::Long)
            }
            OpKind::Ext => {
                let suffix = if (op & 0x0040) == 0 { "W" } else { "L" };
                write!(f, "EXT.{} D{}", suffix, reg)
            }
            OpKind::Extb => write!(f, "EXTB.L D{}", reg),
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
            OpKind::MulLong => {
                let ext = c.next_word();
                let dl = (ext >> 12) & 7;
                let signed = (ext & 0x0800) != 0;
                let is_64 = (ext & 0x0400) != 0;
                let dh = ext & 7;
                write!(f, "{} ", if signed { "MULS.L" } else { "MULU.L" })?;
                c.fmt_ea(f, mode, reg, Size::Long)?;
                if is_64 {
                    write!(f, ",D{}:D{}", dh, dl)
                } else {
                    write!(f, ",D{}", dl)
                }
            }
            OpKind::DivLong => {
                let ext = c.next_word();
                let dq = (ext >> 12) & 7;
                let signed = (ext & 0x0800) != 0;
                let is_64 = (ext & 0x0400) != 0;
                let dr = ext & 7;
                let mnem = match (signed, is_64, dr == dq) {
                    (true, false, false) => "DIVSL.L",
                    (false, false, false) => "DIVUL.L",
                    (true, _, _) => "DIVS.L",
                    (false, _, _) => "DIVU.L",
                };
                write!(f, "{} ", mnem)?;
                c.fmt_ea(f, mode, reg, Size::Long)?;
                if is_64 || dr != dq {
                    write!(f, ",D{}:D{}", dr, dq)
                } else {
                    write!(f, ",D{}", dq)
                }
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
            OpKind::LinkLong => {
                let d = c.next_long() as i32;
                write!(f, "LINK.L A{},#", reg)?;
                fmt_signed_i32(f, d)
            }
            OpKind::Unlk => write!(f, "UNLK A{}", reg),
            OpKind::MoveToUsp => write!(f, "MOVE.L A{},USP", reg),
            OpKind::MoveFromUsp => write!(f, "MOVE.L USP,A{}", reg),
            OpKind::Movec => {
                let ext = c.next_word();
                let p = if (ext & 0x8000) != 0 { 'A' } else { 'D' };
                let rn = (ext >> 12) & 7;
                let rc = fmt_ctrl_reg(ext & 0x0FFF);
                if (op & 1) != 0 {
                    write!(f, "MOVEC {}{},{}", p, rn, rc)
                } else {
                    write!(f, "MOVEC {},{}{}", rc, p, rn)
                }
            }
            OpKind::Reset => f.write_str("RESET"),
            OpKind::Nop => f.write_str("NOP"),
            OpKind::Stop => write!(f, "STOP #${:04X}", c.next_word()),
            OpKind::Rte => f.write_str("RTE"),
            OpKind::Rtd => {
                let d = c.next_word() as i16;
                f.write_str("RTD #")?;
                fmt_signed_disp16(f, d)
            }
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
                let is_long = self.is_68030 && ((op >> 6) & 7) == 4;
                let (suffix, size) = if is_long {
                    ("L", Size::Long)
                } else {
                    ("W", Size::Word)
                };
                write!(f, "CHK.{} ", suffix)?;
                c.fmt_ea(f, mode, reg, size)?;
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
            OpKind::Trapcc => {
                let cond = Condition::from_bits(op >> 8);
                match reg {
                    2 => write!(f, "TRAP{}.W #${:04X}", cond.mnemonic(), c.next_word()),
                    3 => write!(f, "TRAP{}.L #${:08X}", cond.mnemonic(), c.next_long()),
                    _ => write!(f, "TRAP{}", cond.mnemonic()),
                }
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
                if self.is_68030 {
                    write!(f, "DB{} D{},${:08X}", suffix, reg, target)
                } else {
                    write!(f, "DB{} D{},${:06X}", suffix, reg, target & 0x00FF_FFFF)
                }
            }
            OpKind::Bra | OpKind::Bsr | OpKind::Bcc => {
                let disp8_raw = (op & 0xFF) as u8;
                let disp8 = disp8_raw as i8;
                let (width, disp) = if disp8 == 0 {
                    ("W", i32::from(c.next_word() as i16))
                } else if self.is_68030 && disp8_raw == 0xFF {
                    ("L", c.next_long() as i32)
                } else {
                    ("S", i32::from(disp8))
                };
                let target = self.addr.wrapping_add(2).wrapping_add(disp as u32);
                let mnem = match self.kind {
                    OpKind::Bra => "BRA",
                    OpKind::Bsr => "BSR",
                    _ => "",
                };
                if self.is_68030 {
                    if mnem.is_empty() {
                        let cond = Condition::from_bits(op >> 8);
                        write!(f, "B{}.{} ${:08X}", cond.mnemonic(), width, target)
                    } else {
                        write!(f, "{}.{} ${:08X}", mnem, width, target)
                    }
                } else if mnem.is_empty() {
                    let cond = Condition::from_bits(op >> 8);
                    write!(
                        f,
                        "B{}.{} ${:06X}",
                        cond.mnemonic(),
                        width,
                        target & 0x00FF_FFFF
                    )
                } else {
                    write!(f, "{}.{} ${:06X}", mnem, width, target & 0x00FF_FFFF)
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
            OpKind::Pack | OpKind::Unpk => {
                let mnem = if self.kind == OpKind::Pack {
                    "PACK"
                } else {
                    "UNPK"
                };
                let adj = c.next_word();
                if (op & 0x0008) != 0 {
                    write!(f, "{} -(A{}),-(A{}),#${:04X}", mnem, reg, rx, adj)
                } else {
                    write!(f, "{} D{},D{},#${:04X}", mnem, reg, rx, adj)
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
            OpKind::Bitfield => {
                let bf_op = (op >> 8) & 7;
                let mnem = match bf_op {
                    0 => "BFTST",
                    1 => "BFEXTU",
                    2 => "BFCHG",
                    3 => "BFEXTS",
                    4 => "BFCLR",
                    5 => "BFFFO",
                    6 => "BFSET",
                    _ => "BFINS",
                };
                let ext = c.next_word();
                let dn = (ext >> 12) & 7;
                write!(f, "{} ", mnem)?;
                if bf_op == 7 {
                    write!(f, "D{},", dn)?;
                }
                c.fmt_ea(f, mode, reg, Size::Long)?;
                f.write_char('{')?;
                if (ext & 0x0800) != 0 {
                    write!(f, "D{}:", (ext >> 6) & 7)?;
                } else {
                    write!(f, "{}:", (ext >> 6) & 31)?;
                }
                if (ext & 0x0020) != 0 {
                    write!(f, "D{}", ext & 7)?;
                } else {
                    let w = ext & 31;
                    write!(f, "{}", if w == 0 { 32 } else { w })?;
                }
                f.write_char('}')?;
                if matches!(bf_op, 1 | 3 | 5) {
                    write!(f, ",D{}", dn)?;
                }
                Ok(())
            }
            OpKind::Pmmu => self.fmt_pmmu(f, &mut c, op, mode, reg),
            OpKind::Fpu => self.fmt_fpu(f, &mut c, op, mode, reg),
        }
    }
}

impl DisassembledInstruction {
    fn fmt_pmmu(
        &self,
        f: &mut fmt::Formatter<'_>,
        c: &mut SliceCursor<'_>,
        op: u16,
        mode: u16,
        reg: u16,
    ) -> fmt::Result {
        let cp_type = (op >> 6) & 7;
        match cp_type {
            0 => {
                let cmd = c.next_word();
                let opclass = (cmd >> 13) & 7;
                match opclass {
                    0 => {
                        let rname = if ((cmd >> 10) & 7) == 2 { "TT0" } else { "TT1" };
                        let to_mem = (cmd & 0x0200) != 0;
                        if to_mem {
                            write!(f, "PMOVE {},", rname)?;
                            c.fmt_ea(f, mode, reg, Size::Long)
                        } else {
                            f.write_str("PMOVE ")?;
                            c.fmt_ea(f, mode, reg, Size::Long)?;
                            write!(f, ",{}", rname)
                        }
                    }
                    1 => match (cmd >> 10) & 7 {
                        0 => {
                            let rw = if (cmd & 0x0200) != 0 { 'R' } else { 'W' };
                            write!(f, "PLOAD{} #${:02X},", rw, cmd & 0x1F)?;
                            c.fmt_ea(f, mode, reg, Size::Long)
                        }
                        1 => f.write_str("PFLUSHA"),
                        4 => write!(f, "PFLUSH #${:02X},#{}", cmd & 0x1F, (cmd >> 5) & 7),
                        6 => {
                            write!(f, "PFLUSH #${:02X},#{},", cmd & 0x1F, (cmd >> 5) & 7)?;
                            c.fmt_ea(f, mode, reg, Size::Long)
                        }
                        _ => write!(f, "PMMU ${:04X},${:04X}", op, cmd),
                    },
                    2 => {
                        let preg = (cmd >> 10) & 7;
                        let rname = match preg {
                            0 => "TC",
                            2 => "SRP",
                            3 => "CRP",
                            _ => "?",
                        };
                        let to_mem = (cmd & 0x0200) != 0;
                        if to_mem {
                            write!(f, "PMOVE {},", rname)?;
                            c.fmt_ea(f, mode, reg, Size::Long)
                        } else if (preg == 2 || preg == 3) && mode == 7 && reg == 4 {
                            let hi = c.next_long();
                            let lo = c.next_long();
                            write!(f, "PMOVE #${:08X}{:08X},{}", hi, lo, rname)
                        } else {
                            f.write_str("PMOVE ")?;
                            c.fmt_ea(f, mode, reg, Size::Long)?;
                            write!(f, ",{}", rname)
                        }
                    }
                    3 => {
                        let to_mem = (cmd & 0x0200) != 0;
                        if to_mem {
                            f.write_str("PMOVE MMUSR,")?;
                            c.fmt_ea(f, mode, reg, Size::Word)
                        } else {
                            f.write_str("PMOVE ")?;
                            c.fmt_ea(f, mode, reg, Size::Word)?;
                            f.write_str(",MMUSR")
                        }
                    }
                    4 => {
                        let rw = if (cmd & 0x0200) != 0 { 'R' } else { 'W' };
                        let level = (cmd >> 10) & 7;
                        write!(f, "PTEST{} #${:02X},", rw, cmd & 0x1F)?;
                        c.fmt_ea(f, mode, reg, Size::Long)?;
                        write!(f, ",#{}", level)?;
                        if (cmd & 0x0100) != 0 {
                            write!(f, ",A{}", (cmd >> 5) & 7)?;
                        }
                        Ok(())
                    }
                    _ => write!(f, "PMMU ${:04X},${:04X}", op, cmd),
                }
            }
            1 => {
                let cond = fmt_pmmu_cond(c.next_word());
                if mode == 1 {
                    let d = c.next_word() as i16;
                    let target = self.addr.wrapping_add(4).wrapping_add(i32::from(d) as u32);
                    write!(f, "PDB{} D{},${:08X}", cond, reg, target)
                } else if mode == 7 && (reg == 2 || reg == 3 || reg == 4) {
                    match reg {
                        2 => write!(f, "PTRAP{}.W #${:04X}", cond, c.next_word()),
                        3 => write!(f, "PTRAP{}.L #${:08X}", cond, c.next_long()),
                        _ => write!(f, "PTRAP{}", cond),
                    }
                } else {
                    write!(f, "PS{} ", cond)?;
                    c.fmt_ea(f, mode, reg, Size::Byte)
                }
            }
            2 => {
                let d = c.next_word() as i16;
                let target = self.addr.wrapping_add(2).wrapping_add(i32::from(d) as u32);
                write!(f, "PB{}.W ${:08X}", fmt_pmmu_cond(op), target)
            }
            3 => {
                let d = c.next_long() as i32;
                let target = self.addr.wrapping_add(2).wrapping_add(d as u32);
                write!(f, "PB{}.L ${:08X}", fmt_pmmu_cond(op), target)
            }
            _ => write!(f, "LINEF ${:04X}", op),
        }
    }

    fn fmt_fpu(
        &self,
        f: &mut fmt::Formatter<'_>,
        c: &mut SliceCursor<'_>,
        op: u16,
        mode: u16,
        reg: u16,
    ) -> fmt::Result {
        let cp_type = (op >> 6) & 7;
        match cp_type {
            0 => {
                let cmd = c.next_word();
                let opclass = (cmd >> 13) & 7;
                match opclass {
                    0 => {
                        let src = (cmd >> 10) & 7;
                        let dst = (cmd >> 7) & 7;
                        let fop = cmd & 0x7F;
                        let mnem = fmt_fpu_op(fop);
                        if fop == 0x3A {
                            write!(f, "{}.X FP{}", mnem, src)
                        } else if (0x30..=0x37).contains(&fop) {
                            write!(f, "FSINCOS.X FP{},FP{}:FP{}", src, fop & 7, dst)
                        } else {
                            write!(f, "{}.X FP{},FP{}", mnem, src, dst)
                        }
                    }
                    2 => {
                        let fmt_code = (cmd >> 10) & 7;
                        let dst = (cmd >> 7) & 7;
                        let fop = cmd & 0x7F;
                        if fmt_code == 7 {
                            write!(f, "FMOVECR.X #${:02X},FP{}", fop, dst)
                        } else {
                            let mnem = fmt_fpu_op(fop);
                            let suf = fmt_fpu_fmt_suffix(fmt_code);
                            let ea_sz = match fmt_code {
                                4 => Size::Word,
                                6 => Size::Byte,
                                _ => Size::Long,
                            };
                            write!(f, "{}.{} ", mnem, suf)?;
                            c.fmt_ea(f, mode, reg, ea_sz)?;
                            if fop == 0x3A {
                                Ok(())
                            } else if (0x30..=0x37).contains(&fop) {
                                write!(f, ",FP{}:FP{}", fop & 7, dst)
                            } else {
                                write!(f, ",FP{}", dst)
                            }
                        }
                    }
                    3 => {
                        let fmt_code = (cmd >> 10) & 7;
                        let src = (cmd >> 7) & 7;
                        let suf = fmt_fpu_fmt_suffix(fmt_code);
                        write!(f, "FMOVE.{} FP{},", suf, src)?;
                        c.fmt_ea(f, mode, reg, Size::Long)
                    }
                    4 | 5 => {
                        let to_mem = opclass == 5;
                        let rmask = (cmd >> 10) & 7;
                        let mnem = if rmask.count_ones() > 1 {
                            "FMOVEM.L"
                        } else {
                            "FMOVE.L"
                        };
                        write!(f, "{} ", mnem)?;
                        if to_mem {
                            fmt_fpu_ctrl_list(f, rmask)?;
                            f.write_char(',')?;
                            c.fmt_ea(f, mode, reg, Size::Long)
                        } else {
                            c.fmt_ea(f, mode, reg, Size::Long)?;
                            f.write_char(',')?;
                            fmt_fpu_ctrl_list(f, rmask)
                        }
                    }
                    6 | 7 => {
                        let to_mem = opclass == 7;
                        let is_dyn = (cmd & 0x0800) != 0;
                        let is_postinc_order = (cmd & 0x1000) != 0;
                        f.write_str("FMOVEM.X ")?;
                        if to_mem {
                            if is_dyn {
                                write!(f, "D{},", (cmd >> 4) & 7)?;
                            } else {
                                fmt_fp_reg_list(f, (cmd & 0xFF) as u8, is_postinc_order)?;
                                f.write_char(',')?;
                            }
                            c.fmt_ea(f, mode, reg, Size::Long)
                        } else {
                            c.fmt_ea(f, mode, reg, Size::Long)?;
                            f.write_char(',')?;
                            if is_dyn {
                                write!(f, "D{}", (cmd >> 4) & 7)
                            } else {
                                fmt_fp_reg_list(f, (cmd & 0xFF) as u8, is_postinc_order)
                            }
                        }
                    }
                    _ => write!(f, "FPU ${:04X},${:04X}", op, cmd),
                }
            }
            1 => {
                let pred = fmt_fpu_cond(c.next_word());
                if mode == 1 {
                    let d = c.next_word() as i16;
                    let target = self.addr.wrapping_add(4).wrapping_add(i32::from(d) as u32);
                    write!(f, "FDB{} D{},${:08X}", pred, reg, target)
                } else if mode == 7 && (reg == 2 || reg == 3 || reg == 4) {
                    match reg {
                        2 => write!(f, "FTRAP{}.W #${:04X}", pred, c.next_word()),
                        3 => write!(f, "FTRAP{}.L #${:08X}", pred, c.next_long()),
                        _ => write!(f, "FTRAP{}", pred),
                    }
                } else {
                    write!(f, "FS{} ", pred)?;
                    c.fmt_ea(f, mode, reg, Size::Byte)
                }
            }
            2 => {
                let d = c.next_word() as i16;
                if (op & 0x3F) == 0 && d == 0 {
                    f.write_str("FNOP")
                } else {
                    let target = self.addr.wrapping_add(2).wrapping_add(i32::from(d) as u32);
                    write!(f, "FB{}.W ${:08X}", fmt_fpu_cond(op), target)
                }
            }
            3 => {
                let d = c.next_long() as i32;
                let target = self.addr.wrapping_add(2).wrapping_add(d as u32);
                write!(f, "FB{}.L ${:08X}", fmt_fpu_cond(op), target)
            }
            4 => {
                f.write_str("FSAVE ")?;
                c.fmt_ea(f, mode, reg, Size::Long)
            }
            5 => {
                f.write_str("FRESTORE ")?;
                c.fmt_ea(f, mode, reg, Size::Long)
            }
            _ => write!(f, "LINEF ${:04X}", op),
        }
    }
}

fn fmt_fp_reg_list(f: &mut fmt::Formatter<'_>, mask: u8, postinc_order: bool) -> fmt::Result {
    // Normalize into bit 0 = FP0 .. bit 7 = FP7.
    let norm = if postinc_order {
        mask.reverse_bits()
    } else {
        mask
    };
    let mut first = true;
    let mut i = 0u8;
    while i < 8 {
        if (norm & (1 << i)) != 0 {
            let start = i;
            while i + 1 < 8 && (norm & (1 << (i + 1))) != 0 {
                i += 1;
            }
            if !first {
                f.write_char('/')?;
            }
            first = false;
            if start == i {
                write!(f, "FP{}", start)?;
            } else {
                write!(f, "FP{}-FP{}", start, i)?;
            }
        }
        i += 1;
    }
    if first {
        f.write_str("#0")?;
    }
    Ok(())
}

fn fmt_fpu_ctrl_list(f: &mut fmt::Formatter<'_>, mask: u16) -> fmt::Result {
    let mut first = true;
    for (bit, name) in [(4, "FPCR"), (2, "FPSR"), (1, "FPIAR")] {
        if (mask & bit) != 0 {
            if !first {
                f.write_char('/')?;
            }
            first = false;
            f.write_str(name)?;
        }
    }
    if first {
        f.write_str("#0")?;
    }
    Ok(())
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
