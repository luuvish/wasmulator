// SPDX-License-Identifier: MIT
//! Lightweight, side-effect-free Zilog Z80A disassembler.
//!
//! Decodes all official and undocumented Z80 instructions across unprefixed,
//! `CB`, `ED`, `DD`, `FD`, `DDCB`, and `FDCB` opcode spaces using [`BusZ80::peek_mem`].

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::BusZ80;

/// Prefix classification of a decoded Z80 instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OpcodeSpace {
    /// Unprefixed main opcode page (`0x00..=0xFF`).
    Main,
    /// `CB` bit/rotate/shift page.
    Cb,
    /// `ED` extended page.
    Ed,
    /// `DD` (`IX`) indexed page.
    Dd,
    /// `FD` (`IY`) indexed page.
    Fd,
    /// `DDCB` displaced `IX` bit/rotate/shift page.
    DdCb,
    /// `FDCB` displaced `IY` bit/rotate/shift page.
    FdCb,
    /// Redundant `DD`/`FD` prefix immediately followed by `DD`, `FD`, or `ED`.
    RedundantPrefix,
}

/// Decoded single Z80 instruction produced by [`disassemble_at`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DisassembledInstruction {
    /// Start address of the instruction.
    pub addr: u16,
    /// Raw encoded instruction bytes (indices `len..4` are 0).
    pub bytes: [u8; 4],
    /// Instruction length in bytes (`1..=4`).
    pub len: u8,
    /// Opcode prefix space.
    pub space: OpcodeSpace,
    /// True for documented Z80 opcodes, false for undocumented opcodes.
    pub official: bool,
}

impl DisassembledInstruction {
    /// Format the disassembled instruction as an owned `String` (e.g. `"LD IX, $1234"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

const REG8_STD: [&str; 8] = ["B", "C", "D", "E", "H", "L", "(HL)", "A"];
const REG8_IX: [&str; 8] = ["B", "C", "D", "E", "IXH", "IXL", "(IX)", "A"];
const REG8_IY: [&str; 8] = ["B", "C", "D", "E", "IYH", "IYL", "(IY)", "A"];
const RP_STD: [&str; 4] = ["BC", "DE", "HL", "SP"];
const RP2_STD: [&str; 4] = ["BC", "DE", "HL", "AF"];
const CC_NAMES: [&str; 8] = ["NZ", "Z", "NC", "C", "PO", "PE", "P", "M"];
const ALU_NAMES: [&str; 8] = [
    "ADD A,", "ADC A,", "SUB", "SBC A,", "AND", "XOR", "OR", "CP",
];
const ROT_NAMES: [&str; 8] = ["RLC", "RRC", "RL", "RR", "SLA", "SRA", "SLL", "SRL"];

fn fmt_disp(f: &mut fmt::Formatter<'_>, idx_name: &str, d: u8) -> fmt::Result {
    let signed = d as i8;
    if signed >= 0 {
        write!(f, "({}+${:02X})", idx_name, signed as u8)
    } else {
        write!(f, "({}-${:02X})", idx_name, signed.unsigned_abs())
    }
}

fn rel_target(addr: u16, len: u8, disp: u8) -> u16 {
    addr.wrapping_add(u16::from(len))
        .wrapping_add(i16::from(disp as i8) as u16)
}

fn rp_name(space: OpcodeSpace, idx: usize) -> &'static str {
    if idx == 2 {
        match space {
            OpcodeSpace::Dd => "IX",
            OpcodeSpace::Fd => "IY",
            _ => "HL",
        }
    } else {
        RP_STD[idx]
    }
}

fn rp2_name(space: OpcodeSpace, idx: usize) -> &'static str {
    if idx == 2 {
        match space {
            OpcodeSpace::Dd => "IX",
            OpcodeSpace::Fd => "IY",
            _ => "HL",
        }
    } else {
        RP2_STD[idx]
    }
}

fn reg8_idx_name(space: OpcodeSpace, idx: usize) -> &'static str {
    match space {
        OpcodeSpace::Dd => REG8_IX[idx],
        OpcodeSpace::Fd => REG8_IY[idx],
        _ => REG8_STD[idx],
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.space {
            OpcodeSpace::RedundantPrefix => write!(f, "*PREFIX ${:02X}", self.bytes[0]),
            OpcodeSpace::Cb => self.fmt_cb(f),
            OpcodeSpace::Ed => self.fmt_ed(f),
            OpcodeSpace::DdCb => self.fmt_indexed_cb(f, "IX"),
            OpcodeSpace::FdCb => self.fmt_indexed_cb(f, "IY"),
            OpcodeSpace::Main | OpcodeSpace::Dd | OpcodeSpace::Fd => self.fmt_main_or_idx(f),
        }
    }
}

impl DisassembledInstruction {
    fn fmt_cb(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = self.bytes[1];
        let group = op >> 6;
        let y = usize::from((op >> 3) & 7);
        let r = usize::from(op & 7);
        match group {
            0 => {
                let pfx = if y == 6 { "*" } else { "" };
                write!(f, "{}{} {}", pfx, ROT_NAMES[y], REG8_STD[r])
            }
            1 => write!(f, "BIT {}, {}", y, REG8_STD[r]),
            2 => write!(f, "RES {}, {}", y, REG8_STD[r]),
            _ => write!(f, "SET {}, {}", y, REG8_STD[r]),
        }
    }

    fn fmt_indexed_cb(&self, f: &mut fmt::Formatter<'_>, idx_name: &str) -> fmt::Result {
        let d = self.bytes[2];
        let op = self.bytes[3];
        let group = op >> 6;
        let y = usize::from((op >> 3) & 7);
        let r = usize::from(op & 7);
        let pfx = if self.official { "" } else { "*" };
        match group {
            0 => {
                write!(f, "{}{} ", pfx, ROT_NAMES[y])?;
                fmt_disp(f, idx_name, d)?;
                if r != 6 {
                    write!(f, ", {}", REG8_STD[r])?;
                }
                Ok(())
            }
            1 => {
                write!(f, "{}BIT {}, ", pfx, y)?;
                fmt_disp(f, idx_name, d)
            }
            2 => {
                write!(f, "{}RES {}, ", pfx, y)?;
                fmt_disp(f, idx_name, d)?;
                if r != 6 {
                    write!(f, ", {}", REG8_STD[r])?;
                }
                Ok(())
            }
            _ => {
                write!(f, "{}SET {}, ", pfx, y)?;
                fmt_disp(f, idx_name, d)?;
                if r != 6 {
                    write!(f, ", {}", REG8_STD[r])?;
                }
                Ok(())
            }
        }
    }

    fn fmt_ed(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = self.bytes[1];
        let nn = u16::from_le_bytes([self.bytes[2], self.bytes[3]]);
        match op {
            0x40 | 0x48 | 0x50 | 0x58 | 0x60 | 0x68 | 0x78 => {
                write!(f, "IN {}, (C)", REG8_STD[usize::from((op >> 3) & 7)])
            }
            0x70 => write!(f, "*IN (C)"),
            0x41 | 0x49 | 0x51 | 0x59 | 0x61 | 0x69 | 0x79 => {
                write!(f, "OUT (C), {}", REG8_STD[usize::from((op >> 3) & 7)])
            }
            0x71 => write!(f, "*OUT (C), 0"),
            0x42 | 0x52 | 0x62 | 0x72 => {
                write!(f, "SBC HL, {}", RP_STD[usize::from((op >> 4) & 3)])
            }
            0x4A | 0x5A | 0x6A | 0x7A => {
                write!(f, "ADC HL, {}", RP_STD[usize::from((op >> 4) & 3)])
            }
            0x43 | 0x53 | 0x73 => {
                write!(
                    f,
                    "LD (${:04X}), {}",
                    nn,
                    RP_STD[usize::from((op >> 4) & 3)]
                )
            }
            0x63 => write!(f, "*LD (${:04X}), HL", nn),
            0x4B | 0x5B | 0x7B => {
                write!(
                    f,
                    "LD {}, (${:04X})",
                    RP_STD[usize::from((op >> 4) & 3)],
                    nn
                )
            }
            0x6B => write!(f, "*LD HL, (${:04X})", nn),
            0x44 => write!(f, "NEG"),
            0x4C | 0x54 | 0x5C | 0x64 | 0x6C | 0x74 | 0x7C => write!(f, "*NEG"),
            0x45 => write!(f, "RETN"),
            0x55 | 0x5D | 0x65 | 0x6D | 0x75 | 0x7D => write!(f, "*RETN"),
            0x4D => write!(f, "RETI"),
            0x46 => write!(f, "IM 0"),
            0x4E | 0x66 | 0x6E => write!(f, "*IM 0"),
            0x56 => write!(f, "IM 1"),
            0x76 => write!(f, "*IM 1"),
            0x5E => write!(f, "IM 2"),
            0x7E => write!(f, "*IM 2"),
            0x47 => write!(f, "LD I, A"),
            0x4F => write!(f, "LD R, A"),
            0x57 => write!(f, "LD A, I"),
            0x5F => write!(f, "LD A, R"),
            0x67 => write!(f, "RRD"),
            0x6F => write!(f, "RLD"),
            0xA0 => write!(f, "LDI"),
            0xA1 => write!(f, "CPI"),
            0xA2 => write!(f, "INI"),
            0xA3 => write!(f, "OUTI"),
            0xA8 => write!(f, "LDD"),
            0xA9 => write!(f, "CPD"),
            0xAA => write!(f, "IND"),
            0xAB => write!(f, "OUTD"),
            0xB0 => write!(f, "LDIR"),
            0xB1 => write!(f, "CPIR"),
            0xB2 => write!(f, "INIR"),
            0xB3 => write!(f, "OTIR"),
            0xB8 => write!(f, "LDDR"),
            0xB9 => write!(f, "CPDR"),
            0xBA => write!(f, "INDR"),
            0xBB => write!(f, "OTDR"),
            _ => write!(f, "*NOP (ED ${:02X})", op),
        }
    }

    fn fmt_main_or_idx(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let is_idx = matches!(self.space, OpcodeSpace::Dd | OpcodeSpace::Fd);
        let idx_name = if self.space == OpcodeSpace::Fd {
            "IY"
        } else {
            "IX"
        };
        let off = usize::from(is_idx);
        let op = self.bytes[off];
        let b1 = self.bytes.get(off + 1).copied().unwrap_or(0);
        let b2 = self.bytes.get(off + 2).copied().unwrap_or(0);
        let nn = u16::from_le_bytes([b1, b2]);
        let pfx = if self.official { "" } else { "*" };

        match op {
            0x00 => write!(f, "{}NOP", pfx),
            0x01 | 0x11 | 0x21 | 0x31 => {
                write!(
                    f,
                    "{}LD {}, ${:04X}",
                    pfx,
                    rp_name(self.space, usize::from(op >> 4)),
                    nn
                )
            }
            0x02 => write!(f, "{}LD (BC), A", pfx),
            0x12 => write!(f, "{}LD (DE), A", pfx),
            0x22 => write!(f, "{}LD (${:04X}), {}", pfx, nn, rp_name(self.space, 2)),
            0x32 => write!(f, "{}LD (${:04X}), A", pfx, nn),
            0x03 | 0x13 | 0x23 | 0x33 => {
                write!(
                    f,
                    "{}INC {}",
                    pfx,
                    rp_name(self.space, usize::from(op >> 4))
                )
            }
            0x0B | 0x1B | 0x2B | 0x3B => {
                write!(
                    f,
                    "{}DEC {}",
                    pfx,
                    rp_name(self.space, usize::from(op >> 4))
                )
            }
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                let r = usize::from((op >> 3) & 7);
                if r == 6 && is_idx {
                    write!(f, "{}INC ", pfx)?;
                    fmt_disp(f, idx_name, b1)
                } else {
                    write!(f, "{}INC {}", pfx, reg8_idx_name(self.space, r))
                }
            }
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let r = usize::from((op >> 3) & 7);
                if r == 6 && is_idx {
                    write!(f, "{}DEC ", pfx)?;
                    fmt_disp(f, idx_name, b1)
                } else {
                    write!(f, "{}DEC {}", pfx, reg8_idx_name(self.space, r))
                }
            }
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E => {
                let r = usize::from((op >> 3) & 7);
                if r == 6 && is_idx {
                    write!(f, "{}LD ", pfx)?;
                    fmt_disp(f, idx_name, b1)?;
                    write!(f, ", ${:02X}", b2)
                } else {
                    write!(f, "{}LD {}, ${:02X}", pfx, reg8_idx_name(self.space, r), b1)
                }
            }
            0x07 => write!(f, "{}RLCA", pfx),
            0x08 => write!(f, "{}EX AF, AF'", pfx),
            0x09 | 0x19 | 0x29 | 0x39 => {
                write!(
                    f,
                    "{}ADD {}, {}",
                    pfx,
                    rp_name(self.space, 2),
                    rp_name(self.space, usize::from(op >> 4))
                )
            }
            0x0A => write!(f, "{}LD A, (BC)", pfx),
            0x0F => write!(f, "{}RRCA", pfx),
            0x10 => write!(
                f,
                "{}DJNZ ${:04X}",
                pfx,
                rel_target(self.addr, self.len, b1)
            ),
            0x17 => write!(f, "{}RLA", pfx),
            0x18 => write!(f, "{}JR ${:04X}", pfx, rel_target(self.addr, self.len, b1)),
            0x1A => write!(f, "{}LD A, (DE)", pfx),
            0x1F => write!(f, "{}RRA", pfx),
            0x20 | 0x28 | 0x30 | 0x38 => write!(
                f,
                "{}JR {}, ${:04X}",
                pfx,
                CC_NAMES[usize::from((op >> 3) & 3)],
                rel_target(self.addr, self.len, b1)
            ),
            0x27 => write!(f, "{}DAA", pfx),
            0x2A => write!(f, "{}LD {}, (${:04X})", pfx, rp_name(self.space, 2), nn),
            0x2F => write!(f, "{}CPL", pfx),
            0x37 => write!(f, "{}SCF", pfx),
            0x3A => write!(f, "{}LD A, (${:04X})", pfx, nn),
            0x3F => write!(f, "{}CCF", pfx),
            0x76 => write!(f, "{}HALT", pfx),
            0x40..=0x7F => {
                let dst = usize::from((op >> 3) & 7);
                let src = usize::from(op & 7);
                if dst == 6 && is_idx {
                    write!(f, "{}LD ", pfx)?;
                    fmt_disp(f, idx_name, b1)?;
                    write!(f, ", {}", REG8_STD[src])
                } else if src == 6 && is_idx {
                    write!(f, "{}LD {}, ", pfx, REG8_STD[dst])?;
                    fmt_disp(f, idx_name, b1)
                } else {
                    write!(
                        f,
                        "{}LD {}, {}",
                        pfx,
                        reg8_idx_name(self.space, dst),
                        reg8_idx_name(self.space, src)
                    )
                }
            }
            0x80..=0xBF => {
                let alu = ALU_NAMES[usize::from((op >> 3) & 7)];
                let src = usize::from(op & 7);
                if src == 6 && is_idx {
                    write!(f, "{}{} ", pfx, alu)?;
                    fmt_disp(f, idx_name, b1)
                } else {
                    write!(f, "{}{} {}", pfx, alu, reg8_idx_name(self.space, src))
                }
            }
            0xC0 | 0xC8 | 0xD0 | 0xD8 | 0xE0 | 0xE8 | 0xF0 | 0xF8 => {
                write!(f, "{}RET {}", pfx, CC_NAMES[usize::from((op >> 3) & 7)])
            }
            0xC1 | 0xD1 | 0xE1 | 0xF1 => {
                write!(
                    f,
                    "{}POP {}",
                    pfx,
                    rp2_name(self.space, usize::from((op >> 4) & 3))
                )
            }
            0xC2 | 0xCA | 0xD2 | 0xDA | 0xE2 | 0xEA | 0xF2 | 0xFA => write!(
                f,
                "{}JP {}, ${:04X}",
                pfx,
                CC_NAMES[usize::from((op >> 3) & 7)],
                nn
            ),
            0xC3 => write!(f, "{}JP ${:04X}", pfx, nn),
            0xC4 | 0xCC | 0xD4 | 0xDC | 0xE4 | 0xEC | 0xF4 | 0xFC => write!(
                f,
                "{}CALL {}, ${:04X}",
                pfx,
                CC_NAMES[usize::from((op >> 3) & 7)],
                nn
            ),
            0xC5 | 0xD5 | 0xE5 | 0xF5 => {
                write!(
                    f,
                    "{}PUSH {}",
                    pfx,
                    rp2_name(self.space, usize::from((op >> 4) & 3))
                )
            }
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                write!(
                    f,
                    "{}{} ${:02X}",
                    pfx,
                    ALU_NAMES[usize::from((op >> 3) & 7)],
                    b1
                )
            }
            0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => {
                write!(f, "{}RST ${:02X}", pfx, op & 0x38)
            }
            0xC9 => write!(f, "{}RET", pfx),
            0xCD => write!(f, "{}CALL ${:04X}", pfx, nn),
            0xD3 => write!(f, "{}OUT (${:02X}), A", pfx, b1),
            0xD9 => write!(f, "{}EXX", pfx),
            0xDB => write!(f, "{}IN A, (${:02X})", pfx, b1),
            0xE3 => write!(f, "{}EX (SP), {}", pfx, rp_name(self.space, 2)),
            0xE9 => write!(f, "{}JP ({})", pfx, rp_name(self.space, 2)),
            0xEB => write!(f, "{}EX DE, HL", pfx),
            0xF3 => write!(f, "{}DI", pfx),
            0xF9 => write!(f, "{}LD SP, {}", pfx, rp_name(self.space, 2)),
            0xFB => write!(f, "{}EI", pfx),
            _ => write!(f, "*DB ${:02X}", op),
        }
    }
}

/// Operand byte count (excluding opcode and prefix) for main/indexed opcodes.
const fn main_operand_len(op: u8, indexed: bool) -> u8 {
    match op {
        0x01 | 0x11 | 0x21 | 0x31 | 0x22 | 0x2A | 0x32 | 0x3A | 0xC2 | 0xC3 | 0xC4 | 0xCA
        | 0xCC | 0xCD | 0xD2 | 0xD4 | 0xDA | 0xDC | 0xE2 | 0xE4 | 0xEA | 0xEC | 0xF2 | 0xF4
        | 0xFA | 0xFC => 2,
        0x36 => {
            if indexed {
                2 // disp + imm8
            } else {
                1 // imm8
            }
        }
        0x06 | 0x0E | 0x10 | 0x16 | 0x18 | 0x1E | 0x20 | 0x26 | 0x28 | 0x2E | 0x30 | 0x38
        | 0x3E | 0xC6 | 0xCE | 0xD3 | 0xD6 | 0xDB | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => 1,
        0x34 | 0x35 if indexed => 1,
        0x40..=0x7F if op != 0x76 && indexed && (((op >> 3) & 7) == 6 || (op & 7) == 6) => 1,
        0x80..=0xBF if indexed && (op & 7) == 6 => 1,
        _ => 0,
    }
}

/// Returns whether a `DD`/`FD`-prefixed opcode is documented in the Zilog Z80 manual.
const fn is_official_indexed(op: u8) -> bool {
    match op {
        0x09 | 0x19 | 0x21 | 0x22 | 0x23 | 0x29 | 0x2A | 0x2B | 0x34 | 0x35 | 0x36 | 0x39
        | 0xE1 | 0xE3 | 0xE5 | 0xE9 | 0xF9 => true,
        0x40..=0x7F if op != 0x76 => ((op >> 3) & 7) == 6 || (op & 7) == 6,
        0x80..=0xBF => (op & 7) == 6,
        _ => false,
    }
}

/// Returns whether an `ED`-prefixed opcode is documented in the Zilog Z80 manual.
const fn is_official_ed(op: u8) -> bool {
    matches!(
        op,
        0x40..=0x4B
            | 0x4D
            | 0x4F
            | 0x50..=0x53
            | 0x56..=0x5B
            | 0x5E
            | 0x5F
            | 0x60..=0x62
            | 0x67..=0x6A
            | 0x6F
            | 0x72
            | 0x73
            | 0x78..=0x7B
            | 0xA0..=0xA3
            | 0xA8..=0xAB
            | 0xB0..=0xB3
            | 0xB8..=0xBB
    )
}

/// Disassemble one instruction at `addr` using side-effect-free [`BusZ80::peek_mem`].
pub fn disassemble_at<B: BusZ80>(bus: &B, addr: u16) -> DisassembledInstruction {
    let b0 = bus.peek_mem(addr);
    let mut bytes = [0u8; 4];
    bytes[0] = b0;

    match b0 {
        0xCB => {
            let b1 = bus.peek_mem(addr.wrapping_add(1));
            bytes[1] = b1;
            let official = !matches!(b1, 0x30..=0x37);
            DisassembledInstruction {
                addr,
                bytes,
                len: 2,
                space: OpcodeSpace::Cb,
                official,
            }
        }
        0xED => {
            let b1 = bus.peek_mem(addr.wrapping_add(1));
            bytes[1] = b1;
            let len = if matches!(b1, 0x43 | 0x4B | 0x53 | 0x5B | 0x63 | 0x6B | 0x73 | 0x7B) {
                bytes[2] = bus.peek_mem(addr.wrapping_add(2));
                bytes[3] = bus.peek_mem(addr.wrapping_add(3));
                4
            } else {
                2
            };
            DisassembledInstruction {
                addr,
                bytes,
                len,
                space: OpcodeSpace::Ed,
                official: is_official_ed(b1),
            }
        }
        0xDD | 0xFD => {
            let b1 = bus.peek_mem(addr.wrapping_add(1));
            if matches!(b1, 0xDD | 0xFD | 0xED) {
                return DisassembledInstruction {
                    addr,
                    bytes,
                    len: 1,
                    space: OpcodeSpace::RedundantPrefix,
                    official: false,
                };
            }
            bytes[1] = b1;
            if b1 == 0xCB {
                bytes[2] = bus.peek_mem(addr.wrapping_add(2));
                let op = bus.peek_mem(addr.wrapping_add(3));
                bytes[3] = op;
                let group = op >> 6;
                let y = (op >> 3) & 7;
                let r = op & 7;
                let official = r == 6 && !(group == 0 && y == 6);
                return DisassembledInstruction {
                    addr,
                    bytes,
                    len: 4,
                    space: if b0 == 0xDD {
                        OpcodeSpace::DdCb
                    } else {
                        OpcodeSpace::FdCb
                    },
                    official,
                };
            }
            let extra = main_operand_len(b1, true);
            if extra >= 1 {
                bytes[2] = bus.peek_mem(addr.wrapping_add(2));
            }
            if extra >= 2 {
                bytes[3] = bus.peek_mem(addr.wrapping_add(3));
            }
            DisassembledInstruction {
                addr,
                bytes,
                len: 2 + extra,
                space: if b0 == 0xDD {
                    OpcodeSpace::Dd
                } else {
                    OpcodeSpace::Fd
                },
                official: is_official_indexed(b1),
            }
        }
        _ => {
            let extra = main_operand_len(b0, false);
            if extra >= 1 {
                bytes[1] = bus.peek_mem(addr.wrapping_add(1));
            }
            if extra >= 2 {
                bytes[2] = bus.peek_mem(addr.wrapping_add(2));
            }
            DisassembledInstruction {
                addr,
                bytes,
                len: 1 + extra,
                space: OpcodeSpace::Main,
                official: true,
            }
        }
    }
}
