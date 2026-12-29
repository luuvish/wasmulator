// SPDX-License-Identifier: MIT
//! Lightweight, side-effect-free Sharp SM83 disassembler for `DebugInspector` and TUI.
//!
//! Decodes all 256 base opcodes (marking the 11 hardware-locking illegal opcodes as
//! `official: false`) and all 256 `CB`-prefixed opcodes without allocating or mutating
//! bus state via [`BusSm83::peek`].

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::BusSm83;

/// Opcode space of a decoded SM83 instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OpcodeSpace {
    /// Unprefixed base opcode page (`0x00..=0xFF`).
    Main,
    /// `CB`-prefixed rotate/shift/swap/bit page (`0xCB 0x00..=0xFF`).
    Cb,
}

/// Decoded single Sharp SM83 instruction produced by [`disassemble_at`] or [`disassemble_bytes`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DisassembledInstruction {
    /// Start address of the instruction.
    pub addr: u16,
    /// Raw encoded instruction bytes (indices `len..3` are 0).
    pub bytes: [u8; 3],
    /// Encoded instruction length in bytes (`1..=3`).
    pub len: u8,
    /// Opcode page (`Main` or `Cb`).
    pub space: OpcodeSpace,
    /// `true` for all 245 official base opcodes and 256 `CB` opcodes; `false` for the 11 illegal opcodes.
    pub official: bool,
}

impl DisassembledInstruction {
    /// Format the disassembled instruction as an owned `String` (e.g. `"LD HL, $C000"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

const REG8: [&str; 8] = ["B", "C", "D", "E", "H", "L", "(HL)", "A"];
const RP_SP: [&str; 4] = ["BC", "DE", "HL", "SP"];
const RP_AF: [&str; 4] = ["BC", "DE", "HL", "AF"];
const CC: [&str; 4] = ["NZ", "Z", "NC", "C"];
const ALU: [&str; 8] = [
    "ADD A,", "ADC A,", "SUB", "SBC A,", "AND", "XOR", "OR", "CP",
];
const CB_ROT: [&str; 8] = ["RLC", "RRC", "RL", "RR", "SLA", "SRA", "SWAP", "SRL"];

/// Return whether a base opcode is one of the 11 illegal SM83 opcodes.
#[inline]
pub const fn is_illegal_opcode(op: u8) -> bool {
    matches!(
        op,
        0xD3 | 0xDB | 0xDD | 0xE3 | 0xE4 | 0xEB | 0xEC | 0xED | 0xF4 | 0xFC | 0xFD
    )
}

/// Return the encoded byte length (`1..=3`) of an SM83 instruction starting with `op`.
///
/// Note: `STOP` (`0x10`) is reported as 2 bytes (`10 00`) per standard Game Boy assembly
/// conventions.
#[inline]
pub const fn instruction_len(op: u8) -> u8 {
    match op {
        // 3-byte instructions (u16 immediate / address)
        0x01 | 0x08 | 0x11 | 0x21 | 0x31 | 0xC2 | 0xC3 | 0xC4 | 0xCA | 0xCC | 0xCD | 0xD2
        | 0xD4 | 0xDA | 0xDC | 0xEA | 0xFA => 3,
        // 2-byte instructions (u8 / e8 / CB prefix / STOP)
        0x06 | 0x0E | 0x10 | 0x16 | 0x18 | 0x1E | 0x20 | 0x26 | 0x28 | 0x2E | 0x30 | 0x36
        | 0x38 | 0x3E | 0xC6 | 0xCB | 0xCE | 0xD6 | 0xDE | 0xE0 | 0xE6 | 0xE8 | 0xEE | 0xF0
        | 0xF6 | 0xF8 | 0xFE => 2,
        // 1-byte instructions (including the 11 illegal opcodes)
        _ => 1,
    }
}

fn rel_target(addr: u16, len: u8, disp: u8) -> u16 {
    addr.wrapping_add(u16::from(len))
        .wrapping_add(i16::from(disp as i8) as u16)
}

fn fmt_signed_imm(f: &mut fmt::Formatter<'_>, e8: u8) -> fmt::Result {
    let signed = e8 as i8;
    if signed >= 0 {
        write!(f, "+${:02X}", signed as u8)
    } else {
        write!(f, "-${:02X}", signed.unsigned_abs())
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.space {
            OpcodeSpace::Cb => self.fmt_cb(f),
            OpcodeSpace::Main => self.fmt_main(f),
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
            0 => write!(f, "{} {}", CB_ROT[y], REG8[r]),
            1 => write!(f, "BIT {}, {}", y, REG8[r]),
            2 => write!(f, "RES {}, {}", y, REG8[r]),
            _ => write!(f, "SET {}, {}", y, REG8[r]),
        }
    }

    fn fmt_main(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = self.bytes[0];
        let b1 = self.bytes[1];
        let b2 = self.bytes[2];
        let u16_imm = u16::from_le_bytes([b1, b2]);

        match op {
            0x00 => write!(f, "NOP"),
            0x01 | 0x11 | 0x21 | 0x31 => {
                write!(f, "LD {}, ${:04X}", RP_SP[usize::from(op >> 4)], u16_imm)
            }
            0x02 => write!(f, "LD (BC), A"),
            0x12 => write!(f, "LD (DE), A"),
            0x22 => write!(f, "LD (HL+), A"),
            0x32 => write!(f, "LD (HL-), A"),
            0x0A => write!(f, "LD A, (BC)"),
            0x1A => write!(f, "LD A, (DE)"),
            0x2A => write!(f, "LD A, (HL+)"),
            0x3A => write!(f, "LD A, (HL-)"),
            0x08 => write!(f, "LD (${:04X}), SP", u16_imm),
            0x03 | 0x13 | 0x23 | 0x33 => write!(f, "INC {}", RP_SP[usize::from(op >> 4)]),
            0x0B | 0x1B | 0x2B | 0x3B => write!(f, "DEC {}", RP_SP[usize::from(op >> 4)]),
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                write!(f, "INC {}", REG8[usize::from((op >> 3) & 7)])
            }
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                write!(f, "DEC {}", REG8[usize::from((op >> 3) & 7)])
            }
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E => {
                write!(f, "LD {}, ${:02X}", REG8[usize::from((op >> 3) & 7)], b1)
            }
            0x07 => write!(f, "RLCA"),
            0x0F => write!(f, "RRCA"),
            0x17 => write!(f, "RLA"),
            0x1F => write!(f, "RRA"),
            0x09 | 0x19 | 0x29 | 0x39 => write!(f, "ADD HL, {}", RP_SP[usize::from(op >> 4)]),
            0x10 => write!(f, "STOP ${:02X}", b1),
            0x18 => write!(f, "JR ${:04X}", rel_target(self.addr, self.len, b1)),
            0x20 | 0x28 | 0x30 | 0x38 => write!(
                f,
                "JR {}, ${:04X}",
                CC[usize::from((op >> 3) & 3)],
                rel_target(self.addr, self.len, b1)
            ),
            0x27 => write!(f, "DAA"),
            0x2F => write!(f, "CPL"),
            0x37 => write!(f, "SCF"),
            0x3F => write!(f, "CCF"),
            0x76 => write!(f, "HALT"),
            0x40..=0x7F => write!(
                f,
                "LD {}, {}",
                REG8[usize::from((op >> 3) & 7)],
                REG8[usize::from(op & 7)]
            ),
            0x80..=0xBF => write!(
                f,
                "{} {}",
                ALU[usize::from((op >> 3) & 7)],
                REG8[usize::from(op & 7)]
            ),
            0xC0 | 0xC8 | 0xD0 | 0xD8 => write!(f, "RET {}", CC[usize::from((op >> 3) & 3)]),
            0xC1 | 0xD1 | 0xE1 | 0xF1 => write!(f, "POP {}", RP_AF[usize::from((op >> 4) & 3)]),
            0xC2 | 0xCA | 0xD2 | 0xDA => {
                write!(f, "JP {}, ${:04X}", CC[usize::from((op >> 3) & 3)], u16_imm)
            }
            0xC3 => write!(f, "JP ${:04X}", u16_imm),
            0xC4 | 0xCC | 0xD4 | 0xDC => write!(
                f,
                "CALL {}, ${:04X}",
                CC[usize::from((op >> 3) & 3)],
                u16_imm
            ),
            0xC5 | 0xD5 | 0xE5 | 0xF5 => write!(f, "PUSH {}", RP_AF[usize::from((op >> 4) & 3)]),
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                write!(f, "{} ${:02X}", ALU[usize::from((op >> 3) & 7)], b1)
            }
            0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => {
                write!(f, "RST ${:02X}", op & 0x38)
            }
            0xC9 => write!(f, "RET"),
            0xCD => write!(f, "CALL ${:04X}", u16_imm),
            0xD9 => write!(f, "RETI"),
            0xE0 => write!(f, "LDH ($FF{:02X}), A", b1),
            0xF0 => write!(f, "LDH A, ($FF{:02X})", b1),
            0xE2 => write!(f, "LDH ($FF00+C), A"),
            0xF2 => write!(f, "LDH A, ($FF00+C)"),
            0xE8 => {
                write!(f, "ADD SP, ")?;
                fmt_signed_imm(f, b1)
            }
            0xE9 => write!(f, "JP HL"),
            0xEA => write!(f, "LD (${:04X}), A", u16_imm),
            0xFA => write!(f, "LD A, (${:04X})", u16_imm),
            0xF3 => write!(f, "DI"),
            0xF8 => {
                write!(f, "LD HL, SP")?;
                fmt_signed_imm(f, b1)
            }
            0xF9 => write!(f, "LD SP, HL"),
            0xFB => write!(f, "EI"),
            // 11 illegal opcodes (0xD3, 0xDB, 0xDD, 0xE3, 0xE4, 0xEB, 0xEC, 0xED, 0xF4, 0xFC, 0xFD)
            _ => write!(f, "*ILLEGAL ${:02X}", op),
        }
    }
}

/// Disassemble one instruction directly from up to 3 bytes starting at `addr`.
pub const fn disassemble_bytes(addr: u16, raw: [u8; 3]) -> DisassembledInstruction {
    let b0 = raw[0];
    let len = instruction_len(b0);
    let mut bytes = [0u8; 3];
    bytes[0] = b0;
    if len >= 2 {
        bytes[1] = raw[1];
    }
    if len >= 3 {
        bytes[2] = raw[2];
    }
    let space = if b0 == 0xCB {
        OpcodeSpace::Cb
    } else {
        OpcodeSpace::Main
    };
    DisassembledInstruction {
        addr,
        bytes,
        len,
        space,
        official: !is_illegal_opcode(b0),
    }
}

/// Disassemble one instruction at `addr` using side-effect-free [`BusSm83::peek`].
pub fn disassemble_at<B: BusSm83>(bus: &B, addr: u16) -> DisassembledInstruction {
    let b0 = bus.peek(addr);
    let len = instruction_len(b0);
    let b1 = if len >= 2 {
        bus.peek(addr.wrapping_add(1))
    } else {
        0
    };
    let b2 = if len >= 3 {
        bus.peek(addr.wrapping_add(2))
    } else {
        0
    };
    disassemble_bytes(addr, [b0, b1, b2])
}
