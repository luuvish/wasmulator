// SPDX-License-Identifier: MIT
//! Lightweight, side-effect-free WDC 65C816 disassembler.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::opcodes::{AddressingMode, OPCODE_TABLE};
use crate::{Bus65816, Cpu65816};

/// Decoded single WDC 65C816 instruction produced by [`disassemble_at`] or [`disassemble`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Full 24-bit start address `(pbr << 16) | pc`.
    pub addr: u32,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw encoded instruction bytes (indices `len..4` are 0).
    pub bytes: [u8; 4],
    /// Encoded instruction length in bytes (`1..=4`).
    pub len: u8,
    /// Assembly mnemonic (e.g., `"LDA"`, `"JSL"`, `"MVN"`).
    pub mnemonic: &'static str,
    /// Addressing mode.
    pub mode: AddressingMode,
}

impl DisassembledInstruction {
    /// Format the disassembled instruction as an owned `String` (e.g. `"LDA #$1234"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b1 = self.bytes[1];
        let b2 = self.bytes[2];
        let b3 = self.bytes[3];
        let addr16 = u16::from_le_bytes([b1, b2]);
        let addr24 = (u32::from(b3) << 16) | u32::from(addr16);
        let pc = self.addr as u16;

        match self.mode {
            AddressingMode::Implied => write!(f, "{}", self.mnemonic),
            AddressingMode::Accumulator => write!(f, "{} A", self.mnemonic),
            AddressingMode::Immediate8 => write!(f, "{} #${:02X}", self.mnemonic, b1),
            AddressingMode::ImmediateM | AddressingMode::ImmediateX => {
                if self.len == 3 {
                    write!(f, "{} #${:04X}", self.mnemonic, addr16)
                } else {
                    write!(f, "{} #${:02X}", self.mnemonic, b1)
                }
            }
            AddressingMode::DirectPage => write!(f, "{} ${:02X}", self.mnemonic, b1),
            AddressingMode::DirectPageX => write!(f, "{} ${:02X},X", self.mnemonic, b1),
            AddressingMode::DirectPageY => write!(f, "{} ${:02X},Y", self.mnemonic, b1),
            AddressingMode::DirectPageIndirect => write!(f, "{} (${:02X})", self.mnemonic, b1),
            AddressingMode::DirectPageIndirectX => write!(f, "{} (${:02X},X)", self.mnemonic, b1),
            AddressingMode::DirectPageIndirectY => write!(f, "{} (${:02X}),Y", self.mnemonic, b1),
            AddressingMode::DirectPageIndirectLong => write!(f, "{} [${:02X}]", self.mnemonic, b1),
            AddressingMode::DirectPageIndirectLongY => {
                write!(f, "{} [${:02X}],Y", self.mnemonic, b1)
            }
            AddressingMode::StackRelative => write!(f, "{} ${:02X},S", self.mnemonic, b1),
            AddressingMode::StackRelativeIndirectY => {
                write!(f, "{} (${:02X},S),Y", self.mnemonic, b1)
            }
            AddressingMode::Absolute => write!(f, "{} ${:04X}", self.mnemonic, addr16),
            AddressingMode::AbsoluteX => write!(f, "{} ${:04X},X", self.mnemonic, addr16),
            AddressingMode::AbsoluteY => write!(f, "{} ${:04X},Y", self.mnemonic, addr16),
            AddressingMode::AbsoluteLong => write!(f, "{} ${:06X}", self.mnemonic, addr24),
            AddressingMode::AbsoluteLongX => write!(f, "{} ${:06X},X", self.mnemonic, addr24),
            AddressingMode::AbsoluteIndirect => write!(f, "{} (${:04X})", self.mnemonic, addr16),
            AddressingMode::AbsoluteIndirectLong => {
                write!(f, "{} [${:04X}]", self.mnemonic, addr16)
            }
            AddressingMode::AbsoluteIndexedIndirect => {
                write!(f, "{} (${:04X},X)", self.mnemonic, addr16)
            }
            AddressingMode::Relative8 => {
                let target = pc.wrapping_add(2).wrapping_add(i16::from(b1 as i8) as u16);
                write!(f, "{} ${:04X}", self.mnemonic, target)
            }
            AddressingMode::Relative16 => {
                let target = pc.wrapping_add(3).wrapping_add(addr16);
                write!(f, "{} ${:04X}", self.mnemonic, target)
            }
            // WDC assembly syntax: `MVN $src,$dst` (machine bytes are opcode, dst_bank, src_bank).
            AddressingMode::BlockMove => write!(f, "{} ${:02X},${:02X}", self.mnemonic, b2, b1),
        }
    }
}

/// Disassemble one instruction at `(pbr, pc)` using side-effect-free [`Bus65816::peek`],
/// respecting the effective `M` (8-bit accumulator) and `X` (8-bit index) width flags.
pub fn disassemble_at<B: Bus65816>(
    bus: &B,
    pbr: u8,
    pc: u16,
    flag_m: bool,
    flag_x: bool,
) -> DisassembledInstruction {
    let bank = u32::from(pbr) << 16;
    let opcode = bus.peek(bank | u32::from(pc));
    let info = &OPCODE_TABLE[usize::from(opcode)];
    let len = info.mode.instruction_len(flag_m, flag_x);
    let mut bytes = [0u8; 4];
    bytes[0] = opcode;
    if len >= 2 {
        bytes[1] = bus.peek(bank | u32::from(pc.wrapping_add(1)));
    }
    if len >= 3 {
        bytes[2] = bus.peek(bank | u32::from(pc.wrapping_add(2)));
    }
    if len >= 4 {
        bytes[3] = bus.peek(bank | u32::from(pc.wrapping_add(3)));
    }
    DisassembledInstruction {
        addr: bank | u32::from(pc),
        opcode,
        bytes,
        len,
        mnemonic: info.mnemonic,
        mode: info.mode,
    }
}

/// Disassemble the instruction at `cpu`'s current `(pbr, pc)` using its current `M`/`X` mode flags.
pub fn disassemble<B: Bus65816>(cpu: &Cpu65816, bus: &B) -> DisassembledInstruction {
    disassemble_at(bus, cpu.pbr(), cpu.pc(), cpu.flag_m(), cpu.flag_x())
}
