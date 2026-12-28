// SPDX-License-Identifier: MIT
//! Lightweight, side-effect-free MOS 6502 disassembler.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::opcodes::{AddressingMode, OPCODE_TABLE};
use crate::Bus6502;

/// Decoded single instruction produced by [`disassemble_at`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Start address of the instruction.
    pub addr: u16,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw encoded instruction bytes (indices `len..3` are 0).
    pub bytes: [u8; 3],
    /// Instruction length in bytes (`1..=3`).
    pub len: u8,
    /// Assembly mnemonic (e.g., `"LDA"`, `"LAX"`).
    pub mnemonic: &'static str,
    /// Addressing mode.
    pub mode: AddressingMode,
    /// True for official opcodes, false for undocumented opcodes.
    pub official: bool,
}

impl DisassembledInstruction {
    /// Format the disassembled instruction as an owned `String` (e.g. `"LDA #$42"`).
    #[cfg(feature = "alloc")]
    pub fn format_text(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DisassembledInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let prefix = if self.official { "" } else { "*" };
        let b1 = self.bytes[1];
        let b2 = self.bytes[2];
        let addr16 = u16::from_le_bytes([b1, b2]);
        match self.mode {
            AddressingMode::Implied => write!(f, "{}{}", prefix, self.mnemonic),
            AddressingMode::Accumulator => write!(f, "{}{} A", prefix, self.mnemonic),
            AddressingMode::Immediate => write!(f, "{}{} #${:02X}", prefix, self.mnemonic, b1),
            AddressingMode::ZeroPage => write!(f, "{}{} ${:02X}", prefix, self.mnemonic, b1),
            AddressingMode::ZeroPageX => write!(f, "{}{} ${:02X},X", prefix, self.mnemonic, b1),
            AddressingMode::ZeroPageY => write!(f, "{}{} ${:02X},Y", prefix, self.mnemonic, b1),
            AddressingMode::Relative => {
                let target = self
                    .addr
                    .wrapping_add(2)
                    .wrapping_add(i16::from(b1 as i8) as u16);
                write!(f, "{}{} ${:04X}", prefix, self.mnemonic, target)
            }
            AddressingMode::Absolute => write!(f, "{}{} ${:04X}", prefix, self.mnemonic, addr16),
            AddressingMode::AbsoluteX => write!(f, "{}{} ${:04X},X", prefix, self.mnemonic, addr16),
            AddressingMode::AbsoluteY => write!(f, "{}{} ${:04X},Y", prefix, self.mnemonic, addr16),
            AddressingMode::Indirect => write!(f, "{}{} (${:04X})", prefix, self.mnemonic, addr16),
            AddressingMode::IndirectX => write!(f, "{}{} (${:02X},X)", prefix, self.mnemonic, b1),
            AddressingMode::IndirectY => write!(f, "{}{} (${:02X}),Y", prefix, self.mnemonic, b1),
        }
    }
}

/// Disassemble one instruction at `addr` using side-effect-free [`Bus6502::peek`].
pub fn disassemble_at<B: Bus6502>(bus: &B, addr: u16) -> DisassembledInstruction {
    let opcode = bus.peek(addr);
    let info = &OPCODE_TABLE[usize::from(opcode)];
    let len = info.mode.instruction_len();
    let mut bytes = [0u8; 3];
    bytes[0] = opcode;
    if len >= 2 {
        bytes[1] = bus.peek(addr.wrapping_add(1));
    }
    if len >= 3 {
        bytes[2] = bus.peek(addr.wrapping_add(2));
    }
    DisassembledInstruction {
        addr,
        opcode,
        bytes,
        len,
        mnemonic: info.mnemonic,
        mode: info.mode,
        official: info.official,
    }
}
