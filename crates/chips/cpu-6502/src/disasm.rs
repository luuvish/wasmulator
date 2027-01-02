// SPDX-License-Identifier: MIT
//! Lightweight, side-effect-free MOS 6502 / 6507 / 6502C SALLY / WDC 65SC02 disassembler.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::opcodes::{opcode_table_for, AddressingMode};
use crate::{Bus6502, Cpu6502Variant};

/// Decoded single instruction produced by [`disassemble_at`] or [`disassemble_at_variant`].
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
    /// Assembly mnemonic (e.g., `"LDA"`, `"LAX"`, `"STZ"`, `"BBR0"`).
    pub mnemonic: &'static str,
    /// Addressing mode.
    pub mode: AddressingMode,
    /// True for official opcodes of the decoded variant, false for undocumented opcodes / NOPs.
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
            AddressingMode::ZeroPageIndirect => {
                write!(f, "{}{} (${:02X})", prefix, self.mnemonic, b1)
            }
            AddressingMode::ZeroPageRelative => {
                let target = self
                    .addr
                    .wrapping_add(3)
                    .wrapping_add(i16::from(b2 as i8) as u16);
                write!(f, "{}{} ${:02X},${:04X}", prefix, self.mnemonic, b1, target)
            }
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
            AddressingMode::AbsoluteIndexedIndirect => {
                write!(f, "{}{} (${:04X},X)", prefix, self.mnemonic, addr16)
            }
            AddressingMode::IndirectX => write!(f, "{}{} (${:02X},X)", prefix, self.mnemonic, b1),
            AddressingMode::IndirectY => write!(f, "{}{} (${:02X}),Y", prefix, self.mnemonic, b1),
        }
    }
}

/// Disassemble one NMOS 6502 instruction at `addr` using side-effect-free [`Bus6502::peek`].
pub fn disassemble_at<B: Bus6502>(bus: &B, addr: u16) -> DisassembledInstruction {
    disassemble_at_variant(bus, addr, Cpu6502Variant::Nmos6502)
}

/// Disassemble one instruction at `addr` for a specific [`Cpu6502Variant`] using side-effect-free
/// [`Bus6502::peek`] (selecting NMOS vs 65SC02 opcodes and applying 13-bit address masking for
/// [`Cpu6502Variant::Mos6507`]).
pub fn disassemble_at_variant<B: Bus6502>(
    bus: &B,
    addr: u16,
    variant: Cpu6502Variant,
) -> DisassembledInstruction {
    let mask = variant.default_address_mask();
    let opcode = bus.peek(addr & mask);
    let info = &opcode_table_for(variant)[usize::from(opcode)];
    let len = info.mode.instruction_len();
    let mut bytes = [0u8; 3];
    bytes[0] = opcode;
    if len >= 2 {
        bytes[1] = bus.peek(addr.wrapping_add(1) & mask);
    }
    if len >= 3 {
        bytes[2] = bus.peek(addr.wrapping_add(2) & mask);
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
