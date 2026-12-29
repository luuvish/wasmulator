// SPDX-License-Identifier: MIT
//! Side-effect-free Hudson HuC6280 disassembler for `DebugInspector` and TUI views.

use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

use crate::opcodes::{AddressingMode, OPCODE_TABLE};
use crate::{BusHuC6280, CpuHuC6280};

/// Maximum encoded instruction length on HuC6280 (`7` bytes for block transfers).
pub const MAX_INSTRUCTION_LEN: usize = 7;

/// Decoded single HuC6280 instruction produced by [`disassemble_at`] or [`disassemble_bytes`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DisassembledInstruction {
    /// Logical 16-bit start address of the instruction.
    pub addr: u16,
    /// Primary opcode byte.
    pub opcode: u8,
    /// Raw encoded instruction bytes (indices `len..7` are 0).
    pub bytes: [u8; MAX_INSTRUCTION_LEN],
    /// Instruction length in bytes (`1..=7`).
    pub len: u8,
    /// Assembly mnemonic (e.g., `"LDA"`, `"TAM"`, `"TII"`, `"TST"`, `"BBR0"`).
    pub mnemonic: &'static str,
    /// Addressing mode.
    pub mode: AddressingMode,
    /// `true` for official HuC6280 opcodes; `false` for unimplemented `*NOP` slots.
    pub official: bool,
}

impl DisassembledInstruction {
    /// Format the disassembled instruction as an owned `String` (e.g., `"TII $2000, $4000, $0100"`).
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
        let b3 = self.bytes[3];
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
            AddressingMode::Relative => {
                let target = self
                    .addr
                    .wrapping_add(2)
                    .wrapping_add(i16::from(b1 as i8) as u16);
                write!(f, "{}{} ${:04X}", prefix, self.mnemonic, target)
            }
            AddressingMode::ZeroPageRelative => {
                let target = self
                    .addr
                    .wrapping_add(3)
                    .wrapping_add(i16::from(b2 as i8) as u16);
                write!(
                    f,
                    "{}{} ${:02X}, ${:04X}",
                    prefix, self.mnemonic, b1, target
                )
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
            AddressingMode::ImmediateZeroPage => {
                write!(f, "{}{} #${:02X}, ${:02X}", prefix, self.mnemonic, b1, b2)
            }
            AddressingMode::ImmediateZeroPageX => {
                write!(f, "{}{} #${:02X}, ${:02X},X", prefix, self.mnemonic, b1, b2)
            }
            AddressingMode::ImmediateAbsolute => {
                let target = u16::from_le_bytes([b2, b3]);
                write!(
                    f,
                    "{}{} #${:02X}, ${:04X}",
                    prefix, self.mnemonic, b1, target
                )
            }
            AddressingMode::ImmediateAbsoluteX => {
                let target = u16::from_le_bytes([b2, b3]);
                write!(
                    f,
                    "{}{} #${:02X}, ${:04X},X",
                    prefix, self.mnemonic, b1, target
                )
            }
            AddressingMode::BlockTransfer => {
                let src = u16::from_le_bytes([self.bytes[1], self.bytes[2]]);
                let dst = u16::from_le_bytes([self.bytes[3], self.bytes[4]]);
                let len = u16::from_le_bytes([self.bytes[5], self.bytes[6]]);
                write!(
                    f,
                    "{}{} ${:04X}, ${:04X}, ${:04X}",
                    prefix, self.mnemonic, src, dst, len
                )
            }
        }
    }
}

/// Disassemble one instruction directly from a raw byte slice starting at logical `addr`.
///
/// Any bytes missing past the end of `data` default to `0x00`.
pub fn disassemble_bytes(addr: u16, data: &[u8]) -> DisassembledInstruction {
    let opcode = data.first().copied().unwrap_or(0);
    let info = &OPCODE_TABLE[usize::from(opcode)];
    let len = info.mode.instruction_len();
    let mut bytes = [0u8; MAX_INSTRUCTION_LEN];
    let copy_len = usize::from(len).min(data.len());
    bytes[..copy_len].copy_from_slice(&data[..copy_len]);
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

/// Disassemble one instruction at logical `addr` using `cpu`'s current `MPR` mapping
/// and side-effect-free [`BusHuC6280::peek`] reads.
pub fn disassemble_at<B: BusHuC6280>(
    cpu: &CpuHuC6280,
    bus: &B,
    addr: u16,
) -> DisassembledInstruction {
    let opcode = cpu.peek_logical(bus, addr);
    let info = &OPCODE_TABLE[usize::from(opcode)];
    let len = info.mode.instruction_len();
    let mut bytes = [0u8; MAX_INSTRUCTION_LEN];
    bytes[0] = opcode;
    let mut i = 1u8;
    while i < len {
        bytes[usize::from(i)] = cpu.peek_logical(bus, addr.wrapping_add(u16::from(i)));
        i += 1;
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
