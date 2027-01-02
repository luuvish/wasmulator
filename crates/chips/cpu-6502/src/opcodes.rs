// SPDX-License-Identifier: MIT
//! Complete 256-entry opcode metadata tables for NMOS MOS 6502 / Ricoh 2A03 / MOS 6510 /
//! MOS 6507 / 6502C SALLY ([`OPCODE_TABLE`]) and CMOS WDC 65SC02 ([`OPCODE_TABLE_65SC02`]).

use crate::Cpu6502Variant;

/// 6502 / 65SC02 addressing modes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AddressingMode {
    /// Implied (1 byte).
    Implied,
    /// Accumulator `A` (1 byte).
    Accumulator,
    /// Immediate `#$nn` (2 bytes).
    Immediate,
    /// Zero Page `$nn` (2 bytes).
    ZeroPage,
    /// Zero Page indexed by X `$nn,X` (2 bytes).
    ZeroPageX,
    /// Zero Page indexed by Y `$nn,Y` (2 bytes).
    ZeroPageY,
    /// Zero Page indirect `($nn)` (65SC02, 2 bytes).
    ZeroPageIndirect,
    /// Zero Page + relative branch `$nn,$nnnn` (`BBR0-7`/`BBS0-7` on 65SC02, 3 bytes).
    ZeroPageRelative,
    /// Relative branch target `$nnnn` (2 bytes).
    Relative,
    /// Absolute `$nnnn` (3 bytes).
    Absolute,
    /// Absolute indexed by X `$nnnn,X` (3 bytes).
    AbsoluteX,
    /// Absolute indexed by Y `$nnnn,Y` (3 bytes).
    AbsoluteY,
    /// Indirect jump `($nnnn)` (3 bytes).
    Indirect,
    /// Absolute indexed indirect jump `($nnnn,X)` (`JMP ($nnnn,X)` on 65SC02, 3 bytes).
    AbsoluteIndexedIndirect,
    /// Indexed indirect `($nn,X)` (2 bytes).
    IndirectX,
    /// Indirect indexed `($nn),Y` (2 bytes).
    IndirectY,
}

impl AddressingMode {
    /// Return the encoded length in bytes of an instruction using this addressing mode.
    #[inline]
    pub const fn instruction_len(self) -> u8 {
        match self {
            Self::Implied | Self::Accumulator => 1,
            Self::Immediate
            | Self::ZeroPage
            | Self::ZeroPageX
            | Self::ZeroPageY
            | Self::ZeroPageIndirect
            | Self::Relative
            | Self::IndirectX
            | Self::IndirectY => 2,
            Self::Absolute
            | Self::AbsoluteX
            | Self::AbsoluteY
            | Self::Indirect
            | Self::AbsoluteIndexedIndirect
            | Self::ZeroPageRelative => 3,
        }
    }
}

/// Static metadata describing one 6502 / 65SC02 opcode byte.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OpcodeInfo {
    /// Assembly mnemonic (e.g., `"LDA"`, `"LAX"`, `"STZ"`, `"BBR0"`, `"NOP"`).
    pub mnemonic: &'static str,
    /// Addressing mode.
    pub mode: AddressingMode,
    /// Minimum cycle count (before page-cross, branch-taken, or CMOS decimal penalties).
    pub base_cycles: u8,
    /// True for documented opcodes of the target ISA; false for undocumented opcodes / CMOS NOPs.
    pub official: bool,
}

const fn op(mnemonic: &'static str, mode: AddressingMode, base_cycles: u8) -> OpcodeInfo {
    OpcodeInfo {
        mnemonic,
        mode,
        base_cycles,
        official: true,
    }
}

const fn ill(mnemonic: &'static str, mode: AddressingMode, base_cycles: u8) -> OpcodeInfo {
    OpcodeInfo {
        mnemonic,
        mode,
        base_cycles,
        official: false,
    }
}

use AddressingMode::{
    Absolute as Abs, AbsoluteIndexedIndirect as AbsIndX, AbsoluteX as AbsX, AbsoluteY as AbsY,
    Accumulator as Acc, Immediate as Imm, Implied as Imp, Indirect as Ind, IndirectX as IndX,
    IndirectY as IndY, Relative as Rel, ZeroPage as Zp, ZeroPageIndirect as ZpInd,
    ZeroPageRelative as ZpRel, ZeroPageX as ZpX, ZeroPageY as ZpY,
};

/// Select the 256-entry opcode metadata table matching `variant`.
#[inline]
pub const fn opcode_table_for(variant: Cpu6502Variant) -> &'static [OpcodeInfo; 256] {
    match variant {
        Cpu6502Variant::Wdc65SC02 => &OPCODE_TABLE_65SC02,
        Cpu6502Variant::Gte65SC02 => &OPCODE_TABLE_GTE_65SC02,
        Cpu6502Variant::Nmos6502 | Cpu6502Variant::Mos6507 | Cpu6502Variant::Sally6502C => {
            &OPCODE_TABLE
        }
    }
}

/// Complete 256-entry NMOS 6502 opcode metadata table indexed by opcode byte (`0x00..=0xFF`).
pub const OPCODE_TABLE: [OpcodeInfo; 256] = [
    // 0x00..=0x0F
    op("BRK", Imp, 7),
    op("ORA", IndX, 6),
    ill("JAM", Imp, 2),
    ill("SLO", IndX, 8),
    ill("NOP", Zp, 3),
    op("ORA", Zp, 3),
    op("ASL", Zp, 5),
    ill("SLO", Zp, 5),
    op("PHP", Imp, 3),
    op("ORA", Imm, 2),
    op("ASL", Acc, 2),
    ill("ANC", Imm, 2),
    ill("NOP", Abs, 4),
    op("ORA", Abs, 4),
    op("ASL", Abs, 6),
    ill("SLO", Abs, 6),
    // 0x10..=0x1F
    op("BPL", Rel, 2),
    op("ORA", IndY, 5),
    ill("JAM", Imp, 2),
    ill("SLO", IndY, 8),
    ill("NOP", ZpX, 4),
    op("ORA", ZpX, 4),
    op("ASL", ZpX, 6),
    ill("SLO", ZpX, 6),
    op("CLC", Imp, 2),
    op("ORA", AbsY, 4),
    ill("NOP", Imp, 2),
    ill("SLO", AbsY, 7),
    ill("NOP", AbsX, 4),
    op("ORA", AbsX, 4),
    op("ASL", AbsX, 7),
    ill("SLO", AbsX, 7),
    // 0x20..=0x2F
    op("JSR", Abs, 6),
    op("AND", IndX, 6),
    ill("JAM", Imp, 2),
    ill("RLA", IndX, 8),
    op("BIT", Zp, 3),
    op("AND", Zp, 3),
    op("ROL", Zp, 5),
    ill("RLA", Zp, 5),
    op("PLP", Imp, 4),
    op("AND", Imm, 2),
    op("ROL", Acc, 2),
    ill("ANC", Imm, 2),
    op("BIT", Abs, 4),
    op("AND", Abs, 4),
    op("ROL", Abs, 6),
    ill("RLA", Abs, 6),
    // 0x30..=0x3F
    op("BMI", Rel, 2),
    op("AND", IndY, 5),
    ill("JAM", Imp, 2),
    ill("RLA", IndY, 8),
    ill("NOP", ZpX, 4),
    op("AND", ZpX, 4),
    op("ROL", ZpX, 6),
    ill("RLA", ZpX, 6),
    op("SEC", Imp, 2),
    op("AND", AbsY, 4),
    ill("NOP", Imp, 2),
    ill("RLA", AbsY, 7),
    ill("NOP", AbsX, 4),
    op("AND", AbsX, 4),
    op("ROL", AbsX, 7),
    ill("RLA", AbsX, 7),
    // 0x40..=0x4F
    op("RTI", Imp, 6),
    op("EOR", IndX, 6),
    ill("JAM", Imp, 2),
    ill("SRE", IndX, 8),
    ill("NOP", Zp, 3),
    op("EOR", Zp, 3),
    op("LSR", Zp, 5),
    ill("SRE", Zp, 5),
    op("PHA", Imp, 3),
    op("EOR", Imm, 2),
    op("LSR", Acc, 2),
    ill("ALR", Imm, 2),
    op("JMP", Abs, 3),
    op("EOR", Abs, 4),
    op("LSR", Abs, 6),
    ill("SRE", Abs, 6),
    // 0x50..=0x5F
    op("BVC", Rel, 2),
    op("EOR", IndY, 5),
    ill("JAM", Imp, 2),
    ill("SRE", IndY, 8),
    ill("NOP", ZpX, 4),
    op("EOR", ZpX, 4),
    op("LSR", ZpX, 6),
    ill("SRE", ZpX, 6),
    op("CLI", Imp, 2),
    op("EOR", AbsY, 4),
    ill("NOP", Imp, 2),
    ill("SRE", AbsY, 7),
    ill("NOP", AbsX, 4),
    op("EOR", AbsX, 4),
    op("LSR", AbsX, 7),
    ill("SRE", AbsX, 7),
    // 0x60..=0x6F
    op("RTS", Imp, 6),
    op("ADC", IndX, 6),
    ill("JAM", Imp, 2),
    ill("RRA", IndX, 8),
    ill("NOP", Zp, 3),
    op("ADC", Zp, 3),
    op("ROR", Zp, 5),
    ill("RRA", Zp, 5),
    op("PLA", Imp, 4),
    op("ADC", Imm, 2),
    op("ROR", Acc, 2),
    ill("ARR", Imm, 2),
    op("JMP", Ind, 5),
    op("ADC", Abs, 4),
    op("ROR", Abs, 6),
    ill("RRA", Abs, 6),
    // 0x70..=0x7F
    op("BVS", Rel, 2),
    op("ADC", IndY, 5),
    ill("JAM", Imp, 2),
    ill("RRA", IndY, 8),
    ill("NOP", ZpX, 4),
    op("ADC", ZpX, 4),
    op("ROR", ZpX, 6),
    ill("RRA", ZpX, 6),
    op("SEI", Imp, 2),
    op("ADC", AbsY, 4),
    ill("NOP", Imp, 2),
    ill("RRA", AbsY, 7),
    ill("NOP", AbsX, 4),
    op("ADC", AbsX, 4),
    op("ROR", AbsX, 7),
    ill("RRA", AbsX, 7),
    // 0x80..=0x8F
    ill("NOP", Imm, 2),
    op("STA", IndX, 6),
    ill("NOP", Imm, 2),
    ill("SAX", IndX, 6),
    op("STY", Zp, 3),
    op("STA", Zp, 3),
    op("STX", Zp, 3),
    ill("SAX", Zp, 3),
    op("DEY", Imp, 2),
    ill("NOP", Imm, 2),
    op("TXA", Imp, 2),
    ill("ANE", Imm, 2),
    op("STY", Abs, 4),
    op("STA", Abs, 4),
    op("STX", Abs, 4),
    ill("SAX", Abs, 4),
    // 0x90..=0x9F
    op("BCC", Rel, 2),
    op("STA", IndY, 6),
    ill("JAM", Imp, 2),
    ill("SHA", IndY, 6),
    op("STY", ZpX, 4),
    op("STA", ZpX, 4),
    op("STX", ZpY, 4),
    ill("SAX", ZpY, 4),
    op("TYA", Imp, 2),
    op("STA", AbsY, 5),
    op("TXS", Imp, 2),
    ill("TAS", AbsY, 5),
    ill("SHY", AbsX, 5),
    op("STA", AbsX, 5),
    ill("SHX", AbsY, 5),
    ill("SHA", AbsY, 5),
    // 0xA0..=0xAF
    op("LDY", Imm, 2),
    op("LDA", IndX, 6),
    op("LDX", Imm, 2),
    ill("LAX", IndX, 6),
    op("LDY", Zp, 3),
    op("LDA", Zp, 3),
    op("LDX", Zp, 3),
    ill("LAX", Zp, 3),
    op("TAY", Imp, 2),
    op("LDA", Imm, 2),
    op("TAX", Imp, 2),
    ill("LXA", Imm, 2),
    op("LDY", Abs, 4),
    op("LDA", Abs, 4),
    op("LDX", Abs, 4),
    ill("LAX", Abs, 4),
    // 0xB0..=0xBF
    op("BCS", Rel, 2),
    op("LDA", IndY, 5),
    ill("JAM", Imp, 2),
    ill("LAX", IndY, 5),
    op("LDY", ZpX, 4),
    op("LDA", ZpX, 4),
    op("LDX", ZpY, 4),
    ill("LAX", ZpY, 4),
    op("CLV", Imp, 2),
    op("LDA", AbsY, 4),
    op("TSX", Imp, 2),
    ill("LAS", AbsY, 4),
    op("LDY", AbsX, 4),
    op("LDA", AbsX, 4),
    op("LDX", AbsY, 4),
    ill("LAX", AbsY, 4),
    // 0xC0..=0xCF
    op("CPY", Imm, 2),
    op("CMP", IndX, 6),
    ill("NOP", Imm, 2),
    ill("DCP", IndX, 8),
    op("CPY", Zp, 3),
    op("CMP", Zp, 3),
    op("DEC", Zp, 5),
    ill("DCP", Zp, 5),
    op("INY", Imp, 2),
    op("CMP", Imm, 2),
    op("DEX", Imp, 2),
    ill("AXS", Imm, 2),
    op("CPY", Abs, 4),
    op("CMP", Abs, 4),
    op("DEC", Abs, 6),
    ill("DCP", Abs, 6),
    // 0xD0..=0xDF
    op("BNE", Rel, 2),
    op("CMP", IndY, 5),
    ill("JAM", Imp, 2),
    ill("DCP", IndY, 8),
    ill("NOP", ZpX, 4),
    op("CMP", ZpX, 4),
    op("DEC", ZpX, 6),
    ill("DCP", ZpX, 6),
    op("CLD", Imp, 2),
    op("CMP", AbsY, 4),
    ill("NOP", Imp, 2),
    ill("DCP", AbsY, 7),
    ill("NOP", AbsX, 4),
    op("CMP", AbsX, 4),
    op("DEC", AbsX, 7),
    ill("DCP", AbsX, 7),
    // 0xE0..=0xEF
    op("CPX", Imm, 2),
    op("SBC", IndX, 6),
    ill("NOP", Imm, 2),
    ill("ISB", IndX, 8),
    op("CPX", Zp, 3),
    op("SBC", Zp, 3),
    op("INC", Zp, 5),
    ill("ISB", Zp, 5),
    op("INX", Imp, 2),
    op("SBC", Imm, 2),
    op("NOP", Imp, 2),
    ill("SBC", Imm, 2),
    op("CPX", Abs, 4),
    op("SBC", Abs, 4),
    op("INC", Abs, 6),
    ill("ISB", Abs, 6),
    // 0xF0..=0xFF
    op("BEQ", Rel, 2),
    op("SBC", IndY, 5),
    ill("JAM", Imp, 2),
    ill("ISB", IndY, 8),
    ill("NOP", ZpX, 4),
    op("SBC", ZpX, 4),
    op("INC", ZpX, 6),
    ill("ISB", ZpX, 6),
    op("SED", Imp, 2),
    op("SBC", AbsY, 4),
    ill("NOP", Imp, 2),
    ill("ISB", AbsY, 7),
    ill("NOP", AbsX, 4),
    op("SBC", AbsX, 4),
    op("INC", AbsX, 7),
    ill("ISB", AbsX, 7),
];

/// Complete 256-entry WDC 65SC02 / 65C02 CMOS opcode metadata table indexed by opcode byte.
///
/// Contains all 212 documented WDC 65C02 / 65SC02 opcodes (`official: true`) and all 44 defined
/// CMOS multi-length NOP encodings (`official: false`) with exact byte lengths and cycle counts.
pub const OPCODE_TABLE_65SC02: [OpcodeInfo; 256] = [
    // 0x00..=0x0F
    op("BRK", Imp, 7),
    op("ORA", IndX, 6),
    ill("NOP", Imm, 2),
    ill("NOP", Imp, 1),
    op("TSB", Zp, 5),
    op("ORA", Zp, 3),
    op("ASL", Zp, 5),
    op("RMB0", Zp, 5),
    op("PHP", Imp, 3),
    op("ORA", Imm, 2),
    op("ASL", Acc, 2),
    ill("NOP", Imp, 1),
    op("TSB", Abs, 6),
    op("ORA", Abs, 4),
    op("ASL", Abs, 6),
    op("BBR0", ZpRel, 5),
    // 0x10..=0x1F
    op("BPL", Rel, 2),
    op("ORA", IndY, 5),
    op("ORA", ZpInd, 5),
    ill("NOP", Imp, 1),
    op("TRB", Zp, 5),
    op("ORA", ZpX, 4),
    op("ASL", ZpX, 6),
    op("RMB1", Zp, 5),
    op("CLC", Imp, 2),
    op("ORA", AbsY, 4),
    op("INC", Acc, 2),
    ill("NOP", Imp, 1),
    op("TRB", Abs, 6),
    op("ORA", AbsX, 4),
    op("ASL", AbsX, 6),
    op("BBR1", ZpRel, 5),
    // 0x20..=0x2F
    op("JSR", Abs, 6),
    op("AND", IndX, 6),
    ill("NOP", Imm, 2),
    ill("NOP", Imp, 1),
    op("BIT", Zp, 3),
    op("AND", Zp, 3),
    op("ROL", Zp, 5),
    op("RMB2", Zp, 5),
    op("PLP", Imp, 4),
    op("AND", Imm, 2),
    op("ROL", Acc, 2),
    ill("NOP", Imp, 1),
    op("BIT", Abs, 4),
    op("AND", Abs, 4),
    op("ROL", Abs, 6),
    op("BBR2", ZpRel, 5),
    // 0x30..=0x3F
    op("BMI", Rel, 2),
    op("AND", IndY, 5),
    op("AND", ZpInd, 5),
    ill("NOP", Imp, 1),
    op("BIT", ZpX, 4),
    op("AND", ZpX, 4),
    op("ROL", ZpX, 6),
    op("RMB3", Zp, 5),
    op("SEC", Imp, 2),
    op("AND", AbsY, 4),
    op("DEC", Acc, 2),
    ill("NOP", Imp, 1),
    op("BIT", AbsX, 4),
    op("AND", AbsX, 4),
    op("ROL", AbsX, 6),
    op("BBR3", ZpRel, 5),
    // 0x40..=0x4F
    op("RTI", Imp, 6),
    op("EOR", IndX, 6),
    ill("NOP", Imm, 2),
    ill("NOP", Imp, 1),
    ill("NOP", Zp, 3),
    op("EOR", Zp, 3),
    op("LSR", Zp, 5),
    op("RMB4", Zp, 5),
    op("PHA", Imp, 3),
    op("EOR", Imm, 2),
    op("LSR", Acc, 2),
    ill("NOP", Imp, 1),
    op("JMP", Abs, 3),
    op("EOR", Abs, 4),
    op("LSR", Abs, 6),
    op("BBR4", ZpRel, 5),
    // 0x50..=0x5F
    op("BVC", Rel, 2),
    op("EOR", IndY, 5),
    op("EOR", ZpInd, 5),
    ill("NOP", Imp, 1),
    ill("NOP", ZpX, 4),
    op("EOR", ZpX, 4),
    op("LSR", ZpX, 6),
    op("RMB5", Zp, 5),
    op("CLI", Imp, 2),
    op("EOR", AbsY, 4),
    op("PHY", Imp, 3),
    ill("NOP", Imp, 1),
    ill("NOP", Abs, 8),
    op("EOR", AbsX, 4),
    op("LSR", AbsX, 6),
    op("BBR5", ZpRel, 5),
    // 0x60..=0x6F
    op("RTS", Imp, 6),
    op("ADC", IndX, 6),
    ill("NOP", Imm, 2),
    ill("NOP", Imp, 1),
    op("STZ", Zp, 3),
    op("ADC", Zp, 3),
    op("ROR", Zp, 5),
    op("RMB6", Zp, 5),
    op("PLA", Imp, 4),
    op("ADC", Imm, 2),
    op("ROR", Acc, 2),
    ill("NOP", Imp, 1),
    op("JMP", Ind, 6),
    op("ADC", Abs, 4),
    op("ROR", Abs, 6),
    op("BBR6", ZpRel, 5),
    // 0x70..=0x7F
    op("BVS", Rel, 2),
    op("ADC", IndY, 5),
    op("ADC", ZpInd, 5),
    ill("NOP", Imp, 1),
    op("STZ", ZpX, 4),
    op("ADC", ZpX, 4),
    op("ROR", ZpX, 6),
    op("RMB7", Zp, 5),
    op("SEI", Imp, 2),
    op("ADC", AbsY, 4),
    op("PLY", Imp, 4),
    ill("NOP", Imp, 1),
    op("JMP", AbsIndX, 6),
    op("ADC", AbsX, 4),
    op("ROR", AbsX, 6),
    op("BBR7", ZpRel, 5),
    // 0x80..=0x8F
    op("BRA", Rel, 3),
    op("STA", IndX, 6),
    ill("NOP", Imm, 2),
    ill("NOP", Imp, 1),
    op("STY", Zp, 3),
    op("STA", Zp, 3),
    op("STX", Zp, 3),
    op("SMB0", Zp, 5),
    op("DEY", Imp, 2),
    op("BIT", Imm, 2),
    op("TXA", Imp, 2),
    ill("NOP", Imp, 1),
    op("STY", Abs, 4),
    op("STA", Abs, 4),
    op("STX", Abs, 4),
    op("BBS0", ZpRel, 5),
    // 0x90..=0x9F
    op("BCC", Rel, 2),
    op("STA", IndY, 6),
    op("STA", ZpInd, 5),
    ill("NOP", Imp, 1),
    op("STY", ZpX, 4),
    op("STA", ZpX, 4),
    op("STX", ZpY, 4),
    op("SMB1", Zp, 5),
    op("TYA", Imp, 2),
    op("STA", AbsY, 5),
    op("TXS", Imp, 2),
    ill("NOP", Imp, 1),
    op("STZ", Abs, 4),
    op("STA", AbsX, 5),
    op("STZ", AbsX, 5),
    op("BBS1", ZpRel, 5),
    // 0xA0..=0xAF
    op("LDY", Imm, 2),
    op("LDA", IndX, 6),
    op("LDX", Imm, 2),
    ill("NOP", Imp, 1),
    op("LDY", Zp, 3),
    op("LDA", Zp, 3),
    op("LDX", Zp, 3),
    op("SMB2", Zp, 5),
    op("TAY", Imp, 2),
    op("LDA", Imm, 2),
    op("TAX", Imp, 2),
    ill("NOP", Imp, 1),
    op("LDY", Abs, 4),
    op("LDA", Abs, 4),
    op("LDX", Abs, 4),
    op("BBS2", ZpRel, 5),
    // 0xB0..=0xBF
    op("BCS", Rel, 2),
    op("LDA", IndY, 5),
    op("LDA", ZpInd, 5),
    ill("NOP", Imp, 1),
    op("LDY", ZpX, 4),
    op("LDA", ZpX, 4),
    op("LDX", ZpY, 4),
    op("SMB3", Zp, 5),
    op("CLV", Imp, 2),
    op("LDA", AbsY, 4),
    op("TSX", Imp, 2),
    ill("NOP", Imp, 1),
    op("LDY", AbsX, 4),
    op("LDA", AbsX, 4),
    op("LDX", AbsY, 4),
    op("BBS3", ZpRel, 5),
    // 0xC0..=0xCF
    op("CPY", Imm, 2),
    op("CMP", IndX, 6),
    ill("NOP", Imm, 2),
    ill("NOP", Imp, 1),
    op("CPY", Zp, 3),
    op("CMP", Zp, 3),
    op("DEC", Zp, 5),
    op("SMB4", Zp, 5),
    op("INY", Imp, 2),
    op("CMP", Imm, 2),
    op("DEX", Imp, 2),
    op("WAI", Imp, 3),
    op("CPY", Abs, 4),
    op("CMP", Abs, 4),
    op("DEC", Abs, 6),
    op("BBS4", ZpRel, 5),
    // 0xD0..=0xDF
    op("BNE", Rel, 2),
    op("CMP", IndY, 5),
    op("CMP", ZpInd, 5),
    ill("NOP", Imp, 1),
    ill("NOP", ZpX, 4),
    op("CMP", ZpX, 4),
    op("DEC", ZpX, 6),
    op("SMB5", Zp, 5),
    op("CLD", Imp, 2),
    op("CMP", AbsY, 4),
    op("PHX", Imp, 3),
    op("STP", Imp, 3),
    ill("NOP", Abs, 4),
    op("CMP", AbsX, 4),
    op("DEC", AbsX, 7),
    op("BBS5", ZpRel, 5),
    // 0xE0..=0xEF
    op("CPX", Imm, 2),
    op("SBC", IndX, 6),
    ill("NOP", Imm, 2),
    ill("NOP", Imp, 1),
    op("CPX", Zp, 3),
    op("SBC", Zp, 3),
    op("INC", Zp, 5),
    op("SMB6", Zp, 5),
    op("INX", Imp, 2),
    op("SBC", Imm, 2),
    op("NOP", Imp, 2),
    ill("NOP", Imp, 1),
    op("CPX", Abs, 4),
    op("SBC", Abs, 4),
    op("INC", Abs, 6),
    op("BBS6", ZpRel, 5),
    // 0xF0..=0xFF
    op("BEQ", Rel, 2),
    op("SBC", IndY, 5),
    op("SBC", ZpInd, 5),
    ill("NOP", Imp, 1),
    ill("NOP", ZpX, 4),
    op("SBC", ZpX, 4),
    op("INC", ZpX, 6),
    op("SMB7", Zp, 5),
    op("SED", Imp, 2),
    op("SBC", AbsY, 4),
    op("PLX", Imp, 4),
    ill("NOP", Imp, 1),
    ill("NOP", Abs, 4),
    op("SBC", AbsX, 4),
    op("INC", AbsX, 7),
    op("BBS7", ZpRel, 5),
];

const fn build_gte_65sc02_table() -> [OpcodeInfo; 256] {
    let mut table = OPCODE_TABLE_65SC02;
    let mut op_idx = 0usize;
    while op_idx < 256 {
        let lo = op_idx & 0x0F;
        if lo == 0x07 || lo == 0x0F || op_idx == 0xCB || op_idx == 0xDB {
            table[op_idx] = ill("NOP", Imp, 1);
        }
        op_idx += 1;
    }
    table
}

/// Complete 256-entry GTE / CMD 65SC02 CMOS opcode metadata table (exact Atari Lynx Mikey silicon).
///
/// Contains all 178 documented GTE/CMD 65SC02 opcodes (`official: true`) and all 78 defined CMOS
/// NOPs (`official: false`), treating Rockwell `RMB0-7`/`SMB0-7`/`BBR0-7`/`BBS0-7` and WDC
/// `WAI`/`STP` as 1-byte, 1-cycle NOPs.
pub const OPCODE_TABLE_GTE_65SC02: [OpcodeInfo; 256] = build_gte_65sc02_table();
