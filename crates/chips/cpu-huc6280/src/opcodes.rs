// SPDX-License-Identifier: MIT
//! Complete 256-entry Hudson HuC6280 opcode metadata table.
//!
//! Covers the full WDC 65C02 instruction set plus all Hudson HuC6280 extensions
//! (`TAM`/`TMA`, `TII`/`TDD`/`TIN`/`TIA`/`TAI`, `ST0`/`ST1`/`ST2`, `TST`, `SET`,
//! `CSH`/`CSL`, `CLA`/`CLX`/`CLY`, `SXY`/`SAX`/`SAY`, `BSR`, `RMB0..7`, `SMB0..7`,
//! `BBR0..7`, `BBS0..7`) with exact HuC6280 base cycle counts.

/// HuC6280 instruction addressing modes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AddressingMode {
    /// Implied (1 byte).
    Implied,
    /// Accumulator `A` (1 byte).
    Accumulator,
    /// Immediate `#$nn` (2 bytes).
    Immediate,
    /// Zero Page `$nn` (mapped via `MPR1` at `$2000..=$20FF`, 2 bytes).
    ZeroPage,
    /// Zero Page indexed by X `$nn,X` (2 bytes).
    ZeroPageX,
    /// Zero Page indexed by Y `$nn,Y` (2 bytes).
    ZeroPageY,
    /// Zero Page indirect `($nn)` (65C02/HuC6280, 2 bytes).
    ZeroPageIndirect,
    /// Relative branch target `$nnnn` (2 bytes).
    Relative,
    /// Zero Page bit-test relative branch `$nn, $nnnn` (`BBRn`/`BBSn`, 3 bytes).
    ZeroPageRelative,
    /// Absolute `$nnnn` (3 bytes).
    Absolute,
    /// Absolute indexed by X `$nnnn,X` (3 bytes).
    AbsoluteX,
    /// Absolute indexed by Y `$nnnn,Y` (3 bytes).
    AbsoluteY,
    /// Indirect jump `($nnnn)` (3 bytes).
    Indirect,
    /// Absolute indexed indirect jump `($nnnn,X)` (`JMP ($nnnn,X)`, 3 bytes).
    AbsoluteIndexedIndirect,
    /// Indexed indirect `($nn,X)` (2 bytes).
    IndirectX,
    /// Indirect indexed `($nn),Y` (2 bytes).
    IndirectY,
    /// Immediate + Zero Page `#$nn, $nn` (`TST #imm, zp`, 3 bytes).
    ImmediateZeroPage,
    /// Immediate + Zero Page indexed by X `#$nn, $nn,X` (`TST #imm, zp,X`, 3 bytes).
    ImmediateZeroPageX,
    /// Immediate + Absolute `#$nn, $nnnn` (`TST #imm, abs`, 4 bytes).
    ImmediateAbsolute,
    /// Immediate + Absolute indexed by X `#$nn, $nnnn,X` (`TST #imm, abs,X`, 4 bytes).
    ImmediateAbsoluteX,
    /// Hardware block transfer `$ssss, $dddd, $llll` (`TII`/`TDD`/`TIN`/`TIA`/`TAI`, 7 bytes).
    BlockTransfer,
}

impl AddressingMode {
    /// Return the encoded instruction length in bytes (`1..=7`).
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
            Self::ZeroPageRelative
            | Self::Absolute
            | Self::AbsoluteX
            | Self::AbsoluteY
            | Self::Indirect
            | Self::AbsoluteIndexedIndirect
            | Self::ImmediateZeroPage
            | Self::ImmediateZeroPageX => 3,
            Self::ImmediateAbsolute | Self::ImmediateAbsoluteX => 4,
            Self::BlockTransfer => 7,
        }
    }
}

/// Static metadata describing one HuC6280 opcode byte.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OpcodeInfo {
    /// Assembly mnemonic (e.g., `"LDA"`, `"TAM"`, `"TII"`, `"TST"`, `"BBR0"`).
    pub mnemonic: &'static str,
    /// Addressing mode.
    pub mode: AddressingMode,
    /// Base CPU cycle count on HuC6280 (before branch-taken, decimal `+1`, `T`-flag `+3`,
    /// or block-transfer `+6 * len` additions).
    pub base_cycles: u8,
    /// `true` for the 234 official HuC6280 opcodes; `false` for the 22 unimplemented
    /// opcodes that execute as 1-byte, 2-cycle `NOP`s on HuC6280 silicon.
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

const fn unimp() -> OpcodeInfo {
    OpcodeInfo {
        mnemonic: "NOP",
        mode: AddressingMode::Implied,
        base_cycles: 2,
        official: false,
    }
}

use AddressingMode::{
    Absolute as Abs, AbsoluteIndexedIndirect as AbsIndX, AbsoluteX as AbsX, AbsoluteY as AbsY,
    Accumulator as Acc, BlockTransfer as Blk, Immediate as Imm, ImmediateAbsolute as ImmAbs,
    ImmediateAbsoluteX as ImmAbsX, ImmediateZeroPage as ImmZp, ImmediateZeroPageX as ImmZpX,
    Implied as Imp, Indirect as Ind, IndirectX as IndX, IndirectY as IndY, Relative as Rel,
    ZeroPage as Zp, ZeroPageIndirect as ZpInd, ZeroPageRelative as ZpRel, ZeroPageX as ZpX,
    ZeroPageY as ZpY,
};

/// Complete 256-entry HuC6280 opcode metadata table indexed by opcode byte (`0x00..=0xFF`).
pub const OPCODE_TABLE: [OpcodeInfo; 256] = [
    // 0x00..=0x0F
    op("BRK", Imp, 8),
    op("ORA", IndX, 7),
    op("SXY", Imp, 3),
    op("ST0", Imm, 4),
    op("TSB", Zp, 6),
    op("ORA", Zp, 4),
    op("ASL", Zp, 6),
    op("RMB0", Zp, 7),
    op("PHP", Imp, 3),
    op("ORA", Imm, 2),
    op("ASL", Acc, 2),
    unimp(),
    op("TSB", Abs, 7),
    op("ORA", Abs, 5),
    op("ASL", Abs, 7),
    op("BBR0", ZpRel, 6),
    // 0x10..=0x1F
    op("BPL", Rel, 2),
    op("ORA", IndY, 7),
    op("ORA", ZpInd, 7),
    op("ST1", Imm, 4),
    op("TRB", Zp, 6),
    op("ORA", ZpX, 4),
    op("ASL", ZpX, 6),
    op("RMB1", Zp, 7),
    op("CLC", Imp, 2),
    op("ORA", AbsY, 5),
    op("INC", Acc, 2),
    unimp(),
    op("TRB", Abs, 7),
    op("ORA", AbsX, 5),
    op("ASL", AbsX, 7),
    op("BBR1", ZpRel, 6),
    // 0x20..=0x2F
    op("JSR", Abs, 7),
    op("AND", IndX, 7),
    op("SAX", Imp, 3),
    op("ST2", Imm, 4),
    op("BIT", Zp, 4),
    op("AND", Zp, 4),
    op("ROL", Zp, 6),
    op("RMB2", Zp, 7),
    op("PLP", Imp, 4),
    op("AND", Imm, 2),
    op("ROL", Acc, 2),
    unimp(),
    op("BIT", Abs, 5),
    op("AND", Abs, 5),
    op("ROL", Abs, 7),
    op("BBR2", ZpRel, 6),
    // 0x30..=0x3F
    op("BMI", Rel, 2),
    op("AND", IndY, 7),
    op("AND", ZpInd, 7),
    unimp(),
    op("BIT", ZpX, 4),
    op("AND", ZpX, 4),
    op("ROL", ZpX, 6),
    op("RMB3", Zp, 7),
    op("SEC", Imp, 2),
    op("AND", AbsY, 5),
    op("DEC", Acc, 2),
    unimp(),
    op("BIT", AbsX, 5),
    op("AND", AbsX, 5),
    op("ROL", AbsX, 7),
    op("BBR3", ZpRel, 6),
    // 0x40..=0x4F
    op("RTI", Imp, 7),
    op("EOR", IndX, 7),
    op("SAY", Imp, 3),
    op("TMA", Imm, 4),
    op("BSR", Rel, 8),
    op("EOR", Zp, 4),
    op("LSR", Zp, 6),
    op("RMB4", Zp, 7),
    op("PHA", Imp, 3),
    op("EOR", Imm, 2),
    op("LSR", Acc, 2),
    unimp(),
    op("JMP", Abs, 4),
    op("EOR", Abs, 5),
    op("LSR", Abs, 7),
    op("BBR4", ZpRel, 6),
    // 0x50..=0x5F
    op("BVC", Rel, 2),
    op("EOR", IndY, 7),
    op("EOR", ZpInd, 7),
    op("TAM", Imm, 5),
    op("CSL", Imp, 3),
    op("EOR", ZpX, 4),
    op("LSR", ZpX, 6),
    op("RMB5", Zp, 7),
    op("CLI", Imp, 2),
    op("EOR", AbsY, 5),
    op("PHY", Imp, 3),
    unimp(),
    unimp(),
    op("EOR", AbsX, 5),
    op("LSR", AbsX, 7),
    op("BBR5", ZpRel, 6),
    // 0x60..=0x6F
    op("RTS", Imp, 7),
    op("ADC", IndX, 7),
    op("CLA", Imp, 2),
    unimp(),
    op("STZ", Zp, 4),
    op("ADC", Zp, 4),
    op("ROR", Zp, 6),
    op("RMB6", Zp, 7),
    op("PLA", Imp, 4),
    op("ADC", Imm, 2),
    op("ROR", Acc, 2),
    unimp(),
    op("JMP", Ind, 7),
    op("ADC", Abs, 5),
    op("ROR", Abs, 7),
    op("BBR6", ZpRel, 6),
    // 0x70..=0x7F
    op("BVS", Rel, 2),
    op("ADC", IndY, 7),
    op("ADC", ZpInd, 7),
    op("TII", Blk, 17),
    op("STZ", ZpX, 4),
    op("ADC", ZpX, 4),
    op("ROR", ZpX, 6),
    op("RMB7", Zp, 7),
    op("SEI", Imp, 2),
    op("ADC", AbsY, 5),
    op("PLY", Imp, 4),
    unimp(),
    op("JMP", AbsIndX, 7),
    op("ADC", AbsX, 5),
    op("ROR", AbsX, 7),
    op("BBR7", ZpRel, 6),
    // 0x80..=0x8F
    op("BRA", Rel, 4),
    op("STA", IndX, 7),
    op("CLX", Imp, 2),
    op("TST", ImmZp, 7),
    op("STY", Zp, 4),
    op("STA", Zp, 4),
    op("STX", Zp, 4),
    op("SMB0", Zp, 7),
    op("DEY", Imp, 2),
    op("BIT", Imm, 2),
    op("TXA", Imp, 2),
    unimp(),
    op("STY", Abs, 5),
    op("STA", Abs, 5),
    op("STX", Abs, 5),
    op("BBS0", ZpRel, 6),
    // 0x90..=0x9F
    op("BCC", Rel, 2),
    op("STA", IndY, 7),
    op("STA", ZpInd, 7),
    op("TST", ImmAbs, 8),
    op("STY", ZpX, 4),
    op("STA", ZpX, 4),
    op("STX", ZpY, 4),
    op("SMB1", Zp, 7),
    op("TYA", Imp, 2),
    op("STA", AbsY, 5),
    op("TXS", Imp, 2),
    unimp(),
    op("STZ", Abs, 5),
    op("STA", AbsX, 5),
    op("STZ", AbsX, 5),
    op("BBS1", ZpRel, 6),
    // 0xA0..=0xAF
    op("LDY", Imm, 2),
    op("LDA", IndX, 7),
    op("LDX", Imm, 2),
    op("TST", ImmZpX, 7),
    op("LDY", Zp, 4),
    op("LDA", Zp, 4),
    op("LDX", Zp, 4),
    op("SMB2", Zp, 7),
    op("TAY", Imp, 2),
    op("LDA", Imm, 2),
    op("TAX", Imp, 2),
    unimp(),
    op("LDY", Abs, 5),
    op("LDA", Abs, 5),
    op("LDX", Abs, 5),
    op("BBS2", ZpRel, 6),
    // 0xB0..=0xBF
    op("BCS", Rel, 2),
    op("LDA", IndY, 7),
    op("LDA", ZpInd, 7),
    op("TST", ImmAbsX, 8),
    op("LDY", ZpX, 4),
    op("LDA", ZpX, 4),
    op("LDX", ZpY, 4),
    op("SMB3", Zp, 7),
    op("CLV", Imp, 2),
    op("LDA", AbsY, 5),
    op("TSX", Imp, 2),
    unimp(),
    op("LDY", AbsX, 5),
    op("LDA", AbsX, 5),
    op("LDX", AbsY, 5),
    op("BBS3", ZpRel, 6),
    // 0xC0..=0xCF
    op("CPY", Imm, 2),
    op("CMP", IndX, 7),
    op("CLY", Imp, 2),
    op("TDD", Blk, 17),
    op("CPY", Zp, 4),
    op("CMP", Zp, 4),
    op("DEC", Zp, 6),
    op("SMB4", Zp, 7),
    op("INY", Imp, 2),
    op("CMP", Imm, 2),
    op("DEX", Imp, 2),
    unimp(),
    op("CPY", Abs, 5),
    op("CMP", Abs, 5),
    op("DEC", Abs, 7),
    op("BBS4", ZpRel, 6),
    // 0xD0..=0xDF
    op("BNE", Rel, 2),
    op("CMP", IndY, 7),
    op("CMP", ZpInd, 7),
    op("TIN", Blk, 17),
    op("CSH", Imp, 3),
    op("CMP", ZpX, 4),
    op("DEC", ZpX, 6),
    op("SMB5", Zp, 7),
    op("CLD", Imp, 2),
    op("CMP", AbsY, 5),
    op("PHX", Imp, 3),
    unimp(),
    unimp(),
    op("CMP", AbsX, 5),
    op("DEC", AbsX, 7),
    op("BBS5", ZpRel, 6),
    // 0xE0..=0xEF
    op("CPX", Imm, 2),
    op("SBC", IndX, 7),
    unimp(),
    op("TIA", Blk, 17),
    op("CPX", Zp, 4),
    op("SBC", Zp, 4),
    op("INC", Zp, 6),
    op("SMB6", Zp, 7),
    op("INX", Imp, 2),
    op("SBC", Imm, 2),
    op("NOP", Imp, 2),
    unimp(),
    op("CPX", Abs, 5),
    op("SBC", Abs, 5),
    op("INC", Abs, 7),
    op("BBS6", ZpRel, 6),
    // 0xF0..=0xFF
    op("BEQ", Rel, 2),
    op("SBC", IndY, 7),
    op("SBC", ZpInd, 7),
    op("TAI", Blk, 17),
    op("SET", Imp, 2),
    op("SBC", ZpX, 4),
    op("INC", ZpX, 6),
    op("SMB7", Zp, 7),
    op("SED", Imp, 2),
    op("SBC", AbsY, 5),
    op("PLX", Imp, 4),
    unimp(),
    unimp(),
    op("SBC", AbsX, 5),
    op("INC", AbsX, 7),
    op("BBS7", ZpRel, 6),
];
