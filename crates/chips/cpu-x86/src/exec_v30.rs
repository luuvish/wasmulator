// SPDX-License-Identifier: MIT
//! NEC V30 (`uPD70116`) `0x0F` extension instruction set:
//! - Single-bit operations: `TEST1`, `CLR1`, `SET1`, `NOT1` (`0F 10..1F`)
//! - Packed BCD string operations: `ADD4S`, `SUB4S`, `CMP4S` (`0F 20/22/26`)
//! - 4-bit BCD nibble rotates: `ROL4`, `ROR4` (`0F 28/2A`)
//! - Bitfield extract/insert: `INS`, `EXT` (`0F 31/33/39/3B`)
//! - 8080 emulation entry trap: `BRKEM` (`0F FF`)

use crate::bus::X86Bus;
use crate::decode::DecodedInsn;
use crate::mmu::{CpuResult, X86Fault};
use crate::state::{eflags, reg, seg, X86State};

pub fn exec_v30<B: X86Bus>(cpu: &mut X86State, bus: &mut B, insn: DecodedInsn) -> CpuResult<u32> {
    let op2 = insn.opcode;
    match op2 {
        // ---- TEST1 / CLR1 / SET1 / NOT1 (8-bit, CL or imm8) ----
        0x10 | 0x12 | 0x14 | 0x16 | 0x18 | 0x1A | 0x1C | 0x1E => {
            let bit = if op2 >= 0x18 {
                (insn.imm as u8) & 7
            } else {
                cpu.reg8(1) & 7
            };
            let mask = 1u8 << bit;
            let mut val = cpu.read_rm8(bus, insn)?;
            match op2 & 0x06 {
                0x00 => {
                    // TEST1: ZF = (bit == 0), CF = 0, OF = 0
                    cpu.set_flag(eflags::ZF, (val & mask) == 0);
                    cpu.set_flag(eflags::CF, false);
                    cpu.set_flag(eflags::OF, false);
                }
                0x02 => {
                    // CLR1
                    val &= !mask;
                    cpu.write_rm8(bus, insn, val)?;
                }
                0x04 => {
                    // SET1
                    val |= mask;
                    cpu.write_rm8(bus, insn, val)?;
                }
                _ => {
                    // NOT1
                    val ^= mask;
                    cpu.write_rm8(bus, insn, val)?;
                }
            }
            Ok(5)
        }

        // ---- TEST1 / CLR1 / SET1 / NOT1 (16-bit, CL or imm8) ----
        0x11 | 0x13 | 0x15 | 0x17 | 0x19 | 0x1B | 0x1D | 0x1F => {
            let bit = if op2 >= 0x18 {
                (insn.imm as u8) & 15
            } else {
                cpu.reg8(1) & 15
            };
            let mask = 1u16 << bit;
            let mut val = cpu.read_rm16(bus, insn)?;
            match op2 & 0x06 {
                0x00 => {
                    cpu.set_flag(eflags::ZF, (val & mask) == 0);
                    cpu.set_flag(eflags::CF, false);
                    cpu.set_flag(eflags::OF, false);
                }
                0x02 => {
                    val &= !mask;
                    cpu.write_rm16(bus, insn, val)?;
                }
                0x04 => {
                    val |= mask;
                    cpu.write_rm16(bus, insn, val)?;
                }
                _ => {
                    val ^= mask;
                    cpu.write_rm16(bus, insn, val)?;
                }
            }
            Ok(5)
        }

        // ---- ADD4S (0F 20), SUB4S (0F 22), CMP4S (0F 26) ----
        // Packed BCD string ops: ES:[DI] (dst) op DS:[SI] (src), CL = BCD digit count (1..=254).
        0x20 | 0x22 | 0x26 => {
            let digits = u32::from(cpu.reg8(1));
            let bytes = digits.div_ceil(2);
            let src_seg = insn.seg_override_opt().unwrap_or(seg::DS);
            let si = u32::from(cpu.reg16(reg::SI));
            let di = u32::from(cpu.reg16(reg::DI));

            let mut carry = 0u8;
            let mut all_zero = true;

            for i in 0..bytes {
                let d_byte = cpu.read_mem8(bus, seg::ES, di.wrapping_add(i) & 0xFFFF)?;
                let s_byte = cpu.read_mem8(bus, src_seg, si.wrapping_add(i) & 0xFFFF)?;

                let d_lo = d_byte & 0x0F;
                let d_hi = (d_byte >> 4) & 0x0F;
                let s_lo = s_byte & 0x0F;
                let s_hi = (s_byte >> 4) & 0x0F;

                let (r_lo, r_hi) = if op2 == 0x20 {
                    // BCD Add
                    let sum_lo = d_lo + s_lo + carry;
                    let (lo, c1) = if sum_lo >= 10 {
                        (sum_lo - 10, 1u8)
                    } else {
                        (sum_lo, 0u8)
                    };
                    let sum_hi = d_hi + s_hi + c1;
                    let (hi, c2) = if sum_hi >= 10 {
                        (sum_hi - 10, 1u8)
                    } else {
                        (sum_hi, 0u8)
                    };
                    carry = c2;
                    (lo & 0x0F, hi & 0x0F)
                } else {
                    // BCD Sub / Cmp: dst - src - borrow
                    let sub_lo = i16::from(d_lo) - i16::from(s_lo) - i16::from(carry);
                    let (lo, b1) = if sub_lo < 0 {
                        ((sub_lo + 10) as u8, 1u8)
                    } else {
                        (sub_lo as u8, 0u8)
                    };
                    let sub_hi = i16::from(d_hi) - i16::from(s_hi) - i16::from(b1);
                    let (hi, b2) = if sub_hi < 0 {
                        ((sub_hi + 10) as u8, 1u8)
                    } else {
                        (sub_hi as u8, 0u8)
                    };
                    carry = b2;
                    (lo & 0x0F, hi & 0x0F)
                };

                let res = r_lo | (r_hi << 4);
                if res != 0 {
                    all_zero = false;
                }
                if op2 != 0x26 {
                    cpu.write_mem8(bus, seg::ES, di.wrapping_add(i) & 0xFFFF, res)?;
                }
            }

            cpu.set_flag(eflags::CF, carry != 0);
            cpu.set_flag(eflags::ZF, all_zero);
            Ok(7 + bytes * 19)
        }

        // ---- ROL4 r/m8 (0F 28) ----
        0x28 => {
            let rm = cpu.read_rm8(bus, insn)?;
            let al = cpu.reg8(0);
            let new_al = (al & 0xF0) | (rm >> 4);
            let new_rm = (rm << 4) | (al & 0x0F);
            cpu.write_rm8(bus, insn, new_rm)?;
            cpu.set_reg8(0, new_al);
            Ok(25)
        }

        // ---- ROR4 r/m8 (0F 2A) ----
        0x2A => {
            let rm = cpu.read_rm8(bus, insn)?;
            let al = cpu.reg8(0);
            let new_al = (al & 0xF0) | (rm & 0x0F);
            let new_rm = (rm >> 4) | ((al & 0x0F) << 4);
            cpu.write_rm8(bus, insn, new_rm)?;
            cpu.set_reg8(0, new_al);
            Ok(29)
        }

        // ---- INS r8, r8 (0F 31) / INS r8, imm4 (0F 39) ----
        // Inserts low (len+1) bits of AX into ES:[DI] starting at bit offset `bit_reg & 0xF`,
        // then advances bit offset & DI accordingly.
        0x31 | 0x39 => {
            let bit_reg = insn.modrm & 7;
            let len_minus_1 = if op2 == 0x31 {
                cpu.reg8((insn.modrm >> 3) & 7) & 0x0F
            } else {
                (insn.imm as u8) & 0x0F
            };
            let width = u32::from(len_minus_1) + 1;
            let bit_off = u32::from(cpu.reg8(bit_reg) & 0x0F);
            let di = u32::from(cpu.reg16(reg::DI));
            let ax = u32::from(cpu.reg16(reg::AX));

            // Read 32 bits from ES:[DI] (word-aligned bitfield spans up to 2 words).
            let lo = u32::from(cpu.read_mem16(bus, seg::ES, di)?);
            let hi = u32::from(cpu.read_mem16(bus, seg::ES, di.wrapping_add(2) & 0xFFFF)?);
            let mut combined = lo | (hi << 16);

            let field_mask = if width == 16 {
                0xFFFF
            } else {
                (1u32 << width) - 1
            };
            let insert_bits = ax & field_mask;
            combined = (combined & !(field_mask << bit_off)) | (insert_bits << bit_off);

            cpu.write_mem16(bus, seg::ES, di, combined as u16)?;
            if bit_off + width > 16 {
                cpu.write_mem16(
                    bus,
                    seg::ES,
                    di.wrapping_add(2) & 0xFFFF,
                    (combined >> 16) as u16,
                )?;
            }

            let new_bit = bit_off + width;
            let new_di = (di as u16).wrapping_add(((new_bit >> 4) as u16) * 2);
            cpu.set_reg16(reg::DI, new_di);
            cpu.set_reg8(bit_reg, (new_bit & 0x0F) as u8);
            Ok(32)
        }

        // ---- EXT r8, r8 (0F 33) / EXT r8, imm4 (0F 3B) ----
        // Extracts (len+1) bits from DS:[SI] at bit offset `bit_reg & 0xF` into AX (zero-extended),
        // advancing SI and bit_reg accordingly.
        0x33 | 0x3B => {
            let bit_reg = insn.modrm & 7;
            let len_minus_1 = if op2 == 0x33 {
                cpu.reg8((insn.modrm >> 3) & 7) & 0x0F
            } else {
                (insn.imm as u8) & 0x0F
            };
            let width = u32::from(len_minus_1) + 1;
            let bit_off = u32::from(cpu.reg8(bit_reg) & 0x0F);
            let src_seg = insn.seg_override_opt().unwrap_or(seg::DS);
            let si = u32::from(cpu.reg16(reg::SI));

            let lo = u32::from(cpu.read_mem16(bus, src_seg, si)?);
            let hi = u32::from(cpu.read_mem16(bus, src_seg, si.wrapping_add(2) & 0xFFFF)?);
            let combined = lo | (hi << 16);

            let field_mask = if width == 16 {
                0xFFFF
            } else {
                (1u32 << width) - 1
            };
            let extracted = ((combined >> bit_off) & field_mask) as u16;
            cpu.set_reg16(reg::AX, extracted);

            let new_bit = bit_off + width;
            let new_si = (si as u16).wrapping_add(((new_bit >> 4) as u16) * 2);
            cpu.set_reg16(reg::SI, new_si);
            cpu.set_reg8(bit_reg, (new_bit & 0x0F) as u8);
            Ok(32)
        }

        // ---- BRKEM imm8 (0F FF) ----
        0xFF => {
            let vec = insn.imm as u8;
            cpu.deliver_interrupt(bus, vec, true, None)?;
            Ok(38)
        }

        _ => Err(X86Fault::InvalidOpcode),
    }
}
