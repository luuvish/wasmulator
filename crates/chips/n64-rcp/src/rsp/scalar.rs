// SPDX-License-Identifier: MIT
//! Complete Nintendo 64 RSP Scalar MIPS subset + COP0 SP/DP bridge + COP2 `MFC2`/`MTC2`/`CFC2`/`CTC2`
//! + all 12 `LWC2` vector loads and 12 `SWC2` vector stores.

use crate::emitter::RdpFrame;
use crate::memory::RcpMemory;
use crate::rdp::Rdp;
use crate::rsp::{sp_status, Rsp};

/// Sign-extends a 7-bit signed immediate (`LWC2`/`SWC2` offset).
#[inline(always)]
const fn sext7(raw: u32) -> i32 {
    let v = (raw & 0x7F) as i32;
    (v << 25) >> 25
}

/// Executes one 32-bit RSP instruction fetched from `IMEM[pc]` (including delay slot scheduling).
pub fn step_instruction<M: RcpMemory>(rsp: &mut Rsp, rdp: &mut Rdp, mem: &mut M) {
    step_instruction_with_frame(rsp, rdp, mem, None);
}

/// Executes one 32-bit RSP instruction, optionally forwarding COP0 DP writes to an HLE `RdpFrame`.
pub(crate) fn step_instruction_with_frame<M: RcpMemory>(
    rsp: &mut Rsp,
    rdp: &mut Rdp,
    mem: &mut M,
    hle_frame: Option<&mut RdpFrame>,
) {
    let pc = rsp.pc & 0x0FFC;
    let word = rsp.read_imem_u32(pc as usize);

    // Advance PC: current delay slot target becomes next PC, and default following PC is +4.
    let exec_next = rsp.next_pc & 0x0FFC;
    let mut after_next = exec_next.wrapping_add(4) & 0x0FFC;
    let mut branched = false;

    let op = (word >> 26) & 0x3F;
    let rs = ((word >> 21) & 0x1F) as usize;
    let rt = ((word >> 16) & 0x1F) as usize;
    let rd = ((word >> 11) & 0x1F) as usize;
    let sa = (word >> 6) & 0x1F;
    let funct = word & 0x3F;
    let imm16 = (word & 0xFFFF) as u16;
    let simm = imm16 as i16 as i32;
    let zimm = imm16 as u32;

    match op {
        // SPECIAL
        0x00 => match funct {
            // SLL
            0x00 => rsp.set_gpr(rd, rsp.gpr[rt].wrapping_shl(sa)),
            // SRL
            0x02 => rsp.set_gpr(rd, rsp.gpr[rt].wrapping_shr(sa)),
            // SRA
            0x03 => rsp.set_gpr(rd, ((rsp.gpr[rt] as i32).wrapping_shr(sa)) as u32),
            // SLLV
            0x04 => rsp.set_gpr(rd, rsp.gpr[rt].wrapping_shl(rsp.gpr[rs] & 0x1F)),
            // SRLV
            0x06 => rsp.set_gpr(rd, rsp.gpr[rt].wrapping_shr(rsp.gpr[rs] & 0x1F)),
            // SRAV
            0x07 => rsp.set_gpr(
                rd,
                ((rsp.gpr[rt] as i32).wrapping_shr(rsp.gpr[rs] & 0x1F)) as u32,
            ),
            // JR
            0x08 => {
                after_next = (rsp.gpr[rs] as u16) & 0x0FFC;
                branched = true;
            }
            // JALR
            0x09 => {
                let target = (rsp.gpr[rs] as u16) & 0x0FFC;
                rsp.set_gpr(rd, exec_next.wrapping_add(4) as u32 & 0x0FFC);
                after_next = target;
                branched = true;
            }
            // BREAK
            0x0D => {
                rsp.status |= sp_status::BROKE | sp_status::HALT;
                if (rsp.status & sp_status::INTR_ON_BREAK) != 0 {
                    rsp.sp_irq_pending = true;
                }
            }
            // ADD / ADDU (RSP has no arithmetic overflow traps)
            0x20 | 0x21 => rsp.set_gpr(rd, rsp.gpr[rs].wrapping_add(rsp.gpr[rt])),
            // SUB / SUBU
            0x22 | 0x23 => rsp.set_gpr(rd, rsp.gpr[rs].wrapping_sub(rsp.gpr[rt])),
            // AND
            0x24 => rsp.set_gpr(rd, rsp.gpr[rs] & rsp.gpr[rt]),
            // OR
            0x25 => rsp.set_gpr(rd, rsp.gpr[rs] | rsp.gpr[rt]),
            // XOR
            0x26 => rsp.set_gpr(rd, rsp.gpr[rs] ^ rsp.gpr[rt]),
            // NOR
            0x27 => rsp.set_gpr(rd, !(rsp.gpr[rs] | rsp.gpr[rt])),
            // SLT
            0x2A => rsp.set_gpr(rd, u32::from((rsp.gpr[rs] as i32) < (rsp.gpr[rt] as i32))),
            // SLTU
            0x2B => rsp.set_gpr(rd, u32::from(rsp.gpr[rs] < rsp.gpr[rt])),
            _ => {}
        },
        // REGIMM (BLTZ, BGEZ, BLTZAL, BGEZAL)
        0x01 => {
            let target = exec_next.wrapping_add((simm << 2) as u16) & 0x0FFC;
            let rs_s = rsp.gpr[rs] as i32;
            match rt {
                // BLTZ
                0x00 => {
                    if rs_s < 0 {
                        after_next = target;
                        branched = true;
                    }
                }
                // BGEZ
                0x01 => {
                    if rs_s >= 0 {
                        after_next = target;
                        branched = true;
                    }
                }
                // BLTZAL
                0x10 => {
                    rsp.set_gpr(31, exec_next.wrapping_add(4) as u32 & 0x0FFC);
                    if rs_s < 0 {
                        after_next = target;
                        branched = true;
                    }
                }
                // BGEZAL
                0x11 => {
                    rsp.set_gpr(31, exec_next.wrapping_add(4) as u32 & 0x0FFC);
                    if rs_s >= 0 {
                        after_next = target;
                        branched = true;
                    }
                }
                _ => {}
            }
        }
        // J
        0x02 => {
            after_next = ((word & 0x03FF_FFFF) << 2) as u16 & 0x0FFC;
            branched = true;
        }
        // JAL
        0x03 => {
            rsp.set_gpr(31, exec_next.wrapping_add(4) as u32 & 0x0FFC);
            after_next = ((word & 0x03FF_FFFF) << 2) as u16 & 0x0FFC;
            branched = true;
        }
        // BEQ
        0x04 => {
            if rsp.gpr[rs] == rsp.gpr[rt] {
                after_next = exec_next.wrapping_add((simm << 2) as u16) & 0x0FFC;
                branched = true;
            }
        }
        // BNE
        0x05 => {
            if rsp.gpr[rs] != rsp.gpr[rt] {
                after_next = exec_next.wrapping_add((simm << 2) as u16) & 0x0FFC;
                branched = true;
            }
        }
        // BLEZ
        0x06 => {
            if (rsp.gpr[rs] as i32) <= 0 {
                after_next = exec_next.wrapping_add((simm << 2) as u16) & 0x0FFC;
                branched = true;
            }
        }
        // BGTZ
        0x07 => {
            if (rsp.gpr[rs] as i32) > 0 {
                after_next = exec_next.wrapping_add((simm << 2) as u16) & 0x0FFC;
                branched = true;
            }
        }
        // ADDI / ADDIU
        0x08 | 0x09 => rsp.set_gpr(rt, rsp.gpr[rs].wrapping_add(simm as u32)),
        // SLTI
        0x0A => rsp.set_gpr(rt, u32::from((rsp.gpr[rs] as i32) < simm)),
        // SLTIU
        0x0B => rsp.set_gpr(rt, u32::from(rsp.gpr[rs] < (simm as u32))),
        // ANDI
        0x0C => rsp.set_gpr(rt, rsp.gpr[rs] & zimm),
        // ORI
        0x0D => rsp.set_gpr(rt, rsp.gpr[rs] | zimm),
        // XORI
        0x0E => rsp.set_gpr(rt, rsp.gpr[rs] ^ zimm),
        // LUI
        0x0F => rsp.set_gpr(rt, zimm << 16),
        // COP0 — SP (0..7) and DP (8..15) bridge
        0x10 => match rs {
            // MFC0
            0x00 => {
                let val = read_cop0(rsp, rdp, rd);
                rsp.set_gpr(rt, val);
            }
            // MTC0
            0x04 => {
                let val = rsp.gpr[rt];
                write_cop0(rsp, rdp, mem, rd, val, hle_frame);
            }
            _ => {}
        },
        // COP2 — VU control/element moves & vector compute ops
        0x12 => {
            if (word & (1 << 25)) != 0 {
                rsp.vu.execute_cop2(word);
            } else {
                let el = ((word >> 7) & 0xF) as usize;
                match rs {
                    // MFC2 (sign-extended unaligned big-endian 16-bit element)
                    0x00 => {
                        let val = rsp.vu.read_unaligned_u16(rd, el) as i16 as i32 as u32;
                        rsp.set_gpr(rt, val);
                    }
                    // CFC2 (VCO / VCC / VCE)
                    0x02 => {
                        let val = rsp.vu.read_cfc2(rd);
                        rsp.set_gpr(rt, val);
                    }
                    // MTC2
                    0x04 => {
                        let val = rsp.gpr[rt] as u16;
                        rsp.vu.write_unaligned_u16(rd, el, val);
                    }
                    // CTC2
                    0x06 => {
                        let val = rsp.gpr[rt];
                        rsp.vu.write_ctc2(rd, val);
                    }
                    _ => {}
                }
            }
        }
        // LB (DMEM wrapped at 4 KiB)
        0x20 => {
            let addr = rsp.gpr[rs].wrapping_add(simm as u32) as usize & 0xFFF;
            rsp.set_gpr(rt, rsp.dmem[addr] as i8 as i32 as u32);
        }
        // LH (big-endian, byte-wrapped at 4 KiB)
        0x21 => {
            let addr = rsp.gpr[rs].wrapping_add(simm as u32) as usize & 0xFFF;
            let val = rsp.read_dmem_u16(addr) as i16 as i32 as u32;
            rsp.set_gpr(rt, val);
        }
        // LW (big-endian, byte-wrapped at 4 KiB)
        0x23 => {
            let addr = rsp.gpr[rs].wrapping_add(simm as u32) as usize & 0xFFF;
            let val = rsp.read_dmem_u32(addr);
            rsp.set_gpr(rt, val);
        }
        // LBU
        0x24 => {
            let addr = rsp.gpr[rs].wrapping_add(simm as u32) as usize & 0xFFF;
            rsp.set_gpr(rt, rsp.dmem[addr] as u32);
        }
        // LHU
        0x25 => {
            let addr = rsp.gpr[rs].wrapping_add(simm as u32) as usize & 0xFFF;
            rsp.set_gpr(rt, rsp.read_dmem_u16(addr) as u32);
        }
        // SB
        0x28 => {
            let addr = rsp.gpr[rs].wrapping_add(simm as u32) as usize & 0xFFF;
            rsp.dmem[addr] = rsp.gpr[rt] as u8;
        }
        // SH
        0x29 => {
            let addr = rsp.gpr[rs].wrapping_add(simm as u32) as usize & 0xFFF;
            rsp.write_dmem_u16(addr, rsp.gpr[rt] as u16);
        }
        // SW
        0x2B => {
            let addr = rsp.gpr[rs].wrapping_add(simm as u32) as usize & 0xFFF;
            rsp.write_dmem_u32(addr, rsp.gpr[rt]);
        }
        // LWC2 — Vector Loads
        0x32 => execute_lwc2(rsp, word),
        // SWC2 — Vector Stores
        0x3A => execute_swc2(rsp, word),
        _ => {}
    }

    let _ = branched;
    rsp.pc = exec_next;
    rsp.next_pc = after_next;
    rsp.gpr[0] = 0;

    // Single-step hardware flag halts after executing one instruction.
    if (rsp.status & sp_status::SINGLE_STEP) != 0 {
        rsp.status |= sp_status::HALT;
    }
}

/// Reads RSP COP0 register (`0..7` = SP regs, `8..15` = DP regs).
fn read_cop0(rsp: &mut Rsp, rdp: &Rdp, reg: usize) -> u32 {
    match reg & 0xF {
        0 => rsp.mem_addr,
        1 => rsp.dram_addr,
        2 => rsp.rd_len,
        3 => rsp.wr_len,
        4 => rsp.read_status(),
        5 => rsp.dma_full_reg(),
        6 => rsp.dma_busy_reg(),
        7 => rsp.read_semaphore(),
        8 => rdp.dp_start,
        9 => rdp.dp_end,
        10 => rdp.dp_current,
        11 => rdp.dp_status,
        12 => rdp.dp_clock,
        13 => rdp.dp_busy,
        14 => rdp.dp_pipe_busy,
        15 => rdp.dp_tmem_busy,
        _ => 0,
    }
}

/// Writes RSP COP0 register (`0..7` = SP regs, `8..15` = DP regs).
fn write_cop0<M: RcpMemory>(
    rsp: &mut Rsp,
    rdp: &mut Rdp,
    mem: &mut M,
    reg: usize,
    val: u32,
    hle_frame: Option<&mut RdpFrame>,
) {
    match reg & 0xF {
        0 => rsp.write_mem_addr(val),
        1 => rsp.write_dram_addr(val),
        2 => rsp.write_rd_len(val, mem),
        3 => rsp.write_wr_len(val, mem),
        4 => rsp.write_status(val),
        5 | 6 => {} // read-only
        7 => rsp.write_semaphore(val),
        8 => rdp.write_dp_start(val),
        9 => rdp.write_dp_end_with_frame(val, mem, &rsp.dmem, hle_frame),
        10 => {} // DP_CURRENT is read-only
        11 => rdp.write_dp_status_with_frame(val, mem, &rsp.dmem, hle_frame),
        12..=15 => {} // read-only counters
        _ => {}
    }
}

/// Executes all 12 RSP `LWC2` vector load opcodes (`LBV..LTV`).
fn execute_lwc2(rsp: &mut Rsp, word: u32) {
    let base = ((word >> 21) & 0x1F) as usize;
    let vt = ((word >> 16) & 0x1F) as usize;
    let subop = (word >> 11) & 0x1F;
    let el = ((word >> 7) & 0xF) as usize;
    let off = sext7(word & 0x7F);

    let shift = match subop {
        0x00 => 0, // LBV
        0x01 => 1, // LSV
        0x02 => 2, // LLV
        0x03 => 3, // LDV
        0x04 => 4, // LQV
        0x05 => 4, // LRV
        0x06 => 3, // LPV
        0x07 => 3, // LUV
        0x08 => 4, // LHV
        0x09 => 4, // LFV
        0x0A => 4, // LWV (no-op)
        0x0B => 4, // LTV
        _ => return,
    };

    let addr = rsp.gpr[base].wrapping_add((off << shift) as u32) as usize & 0xFFF;

    match subop {
        // LBV (1 byte)
        0x00 => {
            rsp.vu.write_byte(vt, el, rsp.dmem[addr]);
        }
        // LSV (2 bytes)
        0x01 => {
            let max_bytes = (16 - el).min(2);
            for i in 0..max_bytes {
                rsp.vu
                    .write_byte(vt, el + i, rsp.dmem[(addr + i) & 0xFFF]);
            }
        }
        // LLV (4 bytes)
        0x02 => {
            let max_bytes = (16 - el).min(4);
            for i in 0..max_bytes {
                rsp.vu
                    .write_byte(vt, el + i, rsp.dmem[(addr + i) & 0xFFF]);
            }
        }
        // LDV (8 bytes)
        0x03 => {
            let max_bytes = (16 - el).min(8);
            for i in 0..max_bytes {
                rsp.vu
                    .write_byte(vt, el + i, rsp.dmem[(addr + i) & 0xFFF]);
            }
        }
        // LQV (quad: up to next 16-byte DMEM boundary)
        0x04 => {
            let end = (addr & !0xF) + 16;
            let count = (end - addr).min(16 - el);
            for i in 0..count {
                rsp.vu
                    .write_byte(vt, el + i, rsp.dmem[(addr + i) & 0xFFF]);
            }
        }
        // LRV (rest: from previous 16-byte boundary up to `addr`)
        0x05 => {
            let rem = addr & 0xF;
            let start_el = (16 - rem) + el;
            let base16 = addr & !0xF;
            for i in 0..rem {
                let dst = start_el + i;
                if dst < 16 {
                    rsp.vu.write_byte(vt, dst, rsp.dmem[(base16 + i) & 0xFFF]);
                }
            }
        }
        // LPV (packed: 8 unsigned bytes -> upper 8 bits of 8 lanes)
        0x06 => {
            let base8 = addr & !7;
            let sub = addr & 7;
            for i in 0..8 {
                let b_idx = (sub + ((i + 16 - el) & 0xF)) & 0xF;
                let byte = rsp.dmem[(base8 + b_idx) & 0xFFF] as u16;
                rsp.vu.v[vt][i] = byte << 8;
            }
        }
        // LUV (unsigned packed: 8 bytes -> bits 14..7 of 8 lanes)
        0x07 => {
            let base8 = addr & !7;
            let sub = addr & 7;
            for i in 0..8 {
                let b_idx = (sub + ((i + 16 - el) & 0xF)) & 0xF;
                let byte = rsp.dmem[(base8 + b_idx) & 0xFFF] as u16;
                rsp.vu.v[vt][i] = byte << 7;
            }
        }
        // LHV (half: every 2nd byte in 16-byte block -> bits 14..7 of 8 lanes)
        0x08 => {
            let base16 = addr & !0xF;
            let sub = addr & 0xF;
            for i in 0..8 {
                let b_idx = (sub + ((2 * i + 16 - el) & 0xF)) & 0xF;
                let byte = rsp.dmem[(base16 + b_idx) & 0xFFF] as u16;
                rsp.vu.v[vt][i] = byte << 7;
            }
        }
        // LFV (fourth: every 4th byte in 16-byte block -> 4 lanes starting at `el >> 1`)
        0x09 => {
            let base16 = addr & !0xF;
            let sub = addr & 0xF;
            let mut tmp = [0u8; 16];
            for i in 0..4 {
                let b_idx = (sub + ((4 * i + 16 - el) & 0xF)) & 0xF;
                let val = (rsp.dmem[(base16 + b_idx) & 0xFFF] as u16) << 7;
                let lane = (i * 2) & 0xF;
                tmp[lane] = (val >> 8) as u8;
                tmp[lane + 1] = val as u8;
            }
            let max_end = (el + 8).min(16);
            for b in el..max_end {
                rsp.vu.write_byte(vt, b, tmp[b - el]);
            }
        }
        // LWV — hardware no-op on load
        0x0A => {}
        // LTV (transpose load across 8 vector registers `(vt & !7) + 0..7`)
        0x0B => {
            let base_reg = vt & !7;
            let base8 = addr & !7;
            let sub = addr & 7;
            let e_lane = (el >> 1) & 7;
            for col in 0..8 {
                let reg = base_reg + col;
                let lane = (col + e_lane) & 7;
                let b0 = (sub + (2 * col)) & 0xF;
                let b1 = (sub + (2 * col) + 1) & 0xF;
                let hi = rsp.dmem[(base8 + b0) & 0xFFF] as u16;
                let lo = rsp.dmem[(base8 + b1) & 0xFFF] as u16;
                rsp.vu.v[reg][lane] = (hi << 8) | lo;
            }
        }
        _ => {}
    }
}

/// Executes all 12 RSP `SWC2` vector store opcodes (`SBV..STV`).
fn execute_swc2(rsp: &mut Rsp, word: u32) {
    let base = ((word >> 21) & 0x1F) as usize;
    let vt = ((word >> 16) & 0x1F) as usize;
    let subop = (word >> 11) & 0x1F;
    let el = ((word >> 7) & 0xF) as usize;
    let off = sext7(word & 0x7F);

    let shift = match subop {
        0x00 => 0, // SBV
        0x01 => 1, // SSV
        0x02 => 2, // SLV
        0x03 => 3, // SDV
        0x04 => 4, // SQV
        0x05 => 4, // SRV
        0x06 => 3, // SPV
        0x07 => 3, // SUV
        0x08 => 4, // SHV
        0x09 => 4, // SFV
        0x0A => 4, // SWV
        0x0B => 4, // STV
        _ => return,
    };

    let addr = rsp.gpr[base].wrapping_add((off << shift) as u32) as usize & 0xFFF;

    match subop {
        // SBV (1 byte)
        0x00 => {
            rsp.dmem[addr] = rsp.vu.read_byte(vt, el);
        }
        // SSV (2 bytes)
        0x01 => {
            for i in 0..2 {
                rsp.dmem[(addr + i) & 0xFFF] = rsp.vu.read_byte(vt, el + i);
            }
        }
        // SLV (4 bytes)
        0x02 => {
            for i in 0..4 {
                rsp.dmem[(addr + i) & 0xFFF] = rsp.vu.read_byte(vt, el + i);
            }
        }
        // SDV (8 bytes)
        0x03 => {
            for i in 0..8 {
                rsp.dmem[(addr + i) & 0xFFF] = rsp.vu.read_byte(vt, el + i);
            }
        }
        // SQV (quad: up to next 16-byte DMEM boundary)
        0x04 => {
            let end = (addr & !0xF) + 16;
            let count = end - addr;
            for i in 0..count {
                rsp.dmem[(addr + i) & 0xFFF] = rsp.vu.read_byte(vt, el + i);
            }
        }
        // SRV (rest: from previous 16-byte boundary up to `addr`)
        0x05 => {
            let rem = addr & 0xF;
            let start_el = (16 - rem) + el;
            let base16 = addr & !0xF;
            for i in 0..rem {
                rsp.dmem[(base16 + i) & 0xFFF] = rsp.vu.read_byte(vt, start_el + i);
            }
        }
        // SPV (packed: 8 bytes from upper 8 bits of lanes)
        0x06 => {
            for i in 0..8 {
                let e = (el + i) & 0xF;
                let byte = if e < 8 {
                    (rsp.vu.v[vt][e] >> 8) as u8
                } else {
                    (rsp.vu.v[vt][e & 7] >> 7) as u8
                };
                rsp.dmem[(addr + i) & 0xFFF] = byte;
            }
        }
        // SUV (unsigned packed: 8 bytes from bits 14..7 of lanes)
        0x07 => {
            for i in 0..8 {
                let e = (el + i) & 0xF;
                let byte = if e < 8 {
                    (rsp.vu.v[vt][e] >> 7) as u8
                } else {
                    (rsp.vu.v[vt][e & 7] >> 8) as u8
                };
                rsp.dmem[(addr + i) & 0xFFF] = byte;
            }
        }
        // SHV (half: 8 bytes every 2nd byte within 16-byte DMEM block)
        0x08 => {
            let base16 = addr & !0xF;
            let sub = addr & 0xF;
            for i in 0..8 {
                let e = (el + 2 * i) & 0xF;
                let hi = rsp.vu.read_byte(vt, e) as u16;
                let lo = rsp.vu.read_byte(vt, e + 1) as u16;
                let byte = (((hi << 8) | lo) >> 7) as u8;
                rsp.dmem[(base16 + ((sub + 2 * i) & 0xF)) & 0xFFF] = byte;
            }
        }
        // SFV (fourth: 4 bytes every 4th byte within 16-byte DMEM block)
        0x09 => {
            let base16 = addr & !0xF;
            let sub = addr & 0xF;
            let lanes: [usize; 4] = match el {
                0 | 15 => [0, 1, 2, 3],
                1 => [6, 7, 4, 5],
                4 => [1, 2, 3, 0],
                5 => [7, 4, 5, 6],
                8 => [4, 5, 6, 7],
                11 => [3, 0, 1, 2],
                12 => [5, 6, 7, 4],
                _ => [0, 1, 2, 3],
            };
            for (i, &lane) in lanes.iter().enumerate() {
                let byte = (rsp.vu.v[vt][lane] >> 7) as u8;
                rsp.dmem[(base16 + ((sub + 4 * i) & 0xF)) & 0xFFF] = byte;
            }
        }
        // SWV (wrapped: all 16 bytes wrapping within the 16-byte DMEM block)
        0x0A => {
            let base16 = addr & !0xF;
            let sub = addr & 0xF;
            for i in 0..16 {
                rsp.dmem[(base16 + ((sub + i) & 0xF)) & 0xFFF] = rsp.vu.read_byte(vt, el + i);
            }
        }
        // STV (transpose store across 8 vector registers `(vt & !7) + 0..7`)
        0x0B => {
            let base_reg = vt & !7;
            let base8 = addr & !7;
            let sub = addr & 7;
            let e_lane = (el >> 1) & 7;
            for col in 0..8 {
                let reg = base_reg + col;
                let lane = (col + e_lane) & 7;
                let val = rsp.vu.v[reg][lane];
                let b0 = (sub + (2 * col)) & 0xF;
                let b1 = (sub + (2 * col) + 1) & 0xF;
                rsp.dmem[(base8 + b0) & 0xFFF] = (val >> 8) as u8;
                rsp.dmem[(base8 + b1) & 0xFFF] = val as u8;
            }
        }
        _ => {}
    }
}
