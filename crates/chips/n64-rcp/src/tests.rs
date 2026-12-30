// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for `wasmulator-n64-rcp`:
//! RSP scalar + DMA + COP0/COP2 + LWC2/SWC2 + 128-bit VU + SIMD parity + HLE (Fast3D/F3DEX/F3DEX2/S2DEX/ASP)
//! + LLE RDP (TMEM/combiner/Z-buf/blender/FillRect/TexRect/Triangles) + WGP1 Dual-Mode + Disasm + SaveState.

use alloc::vec;
use alloc::vec::Vec;

use wasmulator_core_api::{GpuCommandBuffer, GpuCommandOpcode, ShaderPipelineId};

use crate::*;

// ---- RSP Instruction Encoders for Clean-Room Tests ----

const fn enc_r(rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
    ((rs & 31) << 21) | ((rt & 31) << 16) | ((rd & 31) << 11) | ((sa & 31) << 6) | (funct & 63)
}

const fn enc_i(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    ((op & 63) << 26) | ((rs & 31) << 21) | ((rt & 31) << 16) | (imm as u32)
}

const fn enc_j(op: u32, target_word: u32) -> u32 {
    ((op & 63) << 26) | (target_word & 0x03FF_FFFF)
}

const fn enc_vu(e: u32, vt: u32, vs: u32, vd: u32, func: u32) -> u32 {
    (0x12 << 26)
        | (1 << 25)
        | ((e & 15) << 21)
        | ((vt & 31) << 16)
        | ((vs & 31) << 11)
        | ((vd & 31) << 6)
        | (func & 63)
}

const fn enc_lwc2(base: u32, vt: u32, subop: u32, el: u32, off7: i8) -> u32 {
    (0x32 << 26)
        | ((base & 31) << 21)
        | ((vt & 31) << 16)
        | ((subop & 31) << 11)
        | ((el & 15) << 7)
        | ((off7 as u8 as u32) & 0x7F)
}

const fn enc_swc2(base: u32, vt: u32, subop: u32, el: u32, off7: i8) -> u32 {
    (0x3A << 26)
        | ((base & 31) << 21)
        | ((vt & 31) << 16)
        | ((subop & 31) << 11)
        | ((el & 15) << 7)
        | ((off7 as u8 as u32) & 0x7F)
}

fn load_imem(rsp: &mut Rsp, words: &[u32]) {
    for (i, &w) in words.iter().enumerate() {
        rsp.write_imem_u32(i * 4, w);
    }
    rsp.set_pc(0);
    rsp.write_status(sp_status_write::CLR_HALT | sp_status_write::CLR_BROKE);
}

// ============================================================================
// 1. RSP MMIO, DMA, Scalar MIPS, Delay Slots, COP0 SP/DP Bridge
// ============================================================================

#[test]
fn rsp_dma_rdram_dmem_imem_and_semaphore() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(65536);

    // Seed two 16-byte rows separated by 16-byte skip in RDRAM at 0x1000.
    for i in 0..16u8 {
        mem.write_u8(0x1000 + i as u32, 0xA0 + i);
        mem.write_u8(0x1020 + i as u32, 0xC0 + i);
    }

    // DMA Read: 2 rows (count-1=1) of 16 bytes (len-1=15), skip=16 -> DMEM 0x0100
    rcp.mmio_write_u32(sp_mmio::SP_MEM_ADDR, 0x0100, &mut mem);
    rcp.mmio_write_u32(sp_mmio::SP_DRAM_ADDR, 0x1000, &mut mem);
    let rd_len = (16 << 20) | (1 << 12) | 15;
    rcp.mmio_write_u32(sp_mmio::SP_RD_LEN, rd_len, &mut mem);

    for i in 0..16usize {
        assert_eq!(rcp.rsp.dmem[0x0100 + i], 0xA0 + i as u8);
        assert_eq!(rcp.rsp.dmem[0x0110 + i], 0xC0 + i as u8);
    }
    assert_eq!(rcp.mmio_read_u32(sp_mmio::SP_DMA_BUSY), 0);
    assert_eq!(rcp.mmio_read_u32(sp_mmio::SP_DMA_FULL), 0);

    // DMA Write: DMEM 0x0100 (32 bytes) -> RDRAM 0x2000
    rcp.mmio_write_u32(sp_mmio::SP_MEM_ADDR, 0x0100, &mut mem);
    rcp.mmio_write_u32(sp_mmio::SP_DRAM_ADDR, 0x2000, &mut mem);
    rcp.mmio_write_u32(sp_mmio::SP_WR_LEN, 31, &mut mem);
    for i in 0..16u8 {
        assert_eq!(mem.read_u8(0x2000 + i as u32), 0xA0 + i);
        assert_eq!(mem.read_u8(0x2010 + i as u32), 0xC0 + i);
    }

    // DMA Read into IMEM (bit 12 set)
    mem.write_u32_be(0x3000, 0xDEAD_BEEF);
    mem.write_u32_be(0x3004, 0xCAFE_BABE);
    rcp.mmio_write_u32(sp_mmio::SP_MEM_ADDR, 0x1000, &mut mem);
    rcp.mmio_write_u32(sp_mmio::SP_DRAM_ADDR, 0x3000, &mut mem);
    rcp.mmio_write_u32(sp_mmio::SP_RD_LEN, 7, &mut mem);
    assert_eq!(rcp.rsp.read_imem_u32(0), 0xDEAD_BEEF);
    assert_eq!(rcp.rsp.read_imem_u32(4), 0xCAFE_BABE);

    // SP_SEMAPHORE atomic test-and-set / clear
    assert_eq!(rcp.mmio_read_u32(sp_mmio::SP_SEMAPHORE), 0);
    assert_eq!(rcp.mmio_read_u32(sp_mmio::SP_SEMAPHORE), 1);
    rcp.mmio_write_u32(sp_mmio::SP_SEMAPHORE, 0, &mut mem);
    assert_eq!(rcp.mmio_read_u32(sp_mmio::SP_SEMAPHORE), 0);
}

#[test]
fn rsp_scalar_alu_branches_delay_slot_and_dmem() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(4096);

    // Compute sum(1..=5) = 15 in $t0 using branch + delay slot, store to DMEM[0x40], BREAK.
    let prog = [
        enc_i(0x09, 0, 8, 0),            // 0x00: addiu $t0, $zero, 0 (sum)
        enc_i(0x09, 0, 9, 5),            // 0x04: addiu $t1, $zero, 5 (counter)
        // loop (0x08):
        enc_r(8, 9, 8, 0, 0x21),         // 0x08: addu  $t0, $t0, $t1
        enc_i(0x05, 9, 0, (-2i16) as u16), // 0x0C: bne $t1, $zero, 0x08 (branch target = 0x10 - 8 = 0x08)
        enc_i(0x09, 9, 9, (-1i16) as u16), // 0x10: [delay slot] addiu $t1, $t1, -1
        // Note: when $t1 enters as 1 -> addu(+1) -> bne(1!=0 taken) -> delay slot $t1=0 -> next iter addu(+0) -> bne(0==0 not taken) -> delay slot $t1=-1
        enc_i(0x2B, 0, 8, 0x0040),       // 0x14: sw $t0, 0x40($zero)
        enc_i(0x23, 0, 10, 0x0040),      // 0x18: lw $t2, 0x40($zero)
        enc_r(0, 0, 0, 0, 0x0D),         // 0x1C: break
    ];
    load_imem(&mut rcp.rsp, &prog);
    rcp.rsp.write_status(sp_status_write::SET_INTR_ON_BREAK);

    let cycles = rcp.step_rsp(&mut mem, 200);
    assert!(cycles < 200);
    assert!(rcp.rsp.is_halted());
    assert_ne!(rcp.rsp.status & sp_status::BROKE, 0);
    assert_eq!(rcp.rsp.gpr[8], 15);
    assert_eq!(rcp.rsp.gpr[10], 15);
    assert_eq!(rcp.rsp.read_dmem_u32(0x40), 15);
    assert_eq!(rcp.take_interrupts(), (true, false));
}

#[test]
fn rsp_cop0_bridge_drives_rdp_xbus_dmem_fillrect() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);

    // Place a 4-command RDP list inside RSP DMEM at 0x0200:
    // SetColorImage (RGBA16, w=32, addr=0x4000)
    // SetOtherModes (CycleType::Fill = 3 << 52)
    // SetFillColor  (0xF801_F801 = solid red RGBA5551)
    // FillRectangle (2, 2)..(5, 5)
    // SyncFull
    let cmds: [u64; 5] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2u64 << 51) | (31u64 << 32) | 0x4000,
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (3u64 << 52),
        ((rdp_cmd::SET_FILL_COLOR as u64) << 56) | 0xF801_F801,
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56)
            | ((5u64 << 2) << 44)
            | ((5u64 << 2) << 32)
            | ((2u64 << 2) << 12)
            | (2u64 << 2),
        (rdp_cmd::SYNC_FULL as u64) << 56,
    ];
    for (i, &c) in cmds.iter().enumerate() {
        rcp.rsp.write_dmem_u32(0x0200 + i * 8, (c >> 32) as u32);
        rcp.rsp.write_dmem_u32(0x0204 + i * 8, c as u32);
    }

    // RSP program uses MTC0 to set XBUS_DMEM_DMA, DP_START=0x200, DP_END=0x228, then BREAK.
    let prog = [
        enc_i(0x0D, 0, 1, dp_status_write::SET_XBUS_DMEM_DMA as u16), // ori $at, 2
        (0x10 << 26) | (0x04 << 21) | (1 << 16) | (11 << 11),         // mtc0 $at, DP_STATUS
        enc_i(0x0D, 0, 2, 0x0200),                                    // ori $v0, 0x0200
        (0x10 << 26) | (0x04 << 21) | (2 << 16) | (8 << 11),          // mtc0 $v0, DP_START
        enc_i(0x0D, 0, 3, 0x0228),                                    // ori $v1, 0x0228
        (0x10 << 26) | (0x04 << 21) | (3 << 16) | (9 << 11),          // mtc0 $v1, DP_END
        (0x10 << 26) | (4 << 16) | (10 << 11),                        // mfc0 $a0, DP_CURRENT
        enc_r(0, 0, 0, 0, 0x0D),                                      // break
    ];
    load_imem(&mut rcp.rsp, &prog);
    rcp.step_rsp(&mut mem, 64);

    assert_eq!(rcp.rsp.gpr[4], 0x0228);
    assert_eq!(rcp.take_interrupts(), (false, true));
    // Verify red pixel (0xF801) inside [2..=5, 2..=5] and black (0x0000) outside.
    assert_eq!(mem.read_u16_be(0x4000 + (3 * 32 + 3) * 2), 0xF801);
    assert_eq!(mem.read_u16_be(0x4000 + (5 * 32 + 5) * 2), 0xF801);
    assert_eq!(mem.read_u16_be(0x4000 + (32 + 1) * 2), 0x0000);
    assert_eq!(mem.read_u16_be(0x4000 + (6 * 32 + 6) * 2), 0x0000);
}

// ============================================================================
// 2. RSP LWC2/SWC2 (LQV/SQV/LTV/STV/LBV/LSV/LLV/LDV/LRV/LPV/LUV/LHV)
// ============================================================================

#[test]
fn rsp_lwc2_swc2_lqv_sqv_and_ltv_stv_transpose() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(4096);

    // Write an 8×8 matrix of 16-bit elements `M[r][c] = (r << 8) | c` at DMEM 0x0100.
    for r in 0..8usize {
        for c in 0..8usize {
            let val = ((r as u16) << 8) | (c as u16);
            rcp.rsp.write_dmem_u16(0x0100 + r * 16 + c * 2, val);
        }
    }

    // Program:
    // 1. LQV $v16[0], 0($t0) and SQV $v16[0], 0($t1) ($t0=0x100, $t1=0x200)
    // 2. 8× LTV $v0[2*r], r($t0) to transpose-load into $v0..$v7
    // 3. 8× STV $v0[2*r], r($t2) ($t2=0x300) to store back out
    let mut prog = vec![
        enc_i(0x0D, 0, 8, 0x0100),  // $t0 = 0x100
        enc_i(0x0D, 0, 9, 0x0200),  // $t1 = 0x200
        enc_i(0x0D, 0, 10, 0x0300), // $t2 = 0x300
        enc_lwc2(8, 16, 0x04, 0, 0), // LQV $v16[0], 0($t0)
        enc_swc2(9, 16, 0x04, 0, 0), // SQV $v16[0], 0($t1)
    ];
    for r in 0..8u32 {
        prog.push(enc_lwc2(8, 0, 0x0B, r * 2, r as i8));
    }
    for r in 0..8u32 {
        prog.push(enc_swc2(10, 0, 0x0B, r * 2, r as i8));
    }
    prog.push(enc_r(0, 0, 0, 0, 0x0D)); // break

    load_imem(&mut rcp.rsp, &prog);
    rcp.step_rsp(&mut mem, 128);

    // Verify LQV + SQV copied row 0 exactly.
    for c in 0..8usize {
        assert_eq!(rcp.rsp.vu.v[16][c], c as u16);
        assert_eq!(rcp.rsp.read_dmem_u16(0x0200 + c * 2), c as u16);
    }

    // Verify LTV diagonal skew loaded column `c` into `$v[c][(c + r) & 7]`.
    for r in 0..8usize {
        for c in 0..8usize {
            assert_eq!(rcp.rsp.vu.v[c][(c + r) & 7], ((r as u16) << 8) | (c as u16));
        }
    }

    // Verify STV restored the entire 8×8 matrix bit-for-bit at 0x0300.
    for r in 0..8usize {
        for c in 0..8usize {
            assert_eq!(
                rcp.rsp.read_dmem_u16(0x0300 + r * 16 + c * 2),
                ((r as u16) << 8) | (c as u16)
            );
        }
    }
}

// ============================================================================
// 3. RSP 128-bit VU Arithmetic, Clamp, Clip, VRCP/VRSQ & SIMD/Scalar Parity
// ============================================================================

#[test]
fn rsp_vu_arithmetic_clamps_carry_and_vsar() {
    let mut vu = VuState::new();

    // VMULF signed saturation: -32768 * -32768 -> +32767 (0x7FFF); 0x4000 * 0x4000 -> 0x2000 (0.5*0.5=0.25)
    vu.v[1] = [0x8000, 0x4000, 0x7FFF, 0xC000, 0x0000, 0x2000, 0xE000, 0x1000];
    vu.v[2] = [0x8000, 0x4000, 0x7FFF, 0x4000, 0x1234, 0x4000, 0x4000, 0x4000];
    vu.execute_cop2(enc_vu(0, 2, 1, 3, 0x00)); // VMULF v3, v1, v2
    assert_eq!(vu.v[3][0], 0x7FFF);
    assert_eq!(vu.v[3][1], 0x2000);
    assert_eq!(vu.v[3][2], 0x7FFE);
    assert_eq!(vu.v[3][3], 0xE000); // -0.5 * 0.5 = -0.25
    assert_eq!(vu.v[3][4], 0x0000);

    // VMULU unsigned clamp: negative -> 0x0000, -32768 * -32768 -> 0xFFFF
    vu.execute_cop2(enc_vu(0, 2, 1, 4, 0x01)); // VMULU v4, v1, v2
    assert_eq!(vu.v[4][0], 0xFFFF);
    assert_eq!(vu.v[4][1], 0x2000);
    assert_eq!(vu.v[4][3], 0x0000);

    // VSAR reads acc_hi (e=8), acc_md (e=9), acc_lo (e=10)
    vu.execute_cop2(enc_vu(8, 0, 0, 5, 0x1D));
    vu.execute_cop2(enc_vu(9, 0, 0, 6, 0x1D));
    vu.execute_cop2(enc_vu(10, 0, 0, 7, 0x1D));
    assert_eq!(vu.v[5], vu.acc_hi);
    assert_eq!(vu.v[6], vu.acc_md);
    assert_eq!(vu.v[7], vu.acc_lo);

    // Multi-precision 32-bit add using VADDC + VADD: 0x0001_FFFF + 0x0002_0002 = 0x0004_0001
    vu.v[10] = [0xFFFF; 8];
    vu.v[11] = [0x0002; 8];
    vu.v[12] = [0x0001; 8];
    vu.v[13] = [0x0002; 8];
    vu.execute_cop2(enc_vu(0, 11, 10, 14, 0x14)); // VADDC lo
    assert_eq!(vu.v[14], [0x0001; 8]);
    assert_eq!(vu.vco, 0x00FF);
    vu.execute_cop2(enc_vu(0, 13, 12, 15, 0x10)); // VADD hi + carry
    assert_eq!(vu.v[15], [0x0004; 8]);
    assert_eq!(vu.vco, 0);

    // VABS hardware quirk: vs = -1, vt = -32768 -> vd = 0x7FFF, acc_lo = 0x8000
    vu.v[1] = [0xFFFF, 0x0000, 0x0001, 0xFFFF, 0, 0, 0, 0];
    vu.v[2] = [0x8000, 0x1234, 0xFFFE, 0xFFFC, 0, 0, 0, 0];
    vu.execute_cop2(enc_vu(0, 2, 1, 3, 0x13)); // VABS
    assert_eq!(vu.v[3][0], 0x7FFF);
    assert_eq!(vu.acc_lo[0], 0x8000);
    assert_eq!(vu.v[3][1], 0x0000);
    assert_eq!(vu.v[3][2], 0xFFFE);
    assert_eq!(vu.v[3][3], 0x0004);
}

#[test]
fn rsp_vu_vch_vcl_clip_and_vrcp_vrsq_precision() {
    let mut vu = VuState::new();

    // 32-bit frustum clip test with VCH + VCL against ±(50 << 16 | 0):
    // Lane 0: +100.0 -> clamped to +50.0 (GE=1, LE=0)
    // Lane 1: -100.0 -> clamped to -50.0 (LE=1, GE=0)
    // Lane 2:  +20.0 -> untouched (LE=0, GE=0)
    // Lane 3:  -20.0 -> untouched (LE=0, GE=0)
    vu.v[1] = [100, (-100i16) as u16, 20, (-20i16) as u16, 0, 0, 0, 0]; // hi
    vu.v[2] = [0, 0, 0, 0, 0, 0, 0, 0]; // lo
    vu.v[3] = [50; 8]; // bound hi
    vu.v[4] = [0; 8]; // bound lo
    vu.execute_cop2(enc_vu(0, 3, 1, 5, 0x25)); // VCH
    vu.execute_cop2(enc_vu(0, 4, 2, 6, 0x24)); // VCL
    assert_eq!(vu.v[5][0], 50);
    assert_eq!(vu.v[5][1], (-50i16) as u16);
    assert_eq!(vu.v[5][2], 20);
    assert_eq!(vu.v[5][3], (-20i16) as u16);
    assert_ne!(vu.vcc & (1 << 8), 0); // lane 0 GE
    assert_ne!(vu.vcc & (1 << 1), 0); // lane 1 LE
    assert_eq!(vu.vcc & ((1 << 2) | (1 << 10)), 0); // lane 2 inside

    // Double-precision VRCPH + VRCPL + VRCPH on 1.0 in s15.16 (`0x0001_0000`) -> `0x0000_7FFF`
    vu.v[10] = [0x0001, 0x0000, 0x0004, 0x0000, 0, 0, 0, 0];
    vu.execute_cop2(enc_vu(0, 10, 0, 11, 0x32)); // VRCPH v11[0], v10[0] (div_in = 1)
    vu.execute_cop2(enc_vu(1, 10, 1, 11, 0x31)); // VRCPL v11[1], v10[1] (input = 0x0001_0000)
    vu.execute_cop2(enc_vu(0, 10, 0, 11, 0x32)); // VRCPH v11[0], v10[0] (reads div_out)
    let rcp_1 = ((vu.v[11][0] as u32) << 16) | (vu.v[11][1] as u32);
    assert_eq!(rcp_1, 0x0000_7FFF);
    assert_eq!(VuState::compute_rcp(0), 0x7FFF_FFFF);
    assert_eq!(VuState::compute_rcp(-32768), 0xFFFF_0000);

    // Double-precision VRSQH + VRSQL on 4.0 (`0x0004_0000`) -> `2^31 / sqrt(2^18) = 0x003F_FFE0`
    vu.execute_cop2(enc_vu(2, 10, 2, 12, 0x36)); // VRSQH
    vu.execute_cop2(enc_vu(3, 10, 3, 12, 0x35)); // VRSQL
    vu.execute_cop2(enc_vu(2, 10, 2, 12, 0x36)); // VRSQH (read div_out)
    let rsq_4 = ((vu.v[12][2] as u32) << 16) | (vu.v[12][3] as u32);
    assert_eq!(rsq_4, 0x003F_FFE0);
    // `2^31 / sqrt(0x0002_0000) = ((0x1_6A09) << 14) >> 8 = 0x005A_8240`
    assert_eq!(VuState::compute_rsq(0x0002_0000), 0x005A_8240);
}

#[test]
fn rsp_vu_simd_scalar_bit_exact_parity() {
    let a = [0x8000, 0x7FFF, 0x0000, 0xFFFF, 0x1234, 0xBEEF, 0x4000, 0xC000];
    let b = [0x8000, 0x0001, 0xFFFF, 0x8000, 0x5678, 0xCAFE, 0x4000, 0x7FFF];

    assert_eq!(vu_simd::lanes_and(a, b), vu_simd::lanes_and_scalar(a, b));
    assert_eq!(vu_simd::lanes_nand(a, b), vu_simd::lanes_nand_scalar(a, b));
    assert_eq!(vu_simd::lanes_or(a, b), vu_simd::lanes_or_scalar(a, b));
    assert_eq!(vu_simd::lanes_nor(a, b), vu_simd::lanes_nor_scalar(a, b));
    assert_eq!(vu_simd::lanes_xor(a, b), vu_simd::lanes_xor_scalar(a, b));
    assert_eq!(vu_simd::lanes_nxor(a, b), vu_simd::lanes_nxor_scalar(a, b));
    assert_eq!(
        vu_simd::lanes_mul_s16_s16(a, b),
        vu_simd::lanes_mul_s16_s16_scalar(a, b)
    );
    assert_eq!(
        vu_simd::lanes_mul_u16_u16(a, b),
        vu_simd::lanes_mul_u16_u16_scalar(a, b)
    );
    assert_eq!(
        vu_simd::lanes_mul_s16_u16(a, b),
        vu_simd::lanes_mul_s16_u16_scalar(a, b)
    );
    assert_eq!(
        vu_simd::lanes_add_sat_s16(a, b),
        vu_simd::lanes_add_sat_s16_scalar(a, b)
    );
    assert_eq!(
        vu_simd::lanes_sub_sat_s16(a, b),
        vu_simd::lanes_sub_sat_s16_scalar(a, b)
    );
    assert_eq!(
        vu_simd::lanes_select_mask(0xA5, a, b),
        vu_simd::lanes_select_mask_scalar(0xA5, a, b)
    );
    assert_eq!(
        vu_simd::lanes_lt_s16(a, b),
        vu_simd::lanes_lt_s16_scalar(a, b)
    );
    assert_eq!(
        vu_simd::lanes_eq_16(a, b),
        vu_simd::lanes_eq_16_scalar(a, b)
    );
    assert_eq!(
        vu_simd::lanes_abs_sat_s16(a),
        vu_simd::lanes_abs_sat_s16_scalar(a)
    );

    // Verify all 16 broadcast specifiers.
    let v = [10, 20, 30, 40, 50, 60, 70, 80];
    assert_eq!(vu_simd::broadcast_element(v, 0), v);
    assert_eq!(vu_simd::broadcast_element(v, 2), [10, 10, 30, 30, 50, 50, 70, 70]);
    assert_eq!(vu_simd::broadcast_element(v, 3), [20, 20, 40, 40, 60, 60, 80, 80]);
    assert_eq!(vu_simd::broadcast_element(v, 4), [10, 10, 10, 10, 50, 50, 50, 50]);
    assert_eq!(vu_simd::broadcast_element(v, 7), [40, 40, 40, 40, 80, 80, 80, 80]);
    for k in 0..8u8 {
        assert_eq!(vu_simd::broadcast_element(v, 8 + k), [v[k as usize]; 8]);
    }
}

// ============================================================================
// 4. HLE RSP (Fast3D, F3DEX2, S2DEX, ASP Audio)
// ============================================================================

fn write_n64_identity_matrix(mem: &mut FlatRdram, addr: u32) {
    // 16.16 split format: 16×i16 int part then 16×u16 frac part
    for r in 0..4usize {
        for c in 0..4usize {
            let v: i16 = if r == c { 1 } else { 0 };
            mem.write_u16_be(addr + ((r * 4 + c) * 2) as u32, v as u16);
            mem.write_u16_be(addr + (32 + (r * 4 + c) * 2) as u32, 0);
        }
    }
}

fn write_n64_vtx(mem: &mut FlatRdram, addr: u32, x: i16, y: i16, z: i16, rgba: [u8; 4]) {
    mem.write_u16_be(addr, x as u16);
    mem.write_u16_be(addr + 2, y as u16);
    mem.write_u16_be(addr + 4, z as u16);
    mem.write_u16_be(addr + 6, 0);
    mem.write_u16_be(addr + 8, 0);
    mem.write_u16_be(addr + 10, 0);
    mem.write_u8(addr + 12, rgba[0]);
    mem.write_u8(addr + 13, rgba[1]);
    mem.write_u8(addr + 14, rgba[2]);
    mem.write_u8(addr + 15, rgba[3]);
}

#[test]
fn rsp_hle_fast3d_f3dex2_s2dex_and_detector() {
    let mut rcp = Rcp::new();
    rcp.set_rsp_mode(RspMode::Hle);
    let mut mem = FlatRdram::new(256 * 1024);

    // 1. Test F3DEX2 microcode detection & execution.
    mem.write_slice(0x0100, b"RSP Gfx ucode F3DEX2 fifo 2.08");
    write_n64_identity_matrix(&mut mem, 0x1000);
    // Scale-down vertices into NDC [-1, 1] via identity matrix -> use small coords (-1,0,1)
    write_n64_vtx(&mut mem, 0x2000, 0, 1, 0, [255, 0, 0, 255]);
    write_n64_vtx(&mut mem, 0x2010, -1, -1, 0, [0, 255, 0, 255]);
    write_n64_vtx(&mut mem, 0x2020, 1, -1, 0, [0, 0, 255, 255]);

    // F3DEX2 display list at 0x3000:
    // SetColorImage (RGBA16, w=64, addr=0x10000)
    // G_MTX (load proj identity)
    // G_VTX (n=3, v0=0 -> v0_end=3, addr=0x2000)
    // G_TRI1 (0, 1, 2 -> encoded ×2: 0, 2, 4)
    // G_RDPFULLSYNC
    // G_ENDDL (0xDF)
    let f3dex2_dl: [(u32, u32); 6] = [
        (0xFF10_003F, 0x0001_0000),
        (0xDA38_0006, 0x0000_1000), // G_MTX proj | load
        (0x0100_3006, 0x0000_2000), // G_VTX n=3, v0_end=3 (3<<1 = 6)
        (0x0500_0204, 0x0000_0000), // G_TRI1 (0, 1, 2)
        (0xE900_0000, 0x0000_0000), // G_RDPFULLSYNC
        (0xDF00_0000, 0x0000_0000), // G_ENDDL
    ];
    for (i, &(w0, w1)) in f3dex2_dl.iter().enumerate() {
        mem.write_u32_be(0x3000 + (i * 8) as u32, w0);
        mem.write_u32_be(0x3004 + (i * 8) as u32, w1);
    }

    let task = OsTask {
        task_type: task_type::GFX,
        ucode_data: 0x0100,
        ucode_data_size: 64,
        data_ptr: 0x3000,
        data_size: (f3dex2_dl.len() * 8) as u32,
        ..OsTask::default()
    };
    task.write_to_dmem(&mut rcp.rsp.dmem);
    assert_eq!(
        detect_microcode_family(&task, &mem),
        MicrocodeFamily::F3dex2
    );

    // Clearing HALT via SP_STATUS automatically dispatches HLE task.
    rcp.mmio_write_u32(
        sp_mmio::SP_STATUS,
        sp_status_write::CLR_HALT | sp_status_write::SET_INTR_ON_BREAK,
        &mut mem,
    );
    assert!(rcp.rsp.is_halted());
    assert_eq!(rcp.take_interrupts(), (true, true));
    assert_eq!(rcp.frame.vertices.len(), 3);
    assert_eq!(rcp.frame.indices.len(), 3);
    assert!(!rcp.rdp.recorded_cmds.is_empty());

    // 2. Test Fast3D display list (/10 triangle indexing).
    rcp.begin_frame();
    mem.write_slice(0x0200, b"RSP SW Version: 2.0D Fast3D");
    let fast3d_dl: [(u32, u32); 3] = [
        (0x0420_0030, 0x0000_2000), // G_VTX Fast3D: count=(2+1)=3, v0=0
        (0xBF00_0000, 0x0000_0A14), // G_TRI1: 0/10=0, 10/10=1, 20/10=2
        (0xB800_0000, 0x0000_0000), // G_ENDDL
    ];
    for (i, &(w0, w1)) in fast3d_dl.iter().enumerate() {
        mem.write_u32_be(0x4000 + (i * 8) as u32, w0);
        mem.write_u32_be(0x4004 + (i * 8) as u32, w1);
    }
    let task_f3d = OsTask {
        task_type: task_type::GFX,
        ucode_data: 0x0200,
        ucode_data_size: 64,
        data_ptr: 0x4000,
        ..OsTask::default()
    };
    task_f3d.write_to_dmem(&mut rcp.rsp.dmem);
    let res = rcp.run_hle_task(&mut mem, None);
    assert!(res.handled);
    assert_eq!(res.family, MicrocodeFamily::Fast3D);
    assert_eq!(res.triangles_emitted, 1);

    // 3. Test S2DEX sprite microcode.
    rcp.begin_frame();
    mem.write_slice(0x0300, b"RSP Gfx ucode S2DEX 1.07");
    // uObjSprite at 0x5100: objX=8.0 (32), scaleW=1024, imageW=16.0 (512), objY=8.0 (32), scaleH=1024, imageH=16.0 (512)
    mem.write_u16_be(0x5100, 32);
    mem.write_u16_be(0x5102, 1024);
    mem.write_u16_be(0x5104, 512);
    mem.write_u16_be(0x5108, 32);
    mem.write_u16_be(0x510A, 1024);
    mem.write_u16_be(0x510C, 512);
    let s2dex_dl: [(u32, u32); 2] = [
        (0x0300_0000, 0x0000_5100), // G_OBJ_RECTANGLE
        (0xDF00_0000, 0x0000_0000), // G_ENDDL
    ];
    for (i, &(w0, w1)) in s2dex_dl.iter().enumerate() {
        mem.write_u32_be(0x5000 + (i * 8) as u32, w0);
        mem.write_u32_be(0x5004 + (i * 8) as u32, w1);
    }
    let task_s2d = OsTask {
        task_type: task_type::GFX,
        ucode_data: 0x0300,
        ucode_data_size: 64,
        data_ptr: 0x5000,
        ..OsTask::default()
    };
    task_s2d.write_to_dmem(&mut rcp.rsp.dmem);
    let res_s2d = rcp.run_hle_task(&mut mem, None);
    assert!(res_s2d.handled);
    assert_eq!(res_s2d.family, MicrocodeFamily::S2dex);
    assert_eq!(res_s2d.triangles_emitted, 2);
}

#[test]
fn rsp_hle_asp_audio_abi_synthesizes_stereo_pcm() {
    let mut rcp = Rcp::new();
    rcp.set_rsp_mode(RspMode::Hle);
    let mut mem = FlatRdram::new(64 * 1024);

    // Input mono PCM ramp (8 samples = 16 bytes) at RDRAM 0x1000.
    for i in 0..8i16 {
        mem.write_u16_be(0x1000 + (i as u32) * 2, ((i + 1) * 1000) as u16);
    }

    // ASP ABI command list at 0x2000:
    // 0: A_CLEARBUFF  out_l=0x200, len=16
    // 1: A_CLEARBUFF  out_r=0x300, len=16
    // 2: A_SETBUFF    in=0x100, out=0x200, count=16
    // 3: A_SETBUFF    aux: dry_r=0x300, wet_l=0x400, wet_r=0x500
    // 4: A_LOADBUFF   src=0x1000 -> DMEM 0x100
    // 5: A_SETVOL     left vol=0x7FFF (1.0)
    // 6: A_SETVOL     right vol=0x4000 (0.5)
    // 7: A_ENVMIXER   mix into dry_l=0x200 & dry_r=0x300
    // 8: A_SETBUFF    out=0x600, count=32 (8 stereo frames = 32 bytes)
    // 9: A_INTERL     count=16 bytes/ch, L=0x200, R=0x300 -> out=0x600
    // 10: A_SAVEBUFF  DMEM 0x600 -> RDRAM 0x3000 (32 bytes)
    let asp_cmds: [(u32, u32); 11] = [
        (0x0200_0200, 16),
        (0x0200_0300, 16),
        (0x0800_0100, (0x0200 << 16) | 16),
        (0x0808_0300, (0x0400 << 16) | 0x0500),
        (0x0400_0000, 0x1000),
        (0x0902_7FFF, 0x7FFF_0000),
        (0x0900_4000, 0x4000_0000),
        (0x0300_0000, 0),
        (0x0800_0100, (0x0600 << 16) | 32),
        (0x0D00_0010, (0x0200 << 16) | 0x0300),
        (0x0600_0000, 0x3000),
    ];
    for (i, &(w0, w1)) in asp_cmds.iter().enumerate() {
        mem.write_u32_be(0x2000 + (i * 8) as u32, w0);
        mem.write_u32_be(0x2004 + (i * 8) as u32, w1);
    }

    let task = OsTask {
        task_type: task_type::AUDIO,
        data_ptr: 0x2000,
        data_size: (asp_cmds.len() * 8) as u32,
        ..OsTask::default()
    };
    task.write_to_dmem(&mut rcp.rsp.dmem);
    let res = rcp.run_hle_task(&mut mem, None);
    assert!(res.handled);
    assert_eq!(res.family, MicrocodeFamily::AspAudio);
    assert_eq!(res.audio_bytes_written, 32);

    // Verify stereo PCM interleaved in RDRAM 0x3000: L ~ full amplitude, R ~ half amplitude!
    for i in 0..8usize {
        let l = mem.read_u16_be(0x3000 + (i * 4) as u32) as i16;
        let r = mem.read_u16_be(0x3000 + (i * 4 + 2) as u32) as i16;
        let expected_l = (i as i16 + 1) * 1000;
        assert!((l - expected_l).abs() <= 2, "L[{i}]={l} expected ~{expected_l}");
        assert!((r - expected_l / 2).abs() <= 2, "R[{i}]={r} expected ~{}", expected_l / 2);
    }
}

// ============================================================================
// 5. LLE RDP TMEM, Combiner, Z-Buffer, FillRect, TexRect, Triangles
// ============================================================================

#[test]
fn rdp_tmem_all_formats_tlut_wrap_mirror_clamp_and_yuv() {
    let mut rdp = Rdp::new();
    let mut mem = FlatRdram::new(64 * 1024);

    // 1. CI8 + LoadTlut (RGBA16 palette) + LoadTile + mirror/clamp
    // Palette at 0x1000: idx 1 = pure green (0x07C1), idx 2 = pure blue (0x003F)
    mem.write_u16_be(0x1002, 0x07C1);
    mem.write_u16_be(0x1004, 0x003F);
    // 4×2 CI8 image at 0x2000: row0=[1,2,1,2], row1=[2,1,2,1]
    mem.write_slice(0x2000, &[1, 2, 1, 2, 2, 1, 2, 1]);

    let cmds = [
        // SetTextureImage RGBA16 w=16 addr=0x1000
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (15 << 32) | 0x1000,
        // SetTile tile=1 tmem=256 (0x800 bytes)
        ((rdp_cmd::SET_TILE as u64) << 56) | (256u64 << 32) | (1u64 << 24),
        // LoadTlut tile=1, sl=0, sh=3<<2
        ((rdp_cmd::LOAD_TLUT as u64) << 56) | (1u64 << 24) | ((3u64 << 2) << 12),
        // SetTextureImage CI8 w=4 addr=0x2000
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 53) | (1 << 51) | (3 << 32) | 0x2000,
        // SetTile tile=0 fmt=CI(2) size=8b(1) line=1 tmem=0 mirror_s mask_s=2 (4 texels) mask_t=1 (2 texels)
        ((rdp_cmd::SET_TILE as u64) << 56)
            | (2u64 << 53)
            | (1u64 << 51)
            | (1u64 << 41)
            | (1u64 << 14) // mask_t = 1
            | (1u64 << 8)  // mirror_s = 1
            | (2u64 << 4), // mask_s = 2
        // LoadTile tile=0 (0,0)..(3,1)
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((3u64 << 2) << 12) | (1u64 << 2),
        // Enable TLUT in OtherModes
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (1u64 << 47),
    ];
    rdp.execute_command_stream(&cmds, &mut mem, None);
    assert!(rdp.tmem_dirty);

    let tile0 = rdp.tiles[0];
    let p00 = rdp.tmem.sample_tile(&tile0, 0, 0, false, true, false, &rdp.convert);
    let p10 = rdp.tmem.sample_tile(&tile0, 1 << 5, 0, false, true, false, &rdp.convert);
    let p01 = rdp.tmem.sample_tile(&tile0, 0, 1 << 5, false, true, false, &rdp.convert);
    // Mirrored s=4 -> ~4 & 3 = 3 -> idx 2 (blue)
    let p40 = rdp.tmem.sample_tile(&tile0, 4 << 5, 0, false, true, false, &rdp.convert);
    assert_eq!(p00, [0, 255, 0, 255]); // green
    assert_eq!(p10, [0, 0, 255, 255]); // blue
    assert_eq!(p01, [0, 0, 255, 255]); // row 1 odd-row swap verified!
    assert_eq!(p40, [0, 0, 255, 255]); // mirror_s verified!

    // 2. RGBA32 split low/high TMEM halves
    mem.write_slice(0x3000, &[0x11, 0x22, 0x33, 0x44, 0xAA, 0xBB, 0xCC, 0xDD]);
    let cmds_32 = [
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (3 << 51) | (1 << 32) | 0x3000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (3 << 51) | (1 << 41),
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12),
    ];
    rdp.execute_command_stream(&cmds_32, &mut mem, None);
    let px0 = rdp.tmem.fetch_texel(&rdp.tiles[0], 0, 0, false, false, &rdp.convert);
    let px1 = rdp.tmem.fetch_texel(&rdp.tiles[0], 1, 0, false, false, &rdp.convert);
    assert_eq!(px0, [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(px1, [0xAA, 0xBB, 0xCC, 0xDD]);

    // 3. IA4 / IA8 / IA16 / I4 / I8 / YUV16 unpack checks
    assert_eq!(Tmem::unpack_ia4(0b1111), [255, 255, 255, 255]);
    assert_eq!(Tmem::unpack_ia8(0x8F), [0x88, 0x88, 0x88, 0xFF]);
    assert_eq!(Tmem::unpack_ia16(0x40C0), [0x40, 0x40, 0x40, 0xC0]);
    assert_eq!(Tmem::unpack_i4(0xA), [0xAA, 0xAA, 0xAA, 0xAA]);
    assert_eq!(Tmem::unpack_i8(0x55), [0x55, 0x55, 0x55, 0x55]);
    // Pure gray Y=128, U=0, V=0 -> [128, 128, 128, 255]
    assert_eq!(Tmem::unpack_yuv(128, 0, 0, &RdpConvert::default()), [128, 128, 128, 255]);
}

#[test]
fn rdp_sw_raster_2cycle_combiner_zbuf_texrect_and_triangles() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(128 * 1024);

    // Framebuffer RGBA32 32×32 at 0x04000, ZImage 16-bit at 0x08000 (clear Z to far 0xFFFC).
    for i in 0..(32 * 32) {
        mem.write_u16_be(0x08000 + (i * 2) as u32, 0xFFFC);
    }

    // 2-cycle combiner:
    // Cycle 0: (Tex0 - 0) * Prim + 0    (sub_a=1, sub_b=15, mul=3, add=7; alpha: 6=1)
    // Cycle 1: (Combined - 0) * Shade + Env  (sub_a=0, sub_b=15, mul=4, add=5; alpha: 6=1)
    let combine_hi: u32 = (1 << 20) | (3 << 15) | (7 << 12) | (7 << 9) | 4;
    let combine_lo: u32 = (15 << 28) | (15 << 24) | (7 << 21) | (7 << 18) | (7 << 15) | (7 << 12) | (6 << 9) | (5 << 6) | (7 << 3) | 6;

    // 1. Set up ColorImage RGBA32, ZImage, Scissor (0..32, 0..32), Combine, Prim=(200,100,50,255), Env=(10,20,30,255).
    // 2. Draw near Z-buffered ShadeZbufTriangle (Z=0x10000) in red, then far triangle (Z=0x28000) in blue overlapping it!
    let other_2cyc_z = (1u64 << 52) | (1u64 << 5) | (1u64 << 4); // TwoCycle | z_update | z_compare

    // Triangle helper: right-triangle from y=4..20, x=4..(4 + (y-4)) (lft=1)
    let make_shade_z_tri = |r: u64, g: u64, b: u64, z18: u64| -> [u64; 14] {
        let w0 = ((rdp_cmd::SHADE_ZBUF_TRIANGLE as u64) << 56)
            | (1u64 << 55) // lft = 1
            | ((20u64 << 2) << 32) // yl = 20
            | ((20u64 << 2) << 16) // ym = 20
            | (4u64 << 2);         // yh = 4
        let w1 = 20u64 << 48; // xl=20, dxldy=0
        let w2 = 4u64 << 48;  // xh=4, dxhdy=0
        let w3 = (4u64 << 48) | 0x0001_0000; // xm=4, dxmdy=+1.0
        let w4 = (r << 48) | (g << 32) | (b << 16) | 255;
        let z_raw = (z18 << 13) as u32;
        [
            w0, w1, w2, w3,
            w4, 0, 0, 0, 0, 0, 0, 0,
            (z_raw as u64) << 32, 0,
        ]
    };

    let setup: [u64; 7] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (3 << 51) | (31 << 32) | 0x04000,
        ((rdp_cmd::SET_Z_IMAGE as u64) << 56) | 0x08000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56) | ((32u64 << 2) << 12) | (32u64 << 2),
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | other_2cyc_z,
        ((rdp_cmd::SET_COMBINE as u64) << 56) | ((combine_hi as u64) << 32) | (combine_lo as u64),
        ((rdp_cmd::SET_PRIM_COLOR as u64) << 56) | 0xC864_32FF, // (200, 100, 50, 255)
        ((rdp_cmd::SET_ENV_COLOR as u64) << 56) | 0x0A14_1EFF,  // (10, 20, 30, 255)
    ];
    rcp.execute_rdp_commands(&setup, &mut mem);

    // Near triangle: Shade=(255,0,0), Z=0x08000 -> CC: Cycle0=Prim=(200,100,50), Cycle1=Prim*Shade+Env=(210,20,30)
    let tri_near = make_shade_z_tri(255, 0, 0, 0x08000);
    rcp.execute_rdp_commands(&tri_near, &mut mem);

    // Far triangle overlapping the exact same region: Shade=(0,0,255), Z=0x28000 -> MUST be rejected by Z-buffer!
    let tri_far = make_shade_z_tri(0, 0, 255, 0x28000);
    rcp.execute_rdp_commands(&tri_far, &mut mem);

    let fb = rcp.rdp.read_color_image_rgba8888(&mem, 32);
    // Pixel (6, 12) is inside the triangle (x in 4..=12): should hold near triangle color (210, 20, 30, 255)!
    let px = &fb[(12 * 32 + 6) * 4..(12 * 32 + 6) * 4 + 4];
    assert_eq!(px, &[210, 20, 30, 255]);
    // Pixel (2, 12) is outside -> black
    let out_px = &fb[(12 * 32 + 2) * 4..(12 * 32 + 2) * 4 + 4];
    assert_eq!(out_px, &[0, 0, 0, 0]);
}

#[test]
fn rdp_texrect_copy_and_flip_and_z_encoding_monotonic() {
    // Verify 14.2 Z encoding is monotonic across the entire 18-bit range.
    let mut prev_raw = 0u16;
    for step in 0..=256u32 {
        let z18 = (step * 1024).min(0x3_FFFF);
        let word = encode_z_word(z18, 0);
        let (dec, _) = decode_z_word(word);
        assert!(word >= prev_raw);
        assert!(dec <= z18 && z18 - dec < 64);
        prev_raw = word;
    }

    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);

    // 2×2 RGBA16 texture at 0x1000: (0,0)=Red 0xF801, (1,0)=Green 0x07C1, (0,1)=Blue 0x003F, (1,1)=White 0xFFFF
    mem.write_u16_be(0x1000, 0xF801);
    mem.write_u16_be(0x1002, 0x07C1);
    mem.write_u16_be(0x1004, 0x003F);
    mem.write_u16_be(0x1006, 0xFFFF);

    let cmds: [u64; 9] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (15 << 32) | 0x4000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56) | ((16u64 << 2) << 12) | (16u64 << 2),
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (1 << 32) | 0x1000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12) | (1u64 << 2),
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (2u64 << 52), // Copy mode
        // TextureRectangle (2, 2)..(3, 3) with dsdx=4.0 (Copy mode divides by 4 -> 1.0), dtdy=1.0
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56)
            | ((3u64 << 2) << 44)
            | ((3u64 << 2) << 32)
            | ((2u64 << 2) << 12)
            | (2u64 << 2),
        ((4u64 << 10) << 16) | (1u64 << 10),
        (rdp_cmd::SYNC_FULL as u64) << 56,
    ];
    rcp.execute_rdp_commands(&cmds, &mut mem);

    assert_eq!(mem.read_u16_be(0x4000 + (2 * 16 + 2) * 2), 0xF801);
    assert_eq!(mem.read_u16_be(0x4000 + (2 * 16 + 3) * 2), 0x07C1);
    assert_eq!(mem.read_u16_be(0x4000 + (3 * 16 + 2) * 2), 0x003F);
    assert_eq!(mem.read_u16_be(0x4000 + (3 * 16 + 3) * 2), 0xFFFF);
}

// ============================================================================
// 6. Locked WGP1 Dual-Mode Contract & Determinism
// ============================================================================

#[test]
fn wgp1_dual_mode_wire_contract_and_determinism() {
    assert_eq!(N64_RDP_PIPELINE_RAW, 4);
    assert_eq!(SHADER_N64_RDP_VERTEX_STRIDE, 48);
    assert_eq!(SHADER_N64_RDP_UNIFORM_SLOT0_BYTES, 96);
    assert_eq!(N64_COMPUTE_LLE_MAGIC, u32::from_le_bytes(*b"RDP1"));

    let run_once = || -> Vec<u8> {
        let mut rcp = Rcp::new();
        let mut mem = FlatRdram::new(64 * 1024);
        rcp.set_video_config(N64VideoConfig {
            prefer_compute_lle: true,
            vi_aa_divot: true,
            vi_gamma: true,
            widescreen_16_9: false,
            internal_scale: 2,
            vi_height: 240,
        });
        rcp.set_primary_fb_addr(0x4000);
        rcp.begin_frame();

        // Upload a 2×2 RGBA16 texture + render FillRect + TexRect to primary FB (0x4000)
        // AND render offscreen to RTT (0x8000) with CPU readback requested!
        mem.write_u16_be(0x1000, 0xF801);
        mem.write_u16_be(0x1002, 0x07C1);
        mem.write_u16_be(0x1004, 0x003F);
        mem.write_u16_be(0x1006, 0xFFFF);

        let cmds: [u64; 10] = [
            ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (319 << 32) | 0x4000,
            ((rdp_cmd::SET_Z_IMAGE as u64) << 56) | 0xC000,
            ((rdp_cmd::SET_PRIM_COLOR as u64) << 56) | (0x80u64 << 32) | 0x1122_3344,
            ((rdp_cmd::SET_ENV_COLOR as u64) << 56) | 0x5566_7788,
            ((rdp_cmd::SET_FOG_COLOR as u64) << 56) | 0x99AA_BBCC,
            ((rdp_cmd::SET_BLEND_COLOR as u64) << 56) | 0xDDEE_FF00,
            ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (1 << 32) | 0x1000,
            ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
            ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12) | (1u64 << 2),
            ((rdp_cmd::FILL_RECTANGLE as u64) << 56) | ((100u64 << 2) << 44) | ((80u64 << 2) << 32),
        ];
        rcp.execute_rdp_commands(&cmds, &mut mem);

        // Also draw one quad to offscreen RTT at 0x8000 and request CPU readback.
        let rtt_cmds: [u64; 2] = [
            ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (63 << 32) | 0x8000,
            ((rdp_cmd::FILL_RECTANGLE as u64) << 56) | ((16u64 << 2) << 44) | ((16u64 << 2) << 32),
        ];
        rcp.execute_rdp_commands(&rtt_cmds, &mut mem);
        assert_eq!(rcp.frame.rtt_tracker.request_cpu_readback(0x8000), Some(1));

        let mut buf = GpuCommandBuffer::with_capacity(8192);
        rcp.emit_gpu_commands(&mut buf, ShaderPipelineId::Present2D);

        // Inspect decoded WGP1 stream invariants.
        let mut saw_bind = false;
        let mut saw_slot0 = false;
        let mut saw_slot4 = false;
        let mut saw_slot5 = false;
        let mut saw_vtx = false;
        let mut saw_draw = false;
        let mut saw_capture_rtt = false;

        for cmd in buf.iter() {
            match cmd.opcode {
                GpuCommandOpcode::BindPipeline => {
                    saw_bind = true;
                    assert_eq!(
                        cmd.flags,
                        pipeline_flags::COMPUTE_LLE_PREFERRED
                            | pipeline_flags::VI_AA_DIVOT
                            | pipeline_flags::VI_GAMMA
                    );
                }
                GpuCommandOpcode::SetUniforms => {
                    let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                    let data = &cmd.payload[8..];
                    match slot {
                        0 => {
                            saw_slot0 = true;
                            assert_eq!(data.len(), SHADER_N64_RDP_UNIFORM_SLOT0_BYTES);
                            let u0 = N64UniformSlot0::from_le_bytes(data).unwrap();
                            assert!((u0.prim_color[0] - (0x11 as f32 / 255.0)).abs() < 1e-5);
                            assert!((u0.env_color[3] - (0x88 as f32 / 255.0)).abs() < 1e-5);
                        }
                        4 => {
                            saw_slot4 = true;
                            let hdr = N64ComputeLleHeader::from_le_bytes(data).unwrap();
                            assert_eq!(hdr.magic, N64_COMPUTE_LLE_MAGIC);
                            // 10 cmds + 1 locked "TMEM" Nop marker after LOAD_TILE + 2 RTT cmds = 13
                            assert_eq!(hdr.cmd_count, 13);
                            assert_eq!(data.len(), 32 + 13 * 8);
                            assert_eq!(hdr.zb_origin, 0xC000);
                            assert_eq!(hdr.flags & compute_header_flags::SCALE_MASK, 2);
                            assert_ne!(hdr.flags & compute_header_flags::TMEM_DIRTY, 0);
                            // Verify command index 9 (right after LOAD_TILE at index 8) is TMEM(0) marker.
                            let marker_off = 32 + 9 * 8;
                            let marker_hi = u32::from_le_bytes(
                                data[marker_off..marker_off + 4].try_into().unwrap(),
                            );
                            let marker_lo = u32::from_le_bytes(
                                data[marker_off + 4..marker_off + 8].try_into().unwrap(),
                            );
                            assert_eq!(marker_hi, N64_TMEM_SELECT_NOP_HI_TAG);
                            assert_eq!(marker_lo, N64_TMEM_SELECT_NOP_LO_MAGIC);
                        }
                        5 => {
                            saw_slot5 = true;
                            assert_eq!(data.len(), TMEM_BYTES);
                        }
                        _ => {}
                    }
                }
                GpuCommandOpcode::UploadVertices => {
                    saw_vtx = true;
                    let stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                    assert_eq!(stride, 48);
                    let v0 = N64RdpVertex::from_le_bytes(&cmd.payload[8..56]).unwrap();
                    assert!((v0.fog_z[1] - (0x80 as f32 / 255.0)).abs() < 1e-5);
                }
                GpuCommandOpcode::DrawIndexed => saw_draw = true,
                GpuCommandOpcode::CaptureVirtualRtt => {
                    saw_capture_rtt = true;
                    assert_eq!(cmd.flags, CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK);
                }
                _ => {}
            }
        }
        assert!(saw_bind && saw_slot0 && saw_slot4 && saw_slot5 && saw_vtx && saw_draw && saw_capture_rtt);
        buf.as_bytes().to_vec()
    };

    // Dual determinism check: two independent runs emit bit-identical WGP1 byte streams.
    assert_eq!(run_once(), run_once());
}

// ============================================================================
// 7. Disassembler & Serde SaveState
// ============================================================================

#[test]
fn disassembler_covers_rsp_vu_and_rdp() {
    assert_eq!(disassemble_rsp(0, 0), "nop");
    assert_eq!(
        disassemble_rsp(enc_vu(8, 2, 1, 3, 0x00), 0),
        "vmulf $v3, $v1, $v2[0]"
    );
    assert_eq!(
        disassemble_rsp(enc_lwc2(8, 4, 0x04, 0, 1), 0),
        "lqv $v4[0], 1($t0)"
    );
    assert_eq!(
        disassemble_rsp(enc_swc2(9, 0, 0x0B, 2, 0), 0),
        "stv $v0[2], 0($t1)"
    );
    assert_eq!(
        disassemble_rdp(&[((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (319 << 32) | 0x4000]),
        "SET_COLOR_IMAGE fmt=0 siz=2 width=320 addr=0x004000"
    );
    assert!(disassemble_rdp(&[(rdp_cmd::SYNC_FULL as u64) << 56]).starts_with("SYNC_FULL"));
}

#[cfg(feature = "serde")]
#[test]
fn serde_savestate_round_trip_postcard_and_json() {
    let mut rcp = Rcp::new();
    rcp.rsp.dmem[0x123] = 0xAB;
    rcp.rsp.imem[0x456] = 0xCD;
    rcp.rsp.gpr[5] = 0x1234_5678;
    rcp.rsp.vu.v[7] = [1, 2, 3, 4, 5, 6, 7, 8];
    rcp.rsp.vu.acc_md[3] = 0xBEEF;
    rcp.rdp.tmem.data[0x888] = 0xEF;
    rcp.rdp.colors.prim_color = [10, 20, 30, 40];
    rcp.set_rsp_mode(RspMode::Hle);

    // Binary postcard round-trip
    let bin = postcard::to_allocvec(&rcp).expect("postcard encode");
    let mut restored_bin: Rcp = postcard::from_bytes(&bin).expect("postcard decode");
    restored_bin.post_load_restore();
    assert_eq!(restored_bin.rsp, rcp.rsp);
    assert_eq!(restored_bin.rdp.tmem, rcp.rdp.tmem);
    assert_eq!(restored_bin.rdp.colors, rcp.rdp.colors);
    assert!(restored_bin.rdp.tmem_dirty);

    // JSON round-trip
    let json = serde_json::to_string(&rcp).expect("json encode");
    let mut restored_json: Rcp = serde_json::from_str(&json).expect("json decode");
    restored_json.post_load_restore();
    assert_eq!(restored_json.rsp, rcp.rsp);
    assert_eq!(restored_json.rdp.tmem, rcp.rdp.tmem);
}

#[test]
fn rsp_scalar_jumps_shifts_wrap_and_single_step() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(4096);

    // Subroutine at word 6 (byte 0x18): shifts $a0 right arithmetic by 4, returns via JR $ra.
    let prog = [
        enc_i(0x0F, 0, 4, 0x8000),      // 0x00: lui $a0, 0x8000
        enc_j(0x03, 6),                 // 0x04: jal 0x18 ($ra = 0x0C)
        enc_i(0x0D, 4, 4, 0x0010),      // 0x08: [delay] ori $a0, $a0, 0x0010 -> 0x8000_0010
        enc_i(0x2B, 0, 2, 0x0FFE),      // 0x0C: sw $v0, 0xFFE($zero) (wraps across 4 KiB DMEM!)
        enc_i(0x23, 0, 3, 0x0FFE),      // 0x10: lw $v1, 0xFFE($zero)
        enc_r(0, 0, 0, 0, 0x0D),        // 0x14: break
        // 0x18:
        enc_r(0, 4, 2, 4, 0x03),        // 0x18: sra $v0, $a0, 4 -> 0xF800_0001
        enc_r(31, 0, 0, 0, 0x08),       // 0x1C: jr $ra
        0,                              // 0x20: nop
    ];
    load_imem(&mut rcp.rsp, &prog);

    // Verify SINGLE_STEP halts after 1 instruction.
    rcp.rsp.write_status(sp_status_write::SET_SSTEP);
    assert_eq!(rcp.step_rsp(&mut mem, 100), 1);
    assert!(rcp.rsp.is_halted());
    assert_eq!(rcp.rsp.gpr[4], 0x8000_0000);

    // Clear SINGLE_STEP + HALT and run to completion.
    rcp.rsp
        .write_status(sp_status_write::CLR_SSTEP | sp_status_write::CLR_HALT);
    rcp.step_rsp(&mut mem, 100);
    assert!(rcp.rsp.is_halted());
    assert_eq!(rcp.rsp.gpr[2], 0xF800_0001);
    assert_eq!(rcp.rsp.gpr[3], 0xF800_0001);
    assert_eq!(rcp.rsp.dmem[0x0FFE], 0xF8);
    assert_eq!(rcp.rsp.dmem[0x0FFF], 0x00);
    assert_eq!(rcp.rsp.dmem[0x0000], 0x00);
    assert_eq!(rcp.rsp.dmem[0x0001], 0x01);
}

#[test]
fn rsp_vu_full_opcode_matrix_and_cop2_moves() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(4096);

    // Exercise MTC2 / MFC2 / CTC2 / CFC2 + LBV/SBV, LSV/SSV, LLV/SLV, LDV/SDV, LPV/SPV, LUV/SUV, LHV/SHV, SWV.
    rcp.rsp.dmem[0x0020..0x0030].copy_from_slice(&[
        0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0,
        0x01,
    ]);
    let prog = [
        enc_i(0x0D, 0, 8, 0x0020),                               // $t0 = 0x20
        enc_i(0x0D, 0, 9, 0x0040),                               // $t1 = 0x40
        enc_lwc2(8, 1, 0x00, 0, 0),                              // LBV v1[0], 0($t0) -> 0x10
        enc_lwc2(8, 1, 0x01, 2, 1),                              // LSV v1[2], 1($t0) -> 0x3040
        enc_lwc2(8, 1, 0x02, 4, 1),                              // LLV v1[4], 1($t0) -> 0x50607080
        enc_lwc2(8, 1, 0x03, 8, 1),                              // LDV v1[8], 1($t0) -> 0x90..0x01
        enc_swc2(9, 1, 0x0A, 0, 0),                              // SWV v1[0], 0($t1)
        enc_lwc2(8, 2, 0x06, 0, 0),                              // LPV v2[0], 0($t0)
        enc_swc2(9, 2, 0x06, 0, 2),                              // SPV v2[0], 2($t1) -> 0x50
        enc_lwc2(8, 3, 0x07, 0, 0),                              // LUV v3[0], 0($t0)
        enc_swc2(9, 3, 0x07, 0, 3),                              // SUV v3[0], 3($t1) -> 0x58
        (0x12 << 26) | (10 << 16) | (1 << 11) | (2 << 7),        // MFC2 $t2, v1[2] -> 0x3040
        enc_i(0x0D, 0, 11, 0x00AA),                              // $t3 = 0xAA
        (0x12 << 26) | (0x06 << 21) | (11 << 16) | (1 << 11),    // CTC2 $t3, VCC
        (0x12 << 26) | (0x02 << 21) | (12 << 16) | (1 << 11),    // CFC2 $t4, VCC
        enc_r(0, 0, 0, 0, 0x0D),                                 // break
    ];
    load_imem(&mut rcp.rsp, &prog);
    rcp.step_rsp(&mut mem, 64);

    assert_eq!(rcp.rsp.gpr[10], 0x3040);
    assert_eq!(rcp.rsp.gpr[12], 0x00AA);
    assert_eq!(rcp.rsp.dmem[0x0040], 0x10);
    assert_eq!(rcp.rsp.dmem[0x0042], 0x30);
    assert_eq!(rcp.rsp.dmem[0x0050..0x0058], [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80]);
    assert_eq!(rcp.rsp.dmem[0x0058..0x0060], [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80]);

    // Test complete remaining VU opcodes: VMUDL/M/N/H, VMADL/M/N/H, VMACF/U, VRNDP/N, VMULQ/VMACQ,
    // VSUBC+VSUB, VLT/VEQ/VNE/VGE/VMRG/VCR, VAND..VNXOR, VMOV, VRCP, VRSQ, VNOP.
    let mut vu = VuState::new();
    // 32×32 fixed-point multiply chain: VMUDL -> VMADM -> VMADN -> VMADH
    // Compute 0x0002_8000 (2.5) * 0x0003_0000 (3.0) = 0x0007_8000 (7.5)
    vu.v[1] = [0x0002; 8]; // a_hi
    vu.v[2] = [0x8000; 8]; // a_lo
    vu.v[3] = [0x0003; 8]; // b_hi
    vu.v[4] = [0x0000; 8]; // b_lo
    vu.execute_cop2(enc_vu(0, 4, 2, 5, 0x04)); // VMUDL a_lo * b_lo
    vu.execute_cop2(enc_vu(0, 4, 1, 5, 0x0D)); // VMADM a_hi * b_lo
    vu.execute_cop2(enc_vu(0, 3, 2, 6, 0x0E)); // VMADN a_lo * b_hi -> lo = 0x8000
    vu.execute_cop2(enc_vu(0, 3, 1, 5, 0x0F)); // VMADH a_hi * b_hi -> hi = 0x0007
    assert_eq!(vu.v[5], [0x0007; 8]);
    assert_eq!(vu.v[6], [0x8000; 8]);

    // VMACF / VMACU / VRNDP / VRNDN / VMULQ / VMACQ
    vu.v[1] = [0x2000; 8];
    vu.v[2] = [0x4000; 8];
    vu.execute_cop2(enc_vu(0, 2, 1, 7, 0x00)); // VMULF -> 0x1000
    vu.execute_cop2(enc_vu(0, 2, 1, 7, 0x08)); // VMACF -> 0x2000
    assert_eq!(vu.v[7], [0x2000; 8]);
    vu.execute_cop2(enc_vu(0, 2, 1, 7, 0x09)); // VMACU -> 0x3000
    assert_eq!(vu.v[7], [0x3000; 8]);
    vu.execute_cop2(enc_vu(0, 1, 1, 7, 0x02)); // VRNDP (dbl=1 since vs=1)
    assert_eq!(vu.v[7], [0x5000; 8]);
    vu.execute_cop2(enc_vu(0, 2, 1, 7, 0x03)); // VMULQ
    vu.execute_cop2(enc_vu(0, 0, 0, 7, 0x0B)); // VMACQ
    assert_eq!(vu.v[7][0] & 0x000F, 0);

    // Multi-precision VSUBC + VSUB: 0x0005_0000 - 0x0001_0001 = 0x0003_FFFF
    vu.v[10] = [0x0000; 8];
    vu.v[11] = [0x0001; 8];
    vu.v[12] = [0x0005; 8];
    vu.v[13] = [0x0001; 8];
    vu.execute_cop2(enc_vu(0, 11, 10, 14, 0x15)); // VSUBC -> 0xFFFF, borrow=1
    vu.execute_cop2(enc_vu(0, 13, 12, 15, 0x11)); // VSUB  -> 5 - 1 - 1 = 3
    assert_eq!(vu.v[14], [0xFFFF; 8]);
    assert_eq!(vu.v[15], [0x0003; 8]);

    // Compare / Merge / VCR / Bitwise / VMOV / VRCP / VRSQ / VNOP
    vu.v[1] = [1, 5, 3, 9, 0xFFFE, 0, 7, 8];
    vu.v[2] = [4, 5, 2, 1, 0x0001, 0, 9, 8];
    vu.execute_cop2(enc_vu(0, 2, 1, 3, 0x20)); // VLT
    assert_eq!(vu.vcc, 0b0101_0001);
    assert_eq!(vu.v[3], [1, 5, 2, 1, 0xFFFE, 0, 7, 8]);
    vu.execute_cop2(enc_vu(0, 2, 1, 3, 0x21)); // VEQ
    assert_eq!(vu.vcc, 0b1010_0010);
    vu.execute_cop2(enc_vu(0, 2, 1, 3, 0x22)); // VNE
    assert_eq!(vu.vcc, 0b0101_1101);
    vu.execute_cop2(enc_vu(0, 2, 1, 3, 0x23)); // VGE
    assert_eq!(vu.vcc, 0b1010_1110);
    vu.execute_cop2(enc_vu(0, 2, 1, 4, 0x27)); // VMRG using VCC
    assert_eq!(vu.v[4][0], 4);
    assert_eq!(vu.v[4][1], 5);
    vu.execute_cop2(enc_vu(0, 2, 1, 4, 0x26)); // VCR
    vu.execute_cop2(enc_vu(0, 2, 1, 5, 0x28)); // VAND
    vu.execute_cop2(enc_vu(0, 2, 1, 6, 0x29)); // VNAND
    assert_eq!(vu.v[5][0], !vu.v[6][0]);
    vu.execute_cop2(enc_vu(0, 2, 1, 5, 0x2A)); // VOR
    vu.execute_cop2(enc_vu(0, 2, 1, 6, 0x2B)); // VNOR
    assert_eq!(vu.v[5][0], !vu.v[6][0]);
    vu.execute_cop2(enc_vu(0, 2, 1, 5, 0x2C)); // VXOR
    vu.execute_cop2(enc_vu(0, 2, 1, 6, 0x2D)); // VNXOR
    assert_eq!(vu.v[5][0], !vu.v[6][0]);
    vu.v[9] = [0x1234, 0x5678, 0, 0, 0, 0, 0, 0];
    vu.execute_cop2(enc_vu(9, 9, 2, 8, 0x33)); // VMOV v8[2], v9[1]
    assert_eq!(vu.v[8][2], 0x5678);
    vu.execute_cop2(enc_vu(0, 9, 0, 8, 0x30)); // VRCP single-precision
    vu.execute_cop2(enc_vu(0, 9, 1, 8, 0x34)); // VRSQ single-precision
    vu.execute_cop2(enc_vu(0, 0, 0, 0, 0x37)); // VNOP
}

#[test]
fn rdp_alpha_compare_blender_bilinear_and_load_block_dxt() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);

    // 1. Pre-fill RGBA32 16×16 FB at 0x4000 with pure blue (0, 0, 200, 255).
    for i in 0..(16 * 16) {
        mem.write_u32_be(0x4000 + (i * 4) as u32, 0x0000_C8FF);
    }

    // 2. Alpha compare discards prim alpha 0x40 < blend threshold 0x80, then passes 0x80 with 50% translucent blend!
    // OneCycle | force_blend (bit 14) | alpha_compare_en (bit 0) | P=Input(0), A=InputA(0), M=Mem(1), B=1-A(0)
    let om_blend_ac: u64 = (1u64 << 22) | (1u64 << 14) | (1u64 << 0);
    // Combine: D = Prim in both cycles (1-cycle mode evaluates Cycle 1: rgb_d1 = 3, a_d1 = 3)
    let comb_prim: u64 = ((15u64 << 20)
        | (31u64 << 15)
        | (7u64 << 12)
        | (7u64 << 9)
        | (15u64 << 5)
        | 31u64)
        << 32
        | (15u64 << 28)
        | (15u64 << 24)
        | (7u64 << 21)
        | (7u64 << 18)
        | (3u64 << 15)
        | (7u64 << 12)
        | (3u64 << 9)
        | (3u64 << 6)
        | (7u64 << 3)
        | 3u64;

    let cmds: [u64; 7] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (3 << 51) | (15 << 32) | 0x4000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56) | ((16u64 << 2) << 12) | (16u64 << 2),
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | om_blend_ac,
        ((rdp_cmd::SET_COMBINE as u64) << 56) | comb_prim,
        ((rdp_cmd::SET_BLEND_COLOR as u64) << 56) | 0x0000_0080, // threshold = 128
        ((rdp_cmd::SET_PRIM_COLOR as u64) << 56) | 0xC800_0040,  // alpha = 64 < 128 -> discarded!
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56) | ((8u64 << 2) << 44) | ((8u64 << 2) << 32),
    ];
    rcp.execute_rdp_commands(&cmds, &mut mem);
    // Must still be pure blue because alpha compare discarded every pixel.
    assert_eq!(mem.read_u32_be(0x4000 + (4 * 16 + 4) * 4), 0x0000_C8FF);

    // Now draw with Prim=(200, 0, 0, 128) -> passes alpha compare & blends ~50/50 with (0, 0, 200) -> ~(100, 0, 100)!
    let cmds2: [u64; 2] = [
        ((rdp_cmd::SET_PRIM_COLOR as u64) << 56) | 0xC800_0080,
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56) | ((8u64 << 2) << 44) | ((8u64 << 2) << 32),
    ];
    rcp.execute_rdp_commands(&cmds2, &mut mem);
    let blended = mem.read_u32_be(0x4000 + (4 * 16 + 4) * 4).to_be_bytes();
    assert!((blended[0] as i32 - 100).abs() <= 2);
    assert!((blended[2] as i32 - 100).abs() <= 2);

    // 3. Test 3-tap bilinear interpolation on a 2×2 RGBA16 checkerboard loaded via LoadBlock (dxt = 2048 = 1 row/qword).
    mem.write_u16_be(0x2000, 0x0001); // black (0,0)
    mem.write_u16_be(0x2002, 0xFFFF); // white (1,0)
    mem.write_u16_be(0x2004, 0x0001);
    mem.write_u16_be(0x2006, 0xFFFF);
    mem.write_u16_be(0x2008, 0xFFFF); // row 1: white (0,1)
    mem.write_u16_be(0x200A, 0x0001); // black (1,1)
    mem.write_u16_be(0x200C, 0xFFFF);
    mem.write_u16_be(0x200E, 0x0001);
    let lb_cmds: [u64; 4] = [
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (3 << 32) | 0x2000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
        // LoadBlock 8 texels (sh=7), dxt=2048 (1<<11 -> 1 row per 64-bit word -> triggers odd-row swap on row 1!)
        ((rdp_cmd::LOAD_BLOCK as u64) << 56) | (7u64 << 12) | 2048u64,
        ((rdp_cmd::SET_TILE_SIZE as u64) << 56) | ((3u64 << 2) << 12) | (1u64 << 2),
    ];
    rcp.execute_rdp_commands(&lb_cmds, &mut mem);
    // Midpoint (0.5, 0.0) in s10.5 = (16, 0) between black (0,0) and white (1,0) -> ~128!
    let mid = rcp
        .rdp
        .tmem
        .sample_tile(&rcp.rdp.tiles[0], 16, 0, true, false, false, &rcp.rdp.convert);
    assert!((mid[0] as i32 - 128).abs() <= 2);
}

#[test]
fn rsp_hle_f3dex_lighting_unknown_fallback_and_asp_adpcm_resample() {
    let mut rcp = Rcp::new();
    rcp.set_rsp_mode(RspMode::Hle);
    let mut mem = FlatRdram::new(64 * 1024);

    // 1. Unknown microcode returns handled=false so caller falls back to LLE RSP!
    let unknown_task = OsTask {
        task_type: task_type::GFX,
        ucode_data: 0x0400,
        ucode_data_size: 64,
        ..OsTask::default()
    };
    unknown_task.write_to_dmem(&mut rcp.rsp.dmem);
    let unk_res = rcp.run_hle_task(&mut mem, None);
    assert!(!unk_res.handled);
    assert_eq!(unk_res.family, MicrocodeFamily::Unknown);

    // 2. F3DEX G_QUAD with directional lighting enabled.
    mem.write_slice(0x0500, b"RSP Gfx ucode F3DEX 1.23");
    write_n64_identity_matrix(&mut mem, 0x1000);
    // 4 vertices with normal (0, 0, +127)
    write_n64_vtx(&mut mem, 0x2000, -1, 1, 0, [0, 0, 127, 255]);
    write_n64_vtx(&mut mem, 0x2010, 1, 1, 0, [0, 0, 127, 255]);
    write_n64_vtx(&mut mem, 0x2020, 1, -1, 0, [0, 0, 127, 255]);
    write_n64_vtx(&mut mem, 0x2030, -1, -1, 0, [0, 0, 127, 255]);
    // Directional light at 0x2100: color=(200, 100, 50), dir=(0, 0, +127)
    mem.write_slice(0x2100, &[200, 100, 50, 0, 200, 100, 50, 0, 0, 0, 127, 0]);
    let f3dex_dl: [(u32, u32); 6] = [
        (0xBC00_0002, 0x8000_0020), // G_MOVEWORD NUMLIGHT = 1
        (0x0386_0010, 0x0000_2100), // G_MOVEMEM LIGHT_0
        (0xB700_0000, 0x0002_0000), // G_SETGEOMETRYMODE G_LIGHTING
        (0x0400_1000, 0x0000_2000), // G_VTX F3DEX: n=4 (4<<10 = 0x1000), v0=0
        (0xB500_0000, 0x0002_0406), // G_QUAD (0, 1, 2, 3 -> ×2 = 0,2,4,6)
        (0xB800_0000, 0x0000_0000), // G_ENDDL
    ];
    for (i, &(w0, w1)) in f3dex_dl.iter().enumerate() {
        mem.write_u32_be(0x3000 + (i * 8) as u32, w0);
        mem.write_u32_be(0x3004 + (i * 8) as u32, w1);
    }
    let f3dex_task = OsTask {
        task_type: task_type::GFX,
        ucode_data: 0x0500,
        ucode_data_size: 64,
        data_ptr: 0x3000,
        ..OsTask::default()
    };
    f3dex_task.write_to_dmem(&mut rcp.rsp.dmem);
    let res = rcp.run_hle_task(&mut mem, None);
    assert!(res.handled);
    assert_eq!(res.family, MicrocodeFamily::F3dex);
    assert_eq!(res.triangles_emitted, 2);
    // Lit vertex color red channel should be ambient(0.25) + directional(200/255) clamped to 1.0
    assert!(rcp.frame.vertices[0].color[0] > 0.9);

    // 3. ASP A_LOADADPCM + A_ADPCM + A_RESAMPLE + A_SAVEBUFF
    // Simple 9-byte VADPCM frame at RDRAM 0x4000: header=0x40 (scale=16, pred=0), nibbles=+1,-1,...
    mem.write_slice(0x4000, &[0x40, 0x1F, 0x2E, 0x3D, 0x4C, 0x5B, 0x6A, 0x79, 0x00]);
    let asp_cmds: [(u32, u32); 5] = [
        (0x0B00_0020, 0x0000_4100),            // A_LOADADPCM (zero codebook = raw delta PCM)
        (0x0800_0100, (0x0200 << 16) | 32),    // A_SETBUFF in=0x100 out=0x200 count=32
        (0x0400_0000, 0x0000_4000),            // A_LOADBUFF 32 bytes from 0x4000
        (0x0101_0000, 0x0000_4200),            // A_ADPCM init=1 state=0x4200
        (0x0600_0000, 0x0000_4300),            // A_SAVEBUFF -> 0x4300
    ];
    for (i, &(w0, w1)) in asp_cmds.iter().enumerate() {
        mem.write_u32_be(0x5000 + (i * 8) as u32, w0);
        mem.write_u32_be(0x5004 + (i * 8) as u32, w1);
    }
    let asp_task = OsTask {
        task_type: task_type::AUDIO,
        data_ptr: 0x5000,
        data_size: (asp_cmds.len() * 8) as u32,
        ..OsTask::default()
    };
    asp_task.write_to_dmem(&mut rcp.rsp.dmem);
    let ares = rcp.run_hle_task(&mut mem, None);
    assert!(ares.handled);
    assert_eq!(ares.audio_bytes_written, 32);
    // First decoded sample = +1 * 16 = +16, second = -1 * 16 = -16
    assert_eq!(mem.read_u16_be(0x4300) as i16, 16);
    assert_eq!(mem.read_u16_be(0x4302) as i16, -16);
}

#[test]
fn rdp_tex_triangle_flip_rect_and_bind_virtual_rtt() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);
    rcp.set_primary_fb_addr(0x4000);
    rcp.begin_frame();

    // 2×2 RGBA16 texture at 0x1000: (0,0)=Red 0xF801, (1,0)=Green 0x07C1, (0,1)=Blue 0x003F, (1,1)=White 0xFFFF
    mem.write_u16_be(0x1000, 0xF801);
    mem.write_u16_be(0x1002, 0x07C1);
    mem.write_u16_be(0x1004, 0x003F);
    mem.write_u16_be(0x1006, 0xFFFF);

    // 1. Test TextureRectangleFlip in Copy mode: (x=1, y=0) reads (s=0, t=1) = Blue (0x003F) instead of Green!
    let flip_cmds: [u64; 8] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (15 << 32) | 0x4000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56) | ((16u64 << 2) << 12) | (16u64 << 2),
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (1 << 32) | 0x1000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12) | (1u64 << 2),
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (2u64 << 52), // Copy mode
        ((rdp_cmd::TEXTURE_RECTANGLE_FLIP as u64) << 56)
            | ((1u64 << 2) << 44)
            | ((1u64 << 2) << 32),
        ((4u64 << 10) << 16) | (1u64 << 10),
    ];
    rcp.execute_rdp_commands(&flip_cmds, &mut mem);
    assert_eq!(mem.read_u16_be(0x4000), 0xF801); // (0,0) -> (s=0,t=0) Red
    assert_eq!(mem.read_u16_be(0x4000 + 2), 0x003F); // (1,0) -> (s=0,t=1) Blue (flipped!)
    assert_eq!(mem.read_u16_be(0x4000 + 16 * 2), 0x07C1); // (0,1) -> (s=1,t=0) Green (flipped!)

    // 2. Test TextureTriangle in 1-Cycle mode (Combiner = Tex0) into offscreen RTT 0x8000,
    // then bind 0x8000 as TextureImage and draw onto primary FB 0x4000 to verify BindVirtualRtt!
    // Combiner D = Tex0 (1), Alpha D = 1 (6) in both cycles (1-cycle mode evaluates Cycle 1)
    let comb_tex0: u64 = ((15u64 << 20)
        | (31u64 << 15)
        | (7u64 << 12)
        | (7u64 << 9)
        | (15u64 << 5)
        | 31u64)
        << 32
        | (15u64 << 28)
        | (15u64 << 24)
        | (7u64 << 21)
        | (7u64 << 18)
        | (1u64 << 15)
        | (7u64 << 12)
        | (6u64 << 9)
        | (1u64 << 6)
        | (7u64 << 3)
        | 6u64;
    let mut tex_tri = [0u64; 12];
    tex_tri[0] = ((rdp_cmd::TEXTURE_TRIANGLE as u64) << 56)
        | (1u64 << 55) // lft=1
        | ((12u64 << 2) << 32)
        | ((12u64 << 2) << 16)
        | (4u64 << 2);
    tex_tri[1] = 12u64 << 48;
    tex_tri[2] = 4u64 << 48;
    tex_tri[3] = (4u64 << 48) | 0x0001_0000;
    // Texture s=0, t=0, w=1.0 (0x0001_0000 -> int part 1 in bits 16..31 of word 4)
    tex_tri[4] = 1u64 << 16;

    let rtt_setup: [u64; 3] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (15 << 32) | 0x8000,
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (1u64 << 51), // OneCycle + persp_tex_en
        ((rdp_cmd::SET_COMBINE as u64) << 56) | comb_tex0,
    ];
    rcp.execute_rdp_commands(&rtt_setup, &mut mem);
    rcp.execute_rdp_commands(&tex_tri, &mut mem);
    // Inside triangle (5, 8) sampled texel (0,0) = Red (0xF801)!
    assert_eq!(mem.read_u16_be(0x8000 + (8 * 16 + 5) * 2), 0xF801);

    // Now render to primary FB 0x4000 sampling TextureImage=0x8000 (active Virtual RTT #1!).
    let sample_rtt: [u64; 4] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (15 << 32) | 0x4000,
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (15 << 32) | 0x8000,
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56) | ((8u64 << 2) << 44) | ((8u64 << 2) << 32),
        ((1u64 << 10) << 16) | (1u64 << 10),
    ];
    rcp.execute_rdp_commands(&sample_rtt, &mut mem);

    let mut wgp1 = GpuCommandBuffer::with_capacity(4096);
    rcp.emit_gpu_commands(&mut wgp1, ShaderPipelineId::Present2D);
    let saw_bind_rtt = wgp1.iter().any(|c| {
        c.opcode == GpuCommandOpcode::BindVirtualRtt
            && u32::from_le_bytes(c.payload[4..8].try_into().unwrap()) == 1
    });
    assert!(saw_bind_rtt, "expected BindVirtualRtt referencing RTT slot 1");
}

#[test]
fn wgp1_upload_texture_flags_match_slot0_tex_flags_parity() {
    // Verify constant-level bit parity between `tex_upload_flags` and Slot 0 `tex_flags` (`N64_TEX_FLAG`).
    assert_eq!(tex_upload_flags::TEXTURED as u32, tex_flags::TEXTURED);
    assert_eq!(tex_upload_flags::CLAMP_S as u32, tex_flags::CLAMP_S);
    assert_eq!(tex_upload_flags::CLAMP_T as u32, tex_flags::CLAMP_T);
    assert_eq!(tex_upload_flags::MIRROR_S as u32, tex_flags::MIRROR_S);
    assert_eq!(tex_upload_flags::MIRROR_T as u32, tex_flags::MIRROR_T);
    assert_eq!(tex_upload_flags::BILINEAR as u32, tex_flags::BILINEAR);

    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);
    rcp.set_primary_fb_addr(0x4000);
    rcp.begin_frame();

    mem.write_u16_be(0x1000, 0xF801);
    mem.write_u16_be(0x1002, 0x07C1);

    // Case 1: clamp_s=1, clamp_t=0, mirror_s=0, mirror_t=1, bilinear=1 (sample_type=2 at bits 44..45)
    let cmds_a: [u64; 8] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (31 << 32) | 0x4000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56) | ((32u64 << 2) << 12) | (32u64 << 2),
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (1 << 32) | 0x1000,
        // SetTile: RGBA16, line=1, mirror_t (bit 18), clamp_s (bit 9)
        ((rdp_cmd::SET_TILE as u64) << 56)
            | (2 << 51)
            | (1 << 41)
            | (1 << 18)
            | (1 << 9),
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12),
        // SetOtherModes: OneCycle + bilinear (sample_type=2 << 44)
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (2u64 << 44),
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56) | ((8u64 << 2) << 44) | ((8u64 << 2) << 32),
        ((1u64 << 10) << 16) | (1u64 << 10),
    ];
    rcp.execute_rdp_commands(&cmds_a, &mut mem);

    // Case 2: clamp_s=0, clamp_t=1, mirror_s=1, mirror_t=0, bilinear=0 (point)
    let cmds_b: [u64; 4] = [
        // SetTile: RGBA16, line=1, clamp_t (bit 19), mirror_s (bit 8)
        ((rdp_cmd::SET_TILE as u64) << 56)
            | (2 << 51)
            | (1 << 41)
            | (1 << 19)
            | (1 << 8),
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56), // OneCycle + point filter
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56) | ((4u64 << 2) << 44) | ((4u64 << 2) << 32),
        ((1u64 << 10) << 16) | (1u64 << 10),
    ];
    rcp.execute_rdp_commands(&cmds_b, &mut mem);

    let mut buf = GpuCommandBuffer::with_capacity(4096);
    rcp.emit_gpu_commands(&mut buf, ShaderPipelineId::Present2D);

    let mut upload_flags_seen = Vec::new();
    let mut slot0_tex_flags_seen = Vec::new();
    for cmd in buf.iter() {
        match cmd.opcode {
            GpuCommandOpcode::UploadTexture => {
                let payload_flags = u16::from_le_bytes([cmd.payload[14], cmd.payload[15]]);
                assert_eq!(cmd.flags, payload_flags);
                upload_flags_seen.push(payload_flags);
            }
            GpuCommandOpcode::SetUniforms => {
                let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                if slot == 0 {
                    let u0 = N64UniformSlot0::from_le_bytes(&cmd.payload[8..]).unwrap();
                    slot0_tex_flags_seen.push((u0.vi_flags[2] as u32 & 0x3F) as u16);
                }
            }
            _ => {}
        }
    }

    let expected_a = tex_upload_flags::TEXTURED
        | tex_upload_flags::CLAMP_S
        | tex_upload_flags::MIRROR_T
        | tex_upload_flags::BILINEAR;
    let expected_b =
        tex_upload_flags::TEXTURED | tex_upload_flags::CLAMP_T | tex_upload_flags::MIRROR_S;
    assert_eq!(upload_flags_seen, vec![expected_a, expected_b]);
    assert_eq!(slot0_tex_flags_seen, vec![expected_a, expected_b]);
}

// ============================================================================
// 8. Phase 14 Real-ROM QA Regression Tests (All 7 RCP Bugs)
// ============================================================================

#[test]
fn rsp_vu_vrsq_exact_shift_and_neg32768_rule() {
    // Verified against PeterLemon RSPCP2VRCP.N64 expected table:
    // VRSQ(+17) == 0x1F0B_6000 (lo=0x6000), VRSQ(-18) == 0xE1D4_8FFF (lo=0x8FFF).
    assert_eq!(VuState::compute_rsq(17), 0x1F0B_6000);
    assert_eq!(VuState::compute_rsq(-18), 0xE1D4_8FFF);
    // -32768 must follow RSQ_LUT (not VRCP's 0xFFFF_0000 special-case).
    assert_ne!(VuState::compute_rsq(-32768), 0xFFFF_0000);
    assert_eq!(VuState::compute_rsq(-32768), 0xFF4A_FB7F);
    assert_eq!(VuState::compute_rsq(0), 0x7FFF_FFFF);

    // Execute real VU VRSQ + VRSQH instructions to verify lo/hi halves end-to-end.
    let mut vu = VuState::new();
    vu.v[1] = [17u16, (-18i16) as u16, (-32768i16) as u16, 0, 0, 0, 0, 0];

    // VRSQ v2[0], v1[0] (+17) -> lo=0x6000, div_out=0x1F0B
    vu.execute_cop2(enc_vu(0, 1, 0, 2, 0x34));
    assert_eq!(vu.v[2][0], 0x6000);
    vu.execute_cop2(enc_vu(0, 1, 1, 2, 0x36)); // VRSQH reads previous div_out
    assert_eq!(vu.v[2][1], 0x1F0B);

    // VRSQ v3[0], v1[1] (-18) -> lo=0x8FFF, div_out=0xE1D4
    vu.execute_cop2(enc_vu(1, 1, 0, 3, 0x34));
    assert_eq!(vu.v[3][0], 0x8FFF);
    vu.execute_cop2(enc_vu(1, 1, 1, 3, 0x36)); // VRSQH reads previous div_out
    assert_eq!(vu.v[3][1], 0xE1D4);

    // VRSQ v4[0], v1[2] (-32768) -> lo=0xFB7F, div_out=0xFF4A
    vu.execute_cop2(enc_vu(2, 1, 0, 4, 0x34));
    assert_eq!(vu.v[4][0], 0xFB7F);
    vu.execute_cop2(enc_vu(2, 1, 1, 4, 0x36));
    assert_eq!(vu.v[4][1], 0xFF4A);
}

#[test]
fn rdp_one_cycle_combiner_evaluates_cycle1_and_lod_frac_defaults_ff() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);

    // Pre-fill 16×16 RGBA16 FB at 0x4000 with solid yellow (0xFFC1).
    for i in 0..(16 * 16) {
        mem.write_u16_be(0x4000 + (i * 2) as u32, 0xFFC1);
    }

    // 2×2 RGBA16 texture at 0x1000: bright cyan opaque (0x07FF) on all 4 texels.
    for i in 0..4u32 {
        mem.write_u16_be(0x1000 + i * 2, 0x07FF);
    }

    // PeterLemon's exact 1-cycle SetCombine (0x3C0000C1_0F2001FF):
    // Cycle 0 is ALL zeros; Cycle 1 RGB = (1 - 0) * TEXEL0 + 0, Alpha = (TEXEL0_A - 0) * LOD_FRAC + 0.
    // SetOtherModes (0x2F002830_00404040): OneCycle, tex_lod_en = 0, force_blend = 1,
    // blend = (CLR_IN * A_IN + CLR_MEM * (1 - A_IN)).
    let cmds: [u64; 9] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (15 << 32) | 0x4000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56) | ((16u64 << 2) << 12) | (16u64 << 2),
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (1 << 32) | 0x1000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12) | (1u64 << 2),
        0x3C00_00C1_0F20_01FF,
        0x2F00_2830_0040_4040,
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56)
            | ((8u64 << 2) << 44)
            | ((8u64 << 2) << 32)
            | ((2u64 << 2) << 12)
            | (2u64 << 2),
        ((1u64 << 10) << 16) | (1u64 << 10),
    ];
    rcp.execute_rdp_commands(&cmds, &mut mem);

    // Because 1-cycle evaluates Cycle 1 AND lod_frac defaults to 0xFF when !tex_lod_en,
    // pixel (4, 4) inside the rect MUST be bright cyan (0x07FF), NOT yellow background!
    let inside = Tmem::unpack_rgba16(mem.read_u16_be(0x4000 + (4 * 16 + 4) * 2));
    assert!(inside[0] <= 16 && inside[1] >= 240 && inside[2] >= 240, "got {inside:?}");
    // Outside the rect remains yellow (0xFFC1).
    assert_eq!(mem.read_u16_be(0x4000 + (16 + 1) * 2), 0xFFC1);

    // Verify tex_lod_en == 1 passes lod_frac = 0 (yielding cc.a = 0 -> blends 100% yellow background).
    let cmds_lod_en: [u64; 3] = [
        0x2F01_2830_0040_4040, // bit 48 (tex_lod_en) = 1
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56)
            | ((14u64 << 2) << 44)
            | ((14u64 << 2) << 32)
            | ((10u64 << 2) << 12)
            | (10u64 << 2),
        ((1u64 << 10) << 16) | (1u64 << 10),
    ];
    rcp.execute_rdp_commands(&cmds_lod_en, &mut mem);
    let lod_px = Tmem::unpack_rgba16(mem.read_u16_be(0x4000 + (12 * 16 + 12) * 2));
    assert!(lod_px[0] >= 240 && lod_px[1] >= 240 && lod_px[2] <= 16, "got {lod_px:?}");
}

#[test]
fn rdp_one_cycle_blender_force_blend_zero_selects_operand_p() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);

    // 16×16 RGBA32 FB at 0x4000, ZImage at 0x8000 (initialized far = 0xFFFC).
    for i in 0..(16 * 16) {
        mem.write_u32_be(0x4000 + (i * 4) as u32, 0x1122_33FF);
        mem.write_u16_be(0x8000 + (i * 2) as u32, 0xFFFC);
    }

    // 1. Cycle1FillRectangle pattern: SetOtherModes = 0x2F002830_80000000
    //    (OneCycle, force_blend = 0, blend_m1a_0 = 2 = BLEND_COLOR).
    let rect_cmds: [u64; 6] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (3 << 51) | (15 << 32) | 0x4000,
        ((rdp_cmd::SET_Z_IMAGE as u64) << 56) | 0x8000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56) | ((16u64 << 2) << 12) | (16u64 << 2),
        0x2F00_2830_8000_0000,
        ((rdp_cmd::SET_BLEND_COLOR as u64) << 56) | 0xFFFF_00FF, // Yellow
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56)
            | ((8u64 << 2) << 44)
            | ((8u64 << 2) << 32)
            | ((2u64 << 2) << 12)
            | (2u64 << 2),
    ];
    rcp.execute_rdp_commands(&rect_cmds, &mut mem);
    assert_eq!(mem.read_u32_be(0x4000 + (4 * 16 + 4) * 4), 0xFFFF_00FF);

    // 2. Cycle1FillZBufferTriangle pattern: SetOtherModes = 0x2F002830_80000070
    //    (OneCycle, force_blend = 0, blend_m1a_0 = 2 = BLEND_COLOR, image_read_en=1, z_upd=1, z_cmp=1).
    let make_fill_z_tri = |z18: u64| -> [u64; 6] {
        let w0 = ((rdp_cmd::FILL_ZBUF_TRIANGLE as u64) << 56)
            | (1u64 << 55) // lft=1
            | ((14u64 << 2) << 32)
            | ((14u64 << 2) << 16)
            | (2u64 << 2);
        let w1 = 14u64 << 48;
        let w2 = 2u64 << 48;
        let w3 = (2u64 << 48) | 0x0001_0000;
        let z_raw = (z18 << 13) as u32;
        [w0, w1, w2, w3, (z_raw as u64) << 32, 0]
    };
    let z_setup: [u64; 2] = [
        0x2F00_2830_8000_0070,
        ((rdp_cmd::SET_BLEND_COLOR as u64) << 56) | 0xFF00_00FF, // Red (near)
    ];
    rcp.execute_rdp_commands(&z_setup, &mut mem);
    rcp.execute_rdp_commands(&make_fill_z_tri(0x08000), &mut mem);
    // Overlapping farther green triangle must be rejected by Z-compare.
    rcp.execute_rdp_commands(
        &[((rdp_cmd::SET_BLEND_COLOR as u64) << 56) | 0x00FF_00FF],
        &mut mem,
    );
    rcp.execute_rdp_commands(&make_fill_z_tri(0x28000), &mut mem);
    assert_eq!(mem.read_u32_be(0x4000 + (10 * 16 + 4) * 4), 0xFF00_00FF);

    // 3. Verify m1a_0 = 3 (FOG_COLOR) and m1a_0 = 1 (MEM_RGB) with force_blend = 0.
    let fog_cmds: [u64; 3] = [
        0x2F00_2830_C000_0000, // m1a_0 = 3 (FOG_COLOR)
        ((rdp_cmd::SET_FOG_COLOR as u64) << 56) | 0x1234_56FF,
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56)
            | ((15u64 << 2) << 44)
            | ((15u64 << 2) << 32)
            | ((12u64 << 2) << 12)
            | (12u64 << 2),
    ];
    rcp.execute_rdp_commands(&fog_cmds, &mut mem);
    assert_eq!(mem.read_u32_be(0x4000 + (13 * 16 + 13) * 4), 0x1234_56FF);

    // m1a_0 = 1 (MEM_RGB) preserves existing framebuffer color 0x1234_56FF!
    let mem_cmds: [u64; 2] = [
        0x2F00_2830_4000_0000, // m1a_0 = 1 (MEM_RGB), force_blend = 0, image_read_en = 0
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56)
            | ((15u64 << 2) << 44)
            | ((15u64 << 2) << 32)
            | ((12u64 << 2) << 12)
            | (12u64 << 2),
    ];
    rcp.execute_rdp_commands(&mem_cmds, &mut mem);
    assert_eq!(mem.read_u32_be(0x4000 + (13 * 16 + 13) * 4), 0x1234_56FF);
}

#[test]
fn rdp_fill_triangle_supports_cycle_type_fill_striped_and_scissor() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);
    rcp.begin_frame();

    // Striped 16-bit fill color: even x = Red (0xF801), odd x = Green (0x07C1).
    // Scissor restricts x to [4, 12), y to [4, 14).
    let setup: [u64; 4] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (15 << 32) | 0x4000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56)
            | ((4u64 << 2) << 44)
            | ((4u64 << 2) << 32)
            | ((12u64 << 2) << 12)
            | (14u64 << 2),
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (3u64 << 52), // CycleType::Fill
        ((rdp_cmd::SET_FILL_COLOR as u64) << 56) | 0xF801_07C1,
    ];
    // FillTriangle spanning y=2..15, x=2..(2 + (y-2)) so scissor clips top/left/right edges.
    let tri: [u64; 4] = [
        ((rdp_cmd::FILL_TRIANGLE as u64) << 56)
            | (1u64 << 55) // lft = 1
            | ((15u64 << 2) << 32)
            | ((15u64 << 2) << 16)
            | (2u64 << 2),
        15u64 << 48,
        2u64 << 48,
        (2u64 << 48) | 0x0001_0000,
    ];
    rcp.execute_rdp_commands(&setup, &mut mem);
    rcp.execute_rdp_commands(&tri, &mut mem);

    // Inside both triangle and scissor at y=10 (x span 2..=10, scissored to 4..=10):
    assert_eq!(mem.read_u16_be(0x4000 + (10 * 16 + 4) * 2), 0xF801); // even x -> hi16 (Red)
    assert_eq!(mem.read_u16_be(0x4000 + (10 * 16 + 5) * 2), 0x07C1); // odd x -> lo16 (Green)
    assert_eq!(mem.read_u16_be(0x4000 + (10 * 16 + 6) * 2), 0xF801); // even x -> hi16 (Red)
    // Clipped by scissor (x=3 < sc_min_x=4, y=3 < sc_min_y=4, y=14 >= sc_max_y=14):
    assert_eq!(mem.read_u16_be(0x4000 + (10 * 16 + 3) * 2), 0x0000);
    assert_eq!(mem.read_u16_be(0x4000 + (3 * 16 + 4) * 2), 0x0000);
    assert_eq!(mem.read_u16_be(0x4000 + (14 * 16 + 6) * 2), 0x0000);

    // Verify HLE frame recorded the FillTriangle using fill_color (Red from hi16), not default white!
    assert_eq!(rcp.frame.vertices.len(), 3);
    assert!(rcp.frame.vertices[0].color[0] > 0.95);
    assert!(rcp.frame.vertices[0].color[1] < 0.05);
    assert!(rcp.frame.vertices[0].color[2] < 0.05);
}

#[test]
fn wgp1_stale_primary_fb_remaps_to_rt0_and_preserves_zbuf_origin() {
    // Case 1: Frame 0 with stale primary_fb_addr == 0 (VI_ORIGIN not written before draws).
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(256 * 1024);
    rcp.set_primary_fb_addr(0);
    rcp.begin_frame();

    // Clear Z-buffer at 0x20000, then draw color scene to 0x10000 (SetZImage set mid-frame).
    let cmds: [u64; 8] = [
        ((rdp_cmd::SET_Z_IMAGE as u64) << 56) | 0x20000,
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (319 << 32) | 0x20000,
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (3u64 << 52),
        ((rdp_cmd::SET_FILL_COLOR as u64) << 56) | 0xFFFC_FFFC,
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32),
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (319 << 32) | 0x10000,
        ((rdp_cmd::SET_FILL_COLOR as u64) << 56) | 0xF801_F801,
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32),
    ];
    rcp.execute_rdp_commands(&cmds, &mut mem);

    let mut buf = GpuCommandBuffer::with_capacity(4096);
    rcp.emit_gpu_commands(&mut buf, ShaderPipelineId::Present2D);

    let mut pass_rts = Vec::new();
    let mut saw_z_set_color_image = false;
    for cmd in buf.iter() {
        match cmd.opcode {
            GpuCommandOpcode::BeginPass => {
                let rt_id = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                pass_rts.push(rt_id);
            }
            GpuCommandOpcode::SetUniforms => {
                let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                if slot == N64_COMPUTE_LLE_UNIFORM_SLOT {
                    let data = &cmd.payload[8..];
                    let hdr = N64ComputeLleHeader::from_le_bytes(data).unwrap();
                    assert_eq!(hdr.zb_origin, 0x20000);
                    assert_eq!(hdr.fb_origin, 0x10000);
                    // Verify SetColorImage(0x20000) is preserved verbatim in "RDP1" payload.
                    for i in 0..hdr.cmd_count as usize {
                        let off = N64_COMPUTE_LLE_HEADER_BYTES + i * 8;
                        let hi = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                        let lo = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
                        if ((hi >> 24) & 0x3F) == rdp_cmd::SET_COLOR_IMAGE as u32
                            && (lo & RDRAM_ADDR_MASK) == 0x20000
                        {
                            saw_z_set_color_image = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Primary framebuffer 0x10000 MUST have been remapped to render_target_id = 0!
    assert!(pass_rts.contains(&0), "expected primary pass rt_id=0, got {pass_rts:?}");
    assert!(saw_z_set_color_image, "expected SetColorImage(0x20000) preserved in RDP1");

    // Case 2: Double-buffered frame where primary_fb_addr still points at frontbuffer A (0x10000)
    // while all non-Z draws target backbuffer B (0x30000).
    rcp.set_primary_fb_addr(0x10000);
    rcp.begin_frame();
    let dbl_cmds: [u64; 3] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (319 << 32) | 0x30000,
        ((rdp_cmd::SET_FILL_COLOR as u64) << 56) | 0x07C1_07C1,
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56) | ((64u64 << 2) << 44) | ((64u64 << 2) << 32),
    ];
    rcp.execute_rdp_commands(&dbl_cmds, &mut mem);
    rcp.emit_gpu_commands(&mut buf, ShaderPipelineId::Present2D);

    let dbl_rts: Vec<u32> = buf
        .iter()
        .filter(|c| c.opcode == GpuCommandOpcode::BeginPass)
        .map(|c| u32::from_le_bytes(c.payload[0..4].try_into().unwrap()))
        .collect();
    assert_eq!(dbl_rts, vec![0]);
}

#[test]
fn wgp1_multi_snapshot_tmem_markers_dedup_fallback_and_cap() {
    let mut rcp = Rcp::new();
    let mut mem = FlatRdram::new(64 * 1024);
    rcp.set_primary_fb_addr(0x4000);
    rcp.begin_frame();

    // Texture A at 0x1000 (Red 0xF801), Texture B at 0x2000 (Blue 0x003F).
    for i in 0..4u32 {
        mem.write_u16_be(0x1000 + i * 2, 0xF801);
        mem.write_u16_be(0x2000 + i * 2, 0x003F);
    }

    // Load A -> draw -> Load B -> draw -> Load A again (must deduplicate to snap 0!).
    let cmds: [u64; 19] = [
        ((rdp_cmd::SET_COLOR_IMAGE as u64) << 56) | (2 << 51) | (31 << 32) | 0x4000,
        ((rdp_cmd::SET_SCISSOR as u64) << 56) | ((32u64 << 2) << 12) | (32u64 << 2),
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (2u64 << 52), // Copy mode
        // Load A (snap 0)
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (1 << 32) | 0x1000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12) | (1u64 << 2),
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56) | ((1u64 << 2) << 44) | ((1u64 << 2) << 32),
        ((4u64 << 10) << 16) | (1u64 << 10),
        // Load B (snap 1)
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (1 << 32) | 0x2000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12) | (1u64 << 2),
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56)
            | ((5u64 << 2) << 44)
            | ((1u64 << 2) << 32)
            | ((4u64 << 2) << 12),
        ((4u64 << 10) << 16) | (1u64 << 10),
        // Reload A (dedups to snap 0!)
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (1 << 32) | 0x1000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
        ((rdp_cmd::LOAD_TILE as u64) << 56) | ((1u64 << 2) << 12) | (1u64 << 2),
        ((rdp_cmd::TEXTURE_RECTANGLE as u64) << 56)
            | ((9u64 << 2) << 44)
            | ((1u64 << 2) << 32)
            | ((8u64 << 2) << 12),
        ((4u64 << 10) << 16) | (1u64 << 10),
        (rdp_cmd::SYNC_FULL as u64) << 56,
    ];
    rcp.execute_rdp_commands(&cmds, &mut mem);
    assert_eq!(rcp.rdp.tmem_snapshots.len(), 2);

    let mut buf = GpuCommandBuffer::with_capacity(16384);
    rcp.emit_gpu_commands(&mut buf, ShaderPipelineId::Present2D);

    let mut markers = Vec::new();
    let mut slot5_bytes = Vec::new();
    for cmd in buf.iter() {
        if cmd.opcode == GpuCommandOpcode::SetUniforms {
            let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
            let data = &cmd.payload[8..];
            if slot == N64_COMPUTE_LLE_UNIFORM_SLOT {
                let hdr = N64ComputeLleHeader::from_le_bytes(data).unwrap();
                assert_eq!(hdr.cmd_count, 19 + 3);
                for i in 0..hdr.cmd_count as usize {
                    let off = N64_COMPUTE_LLE_HEADER_BYTES + i * 8;
                    let hi = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    let lo = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
                    if (hi >> 16) == (N64_TMEM_SELECT_NOP_HI_TAG >> 16)
                        && lo == N64_TMEM_SELECT_NOP_LO_MAGIC
                    {
                        markers.push(hi & 0xFFFF);
                    }
                }
            } else if slot == N64_COMPUTE_TMEM_UNIFORM_SLOT {
                slot5_bytes = data.to_vec();
            }
        }
    }
    assert_eq!(markers, vec![0, 1, 0]);
    assert_eq!(slot5_bytes.len(), 2 * TMEM_BYTES);
    // Snapshot 0 starts with Red 0xF801, Snapshot 1 starts with Blue 0x003F.
    assert_eq!(&slot5_bytes[0..2], &[0xF8, 0x01]);
    assert_eq!(&slot5_bytes[TMEM_BYTES..TMEM_BYTES + 2], &[0x00, 0x3F]);

    // Backward-compat check: frame with K == 0 snapshots (no Load* cmds) still emits 4096 B Slot 5.
    rcp.begin_frame();
    let fill_only: [u64; 3] = [
        ((rdp_cmd::SET_OTHER_MODES as u64) << 56) | (3u64 << 52),
        ((rdp_cmd::SET_FILL_COLOR as u64) << 56) | 0xFFFF_FFFF,
        ((rdp_cmd::FILL_RECTANGLE as u64) << 56) | ((4u64 << 2) << 44) | ((4u64 << 2) << 32),
    ];
    rcp.execute_rdp_commands(&fill_only, &mut mem);
    assert!(rcp.rdp.tmem_snapshots.is_empty());
    rcp.emit_gpu_commands(&mut buf, ShaderPipelineId::Present2D);
    let fallback_slot5_len = buf
        .iter()
        .find_map(|c| {
            if c.opcode == GpuCommandOpcode::SetUniforms
                && u32::from_le_bytes(c.payload[0..4].try_into().unwrap())
                    == N64_COMPUTE_TMEM_UNIFORM_SLOT
            {
                Some(c.payload.len() - 8)
            } else {
                None
            }
        })
        .expect("expected Slot 5 even when K == 0");
    assert_eq!(fallback_slot5_len, TMEM_BYTES);

    // Verify LoadTlut and LoadBlock also emit locked "TMEM" Nop markers immediately after them.
    rcp.begin_frame();
    let tlut_and_block: [u64; 6] = [
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (3 << 32) | 0x1000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (256u64 << 32) | (1u64 << 24),
        ((rdp_cmd::LOAD_TLUT as u64) << 56) | (1u64 << 24) | ((3u64 << 2) << 12),
        ((rdp_cmd::SET_TEXTURE_IMAGE as u64) << 56) | (2 << 51) | (3 << 32) | 0x2000,
        ((rdp_cmd::SET_TILE as u64) << 56) | (2 << 51) | (1 << 41),
        ((rdp_cmd::LOAD_BLOCK as u64) << 56) | (3u64 << 12) | 2048u64,
    ];
    rcp.execute_rdp_commands(&tlut_and_block, &mut mem);
    assert_eq!(rcp.rdp.tmem_snapshots.len(), 2);
    assert_eq!(rcp.rdp.recorded_cmds.len(), 8);
    assert_eq!(rcp.rdp.recorded_cmds[3], encode_tmem_select_nop(0));
    assert_eq!(rcp.rdp.recorded_cmds[7], encode_tmem_select_nop(1));

    // Cap check: inserting > 128 unique TMEM states caps at MAX_TMEM_SNAPSHOTS (128).
    rcp.begin_frame();
    for i in 0..(MAX_TMEM_SNAPSHOTS + 10) {
        rcp.rdp.tmem.data[0] = (i & 0xFF) as u8;
        rcp.rdp.tmem.data[1] = ((i >> 8) & 0xFF) as u8;
        let idx = rcp.rdp.capture_tmem_snapshot();
        assert!((idx as usize) < MAX_TMEM_SNAPSHOTS);
    }
    assert_eq!(rcp.rdp.tmem_snapshots.len(), MAX_TMEM_SNAPSHOTS);
}
