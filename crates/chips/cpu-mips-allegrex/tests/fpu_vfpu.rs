// SPDX-License-Identifier: MIT
//! Tier 1 COP1 FPU and COP2 VFPU (prefixes, matrices, vector/math/memory/RNG) tests.

mod common;

use common::*;
use wasmulator_cpu_mips_allegrex::vfpu::vcr;
use wasmulator_cpu_mips_allegrex::{AllegrexCpu, BusMips};

fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn cop1_fpu_arithmetic_conversions_comparisons_and_branches() {
    let mut bus = TestBus::default();
    bus.write32(0x4000, 3.5f32.to_bits());
    bus.write32(0x4004, (-2.25f32).to_bits());

    let prog = [
        addiu(8, 0, 0x4000),
        lwc1(1, 0, 8),          // $f1 = 3.5
        lwc1(2, 4, 8),          // $f2 = -2.25
        cop1_s(0x00, 3, 1, 2),  // add.s $f3 = 1.25
        cop1_s(0x01, 4, 1, 2),  // sub.s $f4 = 5.75
        cop1_s(0x02, 5, 1, 2),  // mul.s $f5 = -7.875
        cop1_s(0x03, 6, 1, 2),  // div.s $f6 = 3.5 / -2.25
        cop1_s(0x05, 7, 2, 0),  // abs.s $f7 = +2.25
        cop1_s(0x04, 8, 7, 0),  // sqrt.s $f8 = 1.5
        cop1_s(0x07, 9, 8, 0),  // neg.s $f9 = -1.5
        cop1_s(0x06, 10, 9, 0), // mov.s $f10 = -1.5
        // Conversions
        cop1_s(0x0C, 11, 1, 0), // round.w.s(3.5) = 4 (ties to even!)
        cop1_s(0x0D, 12, 2, 0), // trunc.w.s(-2.25) = -2
        cop1_s(0x0E, 13, 2, 0), // ceil.w.s(-2.25) = -2
        cop1_s(0x0F, 14, 2, 0), // floor.w.s(-2.25) = -3
        cvt_s_w(15, 14),        // cvt.s.w(-3) = -3.0
        // Set FCR31 rounding mode = 3 (floor) and test cvt.w.s
        addiu(9, 0, 3),
        ctc1(9, 31),
        cop1_s(0x24, 16, 2, 0), // cvt.w.s(-2.25, RM=floor) = -3
        // Compare c.lt.s($f2, $f1) -> true (-2.25 < 3.5)
        cop1_s(0x34, 0, 2, 1), // c.olt.s -> C = 1
        cfc1(10, 31),          // $t2 = FCR31
        // movt / movf + movn.s / movz.s
        addiu(11, 0, 0x123),
        addiu(12, 0, 0x456),
        movt(13, 11),            // C == 1 -> $t5 = 0x123
        movf(13, 12),            // C == 1 -> ignored
        cop1_s(0x13, 17, 1, 11), // movn.s $f17, $f1, $t3(!=0) -> 3.5
        cop1_s(0x12, 18, 2, 0),  // movz.s $f18, $f2, $zero(==0) -> -2.25
        swc1(3, 8, 8),           // mem[0x4008] = 1.25
        // Branch-likely bc1fl (not taken since C==1) -> nullifies delay slot!
        bc1fl(2),
        addiu(14, 0, 999), // NULLIFIED!
        // Branch bc1t (taken since C==1) -> delay slot executes, skips addiu 16!
        bc1t(2),
        addiu(15, 0, 777), // EXECUTED!
        addiu(16, 0, 888), // skipped
        mfc1(17, 11),      // $s1 = 4
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    cpu.step_block(&mut bus, 32);

    assert_eq!(cpu.fpu().read_f32(3), 1.25);
    assert_eq!(cpu.fpu().read_f32(4), 5.75);
    assert_eq!(cpu.fpu().read_f32(5), -7.875);
    assert!(approx_eq(cpu.fpu().read_f32(6), 3.5 / -2.25, 1e-6));
    assert_eq!(cpu.fpu().read_f32(7), 2.25);
    assert_eq!(cpu.fpu().read_f32(8), 1.5);
    assert_eq!(cpu.fpu().read_f32(9), -1.5);
    assert_eq!(cpu.fpu().read_f32(10), -1.5);
    assert_eq!(cpu.fpu().read_bits(11) as i32, 4);
    assert_eq!(cpu.fpu().read_bits(12) as i32, -2);
    assert_eq!(cpu.fpu().read_bits(13) as i32, -2);
    assert_eq!(cpu.fpu().read_bits(14) as i32, -3);
    assert_eq!(cpu.fpu().read_f32(15), -3.0);
    assert_eq!(cpu.fpu().read_bits(16) as i32, -3);
    assert!(cpu.fpu().cond());
    assert_ne!(cpu.gpr(10) & (1 << 23), 0);
    assert_eq!(cpu.gpr(13), 0x123);
    assert_eq!(cpu.fpu().read_f32(17), 3.5);
    assert_eq!(cpu.fpu().read_f32(18), -2.25);
    assert_eq!(bus.read32(0x4008), 1.25f32.to_bits());
    assert_eq!(cpu.gpr(14), 0);
    assert_eq!(cpu.gpr(15), 777);
    assert_eq!(cpu.gpr(16), 0);
    assert_eq!(cpu.gpr(17), 4);
}

#[test]
fn vfpu_prefixes_swizzle_neg_abs_const_sat_mask_and_autoclear() {
    let mut bus = TestBus::default();
    let c000 = vfpu_col(0, 0, 0);
    let c010 = vfpu_col(0, 1, 0);
    let c020 = vfpu_col(0, 2, 0);
    let c030 = vfpu_col(0, 3, 0);

    // PFXS: lane0 = |y| (swz=1, abs=1), lane1 = -x (swz=0, neg=1),
    //       lane2 = const 2.0 (cst=1, abs=0, swz=2), lane3 = -const 0.5 (cst=1, abs=0, swz=3, neg=1)
    let pfxs_val: u32 = 1
        | (2 << 4)
        | (3 << 6)
        | (1 << 8)   // abs lane 0
        | (1 << 14)  // cst lane 2
        | (1 << 15)  // cst lane 3
        | (1 << 17)  // neg lane 1
        | (1 << 19); // neg lane 3

    // PFXD: lane0 sat [0,1] (1), lane1 sat [-1,1] (3), lane2 no sat (0), lane3 MASKED (bit 11)!
    let pfxd_val: u32 = 1 | (3 << 2) | (1 << 11);

    let prog = [
        vpfxs(pfxs_val),
        vpfxd(pfxd_val),
        vfpu0(0, 4, c020, c000, c010), // vadd.q C020, C000, C010 with prefixes!
        // Next op MUST NOT have prefixes active (auto-cleared!):
        vfpu0(0, 4, c030, c000, c010), // plain vadd.q C030, C000, C010
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    // C000 = [2.0, -3.0, 10.0, 20.0]
    // C010 = [-0.5, 0.5, 1.0, 1.0]
    // C020 pre-seeded = [9.0, 9.0, 9.0, 99.0]
    cpu.vfpu_mut().write_vec_bits(
        c000 as u8,
        4,
        [
            2.0f32.to_bits(),
            (-3.0f32).to_bits(),
            10.0f32.to_bits(),
            20.0f32.to_bits(),
        ],
        [false; 4],
    );
    cpu.vfpu_mut().write_vec_bits(
        c010 as u8,
        4,
        [
            (-0.5f32).to_bits(),
            0.5f32.to_bits(),
            1.0f32.to_bits(),
            1.0f32.to_bits(),
        ],
        [false; 4],
    );
    cpu.vfpu_mut().write_vec_bits(
        c020 as u8,
        4,
        [
            9.0f32.to_bits(),
            9.0f32.to_bits(),
            9.0f32.to_bits(),
            99.0f32.to_bits(),
        ],
        [false; 4],
    );

    cpu.step_block(&mut bus, prog.len() as u32);

    // Expected C020:
    // lane0: |(-3.0)| + (-0.5) = 2.5 -> sat[0,1] = 1.0
    // lane1: -(2.0) + 0.5 = -1.5 -> sat[-1,1] = -1.0
    // lane2: 2.0 + 1.0 = 3.0 -> no sat = 3.0
    // lane3: MASKED -> retains 99.0!
    let c2 = cpu.vfpu().read_vec_bits(c020 as u8, 4).map(f32::from_bits);
    assert_eq!(c2, [1.0, -1.0, 3.0, 99.0]);

    // Expected C030 (prefixes auto-cleared!): plain C000 + C010 = [1.5, -2.5, 11.0, 21.0]
    let c3 = cpu.vfpu().read_vec_bits(c030 as u8, 4).map(f32::from_bits);
    assert_eq!(c3, [1.5, -2.5, 11.0, 21.0]);
    assert!(!cpu.vfpu().pfxs_enabled);
    assert!(!cpu.vfpu().pfxd_enabled);
}

#[test]
fn vfpu_matrices_vmmul_vtfm4_vhtfm4_vdot_vcrs_vcrsp_and_memory_ops() {
    let mut bus = TestBus::default();

    // Load a translation+scale 4x4 matrix into M000 via lv.q (column-major):
    // col0 = [2, 0, 0, 0], col1 = [0, 3, 0, 0], col2 = [0, 0, 4, 0], col3 = [10, 20, 30, 1]
    let mat_a: [f32; 16] = [
        2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 10.0, 20.0, 30.0, 1.0,
    ];
    for (i, &f) in mat_a.iter().enumerate() {
        bus.write32(0x4000 + (i as u32) * 4, f.to_bits());
    }
    // Unaligned vector at 0x4104 = [1.0, 2.0, 3.0, 1.0]
    for (i, &f) in [1.0f32, 2.0, 3.0, 1.0].iter().enumerate() {
        bus.write32(0x4104 + (i as u32) * 4, f.to_bits());
    }

    let m0 = vfpu_mtx(0);
    let m1 = vfpu_mtx(1);
    let m2 = vfpu_mtx(2);
    let c300 = vfpu_col(3, 0, 0);
    let c310 = vfpu_col(3, 1, 0);
    let c320 = vfpu_col(3, 2, 0);
    let c330 = vfpu_col(3, 3, 0);

    let prog = [
        addiu(8, 0, 0x4000),
        lvq(vfpu_col(0, 0, 0), 0, 8),
        lvq(vfpu_col(0, 1, 0), 16, 8),
        lvq(vfpu_col(0, 2, 0), 32, 8),
        lvq(vfpu_col(0, 3, 0), 48, 8),
        // Unaligned load of [1, 2, 3, 1] at 0x4104 into C300 via lvl.q + lvr.q
        addiu(9, 0, 0x4104),
        lvlq(c300, 12, 9),
        lvrq(c300, 0, 9),
        // vtfm4.q C310, M000, C300 -> [2*1+10, 3*2+20, 4*3+30, 1] = [12, 26, 42, 1]
        vfpu6(3, 4, c310, m0, c300),
        // vhtfm4.q C320, M000, C300.t -> same [12, 26, 42, 1] using implicit w=1!
        vfpu6(3, 3, c320, m0, c300),
        // Build M100 = identity, scale by 2.0 via vmscl, then M200 = M000 * M100 (vs ^ 0x20!)
        vfpu6(7, 4, m1, 0, 0x03),             // vmidt.q M100
        viim(vfpu_s(4, 0, 0), 2),             // S400 = 2.0
        vfpu6(4, 4, m1, m1, vfpu_s(4, 0, 0)), // vmscl.q M100, M100, S400 (2*I)
        vfpu6(0, 4, m2, m0 ^ 0x20, m1),       // vmmul.q M200, M000, M100
        // vdot.q S401, C310, C300 = 12*1 + 26*2 + 42*3 + 1*1 = 191
        vfpu1(1, 4, vfpu_s(4, 0, 1), c310, c300),
        // Full 3D cross product vcrsp.t: [1,0,0] x [0,1,0] = [0,0,1]
        vfpu4(0x00, 0x03, 4, vfpu_col(5, 0, 0), 0), // vidt.q C500 = [1,0,0,0]
        vfpu4(0x00, 0x03, 4, vfpu_col(5, 1, 0), 0), // vidt.q C510 = [0,1,0,0]
        vfpu6(
            5,
            3,
            vfpu_col(5, 2, 0),
            vfpu_col(5, 0, 0),
            vfpu_col(5, 1, 0),
        ), // vcrsp.t
        // Partial cross vcrs.t on [2,3,4] and [5,6,7] -> [3*7, 4*5, 2*6] = [21, 20, 12]
        // Store C310 unaligned to 0x4208 via svl.q + svr.q, and verify sv.q / lv.s / sv.s
        addiu(10, 0, 0x4208),
        svlq(c310, 12, 10),
        svrq(c310, 0, 10),
        svq(c320, 0x30, 8),            // sv.q -> 0x4030
        svs(vfpu_s(4, 0, 1), 0x40, 8), // sv.s S401 -> 0x4040
        lvs(vfpu_s(4, 0, 2), 0x40, 8), // lv.s S402 <- 0x4040
        // Move to GPR via mfv
        mfv(11, vfpu_s(4, 0, 2)),
        // Store C310 to C330 via vmov
        vfpu4(0x00, 0x00, 4, c330, c310),
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(
        cpu.vfpu().read_vec_bits(c300 as u8, 4).map(f32::from_bits),
        [1.0, 2.0, 3.0, 1.0]
    );
    assert_eq!(
        cpu.vfpu().read_vec_bits(c310 as u8, 4).map(f32::from_bits),
        [12.0, 26.0, 42.0, 1.0]
    );
    assert_eq!(
        cpu.vfpu().read_vec_bits(c320 as u8, 4).map(f32::from_bits),
        [12.0, 26.0, 42.0, 1.0]
    );
    // M200 = M000 * (2*I) = 2 * M000
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(2, 0, 0) as u8, 4)
            .map(f32::from_bits),
        [4.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(2, 3, 0) as u8, 4)
            .map(f32::from_bits),
        [20.0, 40.0, 60.0, 2.0]
    );
    assert_eq!(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(4, 0, 1) as u8)),
        191.0
    );
    assert_eq!(f32::from_bits(cpu.gpr(11)), 191.0);
    assert_eq!(
        &cpu.vfpu()
            .read_vec_bits(vfpu_col(5, 2, 0) as u8, 3)
            .map(f32::from_bits)[..3],
        &[0.0, 0.0, 1.0]
    );
    // Verify unaligned svl.q/svr.q at 0x4208..0x4218
    assert_eq!(f32::from_bits(bus.read32(0x4208)), 12.0);
    assert_eq!(f32::from_bits(bus.read32(0x420C)), 26.0);
    assert_eq!(f32::from_bits(bus.read32(0x4210)), 42.0);
    assert_eq!(f32::from_bits(bus.read32(0x4214)), 1.0);
    assert_eq!(
        cpu.vfpu().read_vec_bits(c330 as u8, 4).map(f32::from_bits),
        [12.0, 26.0, 42.0, 1.0]
    );
}

#[test]
fn vfpu_vcmp_vcmov_bvt_math_trig_cvt_sort_bfy_rng() {
    let mut bus = TestBus::default();
    let c000 = vfpu_col(0, 0, 0);
    let c010 = vfpu_col(0, 1, 0);
    let c020 = vfpu_col(0, 2, 0);
    let c100 = vfpu_col(1, 0, 0);
    let c110 = vfpu_col(1, 1, 0);
    let c120 = vfpu_col(1, 2, 0);

    let prog = [
        // vcmp.q LT, C000, C010 -> lanes [1<2(T), 5<3(F), 4<4(F), -1<0(T)] => CC = 0b01_1001 (any=1, all=0)
        vfpu3(0, 4, 2, c000, c010),
        mfvc(8, vcr::CC as u32),
        // Per-lane vcmovt.q C020, C000, 6 -> copies lanes 0 & 3 only!
        vfpu4(0x15, 6, 4, c020, c000),
        // Math: vsin(1.0)=1.0, vcos(1.0)=0.0, vexp2(3.0)=8.0, vlog2(8.0)=3.0, vasin(1.0)=1.0
        vfpu4(0x00, 0x12, 4, c100, vfpu_col(2, 0, 0)), // vsin.q
        vfpu4(0x00, 0x13, 4, c110, vfpu_col(2, 0, 0)), // vcos.q
        vfpu4(0x00, 0x14, 1, vfpu_s(3, 0, 0), vfpu_s(2, 1, 0)), // vexp2.s(3.0) = 8.0
        vfpu4(0x00, 0x15, 1, vfpu_s(3, 0, 1), vfpu_s(3, 0, 0)), // vlog2.s(8.0) = 3.0
        vfpu4(0x00, 0x17, 1, vfpu_s(3, 0, 2), vfpu_s(2, 0, 1)), // vasin.s(1.0) = 1.0
        vfpu4(0x00, 0x11, 1, vfpu_s(3, 0, 3), vfpu_s(2, 1, 1)), // vrsq.s(4.0) = 0.5
        // Conversions: vf2iz.q (scale 2: *4 then trunc) & vi2f.q (scale 2: /4)
        vfpu4(0x11, 2, 4, c120, c000),
        vfpu4(0x14, 2, 4, vfpu_col(1, 3, 0), c120),
        // Constants: vcst.s PI (9), vfim.s (1.5 in f16 = 0x3E00)
        vfpu4(0x03, 9, 1, vfpu_s(3, 1, 0), 0),
        vfim(vfpu_s(3, 1, 1), 0x3E00),
        // Butterfly vbfy1.q & vfad.q & vavg.q & vsrt1.q
        vfpu4(0x02, 0x02, 4, vfpu_col(4, 0, 0), c000),
        vfpu4(0x02, 0x06, 4, vfpu_s(4, 1, 0), c000), // vfad.q = 1+5+4-1 = 9
        vfpu4(0x02, 0x07, 4, vfpu_s(4, 1, 1), c000), // vavg.q = 2.25
        vfpu4(0x02, 0x08, 4, vfpu_col(4, 2, 0), c000), // vsrt1.q = [1, 5, -1, 4]
        // vrot.q [c, s, 0, 0] with angle 1.0 -> [0, 1, 0, 0] (cos_idx=0, sin_idx=1 -> imm5=0x04)
        vfpu6(7, 4, vfpu_col(4, 3, 0), vfpu_s(2, 0, 1), 0x20 | 0x04),
        // RNG: vrnds, vrndf1, vrndf2
        vfpu4(0x01, 0x00, 1, 0, vfpu_s(2, 1, 0)),
        vfpu4(0x01, 0x02, 4, vfpu_col(5, 0, 0), 0),
        vfpu4(0x01, 0x03, 4, vfpu_col(5, 1, 0), 0),
        // bvt 4 (CC.any == 1) -> taken, skips addiu 10!
        bvt(4, 2),
        addiu(9, 0, 11),
        addiu(10, 0, 22), // skipped!
        addiu(11, 0, 33),
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    cpu.vfpu_mut().write_vec_bits(
        c000 as u8,
        4,
        [
            1.0f32.to_bits(),
            5.0f32.to_bits(),
            4.0f32.to_bits(),
            (-1.0f32).to_bits(),
        ],
        [false; 4],
    );
    cpu.vfpu_mut().write_vec_bits(
        c010 as u8,
        4,
        [
            2.0f32.to_bits(),
            3.0f32.to_bits(),
            4.0f32.to_bits(),
            0.0f32.to_bits(),
        ],
        [false; 4],
    );
    cpu.vfpu_mut()
        .write_vec_bits(c020 as u8, 4, [99.0f32.to_bits(); 4], [false; 4]);
    // C200 = [0.0, 1.0, 2.0, 3.0] quadrants
    cpu.vfpu_mut().write_vec_bits(
        vfpu_col(2, 0, 0) as u8,
        4,
        [
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            2.0f32.to_bits(),
            3.0f32.to_bits(),
        ],
        [false; 4],
    );
    cpu.vfpu_mut()
        .write_s_bits(vfpu_s(2, 1, 0) as u8, 3.0f32.to_bits());
    cpu.vfpu_mut()
        .write_s_bits(vfpu_s(2, 1, 1) as u8, 4.0f32.to_bits());

    cpu.step_block(&mut bus, 24);

    assert_eq!(cpu.gpr(8), 0b01_1001);
    assert_eq!(
        cpu.vfpu().read_vec_bits(c020 as u8, 4).map(f32::from_bits),
        [1.0, 99.0, 99.0, -1.0]
    );
    // vsin([0, 1, 2, 3]) == [0, 1, 0, -1]; vcos([0, 1, 2, 3]) == [1, 0, -1, 0]
    let sinv = cpu.vfpu().read_vec_bits(c100 as u8, 4).map(f32::from_bits);
    let cosv = cpu.vfpu().read_vec_bits(c110 as u8, 4).map(f32::from_bits);
    assert!(
        approx_eq(sinv[0], 0.0, 1e-6)
            && approx_eq(sinv[1], 1.0, 1e-6)
            && approx_eq(sinv[2], 0.0, 1e-6)
            && approx_eq(sinv[3], -1.0, 1e-6)
    );
    assert!(
        approx_eq(cosv[0], 1.0, 1e-6)
            && approx_eq(cosv[1], 0.0, 1e-6)
            && approx_eq(cosv[2], -1.0, 1e-6)
            && approx_eq(cosv[3], 0.0, 1e-6)
    );
    assert!(approx_eq(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(3, 0, 0) as u8)),
        8.0,
        1e-5
    ));
    assert!(approx_eq(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(3, 0, 1) as u8)),
        3.0,
        1e-5
    ));
    assert!(approx_eq(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(3, 0, 2) as u8)),
        1.0,
        1e-5
    ));
    assert!(approx_eq(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(3, 0, 3) as u8)),
        0.5,
        1e-6
    ));
    // vf2iz(scale 2) of [1, 5, 4, -1] = [4, 20, 16, -4], vi2f(scale 2) = [1, 5, 4, -1]
    assert_eq!(
        cpu.vfpu().read_vec_bits(c120 as u8, 4).map(|b| b as i32),
        [4, 20, 16, -4]
    );
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(1, 3, 0) as u8, 4)
            .map(f32::from_bits),
        [1.0, 5.0, 4.0, -1.0]
    );
    assert!(approx_eq(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(3, 1, 0) as u8)),
        core::f32::consts::PI,
        1e-6
    ));
    assert_eq!(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(3, 1, 1) as u8)),
        1.5
    );
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(4, 0, 0) as u8, 4)
            .map(f32::from_bits),
        [6.0, -4.0, 3.0, 5.0]
    );
    assert_eq!(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(4, 1, 0) as u8)),
        9.0
    );
    assert_eq!(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(4, 1, 1) as u8)),
        2.25
    );
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(4, 2, 0) as u8, 4)
            .map(f32::from_bits),
        [1.0, 5.0, -1.0, 4.0]
    );
    let rotv = cpu
        .vfpu()
        .read_vec_bits(vfpu_col(4, 3, 0) as u8, 4)
        .map(f32::from_bits);
    assert!(
        approx_eq(rotv[0], 0.0, 1e-6)
            && approx_eq(rotv[1], 1.0, 1e-6)
            && rotv[2] == 0.0
            && rotv[3] == 0.0
    );
    for &x in &cpu
        .vfpu()
        .read_vec_bits(vfpu_col(5, 0, 0) as u8, 4)
        .map(f32::from_bits)
    {
        assert!((1.0..2.0).contains(&x), "vrndf1 out of [1, 2): {x}");
    }
    for &x in &cpu
        .vfpu()
        .read_vec_bits(vfpu_col(5, 1, 0) as u8, 4)
        .map(f32::from_bits)
    {
        assert!((2.0..4.0).contains(&x), "vrndf2 out of [2, 4): {x}");
    }
    assert_eq!(cpu.gpr(9), 11);
    assert_eq!(cpu.gpr(10), 0);
    assert_eq!(cpu.gpr(11), 33);
}

#[test]
fn pure_core_math_accuracy_and_ieee754_edge_cases() {
    use wasmulator_cpu_mips_allegrex::math::{
        asin_quadrant_f32, ceil_f32, cos_quadrant_f32, cvt_f32_to_i32, exp2_f32, f16_to_f32,
        f32_to_f16, floor_f32, log2_f32, round_even_f32, sin_quadrant_f32, sqrt_f32, trunc_f32,
        RoundMode,
    };

    // Ties-to-even rounding edge cases.
    assert_eq!(round_even_f32(0.5).to_bits(), 0.0f32.to_bits());
    assert_eq!(round_even_f32(-0.5).to_bits(), (-0.0f32).to_bits());
    assert_eq!(round_even_f32(1.5), 2.0);
    assert_eq!(round_even_f32(2.5), 2.0);
    assert_eq!(round_even_f32(3.5), 4.0);
    assert_eq!(round_even_f32(-1.5), -2.0);
    assert_eq!(round_even_f32(-2.5), -2.0);
    assert_eq!(trunc_f32(-2.9), -2.0);
    assert_eq!(floor_f32(-2.1), -3.0);
    assert_eq!(ceil_f32(2.1), 3.0);

    // MIPS NaN / overflow saturation in cvt_f32_to_i32.
    assert_eq!(cvt_f32_to_i32(f32::NAN, RoundMode::NearestEven), i32::MAX);
    assert_eq!(cvt_f32_to_i32(f32::INFINITY, RoundMode::Trunc), i32::MAX);
    assert_eq!(
        cvt_f32_to_i32(f32::NEG_INFINITY, RoundMode::Trunc),
        i32::MIN
    );
    assert_eq!(cvt_f32_to_i32(3e9, RoundMode::NearestEven), i32::MAX);
    assert_eq!(cvt_f32_to_i32(-3e9, RoundMode::NearestEven), i32::MIN);

    // `sqrt_f32` matches IEEE 754 `f32::sqrt` bit-for-bit across normal, subnormal & special inputs!
    let samples = [
        0.0f32,
        -0.0,
        1.0,
        2.0,
        3.0,
        0.25,
        1e-38,
        1e-42, // subnormal!
        3.4028234e38,
        f32::INFINITY,
    ];
    for &x in &samples {
        assert_eq!(
            sqrt_f32(x).to_bits(),
            x.sqrt().to_bits(),
            "sqrt_f32 bit mismatch on {x}"
        );
    }
    assert!(sqrt_f32(-1.0).is_nan());
    assert!(sqrt_f32(f32::NAN).is_nan());

    // Transcendentals accuracy check.
    for i in -20..=20 {
        let q = (i as f32) * 0.25;
        let rad = q * core::f32::consts::FRAC_PI_2;
        assert!(approx_eq(sin_quadrant_f32(q), rad.sin(), 1e-6));
        assert!(approx_eq(cos_quadrant_f32(q), rad.cos(), 1e-6));
    }
    for i in -10..=10 {
        let x = (i as f32) * 0.1;
        let expected = x.asin() * core::f32::consts::FRAC_2_PI;
        assert!(approx_eq(asin_quadrant_f32(x), expected, 1e-6));
    }
    for i in -20..=20 {
        let x = (i as f32) * 0.5;
        assert!(approx_eq(
            exp2_f32(x),
            x.exp2(),
            x.exp2().abs() * 1e-6 + 1e-7
        ));
    }
    for i in 1..=32 {
        let x = (i as f32) * 0.37;
        assert!(approx_eq(log2_f32(x), x.log2(), 1e-6));
    }

    // Binary16 half-float round-trip.
    for &v in &[0.0f32, -0.0, 1.0, -2.5, 65504.0, 1.0 / 16384.0] {
        let h = f32_to_f16(v);
        assert_eq!(f16_to_f32(h).to_bits(), v.to_bits());
    }
}

#[test]
fn cop1_fpu_all_comparisons_nan_and_bit_exact_neg_abs_mov() {
    let mut bus = TestBus::default();
    let nan_bits = 0x7FC1_2345u32;
    let neg_zero = 0x8000_0000u32;
    let prog = [
        // Preserve NaN payload & -0.0 through mov.s, abs.s, neg.s
        cop1_s(0x06, 10, 1, 0),  // mov.s $f10, $f1 (NaN payload)
        cop1_s(0x05, 11, 2, 0),  // abs.s $f11, $f2 (-0.0 -> +0.0)
        cop1_s(0x07, 12, 2, 0),  // neg.s $f12, $f2 (-0.0 -> +0.0)
        cop1_s(0x07, 13, 11, 0), // neg.s $f13, $f11 (+0.0 -> -0.0)
        // Unordered NaN comparisons: c.un.s (0x31) -> true, c.eq.s (0x32) -> false, c.ueq.s (0x33) -> true
        cop1_s(0x31, 0, 1, 2),
        cfc1(8, 31),
        cop1_s(0x32, 0, 1, 2),
        cfc1(9, 31),
        cop1_s(0x33, 0, 1, 2),
        cfc1(10, 31),
        // movt.s ($f14 <- $f3 since C==1) and movf.s ($f15 unchanged since C==1)
        cop1_s(0x11, 14, 3, 1), // movt.s
        cop1_s(0x11, 15, 3, 0), // movf.s
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    cpu.fpu_mut().write_bits(1, nan_bits);
    cpu.fpu_mut().write_bits(2, neg_zero);
    cpu.fpu_mut().write_f32(3, 42.0);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.fpu().read_bits(10), nan_bits);
    assert_eq!(cpu.fpu().read_bits(11), 0x0000_0000);
    assert_eq!(cpu.fpu().read_bits(12), 0x0000_0000);
    assert_eq!(cpu.fpu().read_bits(13), 0x8000_0000);
    assert_ne!(cpu.gpr(8) & (1 << 23), 0);
    assert_eq!(cpu.gpr(9) & (1 << 23), 0);
    assert_ne!(cpu.gpr(10) & (1 << 23), 0);
    assert_eq!(cpu.fpu().read_f32(14), 42.0);
    assert_eq!(cpu.fpu().read_bits(15), 0);
}

#[test]
fn vfpu_exhaustive_vector_matrix_sort_bfy_and_unaligned_alignments() {
    let mut bus = TestBus::default();
    let c000 = vfpu_col(0, 0, 0);
    let c010 = vfpu_col(0, 1, 0);
    let c020 = vfpu_col(0, 2, 0);
    let c030 = vfpu_col(0, 3, 0);

    // Test all 4 word alignments of lvl.q/lvr.q and svl.q/svr.q!
    for w_align in 0..4u32 {
        let src = 0x4000 + w_align * 4;
        let dst = 0x4100 + w_align * 4;
        for a in (0x3FF0..0x4130).step_by(4) {
            bus.write32(a, 0xDEAD_BEEF);
        }
        let vals = [11.0f32, 22.0, 33.0, 44.0];
        for (i, &v) in vals.iter().enumerate() {
            bus.write32(src + (i as u32) * 4, v.to_bits());
        }

        let prog = [
            addiu(8, 0, src as i16),
            addiu(9, 0, dst as i16),
            lvlq(vfpu_row(0, 2, 0), 12, 8), // load into ROW R002.q!
            lvrq(vfpu_row(0, 2, 0), 0, 8),
            svlq(vfpu_row(0, 2, 0), 12, 9),
            svrq(vfpu_row(0, 2, 0), 0, 9),
        ];
        bus.load_program(0x1000, &prog);
        let mut cpu = AllegrexCpu::new();
        cpu.set_pc(0x1000);
        cpu.step_block(&mut bus, prog.len() as u32);

        assert_eq!(
            cpu.vfpu()
                .read_vec_bits(vfpu_row(0, 2, 0) as u8, 4)
                .map(f32::from_bits),
            vals,
            "Row lvl.q/lvr.q failed at w_align={w_align}"
        );
        assert_eq!(
            bus.read32(dst - 4),
            0xDEAD_BEEF,
            "before guard corrupted at w_align={w_align}"
        );
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(f32::from_bits(bus.read32(dst + (i as u32) * 4)), v);
        }
        assert_eq!(
            bus.read32(dst + 16),
            0xDEAD_BEEF,
            "after guard corrupted at w_align={w_align}"
        );
    }

    // Test vmmov transpose (E000 -> M100), vtfm2/vhtfm2, vtfm3/vhtfm3, vhdp, vcrs,
    // vbfy2, vsrt2/3/4, vsgn, vmin/vmax, vsat0/1, vrcp/vnrcp/vnsin/vrexp2, vf2in/iu/id, vqmul!
    let prog = [
        // vmmov.q M100, E000 -> transposes M000 into M100!
        vfpu6(7, 4, vfpu_mtx(1), vfpu_emtx(0), 0x00),
        // vhdp.q S200, C000, C010 = C000[0]*C010[0] + C000[1]*C010[1] + C000[2]*C010[2] + 1.0*C010[3]
        vfpu1(4, 4, vfpu_s(2, 0, 0), c000, c010),
        // vcrs.t C210, C000, C010 -> [s1*t2, s2*t0, s0*t1]
        vfpu1(5, 3, vfpu_col(2, 1, 0), c000, c010),
        // vscl.q C220, C000, S200
        vfpu1(2, 4, vfpu_col(2, 2, 0), c000, vfpu_s(2, 0, 0)),
        // vbfy2.q C230, C000 -> [s0+s2, s1+s3, s0-s2, s1-s3]
        vfpu4(0x02, 0x03, 4, vfpu_col(2, 3, 0), c000),
        // vsrt2/3/4 on C000
        vfpu4(0x02, 0x09, 4, vfpu_col(3, 0, 0), c000),
        vfpu4(0x02, 0x0A, 4, vfpu_col(3, 1, 0), c000),
        vfpu4(0x02, 0x0B, 4, vfpu_col(3, 2, 0), c000),
        // vsgn, vsat0, vsat1, vmin, vmax
        vfpu4(0x02, 0x0C, 4, vfpu_col(3, 3, 0), c020),
        vfpu4(0x00, 0x04, 4, vfpu_col(4, 0, 0), c020),
        vfpu4(0x00, 0x05, 4, vfpu_col(4, 1, 0), c020),
        vfpu3(2, 4, vfpu_col(4, 2, 0), c000, c010),
        vfpu3(3, 4, vfpu_col(4, 3, 0), c000, c010),
        // vnrcp, vnsin, vrexp2
        vfpu4(0x00, 0x18, 1, vfpu_s(5, 0, 0), vfpu_s(0, 0, 1)), // -1 / 3.0
        vfpu4(0x00, 0x1A, 1, vfpu_s(5, 0, 1), vfpu_s(0, 0, 0)), // -sin(2.0 * pi/2) = 0
        vfpu4(0x00, 0x1C, 1, vfpu_s(5, 0, 2), vfpu_s(0, 0, 0)), // 2^(-2.0) = 0.25
        // vtfm2.p, vhtfm2.p, vtfm3.t, vhtfm3.t
        vfpu6(1, 2, vfpu_col(6, 0, 0), vfpu_mtx(0), c010), // vtfm2.p
        vfpu6(2, 3, vfpu_col(6, 1, 0), vfpu_mtx(0), c010), // vtfm3.t
        vfpu6(2, 2, vfpu_col(6, 2, 0), vfpu_mtx(0), c010), // vhtfm3.t
        // vqmul.q (identity quaternion [0,0,0,1] * [1,2,3,4] = [1,2,3,4])
        vfpu6(5, 4, vfpu_col(7, 0, 0), c030, c000),
        // vf2in, vf2iu, vf2id on C020 = [-2.5, 0.0, 0.75, 2.5]
        vfpu4(0x10, 0, 4, vfpu_col(7, 1, 0), c020),
        vfpu4(0x12, 0, 4, vfpu_col(7, 2, 0), c020),
        vfpu4(0x13, 0, 4, vfpu_col(7, 3, 0), c020),
        // vnop / vsync / vflush
        0xFFFF_0000,
        0xFFFF_0320,
        0xFFFF_040D,
    ];
    bus.load_program(0x1000, &prog);

    let mut cpu = AllegrexCpu::new();
    cpu.set_pc(0x1000);
    // M000 columns:
    cpu.vfpu_mut().write_vec_bits(
        c000 as u8,
        4,
        [2.0f32, 3.0, 4.0, 5.0].map(f32::to_bits),
        [false; 4],
    );
    cpu.vfpu_mut().write_vec_bits(
        c010 as u8,
        4,
        [1.0f32, 6.0, 2.0, 10.0].map(f32::to_bits),
        [false; 4],
    );
    cpu.vfpu_mut().write_vec_bits(
        c020 as u8,
        4,
        [-2.5f32, 0.0, 0.75, 2.5].map(f32::to_bits),
        [false; 4],
    );
    cpu.vfpu_mut().write_vec_bits(
        c030 as u8,
        4,
        [0.0f32, 0.0, 0.0, 1.0].map(f32::to_bits),
        [false; 4],
    );

    cpu.step_block(&mut bus, prog.len() as u32);

    // M100 column 0 == M000 row 0 == [2.0, 1.0, -2.5, 0.0]
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(1, 0, 0) as u8, 4)
            .map(f32::from_bits),
        [2.0, 1.0, -2.5, 0.0]
    );
    // vhdp = 2*1 + 3*6 + 4*2 + 1*10 = 38.0
    assert_eq!(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(2, 0, 0) as u8)),
        38.0
    );
    // vcrs.t = [3*2, 4*1, 2*6] = [6, 4, 12]
    assert_eq!(
        &cpu.vfpu()
            .read_vec_bits(vfpu_col(2, 1, 0) as u8, 3)
            .map(f32::from_bits)[..3],
        &[6.0, 4.0, 12.0]
    );
    // vscl.q = [2,3,4,5] * 38 = [76, 114, 152, 190]
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(2, 2, 0) as u8, 4)
            .map(f32::from_bits),
        [76.0, 114.0, 152.0, 190.0]
    );
    // vbfy2.q([2,3,4,5]) = [6, 8, -2, -2]
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(2, 3, 0) as u8, 4)
            .map(f32::from_bits),
        [6.0, 8.0, -2.0, -2.0]
    );
    // vsgn([-2.5, 0.0, 0.75, 2.5]) = [-1, 0, 1, 1]
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(3, 3, 0) as u8, 4)
            .map(f32::from_bits),
        [-1.0, 0.0, 1.0, 1.0]
    );
    // vsat0 & vsat1
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(4, 0, 0) as u8, 4)
            .map(f32::from_bits),
        [0.0, 0.0, 0.75, 1.0]
    );
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(4, 1, 0) as u8, 4)
            .map(f32::from_bits),
        [-1.0, 0.0, 0.75, 1.0]
    );
    // vmin / vmax
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(4, 2, 0) as u8, 4)
            .map(f32::from_bits),
        [1.0, 3.0, 2.0, 5.0]
    );
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(4, 3, 0) as u8, 4)
            .map(f32::from_bits),
        [2.0, 6.0, 4.0, 10.0]
    );
    // vnrcp, vnsin, vrexp2
    assert!(approx_eq(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(5, 0, 0) as u8)),
        -1.0 / 3.0,
        1e-6
    ));
    assert!(approx_eq(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(5, 0, 1) as u8)),
        0.0,
        1e-6
    ));
    assert!(approx_eq(
        f32::from_bits(cpu.vfpu().read_s_bits(vfpu_s(5, 0, 2) as u8)),
        0.25,
        1e-6
    ));
    // vqmul identity * [2,3,4,5] == [2,3,4,5]
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(7, 0, 0) as u8, 4)
            .map(f32::from_bits),
        [2.0, 3.0, 4.0, 5.0]
    );
    // vf2in (ties-to-even), vf2iu (ceil), vf2id (floor) on [-2.5, 0.0, 0.75, 2.5]
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(7, 1, 0) as u8, 4)
            .map(|b| b as i32),
        [-2, 0, 1, 2]
    );
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(7, 2, 0) as u8, 4)
            .map(|b| b as i32),
        [-2, 0, 1, 3]
    );
    assert_eq!(
        cpu.vfpu()
            .read_vec_bits(vfpu_col(7, 3, 0) as u8, 4)
            .map(|b| b as i32),
        [-3, 0, 0, 2]
    );
}
