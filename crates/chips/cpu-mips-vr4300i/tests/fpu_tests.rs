// SPDX-License-Identifier: MIT
//! Comprehensive NEC VR4300i COP1 IEEE-754 FPU tests covering `FR=0`/`FR=1`
//! modes, `FCR0 = 0x0000_0B00`, `FCR31` rounding modes (`RN`/`RZ`/`RP`/`RM`),
//! `FS` flush-to-zero, exception flags/enables/traps, all single/double/word/
//! long ops, `C.cond.*`, `BC1F/T/FL/TL`, and `LWC1`/`LDC1`/`SWC1`/`SDC1`.

mod common;

use common::*;
use wasmulator_cpu_mips_vr4300i::cop0::{cause, status, ExceptionCode};
use wasmulator_cpu_mips_vr4300i::fpu::fcr31;
use wasmulator_cpu_mips_vr4300i::{sext32, Vr4300Cpu};

#[test]
fn test_fcr0_fr0_paired_vs_fr1_independent_and_cu1_trap() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // Verify FCR0 == 0x0000_0B00 and FR=1 independent registers ($f0 vs $f1).
    let pi_f64 = core::f64::consts::PI;
    let e_f64 = core::f64::consts::E;
    bus.write_be64(0x1000, pi_f64.to_bits());
    bus.write_be64(0x1008, e_f64.to_bits());
    cpu.set_gpr(1, sext32(0x8000_1000));

    let prog = [
        cfc1(2, 0),       // FCR0 == 0x0000_0B00
        ldc1(0, 0, 1),    // $f0 = pi (64-bit)
        ldc1(1, 8, 1),    // $f1 = e  (64-bit independent in FR=1!)
        dmfc1(3, 0),      // r3 = pi.to_bits()
        dmfc1(4, 1),      // r4 = e.to_bits()
        sdc1(1, 16, 1),   // write $f1 to 0x1010
    ];
    bus.load_program(0x0400, &prog);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.gpr(2), 0x0000_0B00);
    assert_eq!(cpu.gpr(3), pi_f64.to_bits());
    assert_eq!(cpu.gpr(4), e_f64.to_bits());
    assert_eq!(bus.read_be64(0x1010), e_f64.to_bits());

    // Switch to FR=0 (16 paired 64-bit registers):
    // LDC1 $f2 loads 64-bit double into ($f2=lo32, $f3=hi32); MFC1 $f2 / $f3 read lo32 / hi32!
    cpu.reset();
    cpu.cop0_mut().set_status(status::CU0 | status::CU1); // FR = 0!
    cpu.set_pc32(0x8000_0500);
    let bits: u64 = 0x4009_21FB_5444_2D18; // pi
    bus.write_be64(0x1000, bits);
    cpu.set_gpr(1, sext32(0x8000_1000));
    cpu.set_gpr(10, 0xAAAA_BBBB);
    cpu.set_gpr(11, 0x4024_0000); // high word of 10.0f64 (0x4024_0000_0000_0000)

    let fr0_prog = [
        ldc1(2, 0, 1),  // loads 64-bit pi into pair ($f2, $f3)
        mfc1(5, 2),     // low 32 bits: 0x5444_2D18
        mfc1(6, 3),     // high 32 bits: 0x4009_21FB
        mtc1(0, 4),     // $f4 lo32 = 0
        mtc1(11, 5),    // $f5 (hi32 of $f4) = 0x4024_0000 -> $f4 = 10.0f64!
        sdc1(4, 24, 1), // store $f4 (10.0f64)
        lwc1(7, 0, 1),  // loads high word of pi (0x4009_21FB) into $f7 (hi32 of pair $f6)
        swc1(7, 32, 1), // stores back 0x4009_21FB
    ];
    bus.load_program(0x0500, &fr0_prog);
    cpu.step_block(&mut bus, fr0_prog.len() as u32);

    assert_eq!(cpu.gpr(5), sext32(0x5444_2D18));
    assert_eq!(cpu.gpr(6), sext32(0x4009_21FB));
    assert_eq!(bus.read_be64(0x1018), 10.0f64.to_bits());
    assert_eq!(bus.read_be32(0x1020), 0x4009_21FB);

    // CU1=0 raises CoprocessorUnusable with CE=1!
    cpu.reset();
    cpu.cop0_mut().set_status(status::CU0); // CU1 disabled
    cpu.set_pc32(0x8000_0600);
    bus.load_program(0x0600, &[cfc1(2, 0)]);
    cpu.step(&mut bus);
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::CoprocessorUnusable as u32
    );
    assert_eq!((cpu.cop0().cause() & cause::CE_MASK) >> 28, 1);
}

#[test]
fn test_fpu_rounding_modes_rn_rz_rp_rm_and_arithmetic() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();

    // Test 1.0 / 3.0 in f32 across all 4 rounding modes!
    // Exact 1/3 = 0.33333333... -> RN=0x3EAAAAAB, RZ=0x3EAAAAAA, RP=0x3EAAAAAB, RM=0x3EAAAAAA.
    // Test -1.0 / 3.0 in f32 across all 4 rounding modes:
    // Exact -1/3 -> RN=0xBEAAAAAB, RZ=0xBEAAAAAA, RP=0xBEAAAAAA, RM=0xBEAAAAAB.
    let expected_pos = [0x3EAA_AAABu32, 0x3EAA_AAAA, 0x3EAA_AAAB, 0x3EAA_AAAA];
    let expected_neg = [0xBEAA_AAABu32, 0xBEAA_AAAA, 0xBEAA_AAAA, 0xBEAA_AAAB];

    for rm in 0..4u32 {
        cpu.reset();
        cpu.set_pc32(0x8000_0400);
        cpu.cop1_mut().write_fcr(31, rm);
        cpu.cop1_mut().write_f32(1, true, 1.0);
        cpu.cop1_mut().write_f32(2, true, -1.0);
        cpu.cop1_mut().write_f32(3, true, 3.0);

        let prog = [
            cop1_s(4, 1, 3, 0x03), // DIV.S $f4 = 1.0 / 3.0
            cop1_s(5, 2, 3, 0x03), // DIV.S $f5 = -1.0 / 3.0
        ];
        bus.load_program(0x0400, &prog);
        cpu.step_block(&mut bus, 2);

        assert_eq!(cpu.cop1().read_f32_bits(4, true), expected_pos[rm as usize], "pos rm={rm}");
        assert_eq!(cpu.cop1().read_f32_bits(5, true), expected_neg[rm as usize], "neg rm={rm}");
        // Inexact sticky flag must be set (bit 2).
        assert_ne!(cpu.cop1().read_fcr(31) & (1 << 2), 0);
    }

    // Test double-precision ADD/SUB/MUL/DIV/SQRT/ABS/MOV/NEG + conversions.
    cpu.reset();
    cpu.set_pc32(0x8000_0400);
    cpu.cop1_mut().write_f64(2, true, 9.0);
    cpu.cop1_mut().write_f64(4, true, 2.5);
    cpu.cop1_mut().write_f64(6, true, -3.5);

    let prog = [
        cop1_d(8, 2, 4, 0x00),  // ADD.D = 11.5
        cop1_d(10, 2, 4, 0x01), // SUB.D = 6.5
        cop1_d(12, 2, 4, 0x02), // MUL.D = 22.5
        cop1_d(14, 2, 4, 0x03), // DIV.D = 3.6
        cop1_d(16, 2, 0, 0x04), // SQRT.D(9.0) = 3.0
        cop1_d(18, 6, 0, 0x05), // ABS.D(-3.5) = 3.5
        cop1_d(20, 6, 0, 0x06), // MOV.D(-3.5) = -3.5
        cop1_d(22, 4, 0, 0x07), // NEG.D(2.5) = -2.5
        cop1_d(24, 4, 0, 0x08), // ROUND.L.D(2.5) = 2 (ties to even!)
        cop1_d(25, 6, 0, 0x08), // ROUND.L.D(-3.5) = -4 (ties to even!)
        cop1_d(26, 6, 0, 0x09), // TRUNC.L.D(-3.5) = -3
        cop1_d(27, 6, 0, 0x0A), // CEIL.L.D(-3.5) = -3
        cop1_d(28, 6, 0, 0x0B), // FLOOR.L.D(-3.5) = -4
        cop1_d(29, 8, 0, 0x20), // CVT.S.D(11.5) = 11.5f32
        cop1_s(30, 29, 0, 0x21), // CVT.D.S(11.5f32) = 11.5f64
    ];
    bus.load_program(0x0400, &prog);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.cop1().read_f64(8, true), 11.5);
    assert_eq!(cpu.cop1().read_f64(10, true), 6.5);
    assert_eq!(cpu.cop1().read_f64(12, true), 22.5);
    assert_eq!(cpu.cop1().read_f64(14, true), 9.0 / 2.5);
    assert_eq!(cpu.cop1().read_f64(16, true), 3.0);
    assert_eq!(cpu.cop1().read_f64(18, true), 3.5);
    assert_eq!(cpu.cop1().read_f64(20, true), -3.5);
    assert_eq!(cpu.cop1().read_f64(22, true), -2.5);
    assert_eq!(cpu.cop1().read_f64_bits(24, true) as i64, 2);
    assert_eq!(cpu.cop1().read_f64_bits(25, true) as i64, -4);
    assert_eq!(cpu.cop1().read_f64_bits(26, true) as i64, -3);
    assert_eq!(cpu.cop1().read_f64_bits(27, true) as i64, -3);
    assert_eq!(cpu.cop1().read_f64_bits(28, true) as i64, -4);
    assert_eq!(cpu.cop1().read_f32(29, true), 11.5f32);
    assert_eq!(cpu.cop1().read_f64(30, true), 11.5f64);

    // Test integer <-> float conversions (`CVT.S.W`, `CVT.D.W`, `CVT.S.L`, `CVT.D.L`).
    cpu.reset();
    cpu.set_pc32(0x8000_0400);
    cpu.cop1_mut().write_f32_bits(1, true, (-12345i32) as u32);
    cpu.cop1_mut().write_f64_bits(2, true, (1_000_000_000_000i64) as u64);
    let cvt_prog = [
        cop1_w(3, 1, 0x20), // CVT.S.W
        cop1_w(4, 1, 0x21), // CVT.D.W
        cop1_l(5, 2, 0x20), // CVT.S.L
        cop1_l(6, 2, 0x21), // CVT.D.L
    ];
    bus.load_program(0x0400, &cvt_prog);
    cpu.step_block(&mut bus, cvt_prog.len() as u32);
    assert_eq!(cpu.cop1().read_f32(3, true), -12345.0f32);
    assert_eq!(cpu.cop1().read_f64(4, true), -12345.0f64);
    assert_eq!(cpu.cop1().read_f32(5, true), 1_000_000_000_000.0f32);
    assert_eq!(cpu.cop1().read_f64(6, true), 1_000_000_000_000.0f64);
}

#[test]
fn test_fpu_flush_to_zero_traps_and_bc1_branches() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // 1. FS = 1 flushes subnormal output to +0.0 (RN) and +min_normal (RP)!
    let min_norm = 0x0080_0000u32; // 2^-126
    cpu.cop1_mut().write_f32_bits(1, true, min_norm);
    cpu.cop1_mut().write_f32(2, true, 0.5);

    // FS=1, RN=0 -> 2^-126 * 0.5 = subnormal -> flushed to +0.0
    cpu.cop1_mut().write_fcr(31, fcr31::FS);
    bus.load_program(0x0400, &[cop1_s(3, 1, 2, 0x02)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.cop1().read_f32_bits(3, true), 0x0000_0000);
    assert_ne!(cpu.cop1().read_fcr(31) & (1 << 3), 0); // Underflow flag set

    // FS=1, RP=2 -> positive subnormal flushed to +min_normal!
    cpu.cop1_mut().write_fcr(31, fcr31::FS | 2);
    cpu.set_pc32(0x8000_0400);
    cpu.step(&mut bus);
    assert_eq!(cpu.cop1().read_f32_bits(3, true), min_norm);

    // FS=0, RN=0 -> exact IEEE subnormal (0x0040_0000)!
    cpu.cop1_mut().write_fcr(31, 0);
    cpu.set_pc32(0x8000_0400);
    cpu.step(&mut bus);
    assert_eq!(cpu.cop1().read_f32_bits(3, true), 0x0040_0000);

    // 2. Enabled Divide-by-Zero trap (`Enables.Z`, bit 10): raises FloatingPoint & preserves fd!
    cpu.reset();
    cpu.set_pc32(0x8000_0400);
    cpu.cop1_mut().write_fcr(31, 1 << 10); // Enable Z trap
    cpu.cop1_mut().write_f32(1, true, 1.0);
    cpu.cop1_mut().write_f32(2, true, 0.0);
    cpu.cop1_mut().write_f32_bits(3, true, 0xDEAD_BEEF);
    bus.load_program(0x0400, &[cop1_s(3, 1, 2, 0x03)]); // DIV.S 1.0 / 0.0
    cpu.step(&mut bus);
    assert_eq!(cpu.cop1().read_f32_bits(3, true), 0xDEAD_BEEF); // fd NOT modified on trap
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::FloatingPoint as u32
    );

    // 3. C.LT.S + BC1T / BC1FL / BC1TL tests.
    cpu.reset();
    cpu.set_pc32(0x8000_0500);
    cpu.cop1_mut().write_f32(1, true, 1.5);
    cpu.cop1_mut().write_f32(2, true, 2.5);
    let br_prog = [
        cop1_s(0, 1, 2, 0x3C), // C.LT.S $f1, $f2 -> C = true (1.5 < 2.5)
        bc1fl(2),              // NOT taken -> nullifies delay slot
        addiu(10, 0, 99),      // NULLIFIED!
        bc1tl(2),              // TAKEN -> runs delay slot, jumps to +2
        addiu(11, 0, 42),      // EXECUTED!
        addiu(12, 0, 77),      // SKIPPED
        cop1_s(0, 2, 1, 0x3C), // C.LT.S 2.5 < 1.5 -> C = false
        bc1f(2),               // TAKEN -> runs delay slot, jumps over +1 to +2
        addiu(13, 0, 55),      // EXECUTED!
        addiu(14, 0, 88),      // SKIPPED
        addiu(15, 0, 1),       // reached!
    ];
    bus.load_program(0x0500, &br_prog);
    cpu.step_block(&mut bus, 8);
    assert_eq!(cpu.gpr(10), 0);
    assert_eq!(cpu.gpr(11), 42);
    assert_eq!(cpu.gpr(12), 0);
    assert_eq!(cpu.gpr(13), 55);
    assert_eq!(cpu.gpr(14), 0);
    assert_eq!(cpu.gpr(15), 1);
}

#[test]
fn test_fpu_ieee754_exactness_vs_host_std_and_all_16_comparisons() {
    use wasmulator_cpu_mips_vr4300i::math::{
        add_f32, add_f64, cmp_f32, cmp_f64, div_f32, div_f64, mul_f32, mul_f64, sqrt_f32, sqrt_f64,
        sub_f32, sub_f64, FpFlags, RoundMode,
    };

    // Bit-exact verification of pure-core RN f32 & f64 ops against hardware/std IEEE-754!
    let f32_vals: [f32; 14] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        3.0,
        0.5,
        1e-20,
        1e20,
        f32::from_bits(0x0000_0001), // min subnormal
        f32::from_bits(0x007F_FFFF), // max subnormal
        f32::from_bits(0x0080_0000), // min normal
        f32::MAX,
        core::f32::consts::PI,
    ];
    for &a in &f32_vals {
        let (sq, _) = sqrt_f32(a.to_bits(), RoundMode::NearestEven, false);
        if !a.is_sign_negative() || a == 0.0 {
            assert_eq!(sq, a.sqrt().to_bits(), "sqrt_f32({a:?})");
        }
        for &b in &f32_vals {
            let (ad, _) = add_f32(a.to_bits(), b.to_bits(), RoundMode::NearestEven, false);
            let (sb, _) = sub_f32(a.to_bits(), b.to_bits(), RoundMode::NearestEven, false);
            let (ml, _) = mul_f32(a.to_bits(), b.to_bits(), RoundMode::NearestEven, false);
            let (dv, _) = div_f32(a.to_bits(), b.to_bits(), RoundMode::NearestEven, false);
            if !(a + b).is_nan() {
                assert_eq!(ad, (a + b).to_bits(), "add_f32({a:?}, {b:?})");
            }
            if !(a - b).is_nan() {
                assert_eq!(sb, (a - b).to_bits(), "sub_f32({a:?}, {b:?})");
            }
            if !(a * b).is_nan() {
                assert_eq!(ml, (a * b).to_bits(), "mul_f32({a:?}, {b:?})");
            }
            if !(a / b).is_nan() {
                assert_eq!(dv, (a / b).to_bits(), "div_f32({a:?}, {b:?})");
            }
        }
    }

    let f64_vals: [f64; 14] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        3.0,
        0.5,
        1e-200,
        1e200,
        f64::from_bits(0x0000_0000_0000_0001),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::from_bits(0x0010_0000_0000_0000),
        f64::MAX,
        core::f64::consts::PI,
    ];
    for &a in &f64_vals {
        let (sq, _) = sqrt_f64(a.to_bits(), RoundMode::NearestEven, false);
        if !a.is_sign_negative() || a == 0.0 {
            assert_eq!(sq, a.sqrt().to_bits(), "sqrt_f64({a:?})");
        }
        for &b in &f64_vals {
            let (ad, _) = add_f64(a.to_bits(), b.to_bits(), RoundMode::NearestEven, false);
            let (sb, _) = sub_f64(a.to_bits(), b.to_bits(), RoundMode::NearestEven, false);
            let (ml, _) = mul_f64(a.to_bits(), b.to_bits(), RoundMode::NearestEven, false);
            let (dv, _) = div_f64(a.to_bits(), b.to_bits(), RoundMode::NearestEven, false);
            if !(a + b).is_nan() {
                assert_eq!(ad, (a + b).to_bits(), "add_f64({a:?}, {b:?})");
            }
            if !(a - b).is_nan() {
                assert_eq!(sb, (a - b).to_bits(), "sub_f64({a:?}, {b:?})");
            }
            if !(a * b).is_nan() {
                assert_eq!(ml, (a * b).to_bits(), "mul_f64({a:?}, {b:?})");
            }
            if !(a / b).is_nan() {
                assert_eq!(dv, (a / b).to_bits(), "div_f64({a:?}, {b:?})");
            }
        }
    }

    // All 16 IEEE C.cond.{S,D} predicates (0..=15) across (<, ==, >, qNaN).
    let qnan32 = 0x7FBF_FFFFu32;
    let qnan64 = 0x7FF7_FFFF_FFFF_FFFFu64;
    for cond in 0..16u8 {
        let (lt32, fl_lt) = cmp_f32(1.0f32.to_bits(), 2.0f32.to_bits(), cond, false);
        let (eq32, _) = cmp_f32(2.0f32.to_bits(), 2.0f32.to_bits(), cond, false);
        let (gt32, _) = cmp_f32(3.0f32.to_bits(), 2.0f32.to_bits(), cond, false);
        let (un32, fl_un) = cmp_f32(qnan32, 2.0f32.to_bits(), cond, false);
        assert_eq!(fl_lt, FpFlags::NONE);
        assert_eq!(lt32, (cond & 4) != 0);
        assert_eq!(eq32, (cond & 2) != 0);
        assert!(!gt32);
        assert_eq!(un32, (cond & 1) != 0);
        assert_eq!(fl_un.contains(FpFlags::INVALID), (cond & 8) != 0);

        let (lt64, _) = cmp_f64(1.0f64.to_bits(), 2.0f64.to_bits(), cond, false);
        let (un64, fl_un64) = cmp_f64(qnan64, 2.0f64.to_bits(), cond, false);
        assert_eq!(lt64, (cond & 4) != 0);
        assert_eq!(un64, (cond & 1) != 0);
        assert_eq!(fl_un64.contains(FpFlags::INVALID), (cond & 8) != 0);
    }
}
