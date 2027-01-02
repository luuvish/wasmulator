// SPDX-License-Identifier: MIT
//! Complete 80387 x87 FPU unit tests: 80-bit extended round-trip, packed BCD,
//! 64-bit integer exact conversion, stack wrap/underflow/overflow, rounding modes,
//! comparisons (`FNSTSW AX`), environment save/restore (`FNSAVE`/`FRSTOR`),
//! `CR0.EM`/`TS` `#NM` trapping, and pure-Rust deterministic transcendentals.

#![forbid(unsafe_code)]

use wasmulator_cpu_x86::{
    cr0, fpu_sw, fpu_tag, reg, CpuModel, Ext80, FpuRound, SegmentReg, X86Bus, X86InterpreterCpu,
};

struct FpuBus {
    ram: Vec<u8>,
}

impl FpuBus {
    fn new(size: usize) -> Self {
        Self { ram: vec![0; size] }
    }

    fn load(&mut self, addr: u32, bytes: &[u8]) {
        let a = addr as usize;
        self.ram[a..a + bytes.len()].copy_from_slice(bytes);
    }

    fn r16(&self, addr: u32) -> u16 {
        let a = addr as usize;
        u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
    }

    fn r32(&self, addr: u32) -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([
            self.ram[a],
            self.ram[a + 1],
            self.ram[a + 2],
            self.ram[a + 3],
        ])
    }

    fn r64(&self, addr: u32) -> u64 {
        u64::from(self.r32(addr)) | (u64::from(self.r32(addr + 4)) << 32)
    }
}

impl X86Bus for FpuBus {
    fn read8(&mut self, phys_addr: u32) -> u8 {
        self.ram.get(phys_addr as usize).copied().unwrap_or(0)
    }

    fn write8(&mut self, phys_addr: u32, val: u8) {
        if let Some(slot) = self.ram.get_mut(phys_addr as usize) {
            *slot = val;
        }
    }

    fn peek8(&self, phys_addr: u32) -> u8 {
        self.ram.get(phys_addr as usize).copied().unwrap_or(0)
    }
}

fn new_386_real(ip: u32) -> X86InterpreterCpu {
    let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
    for s in 0..6 {
        cpu.state.segs[s] = SegmentReg::new_real(0);
    }
    cpu.state.eip = ip;
    cpu.state.set_reg16(reg::SP, 0x2000);
    cpu
}

fn run_until_hlt(cpu: &mut X86InterpreterCpu, bus: &mut FpuBus) {
    for _ in 0..200 {
        if cpu.state.halted {
            return;
        }
        cpu.step(bus);
    }
    panic!("FPU program did not halt within 200 steps");
}

#[test]
fn test_x87_80bit_extended_bcd_and_i64_exact_roundtrip() {
    let mut bus = FpuBus::new(0x10000);
    let mut cpu = new_386_real(0x1000);

    // Arbitrary 80-bit extended bit pattern with all 64 significand bits active!
    let raw_ext: [u8; 10] = [0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0xC1, 0x05, 0x40];
    bus.load(0x3000, &raw_ext);

    // 18-digit negative packed BCD: -123_456_789_012_345_678
    let raw_bcd: [u8; 10] = [0x78, 0x56, 0x34, 0x12, 0x90, 0x78, 0x56, 0x34, 0x12, 0x80];
    bus.load(0x3020, &raw_bcd);

    // Full 63-bit integer (exceeds f64 53-bit mantissa!): 0x1234_5678_9ABC_DEF1
    let big_i64: i64 = 0x1234_5678_9ABC_DEF1;
    bus.load(0x3040, &big_i64.to_le_bytes());

    let code: &[u8] = &[
        0xDB, 0xE3, // FNINIT
        0xDB, 0x2E, 0x00, 0x30, // FLD TBYTE PTR [0x3000]
        0xDB, 0x3E, 0x10, 0x30, // FSTP TBYTE PTR [0x3010]
        0xDF, 0x26, 0x20, 0x30, // FBLD TBYTE PTR [0x3020]
        0xDF, 0x36, 0x30, 0x30, // FBSTP TBYTE PTR [0x3030]
        0xDF, 0x2E, 0x40, 0x30, // FILD QWORD PTR [0x3040]
        0xDF, 0x3E, 0x50, 0x30, // FISTP QWORD PTR [0x3050]
        0xF4, // HLT
    ];
    bus.load(0x1000, code);
    run_until_hlt(&mut cpu, &mut bus);

    assert_eq!(
        &bus.ram[0x3010..0x301A],
        &raw_ext,
        "80-bit extended FLD/FSTP must be 100% bit-exact"
    );
    assert_eq!(
        &bus.ram[0x3030..0x303A],
        &raw_bcd,
        "18-digit packed BCD FBLD/FBSTP must be 100% exact"
    );
    assert_eq!(
        bus.r64(0x3050) as i64,
        big_i64,
        "64-bit integer FILD/FISTP must preserve all 63 bits without f64 truncation"
    );
}

#[test]
fn test_x87_stack_overflow_underflow_rounding_and_comparisons() {
    let mut bus = FpuBus::new(0x10000);
    let mut cpu = new_386_real(0x1000);

    // Test stack underflow on empty stack (FADD ST(0), ST(1) after FNINIT)
    bus.load(
        0x1000,
        &[
            0xDB, 0xE3, // FNINIT
            0xD8, 0xC1, // FADD ST(0), ST(1) -> underflow: IE|SF, C1=0
            0xDF, 0xE0, // FNSTSW AX
            0xF4, // HLT
        ],
    );
    run_until_hlt(&mut cpu, &mut bus);
    let sw_under = cpu.state.reg16(reg::AX);
    assert_ne!(sw_under & fpu_sw::IE, 0);
    assert_ne!(sw_under & fpu_sw::SF, 0);
    assert_eq!(sw_under & fpu_sw::C1, 0, "Underflow must clear C1");

    // Test stack overflow (push 9 times -> 9th sets IE|SF|C1!)
    let mut cpu2 = new_386_real(0x1100);
    let mut prog = vec![0xDB, 0xE3]; // FNINIT
    for _ in 0..9 {
        prog.extend_from_slice(&[0xD9, 0xE8]); // FLD1
    }
    prog.extend_from_slice(&[0xDF, 0xE0, 0xF4]); // FNSTSW AX; HLT
    bus.load(0x1100, &prog);
    run_until_hlt(&mut cpu2, &mut bus);
    let sw_over = cpu2.state.reg16(reg::AX);
    assert_ne!(sw_over & fpu_sw::IE, 0);
    assert_ne!(sw_over & fpu_sw::SF, 0);
    assert_ne!(sw_over & fpu_sw::C1, 0, "Overflow must set C1");
    assert!(cpu2.state.fpu.st(0).is_nan());

    // Test all 4 rounding modes on -2.5 via FLDCW + FRNDINT + FISTP m32!
    let val_f64: f64 = -2.5;
    bus.load(0x4000, &val_f64.to_le_bytes());
    for (rc_bits, expected_i32) in [
        (0u16 << 10, -2i32), // NearestEven: -2.5 -> -2
        (1u16 << 10, -3i32), // Down (-inf): -2.5 -> -3
        (2u16 << 10, -2i32), // Up (+inf): -2.5 -> -2
        (3u16 << 10, -2i32), // Trunc (0): -2.5 -> -2
    ] {
        let mut c = new_386_real(0x1200);
        bus.load(0x4010, &(0x037F | rc_bits).to_le_bytes());
        bus.load(
            0x1200,
            &[
                0xDB, 0xE3, // FNINIT
                0xD9, 0x2E, 0x10, 0x40, // FLDCW [0x4010]
                0xDD, 0x06, 0x00, 0x40, // FLD QWORD PTR [0x4000] (-2.5)
                0xD9, 0xFC, // FRNDINT
                0xDB, 0x1E, 0x20, 0x40, // FISTP DWORD PTR [0x4020]
                0xF4,
            ],
        );
        run_until_hlt(&mut c, &mut bus);
        assert_eq!(bus.r32(0x4020) as i32, expected_i32);
    }

    // Test comparisons (FCOMPP + FNSTSW AX): 1.0 < pi -> C3=0, C2=0, C0=1!
    let mut cpu3 = new_386_real(0x1300);
    bus.load(
        0x1300,
        &[
            0xDB, 0xE3, // FNINIT
            0xD9, 0xEB, // FLDPI (ST(1))
            0xD9, 0xE8, // FLD1  (ST(0))
            0xDE, 0xD9, // FCOMPP (compare ST(0)=1.0 vs ST(1)=pi, pop both)
            0xDF, 0xE0, // FNSTSW AX
            0xF4,
        ],
    );
    run_until_hlt(&mut cpu3, &mut bus);
    let sw_cmp = cpu3.state.reg16(reg::AX);
    assert_eq!(sw_cmp & (fpu_sw::C3 | fpu_sw::C2 | fpu_sw::C0), fpu_sw::C0);
    assert_eq!(
        cpu3.state.fpu.get_tag_phys(cpu3.state.fpu.phys_index(0)),
        fpu_tag::EMPTY
    );
}

#[test]
fn test_x87_transcendentals_sqrt_and_fsave_frstor() {
    let mut bus = FpuBus::new(0x10000);
    let mut cpu = new_386_real(0x1000);

    // Compute:
    // 1. sin(pi/6) = 0.5, cos(pi/6) = sqrt(3)/2 via FSINCOS
    // 2. tan(pi/4) = 1.0 via FPTAN
    // 3. atan2(1.0, 1.0) = pi/4 via FPATAN
    // 4. 2^0.5 - 1 = sqrt(2) - 1 via F2XM1
    // 5. 3.0 * log2(8.0) = 9.0 via FYL2X
    // 6. 10.0 * log2(1 + 1e-6) via FYL2XP1
    // 7. sqrt(2.0) via FSQRT
    bus.load(0x3000, &(core::f64::consts::PI / 6.0).to_le_bytes());
    bus.load(0x3008, &core::f64::consts::FRAC_PI_4.to_le_bytes());
    bus.load(0x3010, &0.5f64.to_le_bytes());
    bus.load(0x3018, &3.0f64.to_le_bytes());
    bus.load(0x3020, &8.0f64.to_le_bytes());
    bus.load(0x3028, &10.0f64.to_le_bytes());
    bus.load(0x3030, &1.0e-6f64.to_le_bytes());
    bus.load(0x3038, &2.0f64.to_le_bytes());

    let code: &[u8] = &[
        0xDB, 0xE3, // FNINIT
        // FSINCOS(pi/6) -> ST(0)=cos, ST(1)=sin
        0xDD, 0x06, 0x00, 0x30, // FLD qword [0x3000]
        0xD9, 0xFB, // FSINCOS
        0xDD, 0x1E, 0x00, 0x31, // FSTP qword [0x3100] (cos)
        0xDD, 0x1E, 0x08, 0x31, // FSTP qword [0x3108] (sin)
        // FPTAN(pi/4) -> ST(0)=1.0, ST(1)=tan(pi/4)
        0xDD, 0x06, 0x08, 0x30, // FLD qword [0x3008]
        0xD9, 0xF2, // FPTAN
        0xDD, 0x1E, 0x10, 0x31, // FSTP qword [0x3110] (1.0)
        0xDD, 0x1E, 0x18, 0x31, // FSTP qword [0x3118] (tan)
        // FPATAN(1.0, 1.0) -> pi/4
        0xD9, 0xE8, // FLD1 (y)
        0xD9, 0xE8, // FLD1 (x)
        0xD9, 0xF3, // FPATAN
        0xDD, 0x1E, 0x20, 0x31, // FSTP qword [0x3120]
        // F2XM1(0.5) -> sqrt(2) - 1
        0xDD, 0x06, 0x10, 0x30, // FLD qword [0x3010]
        0xD9, 0xF0, // F2XM1
        0xDD, 0x1E, 0x28, 0x31, // FSTP qword [0x3128]
        // FYL2X(y=3.0, x=8.0) -> 9.0
        0xDD, 0x06, 0x18, 0x30, // FLD qword [0x3018] (y)
        0xDD, 0x06, 0x20, 0x30, // FLD qword [0x3020] (x)
        0xD9, 0xF1, // FYL2X
        0xDD, 0x1E, 0x30, 0x31, // FSTP qword [0x3130]
        // FYL2XP1(y=10.0, x=1e-6)
        0xDD, 0x06, 0x28, 0x30, // FLD qword [0x3028] (y)
        0xDD, 0x06, 0x30, 0x30, // FLD qword [0x3030] (x)
        0xD9, 0xF9, // FYL2XP1
        0xDD, 0x1E, 0x38, 0x31, // FSTP qword [0x3138]
        // FSQRT(2.0) -> sqrt(2)
        0xDD, 0x06, 0x38, 0x30, // FLD qword [0x3038]
        0xD9, 0xFA, // FSQRT
        0xDD, 0x1E, 0x40, 0x31, // FSTP qword [0x3140]
        // FNSAVE / FRSTOR round-trip with FLDPI on stack
        0xD9, 0xEB, // FLDPI
        0xDD, 0x36, 0x00, 0x32, // FNSAVE [0x3200] (also resets FPU!)
        0xDD, 0x26, 0x00, 0x32, // FRSTOR [0x3200]
        0xF4, // HLT
    ];
    bus.load(0x1000, code);
    run_until_hlt(&mut cpu, &mut bus);

    let rf64 = |addr: u32| f64::from_bits(bus.r64(addr));
    let cos_val = rf64(0x3100);
    let sin_val = rf64(0x3108);
    let one_val = rf64(0x3110);
    let tan_val = rf64(0x3118);
    let atan_val = rf64(0x3120);
    let f2xm1_val = rf64(0x3128);
    let fyl2x_val = rf64(0x3130);
    let fyl2xp1_val = rf64(0x3138);
    let sqrt2_val = rf64(0x3140);

    assert!((sin_val - 0.5).abs() < 1e-14, "FSINCOS sin(pi/6)={sin_val}");
    assert!(
        (cos_val - (3.0f64.sqrt() / 2.0)).abs() < 1e-14,
        "FSINCOS cos(pi/6)={cos_val}"
    );
    assert_eq!(one_val, 1.0);
    assert!((tan_val - 1.0).abs() < 1e-14, "FPTAN(pi/4)={tan_val}");
    assert!(
        (atan_val - core::f64::consts::FRAC_PI_4).abs() < 1e-14,
        "FPATAN(1,1)={atan_val}"
    );
    assert!(
        (f2xm1_val - (core::f64::consts::SQRT_2 - 1.0)).abs() < 1e-14,
        "F2XM1(0.5)={f2xm1_val}"
    );
    assert!((fyl2x_val - 9.0).abs() < 1e-13, "FYL2X(3,8)={fyl2x_val}");
    let expect_l2p1 = 10.0 * (1.0e-6f64).ln_1p() * core::f64::consts::LOG2_E;
    assert!(
        (fyl2xp1_val - expect_l2p1).abs() < 1e-14,
        "FYL2XP1={fyl2xp1_val} vs {expect_l2p1}"
    );
    assert!(
        (sqrt2_val - core::f64::consts::SQRT_2).abs() < 1e-15,
        "FSQRT(2)={sqrt2_val}"
    );
    assert_eq!(
        cpu.state.fpu.st(0),
        Ext80::PI,
        "FNSAVE/FRSTOR must restore exact 80-bit PI"
    );

    // Verify CR0.TS raises #NM (vector 7) on x87 instruction!
    let mut cpu_nm = new_386_real(0x1500);
    cpu_nm.state.cr0 |= cr0::TS;
    bus.load(7 * 4, &[0x00, 0x09, 0x00, 0x00]); // IVT[7] -> 0000:0900
    bus.load(0x1500, &[0xD9, 0xE8]); // FLD1
    cpu_nm.step(&mut bus);
    assert_eq!(
        cpu_nm.state.eip, 0x0900,
        "CR0.TS=1 must raise #NM (vector 7)"
    );
    assert_eq!(bus.r16(cpu_nm.state.reg16(reg::SP) as u32), 0x1500);
    assert!((Ext80::ONE.to_f64(FpuRound::NearestEven) - 1.0).abs() == 0.0);
}

#[test]
fn test_x87_scale_xtract_prem_fxam_constants_and_int_arith() {
    let mut bus = FpuBus::new(0x10000);
    let mut cpu = new_386_real(0x1000);

    // 10 (i16) at 0x3000, 3 (i32) at 0x3004, 1.5 (f32) at 0x3008
    bus.load(0x3000, &10i16.to_le_bytes());
    bus.load(0x3004, &3i32.to_le_bytes());
    bus.load(0x3008, &1.5f32.to_le_bytes());

    let code: &[u8] = &[
        0xDB, 0xE3, // FNINIT
        // FSCALE: 1.5 * 2^3 = 12.0
        0xDB, 0x06, 0x04, 0x30, // FILD dword [0x3004] (3.0 -> ST(1))
        0xD9, 0x06, 0x08, 0x30, // FLD dword [0x3008]  (1.5 -> ST(0))
        0xD9, 0xFD, // FSCALE -> ST(0) = 12.0
        // FIADD word [0x3000] (+10 -> 22.0)
        0xDE, 0x06, 0x00, 0x30, // FIADD word [0x3000] -> 22.0
        0xD9, 0xE0, // FCHS -> -22.0
        0xD9, 0xE1, // FABS -> 22.0
        // FPREM(22.0, 3.0) -> rem = 1.0 (q = 7)
        0xD9, 0xF8, // FPREM
        0xDD, 0x1E, 0x00, 0x31, // FSTP qword [0x3100] (1.0)
        0xDD, 0xD8, // FSTP ST(0) (pop 3.0)
        // FXTRACT(12.0) -> exp=3.0 (ST(1)), sig=1.5 (ST(0))
        0xD9, 0x06, 0x08, 0x30, // FLD 1.5
        0xDB, 0x06, 0x04, 0x30, // FILD 3
        0xD9, 0xC9, // FXCH ST(1)
        0xD9, 0xFD, // FSCALE -> 12.0
        0xD9, 0xF4, // FXTRACT -> ST(0)=1.5, ST(1)=3.0
        0xDD, 0x1E, 0x08, 0x31, // FSTP qword [0x3108] (sig = 1.5)
        0xDD, 0x1E, 0x10, 0x31, // FSTP qword [0x3110] (exp = 3.0)
        // Constants + FSIN(0) + FCOS(0) + FXAM(-0.0)
        0xD9, 0xEE, // FLDZ
        0xD9, 0xE0, // FCHS (-0.0)
        0xD9, 0xE5, // FXAM -> C3=1, C2=0, C1=1(neg), C0=0
        0xDF, 0xE0, // FNSTSW AX
        0xF4,
    ];
    bus.load(0x1000, code);
    run_until_hlt(&mut cpu, &mut bus);

    let rf64 = |a: u32| f64::from_bits(bus.r64(a));
    assert!(
        (rf64(0x3100) - 1.0).abs() < 1e-14,
        "FPREM(22,3) should be 1.0"
    );
    assert!(
        (rf64(0x3108) - 1.5).abs() < 1e-14,
        "FXTRACT(12) sig should be 1.5"
    );
    assert!(
        (rf64(0x3110) - 3.0).abs() < 1e-14,
        "FXTRACT(12) exp should be 3.0"
    );
    let sw = cpu.state.reg16(reg::AX);
    assert_eq!(
        sw & (fpu_sw::C3 | fpu_sw::C2 | fpu_sw::C1 | fpu_sw::C0),
        fpu_sw::C3 | fpu_sw::C1,
        "FXAM(-0.0) must set C3=1, C1=1, C2=0, C0=0"
    );
}

#[test]
fn test_dos26_x87_ext80_fprem_fprem1_exact_and_dc_d0_df_aliases() {
    // 1. Ext80 exact 64-bit significand FPREM / FPREM1 (no f64 53-bit truncation loss!).
    //    a = 2^63 + 1 (exact in 80-bit Ext80, rounds to 2^63 in f64!), b = 2.0.
    let two = Ext80::from_i64(2);
    let big_odd = Ext80 {
        sig: 0x8000_0000_0000_0001,
        exp: (Ext80::BIAS + 63) as u16,
        sign: false,
    };
    let (rem_prem, q_prem, done_prem) = big_odd.partial_rem(two, false);
    assert!(done_prem);
    assert_eq!(rem_prem, Ext80::ONE, "FPREM(2^63+1, 2) must be exact 1.0");
    assert_eq!(q_prem, 0, "(2^62) & 7 == 0");

    // FPREM1 tie-to-even: (2^63 + 1) / 2 = 2^62 + 0.5 -> q=2^62 (even) -> rem = +1.0!
    let (rem_p1_even, q_p1_even, done_p1_even) = big_odd.partial_rem(two, true);
    assert!(done_p1_even);
    assert_eq!(rem_p1_even, Ext80::ONE);
    assert_eq!(q_p1_even, 0);

    // FPREM1 tie-to-even: (2^63 + 3) / 2 = (2^62 + 1) + 0.5 -> q=2^62+1 (odd) -> rounds to 2^62+2, rem = -1.0!
    let big_odd3 = Ext80 {
        sig: 0x8000_0000_0000_0003,
        exp: (Ext80::BIAS + 63) as u16,
        sign: false,
    };
    let (rem_p1_odd, q_p1_odd, done_p1_odd) = big_odd3.partial_rem(two, true);
    assert!(done_p1_odd);
    assert_eq!(rem_p1_odd, Ext80::ONE.neg());
    assert_eq!(q_p1_odd, 2);

    // |a| < |b| with |a| > |b|/2 in FPREM1: 3.0 rem 4.0 -> q=1, rem=-1.0!
    let (rem_lt, q_lt, done_lt) = Ext80::from_i64(3).partial_rem(Ext80::from_i64(4), true);
    assert!(done_lt);
    assert_eq!(rem_lt, Ext80::ONE.neg());
    assert_eq!(q_lt, 1);

    // Iterative partial reduction (exp_diff >= 64): (2^100) mod 5.
    // Since 2^4 = 16 ≡ 1 (mod 5), 2^100 = (2^4)^25 ≡ 1 (mod 5),
    // and floor(2^100 / 5) = (2^100 - 1) / 5: 2^100 mod 40 = 16, so (16 - 1)/5 = 3 => q & 7 == 3!
    let pow100 = Ext80 {
        sig: 0x8000_0000_0000_0000,
        exp: (Ext80::BIAS + 100) as u16,
        sign: false,
    };
    let five = Ext80::from_i64(5);
    let (step1, _, done1) = pow100.partial_rem(five, false);
    assert!(
        !done1,
        "exp_diff=98 >= 64 must return incomplete (C2=1) on first FPREM"
    );
    let (step2, q2, done2) = step1.partial_rem(five, false);
    assert!(done2, "second FPREM step must complete cleanly");
    assert_eq!(step2, Ext80::ONE, "2^100 mod 5 must be exact 1.0");
    assert_eq!(q2, 3, "low 3 bits of floor(2^100 / 5) must be exact 3");

    // 2. Verify x87 DC D0..D7 (FCOM ST(0), ST(i)) & DC D8..DF (FCOMP ST(0), ST(i)) aliases!
    let mut bus = FpuBus::new(0x10000);
    let mut cpu = new_386_real(0x1000);
    // Push ST(1) = pi (~3.14), ST(0) = 1.0 -> ST(0) < ST(1) => C3=0, C2=0, C0=1!
    // (Buggy code previously compared ST(i) vs ST(0), yielding C0=0, and forgot to pop on DC D8..DF!)
    bus.load(
        0x1000,
        &[
            0xDB, 0xE3, // FNINIT
            0xD9, 0xEB, // FLDPI (ST(1) = pi)
            0xD9, 0xE8, // FLD1  (ST(0) = 1.0)
            0xDC, 0xD1, // FCOM ST(0), ST(1) alias -> C0=1, NO pop!
            0xDF, 0xE0, // FNSTSW AX
            0x89, 0xC3, // MOV BX, AX (save FCOM SW in BX)
            0xDC, 0xD9, // FCOMP ST(0), ST(1) alias -> C0=1, POPS ST(0) so ST(0) becomes pi!
            0xDF, 0xE0, // FNSTSW AX (save FCOMP SW in AX)
            0xF4, // HLT
        ],
    );
    run_until_hlt(&mut cpu, &mut bus);

    let sw_fcom = cpu.state.reg16(reg::BX);
    let sw_fcomp = cpu.state.reg16(reg::AX);
    let cc_mask = fpu_sw::C3 | fpu_sw::C2 | fpu_sw::C0;
    assert_eq!(
        sw_fcom & cc_mask,
        fpu_sw::C0,
        "DC D1 must compare ST(0)=1.0 < ST(1)=pi (C0=1)"
    );
    assert_eq!(
        sw_fcomp & cc_mask,
        fpu_sw::C0,
        "DC D9 must compare ST(0)=1.0 < ST(1)=pi (C0=1)"
    );
    // After 2 pushes and 1 pop (DC D9), TOP must point to the single remaining element (pi)!
    assert_eq!(cpu.state.fpu.st(0), Ext80::PI);
    assert_eq!(
        cpu.state.fpu.get_tag_phys(cpu.state.fpu.phys_index(1)),
        fpu_tag::EMPTY,
        "DC D9 must pop ST(0) cleanly"
    );
}
