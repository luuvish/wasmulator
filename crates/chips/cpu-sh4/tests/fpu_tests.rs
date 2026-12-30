// SPDX-License-Identifier: MIT
//! Dual-bank SH-4 FPU tests: single & double precision, rounding/denormals,
//! `FRCHG`/`FSCHG`, 64-bit `FMOV`, `FSCA`, `FSRRA`, FPU Disable/Trap exceptions,
//! and bit-exact `wasm32 simd128` ↔ scalar parity for `FTRV` & `FIPR`.

use wasmulator_cpu_sh4::{
    expevt, fipr_scalar, fipr_simd, fpscr_bit, fsca_sincos, fsrra_f32, ftrv_scalar, ftrv_simd,
    sr_bit, BusSh4, CpuSh4, InterpreterExecutor, SH4_QNAN_F32,
};

struct MemBus {
    ram: Vec<u8>,
}

impl MemBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
        }
    }

    fn load_code(&mut self, paddr: u32, ops: &[u16]) {
        for (i, &op) in ops.iter().enumerate() {
            let off = (paddr as usize) + i * 2;
            self.ram[off..off + 2].copy_from_slice(&op.to_le_bytes());
        }
    }
}

impl BusSh4 for MemBus {
    fn read8(&mut self, paddr: u32) -> u8 {
        self.ram[paddr as usize]
    }
    fn read16(&mut self, paddr: u32) -> u16 {
        let o = paddr as usize;
        u16::from_le_bytes([self.ram[o], self.ram[o + 1]])
    }
    fn read32(&mut self, paddr: u32) -> u32 {
        let o = paddr as usize;
        u32::from_le_bytes([
            self.ram[o],
            self.ram[o + 1],
            self.ram[o + 2],
            self.ram[o + 3],
        ])
    }
    fn write8(&mut self, paddr: u32, val: u8) {
        self.ram[paddr as usize] = val;
    }
    fn write16(&mut self, paddr: u32, val: u16) {
        let o = paddr as usize;
        self.ram[o..o + 2].copy_from_slice(&val.to_le_bytes());
    }
    fn write32(&mut self, paddr: u32, val: u32) {
        let o = paddr as usize;
        self.ram[o..o + 4].copy_from_slice(&val.to_le_bytes());
    }
    fn peek16(&self, paddr: u32) -> u16 {
        let o = paddr as usize;
        u16::from_le_bytes([self.ram[o], self.ram[o + 1]])
    }
}

#[test]
fn test_fpu_single_double_ops_frchg_fschg_and_fmov64() {
    let mut bus = MemBus::new(0x10000);
    // On Little-Endian SH-4 (`SZ == 1`), `vaddr + 0` loads into even `FR[6]` (high 32 bits of DR6)
    // and `vaddr + 4` loads into odd `FR[7]` (low 32 bits of DR6). Place IEEE-754 f64 (3.25) as
    // `(hi_word, lo_word)` at `(0x2000, 0x2004)` so `FMOV @R4+, DR6` loads `DR6 = 3.25` directly!
    let d_in: f64 = 3.25;
    let d_bits = d_in.to_bits();
    bus.ram[0x2000..0x2004].copy_from_slice(&((d_bits >> 32) as u32).to_le_bytes());
    bus.ram[0x2004..0x2008].copy_from_slice(&(d_bits as u32).to_le_bytes());

    let ops: [u16; 18] = [
        0xF08D, // FLDI0 FR0 -> 0.0
        0xF19D, // FLDI1 FR1 -> 1.0
        0xF29D, // FLDI1 FR2 -> 1.0
        0xF210, // FADD FR1, FR2 -> FR2 = 2.0
        0xF39D, // FLDI1 FR3 -> 1.0
        0xF320, // FADD FR2, FR3 -> FR3 = 3.0
        0xF020, // FADD FR2, FR0 -> FR0 = 2.0
        0xF32E, // FMAC FR0, FR2, FR3 -> FR3 = FR0*FR2 + FR3 = 2*2 + 3 = 7.0
        0xF34D, // FNEG FR3 -> -7.0
        0xF35D, // FABS FR3 -> +7.0
        0xF33D, // FTRC FR3, FPUL -> FPUL = 7
        0xF42D, // FLOAT FPUL, FR4 -> FR4 = 7.0
        0xF344, // FCMP/EQ FR4, FR3 -> T = 1
        0xF3FD, // FSCHG -> SZ = 1 (64-bit FMOV!)
        0xF649, // FMOV @R4+, DR6 -> FR6 = mem[R4+0], FR7 = mem[R4+4], R4 += 8!
        0xF56A, // FMOV DR6, @R5 -> mem[R5+0] = FR6, mem[R5+4] = FR7 (8 bytes!)
        0xFBFD, // FRCHG -> flips FR bank: old FR0..15 become XF0..15!
        0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_sr(sr_bit::MD);
    cpu.set_pc(0x8000_1000);
    cpu.set_gpr(4, 0x8000_2000);
    cpu.set_gpr(5, 0x8000_2010);

    for _ in 0..ops.len() {
        cpu.step(&mut bus);
    }

    // After FRCHG, old FR bank is now in XF!
    assert_eq!(cpu.fpu().xf_f32(3), 7.0);
    assert_eq!(cpu.fpu().xf_f32(4), 7.0);
    assert_eq!(cpu.fpu().read_xd_bits(6), d_bits);
    assert_eq!(cpu.gpr(4), 0x8000_2008);
    assert_eq!(
        u32::from_le_bytes(bus.ram[0x2010..0x2014].try_into().unwrap()),
        (d_bits >> 32) as u32
    );
    assert_eq!(
        u32::from_le_bytes(bus.ram[0x2014..0x2018].try_into().unwrap()),
        d_bits as u32
    );
    assert!(cpu.state().t_flag());

    // Now test double-precision arithmetic (PR = 1), FCNVDS, FCNVSD, FSQRT!
    cpu.fpu_mut().frchg(); // flip back so DR6 = 3.25
    cpu.fpu_mut()
        .set_fpscr(fpscr_bit::PR | fpscr_bit::DN); // PR=1, RN=0, DN=1
    cpu.fpu_mut().write_dr_bits(8, 0.75f64.to_bits());
    let dops: [u16; 6] = [
        0xF680, // FADD DR8, DR6 -> 3.25 + 0.75 = 4.0
        0xF66D, // FSQRT DR6 -> 2.0
        0xF6BD, // FCNVDS DR6, FPUL -> 2.0f32 in FPUL
        0xFAAD, // FCNVSD FPUL, DR10 -> 2.0f64 in DR10
        0xF6A4, // FCMP/EQ DR10, DR6 -> T = 1
        0x0009,
    ];
    bus.load_code(0x1200, &dops);
    cpu.set_pc(0x8000_1200);
    for _ in 0..dops.len() {
        cpu.step(&mut bus);
    }
    assert_eq!(f64::from_bits(cpu.fpu().read_dr_bits(6)), 2.0);
    assert_eq!(f32::from_bits(cpu.fpu().fpul), 2.0);
    assert_eq!(f64::from_bits(cpu.fpu().read_dr_bits(10)), 2.0);
    assert!(cpu.state().t_flag());
}

#[test]
fn test_fsca_and_fsrra_accuracy_and_special_cases() {
    // Cardinal points exactness
    let (s0, c0) = fsca_sincos(0x0000);
    assert_eq!(f32::from_bits(s0), 0.0);
    assert_eq!(f32::from_bits(c0), 1.0);

    let (s90, c90) = fsca_sincos(0x4000);
    assert_eq!(f32::from_bits(s90), 1.0);
    assert_eq!(f32::from_bits(c90), 0.0);

    let (s180, c180) = fsca_sincos(0x8000);
    assert_eq!(f32::from_bits(s180), 0.0);
    assert_eq!(f32::from_bits(c180), -1.0);

    let (s270, c270) = fsca_sincos(0xC000);
    assert_eq!(f32::from_bits(s270), -1.0);
    assert_eq!(f32::from_bits(c270), 0.0);

    // Dense sweep across all 8 octants
    for step in (0u32..65536).step_by(137) {
        let (sb, cb) = fsca_sincos(step);
        let s = f32::from_bits(sb) as f64;
        let c = f32::from_bits(cb) as f64;
        let theta = (step as f64) * core::f64::consts::TAU / 65536.0;
        assert!(
            (s - theta.sin()).abs() < 1e-6,
            "FSCA sin mismatch at {step}: got {s}, expected {}",
            theta.sin()
        );
        assert!(
            (c - theta.cos()).abs() < 1e-6,
            "FSCA cos mismatch at {step}: got {c}, expected {}",
            theta.cos()
        );
    }

    // FSRRA exactness & special IEEE-754 inputs
    assert_eq!(f32::from_bits(fsrra_f32(4.0f32.to_bits(), true)), 0.5);
    assert_eq!(f32::from_bits(fsrra_f32(16.0f32.to_bits(), true)), 0.25);
    let inv_s2 = f32::from_bits(fsrra_f32(2.0f32.to_bits(), true));
    assert!((inv_s2 - core::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    assert_eq!(fsrra_f32(0.0f32.to_bits(), true), 0x7F80_0000); // +inf
    assert_eq!(fsrra_f32((-0.0f32).to_bits(), true), 0xFF80_0000); // -inf
    assert_eq!(fsrra_f32(0x7F80_0000, true), 0); // +0.0
    assert_eq!(fsrra_f32((-4.0f32).to_bits(), true), SH4_QNAN_F32);
    assert_eq!(fsrra_f32(SH4_QNAN_F32, true), SH4_QNAN_F32);
}

#[test]
fn test_ftrv_and_fipr_simd128_scalar_bit_exact_parity() {
    // 1. CPU instruction test for column-major XMTRX * FV0 and FIPR FV4, FV8
    let mut bus = MemBus::new(0x4000);
    let ops: [u16; 5] = [
        0xF1FD, // FTRV XMTRX, FV0
        0xF9ED, // FIPR FV4, FV8  (n = 0b10_01 -> fv_n=2 (FV8), fv_m=1 (FV4))
        0xF2FD, // FSCA FPUL, DR2
        0xF07D, // FSRRA FR0
        0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_sr(sr_bit::MD);
    cpu.set_pc(0x8000_1000);

    // Column-major 4x4 affine matrix in XF0..15:
    //   [ 2  0  0  10 ]   [ 1 ]   [ 12 ]
    //   [ 0  3  0  20 ] * [ 2 ] = [ 26 ]
    //   [ 0  0  4  30 ]   [ 3 ]   [ 42 ]
    //   [ 0  0  0   1 ]   [ 1 ]   [  1 ]
    let cols: [f32; 16] = [
        2.0, 0.0, 0.0, 0.0, // col 0: XF0..3
        0.0, 3.0, 0.0, 0.0, // col 1: XF4..7
        0.0, 0.0, 4.0, 0.0, // col 2: XF8..11
        10.0, 20.0, 30.0, 1.0, // col 3: XF12..15
    ];
    for (i, &c) in cols.iter().enumerate() {
        cpu.fpu_mut().set_xf_f32(i, c);
    }
    cpu.fpu_mut().set_fr_f32(0, 1.0);
    cpu.fpu_mut().set_fr_f32(1, 2.0);
    cpu.fpu_mut().set_fr_f32(2, 3.0);
    cpu.fpu_mut().set_fr_f32(3, 1.0);

    // FV4 = [1, 2, 3, 4], FV8 = [5, 6, 7, 8] -> dot = 5 + 12 + 21 + 32 = 70
    for i in 0..4 {
        cpu.fpu_mut().set_fr_f32(4 + i, (i + 1) as f32);
        cpu.fpu_mut().set_fr_f32(8 + i, (i + 5) as f32);
    }

    cpu.step(&mut bus); // FTRV XMTRX, FV0
    assert_eq!(cpu.fpu().fr_f32(0), 12.0);
    assert_eq!(cpu.fpu().fr_f32(1), 26.0);
    assert_eq!(cpu.fpu().fr_f32(2), 42.0);
    assert_eq!(cpu.fpu().fr_f32(3), 1.0);

    cpu.step(&mut bus); // FIPR FV4, FV8 -> FR11
    assert_eq!(cpu.fpu().fr_f32(11), 70.0);

    // 2. Exhaustive bit-exact parity check between `ftrv_simd` <-> `ftrv_scalar`
    //    and `fipr_simd` <-> `fipr_scalar` across regular, subnormal, inf, and NaN cases!
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u32 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };

    let special_vals: [u32; 10] = [
        0.0f32.to_bits(),
        (-0.0f32).to_bits(),
        1.0f32.to_bits(),
        (-3.5f32).to_bits(),
        0x0000_0001, // subnormal
        0x8000_0001, // negative subnormal
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        SH4_QNAN_F32,
        0x3F80_0001,
    ];

    for dn in [false, true] {
        for case in 0..128 {
            let mut m = [0u32; 16];
            let mut v = [0u32; 4];
            let mut u = [0u32; 4];
            for slot in &mut m {
                *slot = if case < 16 {
                    special_vals[(next_u32() as usize) % special_vals.len()]
                } else {
                    (((next_u32() as i32) as f32) * 1e-6).to_bits()
                };
            }
            for i in 0..4 {
                v[i] = if case < 16 {
                    special_vals[(next_u32() as usize) % special_vals.len()]
                } else {
                    (((next_u32() as i32) as f32) * 1e-6).to_bits()
                };
                u[i] = if case < 16 {
                    special_vals[(next_u32() as usize) % special_vals.len()]
                } else {
                    (((next_u32() as i32) as f32) * 1e-6).to_bits()
                };
            }
            assert_eq!(ftrv_simd(&m, v, dn), ftrv_scalar(&m, v, dn));
            assert_eq!(fipr_simd(u, v, dn), fipr_scalar(u, v, dn));
        }
    }
}

#[test]
fn test_fpu_disable_and_enabled_div_by_zero_trap() {
    let mut bus = MemBus::new(0x10000);
    let ops: [u16; 6] = [
        0xF08D, // 1000: FLDI0 FR0 -> raises FPU_DISABLE when SR.FD=1
        0xA002, // 1002: BRA +4
        0xF08D, // 1004: FLDI0 FR0 in delay slot -> SLOT_FPU_DISABLE (0x820), SPC=0x8000_1002!
        0xF19D, // 1006: FLDI1 FR1
        0xF103, // 1008: FDIV FR0, FR1 (1.0 / 0.0 -> trap when FPSCR Enable.Z set!)
        0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_vbr(0x8000_3000);
    cpu.set_sr(sr_bit::MD | sr_bit::FD);
    cpu.set_pc(0x8000_1000);

    // 1. General FPU Disable (`0x800`)
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_3100);
    assert_eq!(cpu.mmu().expevt, expevt::FPU_DISABLE);
    assert_eq!(cpu.spc(), 0x8000_1000);

    // 2. Slot FPU Disable (`0x820`)
    cpu.set_sr(sr_bit::MD | sr_bit::FD);
    cpu.set_pc(0x8000_1002);
    cpu.step(&mut bus); // BRA
    cpu.step(&mut bus); // FLDI0 in delay slot
    assert_eq!(cpu.pc(), 0x8000_3100);
    assert_eq!(cpu.mmu().expevt, expevt::SLOT_FPU_DISABLE);
    assert_eq!(cpu.spc(), 0x8000_1002);

    // 3. Enabled DivByZero FPU Exception (`0x120`)
    cpu.set_sr(sr_bit::MD);
    cpu.fpu_mut().set_fpscr(fpscr_bit::DN | (1 << 10)); // Enable.Z = bit 10
    cpu.fpu_mut().set_fr_f32(0, 0.0);
    cpu.set_pc(0x8000_1006);
    cpu.step(&mut bus); // FLDI1 FR1
    cpu.step(&mut bus); // FDIV FR0, FR1 -> trap!
    assert_eq!(cpu.pc(), 0x8000_3100);
    assert_eq!(cpu.mmu().expevt, expevt::FPU_EXCEPTION);
    assert_eq!(cpu.fpu().fr_f32(1), 1.0); // destination unmodified on trap!
}

#[test]
fn test_fpu_rounding_modes_denormals_and_ftrc_saturation() {
    use wasmulator_cpu_sh4::fp_math::{add_f32, f32_to_i32_trunc, f64_to_i32_trunc, i32_to_f32};
    use wasmulator_cpu_sh4::Sh4RoundMode;

    // 0x7FFF_FFFF -> RN rounds up to 2^31 (0x4F00_0000), RZ truncates to 0x4EFF_FFFF!
    let (rn, _) = i32_to_f32(i32::MAX, Sh4RoundMode::NearestEven);
    let (rz, _) = i32_to_f32(i32::MAX, Sh4RoundMode::Trunc);
    assert_eq!(rn, 0x4F00_0000);
    assert_eq!(rz, 0x4EFF_FFFF);

    // Subnormal preservation (DN=0) vs flush-to-zero (DN=1)
    let tiny = 0x0000_0001u32; // smallest positive subnormal
    let (sum_keep, _) = add_f32(tiny, tiny, Sh4RoundMode::NearestEven, false);
    let (sum_dn, _) = add_f32(tiny, tiny, Sh4RoundMode::NearestEven, true);
    assert_eq!(sum_keep, 0x0000_0002);
    assert_eq!(sum_dn, 0x0000_0000);

    // FTRC saturation edge cases (f32 and f64)
    assert_eq!(f32_to_i32_trunc(0x7F80_0000, true).0, i32::MAX); // +inf
    assert_eq!(f32_to_i32_trunc(0xFF80_0000, true).0, i32::MIN); // -inf
    assert_eq!(f32_to_i32_trunc(SH4_QNAN_F32, true).0, i32::MIN); // NaN
    assert_eq!(f32_to_i32_trunc((-2147483648.0f32).to_bits(), true).0, i32::MIN);
    assert_eq!(f64_to_i32_trunc(3.0e9f64.to_bits(), true).0, i32::MAX);
    assert_eq!(f64_to_i32_trunc((-3.0e9f64).to_bits(), true).0, i32::MIN);
    assert_eq!(f64_to_i32_trunc((-2147483648.5f64).to_bits(), true).0, i32::MIN);

    // Reserved FPSCR.RM = 0b11 (and 0b10) must fall back to NearestEven; only 0b01 is Trunc.
    assert_eq!(Sh4RoundMode::from_fpscr(0b00), Sh4RoundMode::NearestEven);
    assert_eq!(Sh4RoundMode::from_fpscr(0b01), Sh4RoundMode::Trunc);
    assert_eq!(Sh4RoundMode::from_fpscr(0b10), Sh4RoundMode::NearestEven);
    assert_eq!(Sh4RoundMode::from_fpscr(0b11), Sh4RoundMode::NearestEven);
    assert_eq!(
        Sh4RoundMode::from_fpscr(fpscr_bit::DN | 0b11),
        Sh4RoundMode::NearestEven
    );

    // Verify FSUB with FPSCR.RM = 0b11 rounds to NearestEven (matching RM = 0b00), not Trunc!
    let mut bus = MemBus::new(0x4000);
    bus.load_code(0x1000, &[0xF011]); // FSUB FR1, FR0
    let a = 1.0f32.to_bits();
    let b = 0x3280_0001u32; // < 0.5 ULP below 1.0: RN -> 1.0 (0x3F80_0000), RZ -> 0x3F7F_FFFF
    let mut run_fsub = |rm: u32| -> u32 {
        let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
        cpu.set_sr(sr_bit::MD);
        cpu.set_pc(0x8000_1000);
        cpu.fpu_mut().set_fpscr(fpscr_bit::DN | rm);
        cpu.fpu_mut().fr[0] = a;
        cpu.fpu_mut().fr[1] = b;
        cpu.step(&mut bus);
        cpu.fpu().fr[0]
    };
    let res_rn = run_fsub(0b00);
    let res_rz = run_fsub(0b01);
    let res_r3 = run_fsub(0b11);
    assert_ne!(res_rn, res_rz, "test inputs must distinguish RN vs RZ");
    assert_eq!(res_r3, res_rn, "reserved RM=0b11 must round as NearestEven");
}

#[test]
fn test_fmov_sz1_le_word_pair_order_and_8byte_alignment_traps() {
    let mut bus = MemBus::new(0x10000);
    // Write 16 sequential f32 matrix elements (column-major XMTRX like KOS `_mat_load`).
    for i in 0..16u32 {
        let val = (i as f32) + 1.0;
        let off = 0x2000 + (i as usize) * 4;
        bus.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    // Load all 16 floats into XMTRX via `FSCHG; 8x FMOV @R4+, XD{0..14}` + store back via `FMOV XD0, @R5`,
    // plus indexed `FMOV @(R0, R6), DR2` and `FMOV DR2, @-R7`.
    let ops: [u16; 14] = [
        0xF3FD, // FSCHG (SZ = 1)
        0xF149, // FMOV @R4+, XD0  -> XF0=1.0, XF1=2.0
        0xF349, // FMOV @R4+, XD2  -> XF2=3.0, XF3=4.0
        0xF549, // FMOV @R4+, XD4  -> XF4=5.0, XF5=6.0
        0xF749, // FMOV @R4+, XD6  -> XF6=7.0, XF7=8.0
        0xF949, // FMOV @R4+, XD8  -> XF8=9.0, XF9=10.0
        0xFB49, // FMOV @R4+, XD10 -> XF10=11.0, XF11=12.0
        0xFD49, // FMOV @R4+, XD12 -> XF12=13.0, XF13=14.0
        0xFF49, // FMOV @R4+, XD14 -> XF14=15.0, XF15=16.0
        0xF51A, // FMOV XD0, @R5   -> mem[R5+0]=1.0, mem[R5+4]=2.0
        0xF266, // FMOV @(R0, R6), DR2 -> FR2=3.0, FR3=4.0
        0xF72B, // FMOV DR2, @-R7  -> R7 -= 8; mem[R7+0]=3.0, mem[R7+4]=4.0
        0xF3FD, // FSCHG (SZ = 0)
        0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_sr(sr_bit::MD);
    cpu.set_vbr(0x8000_5000);
    cpu.set_pc(0x8000_1000);
    cpu.set_gpr(0, 8);
    cpu.set_gpr(4, 0x8000_2000);
    cpu.set_gpr(5, 0x8000_3000);
    cpu.set_gpr(6, 0x8000_2000);
    cpu.set_gpr(7, 0x8000_3010);

    for _ in 0..ops.len() {
        cpu.step(&mut bus);
    }

    for i in 0..16 {
        assert_eq!(
            cpu.fpu().xf_f32(i),
            (i as f32) + 1.0,
            "XMTRX XF[{i}] must match sequential LE word order"
        );
    }
    assert_eq!(cpu.fpu().fr_f32(2), 3.0);
    assert_eq!(cpu.fpu().fr_f32(3), 4.0);
    assert_eq!(
        f32::from_le_bytes(bus.ram[0x3000..0x3004].try_into().unwrap()),
        1.0
    );
    assert_eq!(
        f32::from_le_bytes(bus.ram[0x3004..0x3008].try_into().unwrap()),
        2.0
    );
    assert_eq!(cpu.gpr(7), 0x8000_3008);
    assert_eq!(
        f32::from_le_bytes(bus.ram[0x3008..0x300C].try_into().unwrap()),
        3.0
    );
    assert_eq!(
        f32::from_le_bytes(bus.ram[0x300C..0x3010].try_into().unwrap()),
        4.0
    );

    // 8-byte alignment traps on 4-byte-aligned (non-8-byte-aligned) addresses when SZ == 1:
    // Load at 0x8000_2004 -> ADDR_ERROR_LOAD (0x0E0), Rm unmodified!
    bus.load_code(0x1100, &[0xF149, 0xF51A]); // FMOV @R4+, XD0; FMOV XD0, @R5
    cpu.set_sr(sr_bit::MD);
    cpu.fpu_mut().set_fpscr(fpscr_bit::SZ | fpscr_bit::DN);
    cpu.set_pc(0x8000_1100);
    cpu.set_gpr(4, 0x8000_2004);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_5100);
    assert_eq!(cpu.mmu().expevt, expevt::ADDR_ERROR_LOAD);
    assert_eq!(cpu.mmu().tea, 0x8000_2004);
    assert_eq!(cpu.gpr_bank(4), 0x8000_2004);

    // Store at 0x8000_3004 -> ADDR_ERROR_STORE (0x100)!
    cpu.set_sr(sr_bit::MD);
    cpu.set_pc(0x8000_1102);
    cpu.set_gpr(5, 0x8000_3004);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_5100);
    assert_eq!(cpu.mmu().expevt, expevt::ADDR_ERROR_STORE);
    assert_eq!(cpu.mmu().tea, 0x8000_3004);
}
