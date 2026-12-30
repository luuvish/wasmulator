// SPDX-License-Identifier: MIT
//! Comprehensive Hitachi SH-4 ISA, branch/delay-slot, exception, bank-swap,
//! `DIV1`/`MAC`, cache/sync, and disassembler tests.

use wasmulator_cpu_sh4::{
    disassemble, disassemble_word, expevt, sr_bit, BusSh4, CacheOp, CpuSh4, InterpreterExecutor,
};

struct FlatBus {
    ram: Vec<u8>,
    cache_ops: Vec<(CacheOp, u32, u32)>,
}

impl FlatBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            cache_ops: Vec::new(),
        }
    }

    fn load_code(&mut self, paddr: u32, ops: &[u16]) {
        for (i, &op) in ops.iter().enumerate() {
            let off = (paddr as usize) + i * 2;
            self.ram[off..off + 2].copy_from_slice(&op.to_le_bytes());
        }
    }

    fn put_u32(&mut self, paddr: u32, val: u32) {
        let off = paddr as usize;
        self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn get_u32(&self, paddr: u32) -> u32 {
        let off = paddr as usize;
        u32::from_le_bytes(self.ram[off..off + 4].try_into().unwrap())
    }
}

impl BusSh4 for FlatBus {
    fn read8(&mut self, paddr: u32) -> u8 {
        self.ram.get(paddr as usize).copied().unwrap_or(0)
    }

    fn read16(&mut self, paddr: u32) -> u16 {
        let o = paddr as usize;
        if o + 2 <= self.ram.len() {
            u16::from_le_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }

    fn read32(&mut self, paddr: u32) -> u32 {
        let o = paddr as usize;
        if o + 4 <= self.ram.len() {
            u32::from_le_bytes([
                self.ram[o],
                self.ram[o + 1],
                self.ram[o + 2],
                self.ram[o + 3],
            ])
        } else {
            0
        }
    }

    fn write8(&mut self, paddr: u32, val: u8) {
        if let Some(b) = self.ram.get_mut(paddr as usize) {
            *b = val;
        }
    }

    fn write16(&mut self, paddr: u32, val: u16) {
        let o = paddr as usize;
        if o + 2 <= self.ram.len() {
            self.ram[o..o + 2].copy_from_slice(&val.to_le_bytes());
        }
    }

    fn write32(&mut self, paddr: u32, val: u32) {
        let o = paddr as usize;
        if o + 4 <= self.ram.len() {
            self.ram[o..o + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    fn peek16(&self, paddr: u32) -> u16 {
        let o = paddr as usize;
        if o + 2 <= self.ram.len() {
            u16::from_le_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }

    fn on_cache_op(&mut self, op: CacheOp, vaddr: u32, paddr: u32) {
        self.cache_ops.push((op, vaddr, paddr));
    }
}

fn new_cpu_at(pc: u32) -> CpuSh4<InterpreterExecutor> {
    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    // Privileged mode, BL=0 (allow exceptions), RB=0, IMASK=0.
    cpu.set_sr(sr_bit::MD);
    cpu.set_pc(pc);
    cpu
}

#[test]
fn test_data_transfer_and_addressing_modes() {
    let mut bus = FlatBus::new(0x10000);
    // Literal pool at 0x1020
    bus.put_u32(0x1020, 0xDEAD_BEEF);
    bus.write16(0x1024, 0xFE80); // -384 as i16

    // Code at P1 0x8000_1000 (phys 0x1000)
    let code: [u16; 16] = [
        0xE17F, // 1000: MOV #127, R1
        0xE280, // 1002: MOV #-128, R2
        0xD307, // 1004: MOV.L @(disp=7*4=28, (1004+4)&!3 = 1008 -> 1024? Wait: 1008 + 24 = 1020 => disp=6)
        0x0009, // 1006: NOP (replaced below)
        0x940D, // 1008: MOV.W @(13*2=26, 1008+4=100C -> 1026? Wait: 100C + 24 = 1024 => disp=12)
        0xC704, // 100A: MOVA @(4*4=16, (100A+4)&!3=100C -> 101C), R0
        0x6538, // 100C: SWAP.B R3, R5
        0x6639, // 100E: SWAP.W R3, R6
        0x265D, // 1010: XTRCT R5, R6
        0x673C, // 1012: EXTU.B R3, R7
        0x683D, // 1014: EXTU.W R3, R8
        0x693E, // 1016: EXTS.B R3, R9
        0x6A3F, // 1018: EXTS.W R3, R10
        0x0018, // 101A: SETT
        0x0B29, // 101C: MOVT R11
        0x0009, // 101E: NOP
    ];
    let mut fixed = code;
    fixed[2] = 0xD306; // (0x1004+4)&!3 = 0x1008; 0x1008 + 6*4 = 0x1020
    fixed[4] = 0x940C; // 0x1008+4 = 0x100C; 0x100C + 12*2 = 0x1024
    bus.load_code(0x1000, &fixed);

    let mut cpu = new_cpu_at(0x8000_1000);
    for _ in 0..16 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(1), 127);
    assert_eq!(cpu.gpr(2), (-128i32) as u32);
    assert_eq!(cpu.gpr(3), 0xDEAD_BEEF);
    assert_eq!(cpu.gpr(4), 0xFFFF_FE80);
    assert_eq!(cpu.gpr(0), 0x8000_101C);
    assert_eq!(cpu.gpr(5), 0xDEAD_EFBE);
    // SWAP.W(0xDEAD_BEEF) = 0xBEEF_DEAD; XTRCT(R5=0xDEAD_EFBE, R6=0xBEEF_DEAD) = 0xEFBE_BEEF
    assert_eq!(cpu.gpr(6), 0xEFBE_BEEF);
    assert_eq!(cpu.gpr(7), 0x0000_00EF);
    assert_eq!(cpu.gpr(8), 0x0000_BEEF);
    assert_eq!(cpu.gpr(9), 0xFFFF_FFEF);
    assert_eq!(cpu.gpr(10), 0xFFFF_BEEF);
    assert_eq!(cpu.gpr(11), 1);
}

#[test]
fn test_postinc_predec_and_aliasing_edge_cases() {
    let mut bus = FlatBus::new(0x10000);
    bus.put_u32(0x2000, 0x1122_3344);
    bus.put_u32(0x2004, 0x5566_7788);

    // Test MOV.L @R4+, R4 (n == m -> R4 gets loaded value, NOT incremented!)
    // and MOV.L R5, @-R5 (n == m -> writes R5 - 4 to @(R5 - 4), sets R5 = R5 - 4!)
    let code: [u16; 6] = [
        0x6146, // MOV.L @R4+, R1  -> R1=0x1122_3344, R4=0x8000_2004
        0x6446, // MOV.L @R4+, R4  -> R4=0x5566_7788 (no post-inc overwrite!)
        0x2556, // MOV.L R5, @-R5  -> R5=0x8000_3000 - 4 = 0x8000_2FFC, mem[2FFC]=0x8000_2FFC
        0x1612, // MOV.L R1, @(8, R6)
        0x5762, // MOV.L @(8, R6), R7
        0x0009,
    ];
    bus.load_code(0x1000, &code);

    let mut cpu = new_cpu_at(0x8000_1000);
    cpu.set_gpr(4, 0x8000_2000);
    cpu.set_gpr(5, 0x8000_3000);
    cpu.set_gpr(6, 0x8000_4000);

    for _ in 0..6 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(1), 0x1122_3344);
    assert_eq!(cpu.gpr(4), 0x5566_7788);
    assert_eq!(cpu.gpr(5), 0x8000_2FFC);
    assert_eq!(bus.get_u32(0x2FFC), 0x8000_2FFC);
    assert_eq!(cpu.gpr(7), 0x1122_3344);
}

#[test]
fn test_arithmetic_carry_overflow_shifts_and_dynamic_shifts() {
    let mut bus = FlatBus::new(0x10000);
    let ops: [u16; 14] = [
        0x0008, // CLRT
        0x312E, // ADDC R2, R1
        0x0329, // MOVT R3
        0x345A, // SUBC R5, R4
        0x0629, // MOVT R6
        0x378F, // ADDV R8, R7
        0x0929, // MOVT R9
        0x3A8B, // SUBV R8, R10
        0x0B29, // MOVT R11
        0x4CDC, // SHAD R13, R12
        0x4C0D, // SHLD R0, R12 (s = -4)
        0x4E1C, // SHAD R1, R14 (R1 = -32)
        0x4F1D, // SHLD R1, R15 (R1 = -32)
        0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = new_cpu_at(0x8000_1000);
    cpu.set_gpr(1, 0xFFFF_FFFF);
    cpu.set_gpr(2, 1);
    cpu.set_gpr(4, 0);
    cpu.set_gpr(5, 0);
    cpu.set_gpr(7, 0x7FFF_FFFF);
    cpu.set_gpr(8, 1);
    cpu.set_gpr(10, 0x8000_0000);
    cpu.set_gpr(12, 0x8000_0000);
    cpu.set_gpr(13, (-4i32) as u32); // arithmetic right shift by 4 -> 0xF800_0000
    cpu.set_gpr(0, (-4i32) as u32); // logical right shift by 4 -> 0x0F80_0000
    cpu.set_gpr(14, 0x8000_1234);
    cpu.set_gpr(15, 0xFFFF_FFFF);

    // Execute first 11 instructions, then set R1 = -32 before SHAD/SHLD -32
    for _ in 0..11 {
        cpu.step(&mut bus);
    }
    cpu.set_gpr(1, (-32i32) as u32);
    for _ in 0..3 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(3), 1);
    assert_eq!(cpu.gpr(4), 0xFFFF_FFFF);
    assert_eq!(cpu.gpr(6), 1);
    assert_eq!(cpu.gpr(7), 0x8000_0000);
    assert_eq!(cpu.gpr(9), 1);
    assert_eq!(cpu.gpr(10), 0x7FFF_FFFF);
    assert_eq!(cpu.gpr(11), 1);
    assert_eq!(cpu.gpr(12), 0x0F80_0000);
    assert_eq!(cpu.gpr(14), 0xFFFF_FFFF);
    assert_eq!(cpu.gpr(15), 0);
}

#[test]
fn test_div0u_div0s_div1_unsigned_and_signed_division() {
    // 1. Standard SH-4 32 / 16 -> 16 unsigned division routine (`DIV0U` + 16x `DIV1` + `ROTCL`):
    //    dividend in R1, divisor << 16 in R2 -> quotient in R1[15:0].
    let mut bus = FlatBus::new(0x10000);
    let mut ops = Vec::new();
    ops.push(0x0019); // DIV0U
    ops.extend(core::iter::repeat_n(0x3124, 16)); // 16x DIV1 R2, R1
    ops.push(0x4124); // ROTCL R1
    ops.push(0x0009); // NOP
    bus.load_code(0x1000, &ops);

    for &(dividend, divisor) in &[
        (1000u32, 7u32),
        (65535, 1),
        (0, 123),
        (0x0123_4567, 0x4567),
        (0x000F_4240, 0x03E8),
    ] {
        let mut cpu = new_cpu_at(0x8000_1000);
        cpu.set_gpr(1, dividend);
        cpu.set_gpr(2, divisor << 16);
        for _ in 0..ops.len() {
            cpu.step(&mut bus);
        }
        let quot = cpu.gpr(1) & 0xFFFF;
        assert_eq!(
            quot,
            dividend / divisor,
            "unsigned DIV1 failed for {dividend} / {divisor}"
        );
    }

    // 2. Standard SH-4 32 / 16 signed division using DIV0S + 16x DIV1 (Hitachi SH-4 manual algorithm):
    //    R1 = dividend (upper 16 bits = sign extension of lower 16 bits or 32-bit dividend / 16-bit divisor),
    //    R2 = divisor << 16.
    //    Algorithm:
    //      if dividend < 0, subtract 1 from dividend (actually standard SH-4 signed 32/16 uses:
    //      EXTS.W / sign extend; DIV0S R2, R1; 16x DIV1; ROTCL R1; adjust negative quotient by +1).
    let mut sops = Vec::new();
    sops.push(0x2127); // DIV0S R2, R1
    sops.extend(core::iter::repeat_n(0x3124, 16)); // 16x DIV1 R2, R1
    sops.push(0x4124); // ROTCL R1
    sops.push(0x611F); // EXTS.W R1, R1
    sops.push(0x0009);
    bus.load_code(0x2000, &sops);

    // Positive / positive: 1000 / 7 = 142
    let mut cpu = new_cpu_at(0x8000_2000);
    cpu.set_gpr(1, 1000);
    cpu.set_gpr(2, 7u32 << 16);
    for _ in 0..sops.len() {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.gpr(1) as i32, 142);

    // Negative / positive: (-1000) / 7 -> raw 1's-complement quotient is -143, +1 = -142!
    let mut cpu = new_cpu_at(0x8000_2000);
    cpu.set_gpr(1, (-1000i32) as u32);
    cpu.set_gpr(2, 7u32 << 16);
    for _ in 0..sops.len() {
        cpu.step(&mut bus);
    }
    assert_eq!((cpu.gpr(1) as i32) + 1, -142);
}

#[test]
fn test_mul_dmul_and_mac_with_saturation() {
    let mut bus = FlatBus::new(0x10000);
    // Data for MAC.L and MAC.W
    bus.put_u32(0x2000, 0x7FFF_FFFF);
    bus.put_u32(0x2004, 0x7FFF_FFFF);
    bus.write16(0x2100, 0x7FFF);
    bus.write16(0x2102, 0x7FFF);

    let ops: [u16; 12] = [
        0x0028, // CLRMAC
        0x0127, // MUL.L R2, R1 -> MACL = R1 * R2
        0x031A, // STS MACL, R3
        0x312D, // DMULS.L R2, R1 -> MACH:MACL = -100 * 200 = -20000
        0x040A, // STS MACH, R4
        0x051A, // STS MACL, R5
        0x0058, // SETS (enable saturation)
        0x0028, // CLRMAC
        0x067F, // MAC.L @R7+, @R6+ (0x7FFF_FFFF * 0x7FFF_FFFF -> saturates to 48-bit max 0x0000_7FFF_FFFF_FFFF)
        0x080A, // STS MACH, R8
        0x091A, // STS MACL, R9
        0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = new_cpu_at(0x8000_1000);
    cpu.set_gpr(1, (-100i32) as u32);
    cpu.set_gpr(2, 200);
    cpu.set_gpr(6, 0x8000_2000);
    cpu.set_gpr(7, 0x8000_2004);

    for _ in 0..ops.len() {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(3), (-20_000i32) as u32);
    assert_eq!(cpu.gpr(4), 0xFFFF_FFFF);
    assert_eq!(cpu.gpr(5), (-20_000i32) as u32);
    assert_eq!(cpu.gpr(8), 0x0000_7FFF);
    assert_eq!(cpu.gpr(9), 0xFFFF_FFFF);
    assert_eq!(cpu.gpr(6), 0x8000_2004);
    assert_eq!(cpu.gpr(7), 0x8000_2008);

    // MAC.W with saturation (SR.S = 1): (-32768)*(-32768) = +2^30, twice = +2^31 -> saturates MACL to 0x7FFF_FFFF, MACH |= 1
    let macw_ops: [u16; 6] = [
        0x0028, // CLRMAC
        0x0058, // SETS
        0x467F, // MAC.W @R7+, @R6+
        0x467F, // MAC.W @R7+, @R6+ (second time -> overflow 32-bit signed!)
        0x0009, 0x0009,
    ];
    bus.write16(0x2100, 0x8000);
    bus.write16(0x2102, 0x8000);
    bus.write16(0x2104, 0x8000);
    bus.write16(0x2106, 0x8000);
    bus.load_code(0x1100, &macw_ops);
    cpu.set_pc(0x8000_1100);
    cpu.set_gpr(6, 0x8000_2100);
    cpu.set_gpr(7, 0x8000_2102);
    for _ in 0..4 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.macl(), 0x7FFF_FFFF);
    assert_eq!(cpu.mach() & 1, 1);
}

#[test]
fn test_delay_slot_exceptions_trapa_rte_and_bank_swap() {
    let mut bus = FlatBus::new(0x10000);
    // Main code at 0x8000_1000:
    //   1000: MOV #0x11, R0
    //   1002: TRAPA #0x25      -> enters VBR+0x100 (0x8000_2100) with SPC=0x8000_1004, RB=1 (bank swapped!)
    //   1004: MOV #0x22, R1    -> executes after RTE restores RB=0 (R0 must still be 0x11!)
    //   1006: BRA +4           -> delay slot at 1008
    //   1008: BRA +0           -> SLOT ILLEGAL INSTRUCTION! EXPEVT=0x1A0, SPC=0x8000_1006!
    let main_ops: [u16; 5] = [
        0xE011, // MOV #0x11, R0
        0xC325, // TRAPA #0x25
        0xE122, // MOV #0x22, R1
        0xA002, // BRA +4
        0xA000, // BRA +0 (slot illegal!)
    ];
    bus.load_code(0x1000, &main_ops);

    // General Exception Handler at VBR + 0x100 = 0x8000_2100:
    //   2100: MOV #0x55, R0    (writes BANK 1 R0!)
    //   2102: STC R0_BANK, R2  (reads BANK 0 R0 = 0x11 into BANK 1 R2!)
    //   2104: STC SGR, R3      (reads saved R15!)
    //   2106: RTE
    //   2108: NOP              (delay slot of RTE executes under restored SR!)
    let handler_ops: [u16; 5] = [
        0xE055, // MOV #0x55, R0
        0x0282, // STC R0_BANK, R2
        0x033A, // STC SGR, R3
        0x002B, // RTE
        0x0009, // NOP
    ];
    bus.load_code(0x2100, &handler_ops);

    let mut cpu = new_cpu_at(0x8000_1000);
    cpu.set_vbr(0x8000_2000);
    cpu.set_gpr(15, 0x8000_F000);

    // Execute MOV #0x11, R0 & TRAPA #0x25
    cpu.step(&mut bus);
    cpu.step(&mut bus);

    assert_eq!(cpu.pc(), 0x8000_2100);
    assert_eq!(cpu.spc(), 0x8000_1004);
    assert_eq!(cpu.sgr(), 0x8000_F000);
    assert_eq!(cpu.mmu().expevt, expevt::TRAPA);
    assert_eq!(cpu.mmu().tra, 0x25 << 2);
    assert_ne!(cpu.sr() & (sr_bit::MD | sr_bit::BL | sr_bit::RB), 0);

    // Execute exception handler through RTE + NOP
    for _ in 0..5 {
        cpu.step(&mut bus);
    }

    // Back in main code with Bank 0 restored!
    assert_eq!(cpu.pc(), 0x8000_1004);
    assert_eq!(cpu.sr() & sr_bit::RB, 0);
    assert_eq!(cpu.sr() & sr_bit::BL, 0);
    assert_eq!(cpu.gpr(0), 0x11); // Bank 0 R0 preserved!
    assert_eq!(cpu.gpr_bank(0), 0x55); // Bank 1 R0 modified by handler!
    assert_eq!(cpu.gpr_bank(2), 0x11); // Handler read R0_BANK = 0x11!
    assert_eq!(cpu.gpr_bank(3), 0x8000_F000); // Handler read SGR = R15!

    // Step MOV #0x22, R1, then BRA +4, then slot-illegal BRA +0
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(1), 0x22);
    cpu.step(&mut bus); // BRA enters delay slot
    assert!(cpu.in_delay_slot());
    cpu.step(&mut bus); // BRA in delay slot raises SLOT_ILLEGAL_INSN!
    assert_eq!(cpu.pc(), 0x8000_2100);
    assert_eq!(cpu.mmu().expevt, expevt::SLOT_ILLEGAL_INSN);
    assert_eq!(cpu.spc(), 0x8000_1006); // Points to the BRANCH instruction!
}

#[test]
fn test_cache_sync_tas_and_disassembler() {
    let mut bus = FlatBus::new(0x10000);
    bus.write8(0x3000, 0x00);
    bus.write8(0x3001, 0x05);

    let ops: [u16; 8] = [
        0x411B, // TAS.B @R1 (0x00 -> T=1, writes 0x80)
        0x0229, // MOVT R2
        0x431B, // TAS.B @R3 (0x05 -> T=0, writes 0x85)
        0x0429, // MOVT R4
        0x05C3, // MOVCA.L R0, @R5
        0x0593, // OCBI @R5
        0x05A3, // OCBP @R5
        0x05B3, // OCBWB @R5
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = new_cpu_at(0x8000_1000);
    cpu.set_gpr(0, 0xCAFE_BABE);
    cpu.set_gpr(1, 0x8000_3000);
    cpu.set_gpr(3, 0x8000_3001);
    cpu.set_gpr(5, 0x8000_3010);

    for _ in 0..8 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(2), 1);
    assert_eq!(bus.read8(0x3000), 0x80);
    assert_eq!(cpu.gpr(4), 0);
    assert_eq!(bus.read8(0x3001), 0x85);
    assert_eq!(bus.get_u32(0x3010), 0xCAFE_BABE);
    assert_eq!(
        bus.cache_ops,
        vec![
            (CacheOp::Movca, 0x8000_3010, 0x3010),
            (CacheOp::Ocbi, 0x8000_3010, 0x3010),
            (CacheOp::Ocbp, 0x8000_3010, 0x3010),
            (CacheOp::Ocbwb, 0x8000_3010, 0x3010),
        ]
    );

    // Disassembler verification across ISA + FPU modes
    assert_eq!(disassemble(0x8C01_0000, 0x0009, 0), "NOP");
    assert_eq!(disassemble(0x8C01_0000, 0xE07F, 0), "MOV #127, R0");
    assert_eq!(disassemble(0x8C01_0000, 0xF1FD, 0), "FTRV XMTRX, FV0");
    assert_eq!(disassemble(0x8C01_0000, 0xF6ED, 0), "FIPR FV8, FV4");
    assert_eq!(disassemble(0x8C01_0000, 0xF2FD, 0), "FSCA FPUL, DR2");
    assert_eq!(disassemble(0x8C01_0000, 0xF47D, 0), "FSRRA FR4");
    assert_eq!(disassemble(0x8C01_0000, 0xFBFD, 0), "FRCHG");
    assert_eq!(disassemble(0x8C01_0000, 0xF3FD, 0), "FSCHG");
    assert_eq!(
        disassemble_word(0x8C01_0000, 0xF240, 1 << 19).as_str(),
        "FADD DR4, DR2"
    );
    assert_eq!(
        disassemble_word(0x8C01_0000, 0xF35C, 1 << 20).as_str(),
        "FMOV XD4, XD2"
    );
}

#[test]
fn test_user_mode_privilege_faults_and_bl_reset() {
    let mut bus = FlatBus::new(0x10000);
    // Code in U0 (`0x0000_1000`) executed in User mode (`SR.MD == 0`):
    let ops: [u16; 6] = [
        0x400E, // 1000: LDC R0, SR (privileged -> ILLEGAL_INSN 0x180)
        0x0038, // 1002: LDTLB (privileged -> ILLEGAL_INSN 0x180)
        0x001B, // 1004: SLEEP (privileged -> ILLEGAL_INSN 0x180)
        0x6122, // 1006: MOV.L @R2, R1 (R2 = P1 0x8000_2000 -> ADDR_ERROR_LOAD 0x0E0)
        0xC301, // 1008: TRAPA #1 (with BL=1 -> MANUAL_RESET 0x020 at PC=0xA000_0000!)
        0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_vbr(0x8000_5000);

    for &(pc, expected_evt) in &[
        (0x0000_1000u32, expevt::ILLEGAL_INSN),
        (0x0000_1002, expevt::ILLEGAL_INSN),
        (0x0000_1004, expevt::ILLEGAL_INSN),
        (0x0000_1006, expevt::ADDR_ERROR_LOAD),
    ] {
        cpu.set_sr(0); // User mode, BL = 0
        cpu.set_pc(pc);
        cpu.set_gpr(2, 0x8000_2000);
        cpu.step(&mut bus);
        assert_eq!(cpu.pc(), 0x8000_5100);
        assert_eq!(cpu.mmu().expevt, expected_evt);
        assert_eq!(cpu.spc(), pc);
    }

    // Exception while SR.BL == 1 triggers manual reset to 0xA000_0000!
    cpu.set_sr(sr_bit::MD | sr_bit::BL);
    cpu.set_pc(0x8000_1008);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0xA000_0000);
    assert_eq!(cpu.mmu().expevt, expevt::MANUAL_RESET);
}

#[test]
fn test_ldc_ssr_preserves_raw_32bit_bits_and_rte_masks_sr() {
    let mut bus = FlatBus::new(0x10000);
    // Raw unmasked 32-bit value with reserved bits set (including bit 31, bits 27..16, bits 14..10, bits 3..2)
    let raw_ssr_1 = 0xFFFF_FFFFu32;
    let raw_ssr_2 = 0x8F12_3C0Cu32 | sr_bit::MD | sr_bit::T;
    bus.put_u32(0x2000, raw_ssr_2);

    let ops: [u16; 8] = [
        0x403E, // LDC R0, SSR     -> SSR = raw_ssr_1 (unmasked!)
        0x0132, // STC SSR, R1     -> R1 == raw_ssr_1
        0x4237, // LDC.L @R2+, SSR -> SSR = raw_ssr_2 (unmasked!), R2 += 4
        0x0332, // STC SSR, R3     -> R3 == raw_ssr_2
        0x444E, // LDC R4, SPC     -> SPC = 0x8000_1020
        0x002B, // RTE             -> SR = raw_ssr_2 & VALID_MASK
        0x0009, // NOP (delay slot)
        0x0009,
    ];
    bus.load_code(0x1000, &ops);
    bus.load_code(0x1020, &[0x0009]);

    let mut cpu = new_cpu_at(0x8000_1000);
    cpu.set_gpr(0, raw_ssr_1);
    cpu.set_gpr(2, 0x8000_2000);
    cpu.set_gpr(4, 0x8000_1020);

    for _ in 0..7 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(1), raw_ssr_1, "LDC Rm, SSR must preserve all 32 raw bits");
    assert_eq!(cpu.gpr(3), raw_ssr_2, "LDC.L @Rm+, SSR must preserve all 32 raw bits");
    assert_eq!(cpu.gpr(2), 0x8000_2004);
    assert_eq!(cpu.ssr(), raw_ssr_2);
    assert_eq!(cpu.pc(), 0x8000_1020);
    assert_eq!(
        cpu.sr(),
        raw_ssr_2 & sr_bit::VALID_MASK,
        "RTE must mask SSR via set_sr(VALID_MASK)"
    );
}

#[test]
fn test_decoded_block_cache_exact_non_colliding_page_invalidation() {
    use wasmulator_cpu_sh4::{DecodedBlockCache, PAGE_SHIFT};

    let mut bus = FlatBus::new(0x10000);
    // Code on physical page 0x1000: `ADD #1, R1; DT R2; BF -6`
    bus.load_code(
        0x1000,
        &[
            0x7101, // ADD #1, R1
            0x4210, // DT R2
            0x8BFD, // BF 0x8000_1000 (disp=-3: (1004+4)-6 = 1002? wait: 1004+4 - 8 = 1000 -> -4 = 0xFC)
            0x0009,
        ],
    );
    bus.load_code(0x1004, &[0x8BFC]);

    let mut cpu = CpuSh4::with_executor(DecodedBlockCache::new());
    cpu.set_sr(sr_bit::MD);
    cpu.set_pc(0x8000_1000);
    cpu.set_gpr(1, 0);
    cpu.set_gpr(2, 100);

    // Warm block on page 0x0000_1000
    cpu.step_block(&mut bus, 9);
    let misses_before = cpu.executor().misses();
    assert_eq!(misses_before, 1);

    // Find a distinct physical page that hashes to the exact same 4096-entry bucket as 0x0000_1000
    let page_bucket = |p: u32| -> usize {
        let page_num = p >> PAGE_SHIFT;
        let mixed = page_num.wrapping_mul(0x9E37_79B9);
        ((mixed ^ (mixed >> 16)) as usize) & 4095
    };
    let target_bucket = page_bucket(0x0000_1000);
    let mut colliding = 0x0400_0000u32;
    while page_bucket(colliding) != target_bucket || colliding == 0x0000_1000 {
        colliding = colliding.wrapping_add(0x1000);
    }

    // Invalidating the colliding non-code page MUST NOT cause any cache miss on 0x0000_1000!
    cpu.invalidate_page(colliding);
    cpu.step_block(&mut bus, 9);
    assert_eq!(
        cpu.executor().misses(),
        misses_before,
        "colliding non-code page invalidation must not evict decoded block"
    );

    // Sub-page disjoint data write on the SAME 4 KiB page (like KOS `krn_stack`
    // at `+0x0078..+0x007B` adjacent to `_irq_save_regs` at `+0x007C`) MUST NOT
    // evict the decoded block at `0x0000_1000..=0x0000_1007`!
    cpu.executor_mut().invalidate_range(0x0000_1078, 0x0000_107B);
    cpu.step_block(&mut bus, 9);
    assert_eq!(
        cpu.executor().misses(),
        misses_before,
        "disjoint same-page data write must not evict decoded block"
    );

    // Sub-page write overlapping the code span (`0x0000_1004..=0x0000_1005`) MUST evict!
    cpu.executor_mut().invalidate_range(0x0000_1004, 0x0000_1005);
    cpu.step_block(&mut bus, 9);
    assert_eq!(cpu.executor().misses(), misses_before + 1);

    // Full-page invalidation of the exact code page MUST also invalidate and re-decode!
    cpu.invalidate_page(0x0000_1000);
    cpu.step_block(&mut bus, 9);
    assert_eq!(cpu.executor().misses(), misses_before + 2);
}
