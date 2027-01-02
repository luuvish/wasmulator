// SPDX-License-Identifier: MIT
//! Comprehensive unit tests and SingleStepTests/65x02 JSON vector harness for `wasmulator-cpu-6502`.

use std::path::{Path, PathBuf};
use wasmulator_cpu_6502::{
    disassemble_at, flags, vectors, AddressingMode, Bus6502, Cpu6502, Cpu6502Config, OPCODE_TABLE,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum BusAccess {
    Read(u16, u8),
    Write(u16, u8),
}

struct TestBus {
    ram: [u8; 65536],
    log: Vec<BusAccess>,
    record: bool,
}

impl TestBus {
    fn new() -> Self {
        Self {
            ram: [0u8; 65536],
            log: Vec::new(),
            record: false,
        }
    }

    fn load(&mut self, addr: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.ram[addr.wrapping_add(i as u16) as usize] = b;
        }
    }

    fn set_vector(&mut self, vec_addr: u16, target: u16) {
        let [lo, hi] = target.to_le_bytes();
        self.ram[vec_addr as usize] = lo;
        self.ram[vec_addr.wrapping_add(1) as usize] = hi;
    }
}

impl Bus6502 for TestBus {
    fn read(&mut self, addr: u16) -> u8 {
        let v = self.ram[addr as usize];
        if self.record {
            self.log.push(BusAccess::Read(addr, v));
        }
        v
    }

    fn write(&mut self, addr: u16, val: u8) {
        self.ram[addr as usize] = val;
        if self.record {
            self.log.push(BusAccess::Write(addr, val));
        }
    }

    fn peek(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }
}

#[test]
fn opcode_table_counts_and_disassembler() {
    let official_count = OPCODE_TABLE.iter().filter(|o| o.official).count();
    let illegal_count = OPCODE_TABLE.iter().filter(|o| !o.official).count();
    assert_eq!(official_count, 151);
    assert_eq!(illegal_count, 105);

    let mut bus = TestBus::new();
    bus.load(
        0x8000,
        &[
            0xA9, 0x42, // LDA #$42
            0x8D, 0x00, 0x20, // STA $2000
            0xD0, 0xFC, // BNE $8003
            0x6C, 0xFF, 0x02, // JMP ($02FF)
            0xA7, 0x10, // *LAX $10
            0x0A, // ASL A
            0xEA, // NOP
        ],
    );

    let d0 = disassemble_at(&bus, 0x8000);
    assert_eq!(d0.len, 2);
    assert_eq!(d0.format_text(), "LDA #$42");

    let d1 = disassemble_at(&bus, 0x8002);
    assert_eq!(d1.len, 3);
    assert_eq!(d1.format_text(), "STA $2000");

    let d2 = disassemble_at(&bus, 0x8005);
    assert_eq!(d2.len, 2);
    assert_eq!(d2.mode, AddressingMode::Relative);
    assert_eq!(d2.format_text(), "BNE $8003");

    let d3 = disassemble_at(&bus, 0x8007);
    assert_eq!(d3.format_text(), "JMP ($02FF)");

    let d4 = disassemble_at(&bus, 0x800A);
    assert!(!d4.official);
    assert_eq!(d4.format_text(), "*LAX $10");

    let d5 = disassemble_at(&bus, 0x800C);
    assert_eq!(d5.format_text(), "ASL A");

    let d6 = disassemble_at(&bus, 0x800D);
    assert_eq!(d6.format_text(), "NOP");
}

#[test]
fn power_on_reset_and_trace_snapshot() {
    let mut bus = TestBus::new();
    bus.set_vector(vectors::RESET, 0xC000);
    bus.load(0xC000, &[0xA2, 0x55]); // LDX #$55

    let mut cpu = Cpu6502::new_2a03();
    cpu.power_on(&mut bus);
    assert_eq!(cpu.pc, 0xC000);
    assert_eq!(cpu.sp, 0xFD);
    assert_eq!(cpu.p, 0x24);
    assert_eq!(cpu.cycles, 7);

    let (cyc, trace) = cpu.step_with_trace(&mut bus);
    assert_eq!(cyc, 2);
    assert_eq!(trace.pc, 0xC000);
    assert_eq!(trace.opcode, 0xA2);
    assert_eq!(trace.bytes, [0xA2, 0x55, 0x00]);
    assert_eq!(trace.len, 2);
    assert_eq!(trace.sp, 0xFD);
    assert_eq!(trace.p, 0x24);
    assert_eq!(trace.cycles, 7);
    assert_eq!(cpu.x, 0x55);
    assert_eq!(cpu.cycles, 9);
}

#[test]
fn addressing_modes_page_crossing_and_zp_wrap() {
    let mut bus = TestBus::new();
    bus.set_vector(vectors::RESET, 0x0200);
    // ZP wrap: LDX #$05; LDA $FE,X -> reads $0003
    bus.ram[0x0003] = 0x77;
    // Abs,X no page cross vs page cross
    bus.ram[0x10F5] = 0x11;
    bus.ram[0x1104] = 0x22;
    // Indirect,X wrap in ZP: ($FF,X) with X=1 -> ptr at $00/$01 -> $2005
    bus.ram[0x0000] = 0x05;
    bus.ram[0x0001] = 0x20;
    bus.ram[0x2005] = 0x33;
    // Indirect,Y wrap in ZP ($FF/$00) + page cross
    bus.ram[0x00FF] = 0xFE;
    // high byte comes from $0000 which is 0x05 -> base = $05FE, + Y(4) = $0602 (page cross)
    bus.ram[0x0602] = 0x44;

    bus.load(
        0x0200,
        &[
            0xA2, 0x05, // LDX #$05 (2)
            0xB5, 0xFE, // LDA $FE,X -> $0003 (4)
            0xBD, 0xF0, 0x10, // LDA $10F0,X -> $10F5, no cross (4)
            0xBD, 0xFF, 0x10, // LDA $10FF,X -> $1104, page cross (5)
            0x9D, 0xF0, 0x10, // STA $10F0,X -> always 5 cycles even without page cross
            0xA2, 0x01, // LDX #$01 (2)
            0xA1, 0xFF, // LDA ($FF,X) -> $2005 (6)
            0xA0, 0x04, // LDY #$04 (2)
            0xB1, 0xFF, // LDA ($FF),Y -> $0602, page cross (6)
        ],
    );

    let mut cpu = Cpu6502::new_2a03();
    cpu.power_on(&mut bus);

    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.a, 0x77);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.a, 0x11);
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(cpu.a, 0x22);
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(bus.ram[0x10F5], 0x22);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(cpu.a, 0x33);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(cpu.a, 0x44);
}

#[test]
fn rmw_dummy_write_and_jmp_indirect_page_bug() {
    let mut bus = TestBus::new();
    bus.ram[0x0040] = 0x10;
    bus.ram[0x02FF] = 0x34;
    bus.ram[0x0200] = 0x12; // Wrapped high byte (buggy NMOS 6502 target = $1234)
    bus.ram[0x0300] = 0x99; // Must NOT be read by JMP ($02FF)
    bus.load(
        0x0400,
        &[
            0xE6, 0x40, // INC $40 (5 cycles, dummy write $10 before $11)
            0x6C, 0xFF, 0x02, // JMP ($02FF) (5 cycles)
        ],
    );

    let mut cpu = Cpu6502::new_2a03();
    cpu.pc = 0x0400;
    bus.record = true;

    let cyc = cpu.step(&mut bus);
    assert_eq!(cyc, 5);
    assert_eq!(bus.ram[0x0040], 0x11);
    assert_eq!(
        bus.log,
        vec![
            BusAccess::Read(0x0400, 0xE6),
            BusAccess::Read(0x0401, 0x40),
            BusAccess::Read(0x0040, 0x10),
            BusAccess::Write(0x0040, 0x10),
            BusAccess::Write(0x0040, 0x11),
        ]
    );

    bus.log.clear();
    let cyc = cpu.step(&mut bus);
    assert_eq!(cyc, 5);
    assert_eq!(cpu.pc, 0x1234);
    assert_eq!(
        bus.log,
        vec![
            BusAccess::Read(0x0402, 0x6C),
            BusAccess::Read(0x0403, 0xFF),
            BusAccess::Read(0x0404, 0x02),
            BusAccess::Read(0x02FF, 0x34),
            BusAccess::Read(0x0200, 0x12),
        ]
    );
}

#[test]
fn branch_penalties_taken_not_taken_and_page_cross() {
    let mut bus = TestBus::new();
    // Place BNE at $02FD so next PC is $02FF; +2 crosses to $0301
    bus.load(
        0x02FB,
        &[
            0xF0, 0x04, // BEQ +4 (not taken when Z=0 -> 2 cycles)
            0xD0, 0x02, // BNE +2 (taken, $02FF -> $0301 page cross -> 4 cycles)
        ],
    );
    bus.load(
        0x0301,
        &[
            0xD0, 0x02, // BNE +2 (taken, $0303 -> $0305 same page -> 3 cycles)
        ],
    );

    let mut cpu = Cpu6502::new_2a03();
    cpu.pc = 0x02FB;
    cpu.set_flag(flags::Z, false);

    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.pc, 0x02FD);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.pc, 0x0301);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.pc, 0x0305);
}

#[test]
fn adc_sbc_binary_vs_nmos_decimal_mode() {
    let mut bus = TestBus::new();
    // Program: SED; CLC; LDA #$99; ADC #$01; SEC; LDA #$40; SBC #$13
    let prog = [
        0xF8, // SED
        0x18, // CLC
        0xA9, 0x99, // LDA #$99
        0x69, 0x01, // ADC #$01
        0x38, // SEC
        0xA9, 0x40, // LDA #$40
        0xE9, 0x13, // SBC #$13
    ];
    bus.load(0x0500, &prog);

    // 1. Ricoh 2A03: D flag is stored in P, but ADC/SBC remain binary.
    let mut nes_cpu = Cpu6502::new_2a03();
    nes_cpu.pc = 0x0500;
    nes_cpu.step(&mut bus); // SED
    assert!(nes_cpu.get_flag(flags::D));
    nes_cpu.step(&mut bus); // CLC
    nes_cpu.step(&mut bus); // LDA #$99
    nes_cpu.step(&mut bus); // ADC #$01 -> 0x9A (binary!)
    assert_eq!(nes_cpu.a, 0x9A);
    assert!(!nes_cpu.get_flag(flags::C));
    nes_cpu.step(&mut bus); // SEC
    nes_cpu.step(&mut bus); // LDA #$40
    nes_cpu.step(&mut bus); // SBC #$13 -> 0x2D (binary!)
    assert_eq!(nes_cpu.a, 0x2D);
    assert!(nes_cpu.get_flag(flags::C));

    // 2. Standard NMOS 6502: BCD enabled.
    let mut mos_cpu = Cpu6502::new_6502();
    mos_cpu.pc = 0x0500;
    mos_cpu.step(&mut bus); // SED
    mos_cpu.step(&mut bus); // CLC
    mos_cpu.step(&mut bus); // LDA #$99
    mos_cpu.step(&mut bus); // ADC #$01 -> 0x00, C=1, Z=0 (NMOS Z comes from binary 0x9A!)
    assert_eq!(mos_cpu.a, 0x00);
    assert!(mos_cpu.get_flag(flags::C));
    assert!(!mos_cpu.get_flag(flags::Z));
    mos_cpu.step(&mut bus); // SEC
    mos_cpu.step(&mut bus); // LDA #$40
    mos_cpu.step(&mut bus); // SBC #$13 -> 0x27, C=1
    assert_eq!(mos_cpu.a, 0x27);
    assert!(mos_cpu.get_flag(flags::C));

    // Verify invalid BCD edge cases on NMOS 6502:
    // 0x00 - 0x0F - 1 (C=0) -> 0x9A, C=0; 0x10 - 0x0F - 1 (C=0) -> 0x0A, C=1
    bus.load(
        0x0600,
        &[
            0x18, 0xA9, 0x00, 0xE9, 0x0F, // CLC; LDA #$00; SBC #$0F
            0x18, 0xA9, 0x10, 0xE9, 0x0F, // CLC; LDA #$10; SBC #$0F
            0x38, 0xA9, 0x0F, 0x69, 0x0F, // SEC; LDA #$0F; ADC #$0F
        ],
    );
    mos_cpu.pc = 0x0600;
    for _ in 0..3 {
        mos_cpu.step(&mut bus);
    }
    assert_eq!(mos_cpu.a, 0x9A);
    assert!(!mos_cpu.get_flag(flags::C));
    for _ in 0..3 {
        mos_cpu.step(&mut bus);
    }
    assert_eq!(mos_cpu.a, 0x0A);
    assert!(mos_cpu.get_flag(flags::C));
    for _ in 0..3 {
        mos_cpu.step(&mut bus);
    }
    assert_eq!(mos_cpu.a, 0x15); // NMOS 1-bit decimal carry into high nibble: 0x0F+0x0F+1 -> 0x15
}

#[test]
fn interrupts_nmi_irq_brk_and_cli_sei_polling_delay() {
    let mut bus = TestBus::new();
    bus.set_vector(vectors::RESET, 0x8000);
    bus.set_vector(vectors::NMI, 0x9000);
    bus.set_vector(vectors::IRQ, 0xA000);

    // Main program: CLI; NOP; NOP; CLI; SEI; NOP
    bus.load(0x8000, &[0x58, 0xEA, 0xEA, 0x58, 0x78, 0xEA]);
    // IRQ handler: RTI
    bus.load(0xA000, &[0x40]);
    // NMI handler: RTI
    bus.load(0x9000, &[0x40]);

    let mut cpu = Cpu6502::new_2a03();
    cpu.power_on(&mut bus);

    // Assert IRQ while I=1
    cpu.set_irq_line(true);
    // Execute CLI: I becomes 0, but IRQ must be delayed by 1 instruction!
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.pc, 0x8001);
    assert!(!cpu.get_flag(flags::I));

    // Next step executes NOP at $8001 (NOT IRQ yet!)
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.pc, 0x8002);

    // Now IRQ fires (7 cycles), pushes PC=$8002 and P with B=0, U=1
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0xA000);
    assert!(cpu.get_flag(flags::I));
    let pushed_p = bus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(1))];
    assert_eq!(pushed_p & flags::B, 0);
    assert_ne!(pushed_p & flags::U, 0);

    // Clear IRQ before RTI so it returns cleanly to $8002
    cpu.set_irq_line(false);
    assert_eq!(cpu.step(&mut bus), 6); // RTI
    assert_eq!(cpu.pc, 0x8002);
    assert!(!cpu.get_flag(flags::I));

    // Step NOP at $8002, then test CLI; SEI latency quirk
    assert_eq!(cpu.step(&mut bus), 2);
    cpu.set_flag(flags::I, true);
    cpu.set_irq_line(true);
    assert_eq!(cpu.step(&mut bus), 2); // CLI at $8003
    assert_eq!(cpu.step(&mut bus), 2); // SEI at $8004 (runs before IRQ!)
    assert!(cpu.get_flag(flags::I));
    // Even though I is now 1, IRQ fires immediately after SEI because I was 0 when polled!
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0xA000);

    // Edge-triggered NMI overrides I=1 and does not retrigger while held high
    cpu.set_irq_line(false);
    cpu.set_nmi_line(true);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0x9000);
    cpu.set_nmi_line(true); // still high -> no new edge
    assert!(!cpu.nmi_pending());
    assert_eq!(cpu.step(&mut bus), 6); // RTI back to $A000
    assert_eq!(cpu.pc, 0xA000);

    // Test BRK pushes B=1, U=1 and PC+2
    bus.load(0xB000, &[0x00, 0x99]);
    cpu.pc = 0xB000;
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0xA000);
    let brk_p = bus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(1))];
    let brk_pcl = bus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(2))];
    let brk_pch = bus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(3))];
    assert_eq!(brk_p & (flags::B | flags::U), flags::B | flags::U);
    assert_eq!(u16::from_le_bytes([brk_pcl, brk_pch]), 0xB002);
}

#[test]
fn undocumented_stable_opcodes_and_state_roundtrip() {
    let mut bus = TestBus::new();
    bus.ram[0x0010] = 0x3C;
    bus.ram[0x0011] = 0x05;
    bus.ram[0x0012] = 0x80;
    bus.ram[0x0013] = 0x41;
    bus.ram[0x0014] = 0x02;
    bus.ram[0x0015] = 0x03;

    bus.load(
        0x0700,
        &[
            0xA7, 0x10, // LAX $10 -> A=X=0x3C (3)
            0x87, 0x20, // SAX $20 -> mem[$20] = A & X = 0x3C (3)
            0xC7, 0x11, // DCP $11 -> mem[$11]=0x04, CMP 0x04 (5)
            0xE7, 0x11, // ISB $11 -> mem[$11]=0x05, SBC 0x05 (5)
            0x07, 0x12, // SLO $12 -> ASL 0x80->0x00 (C=1), ORA (5)
            0x27, 0x13, // RLA $13 -> ROL 0x41->0x83 (C=0), AND (5)
            0x47, 0x14, // SRE $14 -> LSR 0x02->0x01 (C=0), EOR (5)
            0x67, 0x15, // RRA $15 -> ROR 0x03->0x01 (C=1), ADC (5)
            0x0B, 0xFF, // ANC #$FF (2)
            0x4B, 0xFE, // ALR #$FE (2)
            0x6B, 0xFF, // ARR #$FF (2)
            0xCB, 0x10, // AXS #$10 (2)
            0xEB, 0x01, // *SBC #$01 (2)
            0x1C, 0xFF, 0x10, // *NOP $10FF,X (4 or 5 if page cross)
            0x02, // JAM
        ],
    );

    let mut cpu = Cpu6502::new_2a03();
    cpu.pc = 0x0700;
    assert_eq!(cpu.step(&mut bus), 3); // LAX
    assert_eq!(cpu.a, 0x3C);
    assert_eq!(cpu.x, 0x3C);

    assert_eq!(cpu.step(&mut bus), 3); // SAX
    assert_eq!(bus.ram[0x0020], 0x3C);

    assert_eq!(cpu.step(&mut bus), 5); // DCP
    assert_eq!(bus.ram[0x0011], 0x04);
    assert!(cpu.get_flag(flags::C)); // 0x3C >= 0x04

    assert_eq!(cpu.step(&mut bus), 5); // ISB
    assert_eq!(bus.ram[0x0011], 0x05);
    assert_eq!(cpu.a, 0x37); // 0x3C - 0x05

    assert_eq!(cpu.step(&mut bus), 5); // SLO
    assert_eq!(bus.ram[0x0012], 0x00);
    assert!(cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 5); // RLA
    assert_eq!(bus.ram[0x0013], 0x83);
    assert_eq!(cpu.a, 0x37 & 0x83);

    assert_eq!(cpu.step(&mut bus), 5); // SRE
    assert_eq!(bus.ram[0x0014], 0x01);

    assert_eq!(cpu.step(&mut bus), 5); // RRA: ROR 0x03->0x01 (C=1), then ADC 0x01 + C(1) -> A=0x04, C=0
    assert_eq!(bus.ram[0x0015], 0x01);
    assert_eq!(cpu.a, 0x04);
    assert!(!cpu.get_flag(flags::C));

    // State round-trip mid-stream
    let snap = cpu.to_bytes();
    let restored = Cpu6502::from_bytes(&snap);
    assert_eq!(cpu, restored);

    assert_eq!(cpu.step(&mut bus), 2); // ANC
    assert_eq!(cpu.step(&mut bus), 2); // ALR
    assert_eq!(cpu.step(&mut bus), 2); // ARR
    cpu.a = 0xFF;
    cpu.x = 0x25;
    assert_eq!(cpu.step(&mut bus), 2); // AXS #$10 -> X = (0xFF & 0x25) - 0x10 = 0x15
    assert_eq!(cpu.x, 0x15);
    assert!(cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 2); // *SBC #$01 -> 0xFE
    assert_eq!(cpu.a, 0xFE);

    // *NOP $10FF,X with X=0x15 crosses page -> 5 cycles
    assert_eq!(cpu.step(&mut bus), 5);

    // JAM halts CPU cleanly until reset
    assert_eq!(cpu.step(&mut bus), 2);
    assert!(cpu.is_jammed());
    let jammed_pc = cpu.pc;
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.pc, jammed_pc);
    bus.set_vector(vectors::RESET, 0x8000);
    cpu.reset(&mut bus);
    assert!(!cpu.is_jammed());
    assert_eq!(cpu.pc, 0x8000);
}

#[test]
fn stack_subroutines_alu_shifts_and_overflow_flags() {
    let mut bus = TestBus::new();
    bus.ram[0x0050] = 0xC0; // Bits 7 and 6 set for BIT test
    bus.load(
        0x0300,
        &[
            0xA2, 0x00, // LDX #$00
            0x9A, // TXS (SP=$00; must NOT touch N/Z)
            0xA9, 0xAB, // LDA #$AB
            0x48, // PHA -> writes $0100, SP wraps to $FF
            0x20, 0x20, 0x03, // JSR $0320 (pushes $0308 -> $01FF/$01FE)
            0x68, // PLA -> pulls $AB from $0100, SP=$00
            0xBA, // TSX -> X=$00, Z=1, N=0
            0x24, 0x50, // BIT $50 (A=$AB & $C0 = $80 != 0 -> Z=0, N=1, V=1)
            0xA9, 0x01, // LDA #$01
            0x24, 0x50, // BIT $50 (A=$01 & $C0 = 0 -> Z=1, N=1, V=1)
            0x18, // CLC
            0xA9, 0x7F, // LDA #$7F
            0x69, 0x01, // ADC #$01 -> $80 (V=1, N=1, C=0)
            0x38, // SEC
            0xE9, 0x01, // SBC #$01 -> $7F (V=1, N=0, C=1)
            0x0A, // ASL A -> $FE (C=0, N=1)
            0x2A, // ROL A -> $FC (C=1, N=1)
            0x6A, // ROR A -> $FE (C=0, N=1)
            0x4A, // LSR A -> $7F (C=0, N=0)
            0xC9, 0x7F, // CMP #$7F (C=1, Z=1, N=0)
        ],
    );
    // Subroutine at $0320: INX; RTS
    bus.load(0x0320, &[0xE8, 0x60]);

    let mut cpu = Cpu6502::new_2a03();
    cpu.pc = 0x0300;
    cpu.step(&mut bus); // LDX #$00 (Z=1)
    cpu.set_flag(flags::N, true);
    cpu.step(&mut bus); // TXS (preserves N=1, Z=1)
    assert_eq!(cpu.sp, 0x00);
    assert!(cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::Z));

    cpu.step(&mut bus); // LDA #$AB
    assert_eq!(cpu.step(&mut bus), 3); // PHA
    assert_eq!(bus.ram[0x0100], 0xAB);
    assert_eq!(cpu.sp, 0xFF);

    assert_eq!(cpu.step(&mut bus), 6); // JSR $0320
    assert_eq!(cpu.pc, 0x0320);
    assert_eq!(cpu.sp, 0xFD);
    assert_eq!(bus.ram[0x01FF], 0x03);
    assert_eq!(bus.ram[0x01FE], 0x08);

    cpu.step(&mut bus); // INX
    assert_eq!(cpu.step(&mut bus), 6); // RTS
    assert_eq!(cpu.pc, 0x0309);
    assert_eq!(cpu.x, 1);

    assert_eq!(cpu.step(&mut bus), 4); // PLA
    assert_eq!(cpu.a, 0xAB);
    assert_eq!(cpu.sp, 0x00);

    cpu.step(&mut bus); // TSX
    assert_eq!(cpu.x, 0x00);
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));

    cpu.step(&mut bus); // BIT $50 (non-zero)
    assert!(!cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::V));

    cpu.step(&mut bus); // LDA #$01
    cpu.step(&mut bus); // BIT $50 (zero, N/V still set)
    assert!(cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::V));

    cpu.step(&mut bus); // CLC
    cpu.step(&mut bus); // LDA #$7F
    cpu.step(&mut bus); // ADC #$01 -> $80, V=1
    assert_eq!(cpu.a, 0x80);
    assert!(cpu.get_flag(flags::V));
    assert!(cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::C));

    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // SBC #$01 -> $7F, V=1, C=1
    assert_eq!(cpu.a, 0x7F);
    assert!(cpu.get_flag(flags::V));
    assert!(cpu.get_flag(flags::C));

    cpu.step(&mut bus); // ASL A -> $FE
    assert_eq!(cpu.a, 0xFE);
    assert!(!cpu.get_flag(flags::C));
    cpu.step(&mut bus); // ROL A -> $FC, C=1
    assert_eq!(cpu.a, 0xFC);
    assert!(cpu.get_flag(flags::C));
    cpu.step(&mut bus); // ROR A -> $FE, C=0
    assert_eq!(cpu.a, 0xFE);
    assert!(!cpu.get_flag(flags::C));
    cpu.step(&mut bus); // LSR A -> $7F, C=0
    assert_eq!(cpu.a, 0x7F);
    cpu.step(&mut bus); // CMP #$7F
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));
}

#[test]
fn arr_decimal_mode_and_unstable_page_cross_store() {
    let mut bus = TestBus::new();
    // Test ARR in binary mode and NMOS decimal mode + SHY page-cross address corruption
    bus.load(
        0x0800,
        &[
            0x18, // CLC
            0xA9, 0xFF, // LDA #$FF
            0x6B, 0xFF, // ARR #$FF -> $7F, C=1 (bit 6), V=0 (bit6 ^ bit5 = 1^1 = 0)
            0xF8, // SED
            0x38, // SEC
            0xA9, 0x99, // LDA #$99
            0x6B, 0x99, // ARR #$99 (BCD)
            0xA2, 0x01, // LDX #$01
            0xA0, 0x55, // LDY #$55
            0x9C, 0xFF, 0x02, // SHY $02FF,X (page cross -> $0100)
        ],
    );

    let mut cpu = Cpu6502::new_6502();
    cpu.pc = 0x0800;
    cpu.step(&mut bus); // CLC
    cpu.step(&mut bus); // LDA #$FF
    cpu.step(&mut bus); // ARR #$FF (binary)
    assert_eq!(cpu.a, 0x7F);
    assert!(cpu.get_flag(flags::C));
    assert!(!cpu.get_flag(flags::V));

    cpu.step(&mut bus); // SED
    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // LDA #$99
    cpu.step(&mut bus); // ARR #$99 (BCD: t=0x99, res=0xCC, al=9->+6->0xC2, ah=9->C=1,+0x60->0x22)
    assert_eq!(cpu.a, 0x22);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::N));

    cpu.step(&mut bus); // LDX #$01
    cpu.step(&mut bus); // LDY #$55
    assert_eq!(cpu.step(&mut bus), 5); // SHY $02FF,X
    assert_eq!(bus.ram[0x0100], 0x01);
}

#[test]
fn lxa_2a03_magic_and_mid_brk_irq_nmi_hijack() {
    // 1. $AB (LXA/ATX #imm) uses 0xFF on Ricoh 2A03 and 0xEE on standard MOS 6502.
    let mut bus = TestBus::new();
    bus.load(0x0900, &[0xAB, 0x55]); // LXA #$55

    let mut nes_cpu = Cpu6502::new_2a03();
    nes_cpu.pc = 0x0900;
    nes_cpu.a = 0x00;
    assert_eq!(nes_cpu.step(&mut bus), 2);
    assert_eq!(nes_cpu.a, 0x55);
    assert_eq!(nes_cpu.x, 0x55);

    let mut mos_cpu = Cpu6502::new_6502();
    mos_cpu.pc = 0x0900;
    mos_cpu.a = 0x00;
    assert_eq!(mos_cpu.step(&mut bus), 2);
    assert_eq!(mos_cpu.a, 0x44);
    assert_eq!(mos_cpu.x, 0x44);

    // 2. Bus6502::take_nmi_hijack redirects BRK (B=1) and IRQ (B=0) vectors to $FFFA.
    struct HijackBus {
        ram: [u8; 65536],
        pending_hijack: bool,
    }
    impl Bus6502 for HijackBus {
        fn read(&mut self, addr: u16) -> u8 {
            self.ram[addr as usize]
        }
        fn write(&mut self, addr: u16, val: u8) {
            self.ram[addr as usize] = val;
        }
        fn peek(&self, addr: u16) -> u8 {
            self.ram[addr as usize]
        }
        fn take_nmi_hijack(&mut self) -> bool {
            let v = self.pending_hijack;
            self.pending_hijack = false;
            v
        }
    }

    let mut hbus = HijackBus {
        ram: [0u8; 65536],
        pending_hijack: true,
    };
    let [nmi_lo, nmi_hi] = 0x9000u16.to_le_bytes();
    let [irq_lo, irq_hi] = 0xA000u16.to_le_bytes();
    hbus.ram[vectors::NMI as usize] = nmi_lo;
    hbus.ram[vectors::NMI.wrapping_add(1) as usize] = nmi_hi;
    hbus.ram[vectors::IRQ as usize] = irq_lo;
    hbus.ram[vectors::IRQ.wrapping_add(1) as usize] = irq_hi;
    hbus.ram[0x0A00] = 0x00; // BRK

    let mut cpu = Cpu6502::new_2a03();
    cpu.pc = 0x0A00;
    cpu.sp = 0xFD;
    assert_eq!(cpu.step(&mut hbus), 7);
    assert_eq!(cpu.pc, 0x9000);
    assert!(!hbus.pending_hijack);
    let pushed_brk_p = hbus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(1))];
    assert_eq!(pushed_brk_p & (flags::B | flags::U), flags::B | flags::U);

    // IRQ hijacked by mid-IRQ NMI still pushes B=0, U=1 and jumps to $FFFA
    hbus.pending_hijack = true;
    cpu.set_flag(flags::I, false);
    cpu.set_irq_line(true);
    assert_eq!(cpu.step(&mut hbus), 7);
    assert_eq!(cpu.pc, 0x9000);
    assert!(!hbus.pending_hijack);
    let pushed_irq_p = hbus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(1))];
    assert_eq!(pushed_irq_p & (flags::B | flags::U), flags::U);
}

// ============================================================================
// SingleStepTests/65x02 JSON Vector Harness (zero external dev-dependencies)
// ============================================================================

#[derive(Debug)]
enum JsonVal {
    Num(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
    Bool,
    Null,
}

impl JsonVal {
    fn as_obj(&self) -> &[(String, JsonVal)] {
        match self {
            JsonVal::Obj(v) => v,
            _ => panic!("expected JSON object"),
        }
    }
    fn as_arr(&self) -> &[JsonVal] {
        match self {
            JsonVal::Arr(v) => v,
            _ => panic!("expected JSON array"),
        }
    }
    fn as_u16(&self) -> u16 {
        match self {
            JsonVal::Num(n) => *n as u16,
            _ => panic!("expected JSON number"),
        }
    }
    fn as_u8(&self) -> u8 {
        self.as_u16() as u8
    }
    fn as_str(&self) -> &str {
        match self {
            JsonVal::Str(s) => s,
            _ => panic!("expected JSON string"),
        }
    }
    fn field(&self, key: &str) -> &JsonVal {
        self.as_obj()
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing JSON field {key}"))
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_val(&mut self) -> JsonVal {
        self.skip_ws();
        match self.bytes[self.pos] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => JsonVal::Str(self.parse_str()),
            b't' => {
                self.pos += 4;
                JsonVal::Bool
            }
            b'f' => {
                self.pos += 5;
                JsonVal::Bool
            }
            b'n' => {
                self.pos += 4;
                JsonVal::Null
            }
            _ => JsonVal::Num(self.parse_num()),
        }
    }

    fn parse_str(&mut self) -> String {
        assert_eq!(self.bytes[self.pos], b'"');
        self.pos += 1;
        let mut s = String::new();
        while self.bytes[self.pos] != b'"' {
            if self.bytes[self.pos] == b'\\' {
                self.pos += 1;
                s.push(self.bytes[self.pos] as char);
            } else {
                s.push(self.bytes[self.pos] as char);
            }
            self.pos += 1;
        }
        self.pos += 1;
        s
    }

    fn parse_num(&mut self) -> i64 {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .unwrap()
            .parse()
            .unwrap()
    }

    fn parse_arr(&mut self) -> JsonVal {
        self.pos += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes[self.pos] == b']' {
                self.pos += 1;
                return JsonVal::Arr(out);
            }
            out.push(self.parse_val());
            self.skip_ws();
            if self.bytes[self.pos] == b',' {
                self.pos += 1;
            }
        }
    }

    fn parse_obj(&mut self) -> JsonVal {
        self.pos += 1;
        let mut out = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes[self.pos] == b'}' {
                self.pos += 1;
                return JsonVal::Obj(out);
            }
            let k = self.parse_str();
            self.skip_ws();
            assert_eq!(self.bytes[self.pos], b':');
            self.pos += 1;
            let v = self.parse_val();
            out.push((k, v));
            self.skip_ws();
            if self.bytes[self.pos] == b',' {
                self.pos += 1;
            }
        }
    }
}

fn find_single_step_dir() -> Option<(PathBuf, bool)> {
    if let Ok(custom) = std::env::var("WASMULATOR_6502_TESTS_DIR") {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            let decimal = !p.to_string_lossy().contains("nes6502");
            return Some((p, decimal));
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        (
            "../../../local/test-suites/single-step-65x02/nes6502/v1",
            false,
        ),
        ("../../../local/test-suites/65x02/nes6502/v1", false),
        ("../../../local/test-suites/nes6502/v1", false),
        ("../../../local/test-suites/single-step-65x02/6502/v1", true),
        ("../../../local/test-suites/65x02/6502/v1", true),
        ("../../../local/test-suites/6502/v1", true),
    ];
    for (rel, decimal) in candidates {
        let p = manifest_dir.join(rel);
        if p.is_dir() {
            return Some((p, decimal));
        }
    }
    None
}

fn run_single_step_vector_json(json_text: &str, decimal_mode: bool, max_cases: usize) -> usize {
    let root = JsonParser::new(json_text).parse_val();
    let cases = root.as_arr();
    let mut bus = TestBus::new();
    let mut ran = 0usize;

    for case in cases.iter().take(max_cases) {
        let name = case.field("name").as_str();
        let init = case.field("initial");
        let fin = case.field("final");
        let expected_cycles = case.field("cycles").as_arr();

        let mut cpu = Cpu6502::new(if decimal_mode {
            Cpu6502Config::mos_6502()
        } else {
            Cpu6502Config::ricoh_2a03()
        });
        cpu.pc = init.field("pc").as_u16();
        cpu.sp = init.field("s").as_u8();
        cpu.a = init.field("a").as_u8();
        cpu.x = init.field("x").as_u8();
        cpu.y = init.field("y").as_u8();
        cpu.p = init.field("p").as_u8();

        for entry in init.field("ram").as_arr() {
            let pair = entry.as_arr();
            bus.ram[pair[0].as_u16() as usize] = pair[1].as_u8();
        }
        bus.log.clear();
        bus.record = true;

        let cyc = cpu.step(&mut bus);

        assert_eq!(
            usize::from(cyc),
            expected_cycles.len(),
            "cycle count mismatch on {name}"
        );
        assert_eq!(cpu.pc, fin.field("pc").as_u16(), "PC mismatch on {name}");
        assert_eq!(cpu.sp, fin.field("s").as_u8(), "SP mismatch on {name}");
        assert_eq!(cpu.a, fin.field("a").as_u8(), "A mismatch on {name}");
        assert_eq!(cpu.x, fin.field("x").as_u8(), "X mismatch on {name}");
        assert_eq!(cpu.y, fin.field("y").as_u8(), "Y mismatch on {name}");
        let expected_p = fin.field("p").as_u8();
        assert_eq!(
            cpu.p & 0xCF,
            expected_p & 0xCF,
            "P flags mismatch on {name}: actual={:#04X} expected={:#04X}",
            cpu.p,
            expected_p
        );

        for entry in fin.field("ram").as_arr() {
            let pair = entry.as_arr();
            let addr = pair[0].as_u16();
            let val = pair[1].as_u8();
            assert_eq!(
                bus.ram[addr as usize], val,
                "RAM[{addr:#06X}] mismatch on {name}"
            );
        }

        for (idx, cyc_entry) in expected_cycles.iter().enumerate() {
            let triple = cyc_entry.as_arr();
            let addr = triple[0].as_u16();
            let val = triple[1].as_u8();
            let kind = triple[2].as_str();
            let expected = if kind == "write" {
                BusAccess::Write(addr, val)
            } else {
                BusAccess::Read(addr, val)
            };
            assert_eq!(bus.log[idx], expected, "bus cycle {idx} mismatch on {name}");
        }

        ran += 1;
    }

    ran
}

#[test]
fn single_step_json_parser_self_test() {
    // Embedded clean-room synthetic vector matching SingleStepTests/65x02 JSON schema
    // for LDA #$42 (opcode 0xA9, 2 cycles) and INC $10 (opcode 0xE6, 5 cycles).
    let sample_json = r#"[
      {
        "name": "a9 42 synthetic",
        "initial": { "pc": 4096, "s": 253, "a": 0, "x": 0, "y": 0, "p": 36, "ram": [[4096, 169], [4097, 66]] },
        "final": { "pc": 4098, "s": 253, "a": 66, "x": 0, "y": 0, "p": 36, "ram": [[4096, 169], [4097, 66]] },
        "cycles": [[4096, 169, "read"], [4097, 66, "read"]]
      },
      {
        "name": "e6 10 synthetic",
        "initial": { "pc": 4096, "s": 253, "a": 0, "x": 0, "y": 0, "p": 36, "ram": [[4096, 230], [4097, 16], [16, 255]] },
        "final": { "pc": 4098, "s": 253, "a": 0, "x": 0, "y": 0, "p": 38, "ram": [[4096, 230], [4097, 16], [16, 0]] },
        "cycles": [[4096, 230, "read"], [4097, 16, "read"], [16, 255, "read"], [16, 255, "write"], [16, 0, "write"]]
      }
    ]"#;
    let count = run_single_step_vector_json(sample_json, false, 100);
    assert_eq!(count, 2);
}

#[test]
fn single_step_tests_65x02_if_present() {
    let Some((dir, decimal_mode)) = find_single_step_dir() else {
        // Optional external vectors under git-ignored `local/test-suites/` not yet fetched.
        return;
    };

    let mut total_cases = 0usize;
    for opcode in 0u8..=255 {
        let info = &OPCODE_TABLE[usize::from(opcode)];
        if info.mnemonic == "JAM" {
            continue;
        }
        let path = dir.join(format!("{opcode:02x}.json"));
        if !path.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read SingleStepTests vector file");
        total_cases += run_single_step_vector_json(&text, decimal_mode, usize::MAX);
    }
    assert!(
        total_cases > 0,
        "SingleStepTests directory contained no opcode JSON files"
    );
}

#[test]
fn mos_6510_on_cycle_and_rdy_badline_stall_reads_not_writes() {
    struct C64StallBus {
        ram: [u8; 65536],
        cycle_ticks: u64,
        /// Inclusive cycle window `[rdy_start..=rdy_end]` during which `rdy_low()` is true.
        rdy_window: Option<(u64, u64)>,
        access_cycles: Vec<(u64, bool, u16, u8)>, // (cycle, is_write, addr, val)
    }

    impl C64StallBus {
        fn new() -> Self {
            Self {
                ram: [0u8; 65536],
                cycle_ticks: 0,
                rdy_window: None,
                access_cycles: Vec::new(),
            }
        }
    }

    impl Bus6502 for C64StallBus {
        fn read(&mut self, addr: u16) -> u8 {
            let v = self.ram[addr as usize];
            self.access_cycles.push((self.cycle_ticks, false, addr, v));
            v
        }

        fn write(&mut self, addr: u16, val: u8) {
            self.ram[addr as usize] = val;
            self.access_cycles.push((self.cycle_ticks, true, addr, val));
        }

        fn peek(&self, addr: u16) -> u8 {
            self.ram[addr as usize]
        }

        fn on_cycle(&mut self) {
            self.cycle_ticks += 1;
        }

        fn rdy_low(&self) -> bool {
            self.rdy_window
                .is_some_and(|(start, end)| self.cycle_ticks >= start && self.cycle_ticks <= end)
        }
    }

    let mut bus = C64StallBus::new();
    bus.ram[vectors::RESET as usize] = 0x00;
    bus.ram[vectors::RESET.wrapping_add(1) as usize] = 0x10;
    bus.ram[0x0040] = 0x10;
    // Program at $1000:
    //   INC $40  (5 cycles: R op [8], R zp [9], R val [10], W old [11], W new [12])
    //   LDA $40  (3 cycles: R op [13..], R zp, R val)
    bus.ram[0x1000] = 0xE6;
    bus.ram[0x1001] = 0x40;
    bus.ram[0x1002] = 0xA5;
    bus.ram[0x1003] = 0x40;

    let mut cpu = Cpu6502::new_6510();
    assert!(cpu.decimal_mode);
    cpu.power_on(&mut bus);
    assert_eq!(cpu.cycles, 7);
    assert_eq!(bus.cycle_ticks, 7);
    assert_eq!(cpu.pc, 0x1000);

    // Assert RDY (C64 VIC-II BA low) across cycles 11..=50 (40-cycle badline) starting right
    // on INC $40's two WRITE cycles (11 and 12)!
    // Per MOS 6510 hardware:
    // - Cycles 11 and 12 are WRITES, so INC $40 MUST NOT stall!
    // - Cycle 13 is LDA $40's opcode READ, so LDA $40 stalls for 38 cycles (13..=50) and
    //   completes its opcode read on cycle 51, operand on 52, data read on 53 (41 cycles total)!
    bus.rdy_window = Some((11, 50));
    bus.access_cycles.clear();

    let inc_cyc = cpu.step_exact(&mut bus);
    assert_eq!(inc_cyc, 5);
    assert_eq!(bus.cycle_ticks, 12);
    assert_eq!(cpu.cycles, 12);
    assert_eq!(bus.ram[0x0040], 0x11);
    assert_eq!(
        bus.access_cycles,
        vec![
            (8, false, 0x1000, 0xE6),
            (9, false, 0x1001, 0x40),
            (10, false, 0x0040, 0x10),
            (11, true, 0x0040, 0x10), // Write proceeds even while RDY is low!
            (12, true, 0x0040, 0x11), // Write proceeds even while RDY is low!
        ]
    );

    bus.access_cycles.clear();
    let lda_cyc = cpu.step_exact(&mut bus);
    assert_eq!(lda_cyc, 41); // 38 RDY stall cycles (13..=50) + 3 LDA $40 cycles (51, 52, 53)
    assert_eq!(bus.cycle_ticks, 53);
    assert_eq!(cpu.cycles, 53);
    assert_eq!(cpu.a, 0x11);
    assert_eq!(
        bus.access_cycles,
        vec![
            (51, false, 0x1002, 0xA5), // Opcode read waits until RDY releases!
            (52, false, 0x1003, 0x40),
            (53, false, 0x0040, 0x11),
        ]
    );

    // Verify long stall (> 255 cycles): step_exact returns exact u32, step() clamps cleanly,
    // and cpu.cycles stays exact.
    bus.ram[0x1004] = 0xEA; // NOP (2 cycles)
    bus.ram[0x1005] = 0x02; // JAM (2 cycles, then 2 cycles/step while jammed)
    bus.rdy_window = Some((54, 353)); // 300-cycle stall
    let nop_step_u8 = cpu.step(&mut bus);
    assert_eq!(nop_step_u8, u8::MAX);
    assert_eq!(bus.cycle_ticks, 355);
    assert_eq!(cpu.cycles, 355);

    // Verify JAM continues ticking bus.on_cycle() so VIC-II/CIA/SID keep running.
    bus.rdy_window = None;
    assert_eq!(cpu.step_exact(&mut bus), 2); // executes JAM
    assert!(cpu.is_jammed());
    assert_eq!(bus.cycle_ticks, 357);
    assert_eq!(cpu.step_exact(&mut bus), 2); // idle while jammed
    assert_eq!(bus.cycle_ticks, 359);

    // Verify nmi_line() tracks rising/falling edges.
    assert!(!cpu.nmi_line());
    cpu.set_nmi_line(true);
    assert!(cpu.nmi_line());
    assert!(cpu.nmi_pending());
    cpu.set_nmi_line(false);
    assert!(!cpu.nmi_line());
    assert!(cpu.nmi_pending());
}

// ============================================================================
// Phase 20 QA Regression Tests (CH-01, CH-12, CH-13, CH-18)
// ============================================================================

/// Cycle-polled MOS 6510 bus modeling per-cycle `/IRQ` and `/NMI` line schedules,
/// `$DC0D` read-to-clear CIA ICR, `$D019` write-to-clear VIC-II IRR, and `BA`/`AEC` stun cycles.
struct CyclePolledBus {
    ram: [u8; 65536],
    cycle: u64,
    irq: bool,
    nmi: bool,
    /// Optional cycle number at which `irq` transitions to `true` inside `on_cycle()`.
    irq_assert_at: Option<u64>,
    /// Optional cycle number at which `nmi` transitions to `true` inside `on_cycle()`.
    nmi_assert_at: Option<u64>,
    /// Optional inclusive `[start..=end]` window where `BA=0` (`rdy_low() == true`).
    ba_window: Option<(u64, u64)>,
    /// Optional inclusive `[start..=end]` window where `AEC=0` (`aec_low() == true`).
    aec_window: Option<(u64, u64)>,
    /// Log of `(cycle, is_write, addr)` accesses observed on the bus.
    access_log: Vec<(u64, bool, u16)>,
    /// Cycle on which `$DC0D` was first read while `irq == true` (CIA ICR ack).
    cia_ack_cycle: Option<u64>,
}

impl CyclePolledBus {
    fn new() -> Self {
        Self {
            ram: [0u8; 65536],
            cycle: 0,
            irq: false,
            nmi: false,
            irq_assert_at: None,
            nmi_assert_at: None,
            ba_window: None,
            aec_window: None,
            access_log: Vec::new(),
            cia_ack_cycle: None,
        }
    }

    fn load(&mut self, addr: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.ram[addr.wrapping_add(i as u16) as usize] = b;
        }
    }

    fn set_vector(&mut self, vec_addr: u16, target: u16) {
        let [lo, hi] = target.to_le_bytes();
        self.ram[vec_addr as usize] = lo;
        self.ram[vec_addr.wrapping_add(1) as usize] = hi;
    }
}

impl Bus6502 for CyclePolledBus {
    fn on_cycle(&mut self) {
        self.cycle += 1;
        if self.irq_assert_at == Some(self.cycle) {
            self.irq = true;
        }
        if self.nmi_assert_at == Some(self.cycle) {
            self.nmi = true;
        }
    }

    fn rdy_low(&self) -> bool {
        self.ba_window
            .is_some_and(|(s, e)| self.cycle >= s && self.cycle <= e)
    }

    fn aec_low(&self) -> bool {
        self.aec_window
            .is_some_and(|(s, e)| self.cycle >= s && self.cycle <= e)
    }

    fn poll_irq_line(&self) -> Option<bool> {
        Some(self.irq)
    }

    fn poll_nmi_line(&self) -> Option<bool> {
        Some(self.nmi)
    }

    fn read(&mut self, addr: u16) -> u8 {
        self.access_log.push((self.cycle, false, addr));
        if addr == 0xDC0D {
            let was_irq = self.irq;
            if was_irq && self.cia_ack_cycle.is_none() {
                self.cia_ack_cycle = Some(self.cycle);
            }
            self.irq = false;
            return if was_irq { 0x81 } else { 0x00 };
        }
        self.ram[addr as usize]
    }

    fn write(&mut self, addr: u16, val: u8) {
        self.access_log.push((self.cycle, true, addr));
        if addr == 0xD019 && (val & 0x01) != 0 {
            self.irq = false;
        }
        self.ram[addr as usize] = val;
    }

    fn peek(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }
}

#[test]
fn ch01_penultimate_cycle_irq_sei_plp_ack_and_branch_delays() {
    // 1. SEI with IRQ asserted on final cycle (cycle 2) must NOT spuriously fire IRQ after I=1!
    let mut bus = CyclePolledBus::new();
    bus.set_vector(vectors::IRQ, 0xA000);
    bus.set_vector(vectors::NMI, 0x9000);
    bus.load(0x1000, &[0x78, 0xEA]); // SEI; NOP
    bus.load(0xA000, &[0x40]); // RTI

    let mut cpu = Cpu6502::new_6510();
    cpu.pc = 0x1000;
    cpu.set_flag(flags::I, false);
    bus.irq_assert_at = Some(2); // final cycle of SEI (cycle 2)
    assert_eq!(cpu.step(&mut bus), 2); // SEI sets I=1
    assert!(cpu.get_flag(flags::I));
    assert!(bus.irq);
    assert_eq!(cpu.step(&mut bus), 2); // NOP runs (NO spurious IRQ!)
    assert_eq!(cpu.pc, 0x1002);

    // 2. SEI with IRQ asserted on penultimate cycle (cycle 1) while I=0 DOES fire after SEI!
    let mut bus = CyclePolledBus::new();
    bus.set_vector(vectors::IRQ, 0xA000);
    bus.load(0x1000, &[0x78, 0xEA]); // SEI; NOP
    let mut cpu = Cpu6502::new_6510();
    cpu.pc = 0x1000;
    cpu.set_flag(flags::I, false);
    bus.irq_assert_at = Some(1); // penultimate cycle of SEI (cycle 1)
    assert_eq!(cpu.step(&mut bus), 2); // SEI
    assert!(cpu.get_flag(flags::I));
    assert_eq!(cpu.step(&mut bus), 7); // IRQ fires immediately after SEI!
    assert_eq!(cpu.pc, 0xA000);

    // 3. PLP setting I=1: IRQ on cycle 4 (final) must NOT fire; IRQ on cycle 3 (penultimate) MUST fire!
    for (assert_cycle, expect_irq) in [(4u64, false), (3u64, true)] {
        let mut bus = CyclePolledBus::new();
        bus.set_vector(vectors::IRQ, 0xA000);
        bus.load(0x1000, &[0x28, 0xEA]); // PLP; NOP
        bus.ram[0x01FE] = flags::I | flags::U; // pulled P sets I=1
        let mut cpu = Cpu6502::new_6510();
        cpu.pc = 0x1000;
        cpu.sp = 0xFD;
        cpu.set_flag(flags::I, false);
        bus.irq_assert_at = Some(assert_cycle);
        assert_eq!(cpu.step(&mut bus), 4); // PLP
        assert!(cpu.get_flag(flags::I));
        let next_cyc = cpu.step(&mut bus);
        if expect_irq {
            assert_eq!(next_cyc, 7);
            assert_eq!(cpu.pc, 0xA000);
        } else {
            assert_eq!(next_cyc, 2);
            assert_eq!(cpu.pc, 0x1002);
        }
    }

    // 4. LDA $DC0D clearing CIA IRQ on cycle 4 (final): IRQ already active on cycle 3 STILL fires!
    let mut bus = CyclePolledBus::new();
    bus.set_vector(vectors::IRQ, 0xA000);
    bus.load(0x1000, &[0xAD, 0x0D, 0xDC, 0xEA]); // LDA $DC0D; NOP
    let mut cpu = Cpu6502::new_6510();
    cpu.pc = 0x1000;
    cpu.set_flag(flags::I, false);
    bus.irq = true;
    assert_eq!(cpu.step(&mut bus), 4); // LDA $DC0D clears bus.irq on cycle 4
    assert_eq!(cpu.a, 0x81);
    assert!(!bus.irq);
    assert_eq!(cpu.step(&mut bus), 7); // IRQ still fires because cycle 3 polled IRQ=1!
    assert_eq!(cpu.pc, 0xA000);

    // 5. ASL $D019 clearing VIC-II IRQ on cycle 5 (penultimate RMW dummy write): NO double IRQ!
    let mut bus = CyclePolledBus::new();
    bus.set_vector(vectors::IRQ, 0xA000);
    bus.ram[0xD019] = 0x81; // raster IRQ bit set
    bus.load(0x1000, &[0x0E, 0x19, 0xD0, 0xEA]); // ASL $D019; NOP
    let mut cpu = Cpu6502::new_6510();
    cpu.pc = 0x1000;
    cpu.set_flag(flags::I, false);
    bus.irq = true;
    assert_eq!(cpu.step(&mut bus), 6); // ASL $D019 dummy-writes $81 on cycle 5 -> clears IRQ!
    assert!(!bus.irq);
    assert_eq!(cpu.step(&mut bus), 2); // NOP runs cleanly without double IRQ!
    assert_eq!(cpu.pc, 0x1004);

    // 6. Same-page taken BNE (3 cycles) skips cycle 3 poll (sees cycle 1 only, NOT cycle 2 or 3)!
    for (assert_cycle, expect_immediate_irq) in [(1u64, true), (2u64, false), (3u64, false)] {
        let mut bus = CyclePolledBus::new();
        bus.set_vector(vectors::IRQ, 0xA000);
        bus.load(0x1000, &[0xD0, 0x02, 0xEA, 0xEA, 0xEA]); // BNE +2 -> $1004 (same page)
        let mut cpu = Cpu6502::new_6510();
        cpu.pc = 0x1000;
        cpu.set_flag(flags::Z, false);
        cpu.set_flag(flags::I, false);
        bus.irq_assert_at = Some(assert_cycle);
        assert_eq!(cpu.step(&mut bus), 3);
        assert_eq!(cpu.pc, 0x1004);
        let next_cyc = cpu.step(&mut bus);
        if expect_immediate_irq {
            assert_eq!(next_cyc, 7, "cycle {assert_cycle} should fire after BNE");
            assert_eq!(cpu.pc, 0xA000);
        } else {
            assert_eq!(next_cyc, 2, "cycle {assert_cycle} must delay past next NOP");
            assert_eq!(cpu.pc, 0x1005);
            assert_eq!(cpu.step(&mut bus), 7); // fires after next instruction
            assert_eq!(cpu.pc, 0xA000);
        }
    }

    // 7. Page-crossing taken BNE (4 cycles) polls on cycle 3 (fires on C3, delays on C4)!
    for (assert_cycle, expect_immediate_irq) in [(3u64, true), (4u64, false)] {
        let mut bus = CyclePolledBus::new();
        bus.set_vector(vectors::IRQ, 0xA000);
        // BNE at $10FD -> next PC $10FF, +2 -> $1101 (page cross = 4 cycles)
        bus.load(0x10FD, &[0xD0, 0x02]);
        bus.load(0x1101, &[0xEA]); // NOP
        let mut cpu = Cpu6502::new_6510();
        cpu.pc = 0x10FD;
        cpu.set_flag(flags::Z, false);
        cpu.set_flag(flags::I, false);
        bus.irq_assert_at = Some(assert_cycle);
        assert_eq!(cpu.step(&mut bus), 4);
        assert_eq!(cpu.pc, 0x1101);
        let next_cyc = cpu.step(&mut bus);
        if expect_immediate_irq {
            assert_eq!(next_cyc, 7);
            assert_eq!(cpu.pc, 0xA000);
        } else {
            assert_eq!(next_cyc, 2);
            assert_eq!(cpu.pc, 0x1102);
        }
    }

    // 8. Same-page taken BNE skips cycle 3 NMI poll as well (NMI on C2/C3 delays past next NOP).
    for (nmi_cycle, expect_immediate_nmi) in [(1u64, true), (2u64, false), (3u64, false)] {
        let mut bus = CyclePolledBus::new();
        bus.set_vector(vectors::NMI, 0x9000);
        bus.load(0x1000, &[0xD0, 0x02, 0xEA, 0xEA, 0xEA]); // BNE +2 -> $1004 (same page)
        let mut cpu = Cpu6502::new_6510();
        cpu.pc = 0x1000;
        cpu.set_flag(flags::Z, false);
        bus.nmi_assert_at = Some(nmi_cycle);
        assert_eq!(cpu.step(&mut bus), 3);
        assert_eq!(cpu.pc, 0x1004);
        // Also verify SaveState to_bytes/from_bytes preserves pending-next interrupt latch!
        let snap = cpu.to_bytes();
        let mut cpu = Cpu6502::from_bytes(&snap);
        let next_cyc = cpu.step(&mut bus);
        if expect_immediate_nmi {
            assert_eq!(
                next_cyc, 7,
                "NMI on cycle {nmi_cycle} should fire after BNE"
            );
            assert_eq!(cpu.pc, 0x9000);
        } else {
            assert_eq!(
                next_cyc, 2,
                "NMI on cycle {nmi_cycle} must delay past next NOP"
            );
            assert_eq!(cpu.pc, 0x1005);
            assert_eq!(cpu.step(&mut bus), 7);
            assert_eq!(cpu.pc, 0x9000);
        }
    }

    // 9. RTI clearing I=0 fires immediately on next step if IRQ was active on cycle 5 (no delay).
    let mut bus = CyclePolledBus::new();
    bus.set_vector(vectors::IRQ, 0xA000);
    bus.load(0x2000, &[0x40]); // RTI
    bus.load(0x1000, &[0xEA]); // return target NOP
    bus.ram[0x01FE] = flags::U; // pulled P has I=0
    bus.ram[0x01FF] = 0x00; // PCL
    bus.ram[0x0100] = 0x10; // PCH -> $1000
    let mut cpu = Cpu6502::new_6510();
    cpu.pc = 0x2000;
    cpu.sp = 0xFD;
    cpu.set_flag(flags::I, true);
    bus.irq = true;
    assert_eq!(cpu.step(&mut bus), 6); // RTI restores I=0 on cycle 4, polls IRQ on cycle 5
    assert_eq!(cpu.pc, 0x1000);
    assert!(!cpu.get_flag(flags::I));
    assert_eq!(cpu.step(&mut bus), 7); // IRQ fires immediately after RTI!
    assert_eq!(cpu.pc, 0xA000);
}

#[test]
fn ch12_brk_and_irq_nmi_hijack_window_ends_at_t3_not_t4() {
    // Verify BRK: NMI rising edge on cycle 4 (T3 = push PCL) hijacks to $FFFA, while
    // NMI rising edge on cycle 5 (T4 = push P) does NOT hijack and fires after handler's 1st opcode.
    for (nmi_cycle, expect_hijack) in [(4u64, true), (5u64, false)] {
        let mut bus = CyclePolledBus::new();
        bus.set_vector(vectors::NMI, 0x9000);
        bus.set_vector(vectors::IRQ, 0xA000);
        bus.load(0x1000, &[0x00, 0x00]); // BRK
        bus.load(0xA000, &[0xEA, 0xEA]); // IRQ handler: NOP; NOP
        bus.load(0x9000, &[0xEA]); // NMI handler: NOP

        let mut cpu = Cpu6502::new_6510();
        cpu.pc = 0x1000;
        cpu.sp = 0xFD;
        bus.nmi_assert_at = Some(nmi_cycle);

        assert_eq!(cpu.step(&mut bus), 7);
        if expect_hijack {
            assert_eq!(cpu.pc, 0x9000, "T3 NMI edge must hijack BRK to $FFFA");
            // Handler's first instruction executes without a second spurious NMI.
            assert_eq!(cpu.step(&mut bus), 2);
            assert_eq!(cpu.pc, 0x9001);
        } else {
            assert_eq!(cpu.pc, 0xA000, "T4 NMI edge is too late to hijack BRK");
            // Handler's FIRST instruction executes before the pending NMI fires!
            assert_eq!(cpu.step(&mut bus), 2);
            assert_eq!(cpu.pc, 0xA001);
            // NMI fires immediately after the handler's first instruction!
            assert_eq!(cpu.step(&mut bus), 7);
            assert_eq!(cpu.pc, 0x9000);
        }
    }

    // Same T3 vs T4 cutoff check for hardware IRQ sequence.
    for (nmi_cycle, expect_hijack) in [(4u64, true), (5u64, false)] {
        let mut bus = CyclePolledBus::new();
        bus.set_vector(vectors::NMI, 0x9000);
        bus.set_vector(vectors::IRQ, 0xA000);
        bus.load(0x1000, &[0xEA, 0xEA]); // NOP (polls IRQ on cycle 1)
        bus.load(0xA000, &[0xEA, 0xEA]);
        bus.load(0x9000, &[0xEA]);

        let mut cpu = Cpu6502::new_6510();
        cpu.pc = 0x1000;
        cpu.sp = 0xFD;
        cpu.set_flag(flags::I, false);
        bus.irq = true;
        assert_eq!(cpu.step(&mut bus), 2); // NOP polls IRQ=1 on cycle 1 (bus.cycle now = 2)
        bus.irq = false;
        // IRQ sequence runs on cycles 3..=9: T0=3, T1=4, T2=5, T3=6, T4=7, T5=8, T6=9.
        bus.nmi_assert_at = Some(2 + nmi_cycle);
        assert_eq!(cpu.step(&mut bus), 7);
        if expect_hijack {
            assert_eq!(cpu.pc, 0x9000, "T3 NMI edge must hijack IRQ to $FFFA");
        } else {
            assert_eq!(cpu.pc, 0xA000, "T4 NMI edge must not hijack IRQ");
            assert_eq!(cpu.step(&mut bus), 2); // 1st instruction of IRQ handler
            assert_eq!(cpu.pc, 0xA001);
            assert_eq!(cpu.step(&mut bus), 7); // NMI fires after 1st handler instruction
            assert_eq!(cpu.pc, 0x9000);
        }
    }
}

#[test]
fn ch13_rdy_ba_aec_stun_reads_and_reset_through_bus_read() {
    let mut bus = CyclePolledBus::new();
    bus.set_vector(vectors::RESET, 0x1000);
    // Program: LDA $DC0D (4 cycles: op=1, lo=2, hi=3, read $DC0D=4)
    bus.load(0x1000, &[0xAD, 0x0D, 0xDC]);

    let mut cpu = Cpu6502::new_6510();
    // Hold BA low for 2 stun cycles (cycles 3..=4, AEC high) + 2 DMA cycles (cycles 5..=6, AEC low)
    // right in the middle of RESET to confirm reset() routes through bus_read()!
    bus.ba_window = Some((3, 6));
    bus.aec_window = Some((5, 6));
    cpu.power_on(&mut bus);
    assert_eq!(cpu.pc, 0x1000);
    assert_eq!(cpu.cycles, 11); // 7 reset reads + 4 BA stall cycles
    assert_eq!(bus.cycle, 11);

    // Now test LDA $DC0D with BA going low right on cycle 4 of LDA $DC0D (total cycle 15):
    // - Cycles 15..=17: BA=0, AEC=1 (3 VIC-II stun cycles -> live reads of $DC0D!)
    // - Cycles 18..=22: BA=0, AEC=0 (5 VIC-II DMA cycles -> tri-stated, NO reads!)
    // - Cycle 23:       BA=1, AEC=1 (read completes!)
    bus.irq = true;
    bus.cia_ack_cycle = None;
    bus.access_log.clear();
    bus.ba_window = Some((15, 22));
    bus.aec_window = Some((18, 22));

    let cyc = cpu.step_exact(&mut bus);
    assert_eq!(cyc, 12); // 3 fetch cycles (12,13,14) + 8 BA stall cycles (15..=22) + 1 final read (23)
    assert_eq!(
        bus.cia_ack_cycle,
        Some(15),
        "CIA $DC0D ICR must be cleared on the FIRST BA=0, AEC=1 stun cycle (15), not after DMA (23)"
    );
    // Live reads occurred on stun cycles 15, 16, 17 and final cycle 23, with ZERO reads on DMA 18..=22!
    let dc0d_read_cycles: Vec<u64> = bus
        .access_log
        .iter()
        .filter(|&&(_, is_write, addr)| !is_write && addr == 0xDC0D)
        .map(|&(c, _, _)| c)
        .collect();
    assert_eq!(dc0d_read_cycles, vec![15, 16, 17, 23]);
    // Because the first stun read already cleared $DC0D, the final read at cycle 23 sees 0x00!
    assert_eq!(cpu.a, 0x00);
}

#[test]
fn ch18_from_bytes_normalizes_p_and_unstable_rmw_opcode_coverage() {
    // 1. Verify from_bytes enforces B=0 and U=1 on raw P byte regardless of corrupted snapshot.
    let mut cpu = Cpu6502::new_6510();
    cpu.a = 0x12;
    cpu.x = 0x34;
    cpu.y = 0x56;
    cpu.pc = 0xC123;
    let mut bytes = cpu.to_bytes();
    bytes[6] = flags::B; // B=1, U=0 (invalid architectural P)
    let restored = Cpu6502::from_bytes(&bytes);
    assert_eq!(restored.p, flags::U);

    bytes[6] = 0x00; // U=0
    assert_eq!(Cpu6502::from_bytes(&bytes).p, flags::U);

    bytes[6] = 0xFF; // B=1, U=1
    assert_eq!(Cpu6502::from_bytes(&bytes).p, !flags::B);

    // 2. Verify undocumented 8B (ANE), BB (LAS), 93 (SHA ind,Y), 9B (TAS), 9E (SHX), 9F (SHA abs,Y)
    // and multi-mode RMW combos (SLO/RLA/SRE/RRA/DCP/ISB abs,X & ind,Y).
    let mut bus = TestBus::new();
    bus.ram[0x0020] = 0x00;
    bus.ram[0x0021] = 0x20; // ($20) -> $2000
    bus.ram[0x2005] = 0xA5;
    bus.ram[0x2105] = 0x10;
    bus.load(
        0x0800,
        &[
            0xA9, 0x00, // LDA #$00
            0xA2, 0xFF, // LDX #$FF
            0x8B, 0xFF, // ANE #$FF -> (0 | 0xEE) & 0xFF & 0xFF = 0xEE on 6502
            0xA0, 0x05, // LDY #$05
            0xBB, 0x00, 0x20, // LAS $2000,Y -> mem[$2005] & SP -> A=X=SP
            0x93, 0x20, // SHA ($20),Y -> writes (A & X & ($20+1)) to $2005
            0x9F, 0x00, 0x21, // SHA $2100,Y -> writes (A & X & $22) to $2105
            0x9E, 0x01, 0x21, // SHX $2101,Y -> writes (X & $22) to $2106
            0x9B, 0x02, 0x21, // TAS $2102,Y -> SP = A & X, writes (SP & $22) to $2107
            0x13, 0x20, // SLO ($20),Y (8 cycles)
            0x33, 0x20, // RLA ($20),Y (8 cycles)
            0x53, 0x20, // SRE ($20),Y (8 cycles)
            0x73, 0x20, // RRA ($20),Y (8 cycles)
            0xD3, 0x20, // DCP ($20),Y (8 cycles)
            0xF3, 0x20, // ISB ($20),Y (8 cycles)
        ],
    );

    let mut c6502 = Cpu6502::new_6502();
    c6502.pc = 0x0800;
    c6502.sp = 0xF0;
    c6502.step(&mut bus); // LDA #$00
    c6502.step(&mut bus); // LDX #$FF
    assert_eq!(c6502.step(&mut bus), 2); // ANE #$FF
    assert_eq!(c6502.a, 0xEE);

    c6502.step(&mut bus); // LDY #$05
    assert_eq!(c6502.step(&mut bus), 4); // LAS $2000,Y -> 0xA5 & 0xF0 = 0xA0
    assert_eq!(c6502.a, 0xA0);
    assert_eq!(c6502.x, 0xA0);
    assert_eq!(c6502.sp, 0xA0);

    assert_eq!(c6502.step(&mut bus), 6); // SHA ($20),Y -> 0xA0 & 0x21 = 0x20
    assert_eq!(bus.ram[0x2005], 0x20);

    assert_eq!(c6502.step(&mut bus), 5); // SHA $2100,Y -> 0xA0 & 0x22 = 0x20
    assert_eq!(bus.ram[0x2105], 0x20);

    assert_eq!(c6502.step(&mut bus), 5); // SHX $2101,Y -> 0xA0 & 0x22 = 0x20
    assert_eq!(bus.ram[0x2106], 0x20);

    assert_eq!(c6502.step(&mut bus), 5); // TAS $2102,Y -> SP = 0xA0, mem[$2107] = 0x20
    assert_eq!(c6502.sp, 0xA0);
    assert_eq!(bus.ram[0x2107], 0x20);

    // All 6 RMW ind,Y undocumented combos execute in 8 cycles cleanly.
    for _ in 0..6 {
        assert_eq!(c6502.step(&mut bus), 8);
    }
}
