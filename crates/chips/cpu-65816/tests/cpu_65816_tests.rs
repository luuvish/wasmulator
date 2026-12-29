// SPDX-License-Identifier: MIT
//! Comprehensive unit tests and `SingleStepTests/65816` JSON vector harness
//! for `wasmulator-cpu-65816`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use wasmulator_cpu_65816::{
    disassemble, disassemble_at, flags, vectors, AddressingMode, Bus65816, Cpu65816, OPCODE_TABLE,
};

/// Sparse 24-bit test bus recording every bus read, write, and internal idle cycle.
struct SparseBus {
    mem: HashMap<u32, u8>,
    log: Vec<BusEvent>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BusEvent {
    Read(u32, u8),
    Write(u32, u8),
    Idle,
}

impl SparseBus {
    fn new() -> Self {
        Self {
            mem: HashMap::new(),
            log: Vec::new(),
        }
    }

    fn load(&mut self, addr: u32, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.mem.insert((addr + i as u32) & 0x00FF_FFFF, b);
        }
    }

    fn write_u16_raw(&mut self, addr: u32, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.mem.insert(addr & 0x00FF_FFFF, lo);
        self.mem.insert((addr + 1) & 0x00FF_FFFF, hi);
    }

    fn byte(&self, addr: u32) -> u8 {
        self.mem.get(&(addr & 0x00FF_FFFF)).copied().unwrap_or(0)
    }

    fn clear_log(&mut self) {
        self.log.clear();
    }
}

impl Bus65816 for SparseBus {
    fn read(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let val = self.mem.get(&a).copied().unwrap_or(0);
        self.log.push(BusEvent::Read(a, val));
        val
    }

    fn write(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        self.mem.insert(a, val);
        self.log.push(BusEvent::Write(a, val));
    }

    fn peek(&self, addr: u32) -> u8 {
        self.mem.get(&(addr & 0x00FF_FFFF)).copied().unwrap_or(0)
    }

    fn idle(&mut self) {
        self.log.push(BusEvent::Idle);
    }
}

#[test]
fn power_on_reset_accessors_trace_and_mode_transitions() {
    let mut bus = SparseBus::new();
    bus.write_u16_raw(u32::from(vectors::RESET), 0x8000);
    bus.load(
        0x00_8000,
        &[
            0xC2, 0x30, // REP #$30 in E=1 -> M and X MUST stay 1! (3 cyc)
            0x18, // CLC (2 cyc)
            0xFB, // XCE -> E=0 (native), C=1, M=1, X=1 (2 cyc)
            0xC2, 0x30, // REP #$30 -> M=0 (16-bit A), X=0 (16-bit X/Y) (3 cyc)
            0xA9, 0x34, 0x12, // LDA #$1234 (3 cyc)
            0xA2, 0x78, 0x56, // LDX #$5678 (3 cyc)
            0xA0, 0xBC, 0x9A, // LDY #$9ABC (3 cyc)
            0xE2, 0x10, // SEP #$10 -> X=1, zeroes XH/YH, A untouched! (3 cyc)
            0xE2, 0x20, // SEP #$20 -> M=1, B (high byte of A = $12) preserved! (3 cyc)
            0xA9, 0xEE, // LDA #$EE -> A becomes $12EE! (2 cyc)
            0xC2, 0x10, // REP #$10 -> X=0 (3 cyc)
            0xA2, 0xFF, 0x1F, // LDX #$1FFF (3 cyc)
            0x9A, // TXS -> S = $1FFF (2 cyc)
            0x38, // SEC (2 cyc)
            0xFB, // XCE -> E=1, C=0, M=1, X=1, XH=0, YH=0, SH=$01, B=$12 preserved! (2 cyc)
        ],
    );

    let mut cpu = Cpu65816::new();
    cpu.power_on(&mut bus);
    assert_eq!(cpu.pc(), 0x8000);
    assert_eq!(cpu.pbr(), 0x00);
    assert_eq!(cpu.dbr(), 0x00);
    assert_eq!(cpu.d(), 0x0000);
    assert_eq!(cpu.s(), 0x01FF);
    assert!(cpu.emulation());
    assert!(cpu.flag_m());
    assert!(cpu.flag_x());
    assert!(cpu.flag_i());
    assert!(!cpu.flag_d());
    assert_eq!(cpu.cycles(), 7);

    // REP #$30 in emulation mode cannot clear M/X.
    let (cyc, trace) = cpu.step_with_trace(&mut bus);
    assert_eq!(cyc, 3);
    assert_eq!(trace.pc, 0x8000);
    assert_eq!(trace.opcode, 0xC2);
    assert_eq!(trace.len, 2);
    assert!(cpu.flag_m() && cpu.flag_x());
    assert_eq!(cpu.p() & 0x30, 0x30);

    // CLC; XCE -> native mode (E=0, C=1)
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 2);
    assert!(!cpu.emulation());
    assert!(cpu.flag_c());
    assert!(cpu.flag_m() && cpu.flag_x());

    // REP #$30 -> 16-bit M and X
    assert_eq!(cpu.step(&mut bus), 3);
    assert!(!cpu.flag_m() && !cpu.flag_x());

    // 16-bit LDA/LDX/LDY
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.a(), 0x1234);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.x(), 0x5678);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.y(), 0x9ABC);

    // SEP #$10 zeroes XH/YH immediately
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.x(), 0x0078);
    assert_eq!(cpu.y(), 0x00BC);
    assert_eq!(cpu.a(), 0x1234);

    // SEP #$20 preserves B ($12), LDA #$EE writes only A ($EE)
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.a(), 0x1234);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a(), 0x12EE);
    assert_eq!(cpu.a_hi(), 0x12);
    assert_eq!(cpu.a_lo(), 0xEE);

    // REP #$10; LDX #$1FFF; TXS -> S = $1FFF
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.s(), 0x1FFF);

    // SEC; XCE -> returns to emulation mode
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.step(&mut bus), 2);
    assert!(cpu.emulation());
    assert!(!cpu.flag_c());
    assert_eq!(cpu.p() & 0x30, 0x30);
    assert_eq!(cpu.x(), 0x00FF);
    assert_eq!(cpu.s(), 0x01FF);
    assert_eq!(cpu.a(), 0x12EE);
}

#[test]
fn alu_8_and_16_bit_binary_bit_tsb_trb_rmw_write_order() {
    let mut bus = SparseBus::new();
    bus.load(
        0x00_1000,
        &[
            0xA9, 0x00, 0x80, // LDA #$8000
            0x69, 0x00, 0x80, // ADC #$8000 -> $0000, C=1, V=1, Z=1, N=0 (3 cyc)
            0xE9, 0x01, 0x00, // SBC #$0001 (C=1) -> $FFFF, C=0, V=0, Z=0, N=1 (3 cyc)
            0x09, 0x00, 0x00, // ORA #$0000 -> $FFFF
            0x29, 0xF0, 0x0F, // AND #$0FF0 -> $0FF0
            0x49, 0xFF, 0xFF, // EOR #$FFFF -> $F00F
            0xC9, 0x0F, 0xF0, // CMP #$F00F -> C=1, Z=1, N=0
            // BIT #imm must NOT modify N or V!
            0x89, 0x00, 0xC0, // BIT #$C000 -> A&$C000 != 0 -> Z=0, N/V UNCHANGED!
            0x1A, // INC A -> $F010 (2 cyc)
            0x3A, // DEC A -> $F00F (2 cyc)
            0x0A, // ASL A -> $E01E, C=1 (2 cyc)
            0x6A, // ROR A -> $F00F, C=0 (2 cyc)
            0x4A, // LSR A -> $7807, C=1 (2 cyc)
            0x2A, // ROL A -> $F00F, C=0 (2 cyc)
            // TSB & TRB on DP $20 (initially $00FF)
            0x04, 0x20, // TSB $20 -> Z=0 ($F00F & $00FF != 0), mem[$20] = $F0FF (7 cyc)
            0x14, 0x20, // TRB $20 -> Z=0, mem[$20] = $00F0 (7 cyc)
            // 16-bit RMW write order check: INC $0200 (initially $00FF -> $0100)
            0xEE, 0x00,
            0x02, // INC $0200 (8 cyc: high byte $0201 written BEFORE low byte $0200!)
            // STZ $0200 (16-bit)
            0x9C, 0x00,
            0x02, // STZ $0200 (5 cyc: low byte $0200 written BEFORE high byte $0201!)
        ],
    );
    bus.write_u16_raw(0x00_0020, 0x00FF);
    bus.write_u16_raw(0x00_0200, 0x00FF);

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(false);
    cpu.set_p(0x00); // M=0, X=0, C=0, D=0
    cpu.set_pc(0x1000);

    cpu.step(&mut bus); // LDA #$8000
    assert_eq!(cpu.step(&mut bus), 3); // ADC #$8000
    assert_eq!(cpu.a(), 0x0000);
    assert!(cpu.flag_c() && cpu.flag_v() && cpu.flag_z() && !cpu.flag_n());

    assert_eq!(cpu.step(&mut bus), 3); // SBC #$0001
    assert_eq!(cpu.a(), 0xFFFF);
    assert!(!cpu.flag_c() && !cpu.flag_v() && !cpu.flag_z() && cpu.flag_n());

    cpu.step(&mut bus); // ORA
    cpu.step(&mut bus); // AND
    assert_eq!(cpu.a(), 0x0FF0);
    cpu.step(&mut bus); // EOR
    assert_eq!(cpu.a(), 0xF00F);
    cpu.step(&mut bus); // CMP #$F00F
    assert!(cpu.flag_c() && cpu.flag_z() && !cpu.flag_n());

    // Set N=0, V=0 before BIT #$C000 -> must stay N=0, V=0!
    cpu.set_flag(flags::N, false);
    cpu.set_flag(flags::V, false);
    assert_eq!(cpu.step(&mut bus), 3); // BIT #$C000
    assert!(!cpu.flag_z());
    assert!(!cpu.flag_n() && !cpu.flag_v());

    // INC A, DEC A, ASL A, ROR A, LSR A, ROL A
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a(), 0xF010);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a(), 0xF00F);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a(), 0xE01E);
    assert!(cpu.flag_c());
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a(), 0xF00F);
    assert!(!cpu.flag_c());
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a(), 0x7807);
    assert!(cpu.flag_c());
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a(), 0xF00F);
    assert!(!cpu.flag_c());

    // TSB / TRB (7 cycles each in 16-bit mode with DL=0)
    assert_eq!(cpu.step(&mut bus), 7);
    assert!(!cpu.flag_z());
    assert_eq!(u16::from_le_bytes([bus.byte(0x20), bus.byte(0x21)]), 0xF0FF);
    assert_eq!(cpu.step(&mut bus), 7);
    assert!(!cpu.flag_z());
    assert_eq!(u16::from_le_bytes([bus.byte(0x20), bus.byte(0x21)]), 0x00F0);

    // 16-bit INC $0200 write order: high byte ($0201 = $01) BEFORE low byte ($0200 = $00)!
    bus.clear_log();
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(
        u16::from_le_bytes([bus.byte(0x0200), bus.byte(0x0201)]),
        0x0100
    );
    let writes: Vec<(u32, u8)> = bus
        .log
        .iter()
        .filter_map(|e| match *e {
            BusEvent::Write(a, v) => Some((a, v)),
            _ => None,
        })
        .collect();
    assert_eq!(writes, vec![(0x00_0201, 0x01), (0x00_0200, 0x00)]);

    // 16-bit STZ $0200 write order: low byte ($0200) BEFORE high byte ($0201)!
    bus.clear_log();
    assert_eq!(cpu.step(&mut bus), 5);
    let writes: Vec<(u32, u8)> = bus
        .log
        .iter()
        .filter_map(|e| match *e {
            BusEvent::Write(a, v) => Some((a, v)),
            _ => None,
        })
        .collect();
    assert_eq!(writes, vec![(0x00_0200, 0x00), (0x00_0201, 0x00)]);
}

#[test]
fn bcd_8_and_16_bit_adc_and_sbc() {
    let mut bus = SparseBus::new();
    // 8-bit BCD tests (E=0, M=1, D=1)
    bus.load(
        0x00_2000,
        &[
            0xF8, // SED
            0x18, // CLC
            0xA9, 0x15, // LDA #$15
            0x69, 0x27, // ADC #$27 -> $42, C=0, V=0, N=0, Z=0 (2 cyc — no extra BCD cycle!)
            0xA9, 0x99, // LDA #$99
            0x69, 0x01, // ADC #$01 -> $00, C=1, Z=1, N=0, V=0
            0xA9, 0x79, // LDA #$79
            0x18, // CLC
            0x69, 0x01, // ADC #$01 -> $80, C=0, N=1, V=1, Z=0
            // Invalid BCD nibble test: $0F + $0F + 1 -> lo=$05, carry=1 (NOT 2!) -> $15
            0x38, // SEC
            0xA9, 0x0F, // LDA #$0F
            0x69, 0x0F, // ADC #$0F (C=1) -> $15, C=0
            // 8-bit BCD SBC: $42 - $15 (C=1) = $27, C=1
            0x38, // SEC
            0xA9, 0x42, // LDA #$42
            0xE9, 0x15, // SBC #$15 -> $27, C=1, N=0, Z=0, V=0
            // 8-bit BCD SBC borrow: $00 - $01 (C=1) = $99, C=0, N=1
            0x38, // SEC
            0xA9, 0x00, // LDA #$00
            0xE9, 0x01, // SBC #$01 -> $99, C=0, N=1, Z=0, V=0
            // 8-bit BCD SBC overflow: $80 - $01 (C=1) = $79, C=1, V=1, N=0
            0x38, // SEC
            0xA9, 0x80, // LDA #$80
            0xE9, 0x01, // SBC #$01 -> $79, C=1, V=1, N=0, Z=0
            // 8-bit invalid BCD SBC: $00 - $0F - 1 (C=0) -> $9A, C=0, N=1
            0x18, // CLC
            0xA9, 0x00, // LDA #$00
            0xE9, 0x0F, // SBC #$0F -> $9A, C=0, N=1
            // Switch to 16-bit accumulator (M=0) for 16-bit BCD!
            0xC2, 0x20, // REP #$20
            0x18, // CLC
            0xA9, 0x99, 0x99, // LDA #$9999
            0x69, 0x01, 0x00, // ADC #$0001 -> $0000, C=1, Z=1, N=0, V=0 (3 cyc)
            0x18, // CLC
            0xA9, 0x99, 0x79, // LDA #$7999
            0x69, 0x01, 0x00, // ADC #$0001 -> $8000, C=0, N=1, V=1, Z=0
            0x38, // SEC
            0xA9, 0x00, 0x50, // LDA #$5000
            0xE9, 0x01, 0x00, // SBC #$0001 -> $4999, C=1, N=0, Z=0, V=0
            0x38, // SEC
            0xA9, 0x00, 0x00, // LDA #$0000
            0xE9, 0x01, 0x00, // SBC #$0001 -> $9999, C=0, N=1, Z=0, V=0
        ],
    );

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(false);
    cpu.set_p(flags::M | flags::X);
    cpu.set_pc(0x2000);

    cpu.step(&mut bus); // SED
    cpu.step(&mut bus); // CLC
    cpu.step(&mut bus); // LDA #$15
    assert_eq!(cpu.step(&mut bus), 2); // ADC #$27
    assert_eq!(cpu.a_lo(), 0x42);
    assert!(!cpu.flag_c() && !cpu.flag_v() && !cpu.flag_n() && !cpu.flag_z());

    cpu.step(&mut bus); // LDA #$99
    cpu.step(&mut bus); // ADC #$01
    assert_eq!(cpu.a_lo(), 0x00);
    assert!(cpu.flag_c() && cpu.flag_z() && !cpu.flag_n() && !cpu.flag_v());

    cpu.step(&mut bus); // LDA #$79
    cpu.step(&mut bus); // CLC
    cpu.step(&mut bus); // ADC #$01
    assert_eq!(cpu.a_lo(), 0x80);
    assert!(!cpu.flag_c() && cpu.flag_n() && cpu.flag_v() && !cpu.flag_z());

    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // LDA #$0F
    cpu.step(&mut bus); // ADC #$0F -> $15
    assert_eq!(cpu.a_lo(), 0x15);
    assert!(!cpu.flag_c());

    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // LDA #$42
    cpu.step(&mut bus); // SBC #$15 -> $27
    assert_eq!(cpu.a_lo(), 0x27);
    assert!(cpu.flag_c() && !cpu.flag_n() && !cpu.flag_z() && !cpu.flag_v());

    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // LDA #$00
    cpu.step(&mut bus); // SBC #$01 -> $99
    assert_eq!(cpu.a_lo(), 0x99);
    assert!(!cpu.flag_c() && cpu.flag_n() && !cpu.flag_z() && !cpu.flag_v());

    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // LDA #$80
    cpu.step(&mut bus); // SBC #$01 -> $79, V=1
    assert_eq!(cpu.a_lo(), 0x79);
    assert!(cpu.flag_c() && cpu.flag_v() && !cpu.flag_n() && !cpu.flag_z());

    cpu.step(&mut bus); // CLC
    cpu.step(&mut bus); // LDA #$00
    cpu.step(&mut bus); // SBC #$0F -> $9A
    assert_eq!(cpu.a_lo(), 0x9A);
    assert!(!cpu.flag_c() && cpu.flag_n());

    // 16-bit BCD
    cpu.step(&mut bus); // REP #$20
    cpu.step(&mut bus); // CLC
    cpu.step(&mut bus); // LDA #$9999
    assert_eq!(cpu.step(&mut bus), 3); // ADC #$0001 -> $0000
    assert_eq!(cpu.a(), 0x0000);
    assert!(cpu.flag_c() && cpu.flag_z() && !cpu.flag_n() && !cpu.flag_v());

    cpu.step(&mut bus); // CLC
    cpu.step(&mut bus); // LDA #$7999
    cpu.step(&mut bus); // ADC #$0001 -> $8000, V=1
    assert_eq!(cpu.a(), 0x8000);
    assert!(!cpu.flag_c() && cpu.flag_n() && cpu.flag_v() && !cpu.flag_z());

    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // LDA #$5000
    cpu.step(&mut bus); // SBC #$0001 -> $4999
    assert_eq!(cpu.a(), 0x4999);
    assert!(cpu.flag_c() && !cpu.flag_n() && !cpu.flag_z() && !cpu.flag_v());

    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // LDA #$0000
    cpu.step(&mut bus); // SBC #$0001 -> $9999
    assert_eq!(cpu.a(), 0x9999);
    assert!(!cpu.flag_c() && cpu.flag_n() && !cpu.flag_z() && !cpu.flag_v());
}

#[test]
fn transfers_and_xba_in_mixed_mx_and_emulation_modes() {
    let mut bus = SparseBus::new();
    bus.load(
        0x00_2200,
        &[
            // M=1, X=0: TAX transfers full 16-bit C (including hidden B byte!)
            0xAA, // TAX -> X = $1234 (2 cyc)
            0x9B, // TXY -> Y = $1234 (2 cyc)
            0x5B, // TCD -> D = $1234 (2 cyc)
            0x1B, // TCS -> S = $1234 (2 cyc, no flags!)
            0xEB, // XBA -> A = $3412, N=0, Z=0 from low byte $12 (3 cyc)
            0xA9, 0x00, // LDA #$00 -> C = $3400
            0xEB, // XBA -> C = $0034, Z=0 (low byte = $34)
            0xEB, // XBA -> C = $3400, Z=1 (low byte = $00!)
            0x3B, // TSC -> C = $1234 (16-bit even with M=1!)
            0x7B, // TDC -> C = $1234
            // TXA with M=1 writes only low byte of C, preserving B!
            0xA2, 0xAA, 0x55, // LDX #$55AA
            0x8A, // TXA -> C = $12AA (B=$12 preserved!)
            // TXS with E=0, X=1 sets SH = $00
            0xE2, 0x10, // SEP #$10 -> X = $00AA
            0x9A, // TXS -> S = $00AA
            // Switch to E=1: TCS forces SH = $01, TSC still reads full 16-bit $01AA
            0x38, 0xFB, // SEC; XCE
            0x1B, // TCS -> S = $01AA (C=$12AA -> low byte $AA)
            0x3B, // TSC -> C = $01AA (overwrites B with $01!)
        ],
    );

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(false);
    cpu.set_p(flags::M); // M=1, X=0
    cpu.set_a(0x1234);
    cpu.set_pc(0x2200);

    assert_eq!(cpu.step(&mut bus), 2); // TAX
    assert_eq!(cpu.x(), 0x1234);
    assert_eq!(cpu.step(&mut bus), 2); // TXY
    assert_eq!(cpu.y(), 0x1234);
    assert_eq!(cpu.step(&mut bus), 2); // TCD
    assert_eq!(cpu.d(), 0x1234);
    assert_eq!(cpu.step(&mut bus), 2); // TCS
    assert_eq!(cpu.s(), 0x1234);

    assert_eq!(cpu.step(&mut bus), 3); // XBA
    assert_eq!(cpu.a(), 0x3412);
    assert!(!cpu.flag_z() && !cpu.flag_n());

    cpu.step(&mut bus); // LDA #$00 -> $3400
    assert_eq!(cpu.step(&mut bus), 3); // XBA -> $0034
    assert!(!cpu.flag_z());
    assert_eq!(cpu.step(&mut bus), 3); // XBA -> $3400 (low byte == 0 -> Z=1!)
    assert!(cpu.flag_z());

    assert_eq!(cpu.step(&mut bus), 2); // TSC
    assert_eq!(cpu.a(), 0x1234);
    assert_eq!(cpu.step(&mut bus), 2); // TDC
    assert_eq!(cpu.a(), 0x1234);

    cpu.step(&mut bus); // LDX #$55AA
    assert_eq!(cpu.step(&mut bus), 2); // TXA (M=1 preserves B=$12)
    assert_eq!(cpu.a(), 0x12AA);

    cpu.step(&mut bus); // SEP #$10 -> X=$00AA
    assert_eq!(cpu.step(&mut bus), 2); // TXS -> S=$00AA
    assert_eq!(cpu.s(), 0x00AA);

    cpu.step(&mut bus); // SEC
    cpu.step(&mut bus); // XCE -> E=1
    cpu.step(&mut bus); // TCS -> S=$01AA
    assert_eq!(cpu.s(), 0x01AA);
    cpu.step(&mut bus); // TSC -> C=$01AA
    assert_eq!(cpu.a(), 0x01AA);
}

#[test]
fn addressing_modes_dp_wrapping_stack_relative_long_and_bank_crossing() {
    let mut bus = SparseBus::new();

    // 1) Emulation mode (E=1), DL == 0 ($0200):
    //    - dp,X wraps inside page $0200..$02FF ($FE + $05 -> $0203)
    //    - (dp) wraps pointer high byte inside page $0200..$02FF ($02FF -> $0200)
    //    - [dp] does NOT wrap inside page $0200..$02FF ($02FF, $0300, $0301!)
    //    - [dp],Y does NOT wrap inside page $0200..$02FF and crosses banks!
    //    - sr,S does NOT wrap inside page $0100..$01FF ($01F0 + $20 = $0210!)
    bus.mem.insert(0x00_0203, 0x42);
    bus.mem.insert(0x00_02FF, 0x10); // ptr_lo
    bus.mem.insert(0x00_0200, 0x50); // wrapped ptr_hi for (dp) -> $5010
    bus.mem.insert(0x00_0300, 0x60); // non-wrapped ptr_hi for [dp] -> $03:6010
    bus.mem.insert(0x00_0301, 0x03); // ptr_bank for [dp]
    bus.mem.insert(0x02_5010, 0x77); // DBR=$02 -> (dp) target
    bus.mem.insert(0x03_6010, 0x88); // [dp] target
    bus.mem.insert(0x03_6015, 0x99); // [dp],Y target (Y=5)
    bus.mem.insert(0x00_0210, 0xAB); // sr,S target ($01F0 + $20)
                                     // (sr,S),Y pointer at $00:0210..$0211 = $FFFE, DBR=$02, Y=$05 -> $03:0003!
    bus.mem.insert(0x00_0211, 0xFF);
    bus.mem.insert(0x00_0210, 0xFE);
    bus.mem.insert(0x03_0003, 0xCD);
    // Keep $00_0210 as $AB first for sr,S test, then overwrite below via separate program.
    bus.mem.insert(0x00_0210, 0xAB);
    bus.mem.insert(0x00_0212, 0xFE);
    bus.mem.insert(0x00_0213, 0xFF);

    bus.load(
        0x00_3000,
        &[
            0xB5, 0xFE, // LDA $FE,X -> $0203 = $42 (4 cyc, DL=0)
            0xB2, 0xFF, // LDA ($FF) -> ptr ($02FF,$0200)=$5010, DBR=$02 -> $77 (5 cyc)
            0xA7, 0xFF, // LDA [$FF] -> ptr ($02FF,$0300,$0301)=$03:6010 -> $88 (6 cyc)
            0xB7, 0xFF, // LDA [$FF],Y -> $03:6015 -> $99 (6 cyc, NO page-cross penalty!)
            0xA3, 0x20, // LDA $20,S -> $00:0210 -> $AB (4 cyc)
            0xB3,
            0x22, // LDA ($22,S),Y -> ptr ($0212,$0213)=$FFFE, DBR=$02, +Y(5)=$03:0003 -> $CD (7 cyc)
        ],
    );

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(true);
    cpu.set_p(flags::M | flags::X);
    cpu.set_d(0x0200);
    cpu.set_dbr(0x02);
    cpu.set_s(0x01F0);
    cpu.set_x(0x05);
    cpu.set_y(0x05);
    cpu.set_pc(0x3000);

    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.a_lo(), 0x42);
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(cpu.a_lo(), 0x77);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(cpu.a_lo(), 0x88);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(cpu.a_lo(), 0x99);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.a_lo(), 0xAB);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.a_lo(), 0xCD);

    // 2) Emulation mode (E=1), DL != 0 ($0201):
    //    - Adds +1 cycle to ALL DP modes AND disables 8-bit page wrapping!
    bus.mem.insert(0x00_0304, 0x55); // $0201 + $FE + $05 = $0304 (NO page wrap!)
    bus.load(0x00_3100, &[0xB5, 0xFE]); // LDA $FE,X -> 4 + 1(DL!=0) = 5 cyc
    cpu.set_d(0x0201);
    cpu.set_pc(0x3100);
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(cpu.a_lo(), 0x55);

    // 3) Native mode (E=0):
    //    - 16-bit DP wraps in Bank $00 ($00:FFFF -> $00:0000)
    //    - 16-bit ABS crosses bank ($01:FFFF -> $02:0000)
    //    - ABS,X crosses bank and takes +1 cycle whenever X=0 (even if X==0!)
    //    - ABS_LONG,X crosses bank and NEVER takes an extra cycle!
    bus.mem.insert(0x00_FFFF, 0x34);
    bus.mem.insert(0x00_0000, 0x12);
    bus.mem.insert(0x01_FFFF, 0x78);
    bus.mem.insert(0x02_0000, 0x56);
    bus.mem.insert(0x05_0002, 0xCD);
    bus.mem.insert(0x05_0003, 0xAB);

    bus.load(
        0x00_3200,
        &[
            0xA5,
            0xFF, // LDA $FF (D=$FF00, DL=0) -> $00:FFFF,$00:0000 = $1234 (4 cyc: 3+1(M=0))
            0xAD, 0xFF,
            0xFF, // LDA $FFFF (DBR=$01) -> $01:FFFF,$02:0000 = $5678 (5 cyc: 4+1(M=0))
            0xBD, 0x00, 0x10, // LDA $1000,X (X=0, 16-bit X!) -> 4+1(M=0)+1(!X) = 6 cyc!
            0xBF, 0xFF, 0xFF,
            0x04, // LDA $04FFFF,X (X=3) -> $05:0002 = $ABCD (6 cyc: 5+1(M=0), NO !X penalty!)
        ],
    );

    cpu.set_emulation(false);
    cpu.set_p(0x00); // M=0, X=0
    cpu.set_d(0xFF00);
    cpu.set_dbr(0x01);
    cpu.set_x(0x0000);
    cpu.set_pc(0x3200);

    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.a(), 0x1234);
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(cpu.a(), 0x5678);
    assert_eq!(cpu.step(&mut bus), 6); // X=0 adds extra cycle even when index == 0!
    cpu.set_x(0x0003);
    assert_eq!(cpu.step(&mut bus), 6); // ABS_LONG,X has NO !X or page-cross penalty!
    assert_eq!(cpu.a(), 0xABCD);
}

#[test]
fn emulation_stack_legacy_vs_new_65816_ops_and_branches() {
    let mut bus = SparseBus::new();

    // Test legacy PHA/PLA wrapping inside $01xx vs new PEA/PLB/PEI/PER crossing $0100/$01FF then clamping SH=1
    bus.load(
        0x00_4000,
        &[
            0xA9, 0xAA, // LDA #$AA
            0x48, // PHA at S=$0100 -> writes $0100, S=$01FF (3 cyc)
            0x68, // PLA at S=$01FF -> wraps to $0100, reads $AA, S=$0100 (4 cyc)
            0xF4, 0x34,
            0x12, // PEA $1234 at S=$0100 -> writes $0100=$12, $00FF=$34, S clamps to $01FE! (5 cyc)
            0xAB, // PLB at S=$01FF -> reads $0200, S clamps to $0100! (4 cyc)
            0x62, 0x05, 0x00, // PER +5 (6 cyc)
            0xD4, 0xFF, // PEI ($FF) with D=$0200 -> reads ($02FF,$0300) NOT wrapped! (6 cyc)
        ],
    );
    bus.mem.insert(0x00_0200, 0x7E);
    bus.mem.insert(0x00_02FF, 0xEF);
    bus.mem.insert(0x00_0300, 0xBE);

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(true);
    cpu.set_p(flags::M | flags::X);
    cpu.set_d(0x0200);
    cpu.set_s(0x0100);
    cpu.set_pc(0x4000);

    cpu.step(&mut bus); // LDA #$AA
    assert_eq!(cpu.step(&mut bus), 3); // PHA
    assert_eq!(bus.byte(0x00_0100), 0xAA);
    assert_eq!(cpu.s(), 0x01FF);
    cpu.set_a(0x0000);
    assert_eq!(cpu.step(&mut bus), 4); // PLA
    assert_eq!(cpu.a_lo(), 0xAA);
    assert_eq!(cpu.s(), 0x0100);

    // PEA $1234 at S=$0100 crosses into $00FF, then clamps S=$01FE!
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(bus.byte(0x00_0100), 0x12);
    assert_eq!(bus.byte(0x00_00FF), 0x34);
    assert_eq!(cpu.s(), 0x01FE);

    // PLB at S=$01FF reads $0200, then clamps S=$0100!
    cpu.set_s(0x01FF);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.dbr(), 0x7E);
    assert_eq!(cpu.s(), 0x0100);

    // PER +5 at $4008 (next PC=$400B, pushes $4010)
    cpu.set_s(0x0180);
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(bus.byte(0x00_0180), 0x40);
    assert_eq!(bus.byte(0x00_017F), 0x10);
    assert_eq!(cpu.s(), 0x017E);

    // PEI ($FF) at D=$0200 reads $02FF/$0300 ($BEEF), NO 8-bit wrap!
    assert_eq!(cpu.step(&mut bus), 6);
    assert_eq!(bus.byte(0x00_017E), 0xBE);
    assert_eq!(bus.byte(0x00_017D), 0xEF);
    assert_eq!(cpu.s(), 0x017C);

    // Branch page-cross timing: +1 cycle ONLY in emulation mode!
    bus.load(0x00_40FE, &[0x80, 0x05]); // BRA +5: next PC=$4100 -> $4105 (wait: $40FE+2=$4100, no cross!)
    bus.load(0x00_40FD, &[0x80, 0x05]); // BRA +5: next PC=$40FF -> $4104 (CROSSES PAGE $40->$41!)
    bus.load(0x00_4104, &[0x82, 0x00, 0x01]); // BRL +$0100 -> $4207 (4 cyc)

    cpu.set_emulation(true);
    cpu.set_pc(0x40FD);
    assert_eq!(cpu.step(&mut bus), 4); // Emulation mode: 3 + 1 page-cross = 4 cyc!
    assert_eq!(cpu.pc(), 0x4104);

    cpu.set_emulation(false);
    cpu.set_pc(0x40FD);
    assert_eq!(cpu.step(&mut bus), 3); // Native mode: NO page-cross penalty -> 3 cyc!
    assert_eq!(cpu.pc(), 0x4104);

    assert_eq!(cpu.step(&mut bus), 4); // BRL -> $4207
    assert_eq!(cpu.pc(), 0x4207);
}

#[test]
fn jumps_subroutines_jsl_jml_rtl_and_indirect_modes() {
    let mut bus = SparseBus::new();

    // Bank $01 code calling Bank $02 via JSL, returning via RTL, testing JML, JMP (abs), JSR (abs,X)
    bus.load(
        0x01_5000,
        &[
            0x22, 0x00, 0x60, 0x02, // JSL $026000 (8 cyc)
            0x5C, 0x10, 0x60, 0x02, // JML $026010 (4 cyc)
        ],
    );
    bus.load(0x02_6000, &[0x6B]); // RTL (6 cyc)
    bus.load(
        0x02_6010,
        &[
            0x6C, 0xFF,
            0x02, // JMP ($02FF) -> reads Bank $00:$02FF & $00:$0300 (no 6502 page bug!) (5 cyc)
        ],
    );
    bus.mem.insert(0x00_02FF, 0x20);
    bus.mem.insert(0x00_0300, 0x60); // -> $02:6020
    bus.load(
        0x02_6020,
        &[
            0xFC, 0x00, 0x70, // JSR ($7000,X) in PBR=$02 (8 cyc)
            0xDC, 0xFE, 0x02, // JML [$02FE] -> Bank $00:$02FE..$0300 (6 cyc)
        ],
    );
    bus.mem.insert(0x02_7004, 0x30);
    bus.mem.insert(0x02_7005, 0x60); // -> $02:6030
    bus.load(0x02_6030, &[0x60]); // RTS -> $02:6023 (6 cyc)

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(false);
    cpu.set_p(0x00);
    cpu.set_s(0x1FFF);
    cpu.set_pbr(0x01);
    cpu.set_pc(0x5000);
    cpu.set_x(0x0004);

    assert_eq!(cpu.step(&mut bus), 8); // JSL $026000
    assert_eq!(cpu.pbr(), 0x02);
    assert_eq!(cpu.pc(), 0x6000);
    assert_eq!(cpu.s(), 0x1FFC);

    assert_eq!(cpu.step(&mut bus), 6); // RTL -> $01:5004
    assert_eq!(cpu.pbr(), 0x01);
    assert_eq!(cpu.pc(), 0x5004);
    assert_eq!(cpu.s(), 0x1FFF);

    assert_eq!(cpu.step(&mut bus), 4); // JML $026010
    assert_eq!(cpu.pbr(), 0x02);
    assert_eq!(cpu.pc(), 0x6010);

    assert_eq!(cpu.step(&mut bus), 5); // JMP ($02FF)
    assert_eq!(cpu.pbr(), 0x02);
    assert_eq!(cpu.pc(), 0x6020);

    assert_eq!(cpu.step(&mut bus), 8); // JSR ($7000,X)
    assert_eq!(cpu.pbr(), 0x02);
    assert_eq!(cpu.pc(), 0x6030);

    assert_eq!(cpu.step(&mut bus), 6); // RTS
    assert_eq!(cpu.pc(), 0x6023);

    // Populate Bank $00:$02FE..$0300 for JML [$02FE] -> $07:8040
    bus.mem.insert(0x00_02FE, 0x40);
    bus.mem.insert(0x00_02FF, 0x80);
    bus.mem.insert(0x00_0300, 0x07);
    assert_eq!(cpu.step(&mut bus), 6); // JML [$02FE]
    assert_eq!(cpu.pbr(), 0x07);
    assert_eq!(cpu.pc(), 0x8040);

    // JMP ($8100,X) in PBR=$07 (X=$0004 -> reads $07:8104..$8105)
    bus.load(0x07_8040, &[0x7C, 0x00, 0x81]);
    bus.mem.insert(0x07_8104, 0x55);
    bus.mem.insert(0x07_8105, 0xAA);
    assert_eq!(cpu.step(&mut bus), 6); // JMP ($8100,X)
    assert_eq!(cpu.pbr(), 0x07);
    assert_eq!(cpu.pc(), 0xAA55);
}

#[test]
fn mvn_and_mvp_block_moves_and_interruptibility() {
    let mut bus = SparseBus::new();

    // Source in bank $01:$1000..$1002 -> Dest in bank $02:$2000..$2002 using MVN ($54 dst=$02, src=$01)
    bus.load(0x01_1000, &[0x11, 0x22, 0x33]);
    bus.load(
        0x00_5000,
        &[
            0x54, 0x02, 0x01, // MVN $01,$02 (bytes: $54, dst=$02, src=$01)
            0xEA, // NOP
        ],
    );
    // NMI ISR at $00:9000: RTI
    bus.write_u16_raw(u32::from(vectors::NATIVE_NMI), 0x9000);
    bus.load(0x00_9000, &[0x40]);

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(false);
    cpu.set_p(0x00); // M=0, X=0
    cpu.set_s(0x1FFF);
    cpu.set_pc(0x5000);
    cpu.set_a(0x0002); // 3 bytes (length - 1)
    cpu.set_x(0x1000);
    cpu.set_y(0x2000);

    // Byte 1: 7 cycles, PC stays at $5000, DBR becomes $02
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc(), 0x5000);
    assert_eq!(cpu.dbr(), 0x02);
    assert_eq!(cpu.a(), 0x0001);
    assert_eq!(cpu.x(), 0x1001);
    assert_eq!(cpu.y(), 0x2001);
    assert_eq!(bus.byte(0x02_2000), 0x11);

    // Fire NMI mid-MVN! CPU services NMI, RTI returns to $5000 and finishes MVN cleanly!
    cpu.nmi();
    assert_eq!(cpu.step(&mut bus), 8); // Native NMI
    assert_eq!(cpu.pc(), 0x9000);
    assert_eq!(cpu.step(&mut bus), 7); // Native RTI
    assert_eq!(cpu.pc(), 0x5000);

    // Bytes 2 and 3
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc(), 0x5000);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc(), 0x5003); // Finished!
    assert_eq!(cpu.a(), 0xFFFF);
    assert_eq!(bus.byte(0x02_2001), 0x22);
    assert_eq!(bus.byte(0x02_2002), 0x33);

    // MVP ($44 dst=$04, src=$03) with X=1 (8-bit index wrap!) and M=1 (A still 16-bit counter!)
    bus.load(0x03_0000, &[0xAA]);
    bus.load(0x03_00FF, &[0xBB]);
    bus.load(0x00_5100, &[0x44, 0x04, 0x03]); // MVP $03,$04
    cpu.set_p(flags::M | flags::X);
    cpu.set_pc(0x5100);
    cpu.set_a(0x0001); // 2 bytes
    cpu.set_x(0x0000);
    cpu.set_y(0x0000);

    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(bus.byte(0x04_0000), 0xAA);
    assert_eq!(cpu.x(), 0x00FF); // Wrapped 8-bit because X=1!
    assert_eq!(cpu.y(), 0x00FF);
    assert_eq!(cpu.a(), 0x0000);

    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(bus.byte(0x04_00FF), 0xBB);
    assert_eq!(cpu.x(), 0x00FE);
    assert_eq!(cpu.y(), 0x00FE);
    assert_eq!(cpu.a(), 0xFFFF);
    assert_eq!(cpu.pc(), 0x5103);
    assert_eq!(cpu.dbr(), 0x04);
}

#[test]
fn interrupts_wai_stp_wdm_cop_brk_abort_and_cli_delay() {
    let mut bus = SparseBus::new();

    // Vectors
    bus.write_u16_raw(u32::from(vectors::NATIVE_COP), 0xA000);
    bus.write_u16_raw(u32::from(vectors::NATIVE_BRK), 0xA100);
    bus.write_u16_raw(u32::from(vectors::NATIVE_ABORT), 0xA200);
    bus.write_u16_raw(u32::from(vectors::NATIVE_NMI), 0xA300);
    bus.write_u16_raw(u32::from(vectors::NATIVE_IRQ), 0xA400);
    bus.write_u16_raw(u32::from(vectors::EMUL_COP), 0xB000);
    bus.write_u16_raw(u32::from(vectors::EMUL_ABORT), 0xB100);
    bus.write_u16_raw(u32::from(vectors::EMUL_NMI), 0xB200);
    bus.write_u16_raw(u32::from(vectors::RESET), 0x8000);
    bus.write_u16_raw(u32::from(vectors::EMUL_IRQ), 0xB300);

    // ISRs: RTI
    for addr in [
        0xA000u32, 0xA100, 0xA200, 0xA300, 0xA400, 0xB000, 0xB100, 0xB200, 0xB300,
    ] {
        bus.load(addr, &[0x40]); // RTI
    }

    bus.load(
        0x03_6000,
        &[
            0x42, 0x99, // WDM #$99 (2 cyc)
            0x02, 0x55, // COP #$55 (8 cyc native)
            0x00, 0x77, // BRK #$77 (8 cyc native)
            0xCB, // WAI (3 cyc)
            0xEA, // NOP (executes after WAI wakes with I=1!)
            0x58, // CLI (1-instruction delay before IRQ!)
            0xEA, // NOP (must execute BEFORE IRQ!)
            0xDB, // STP (3 cyc)
        ],
    );

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(false);
    cpu.set_p(flags::I | flags::D);
    cpu.set_s(0x1FFF);
    cpu.set_pbr(0x03);
    cpu.set_pc(0x6000);

    // WDM
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.pc(), 0x6002);

    // Native COP -> clears D, sets I, PBR=0, PC=$A000; RTI returns to $03:6004
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pbr(), 0x00);
    assert_eq!(cpu.pc(), 0xA000);
    assert!(cpu.flag_i() && !cpu.flag_d());
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pbr(), 0x03);
    assert_eq!(cpu.pc(), 0x6004);

    // Native BRK -> PC=$A100; RTI returns to $03:6006
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pc(), 0xA100);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pbr(), 0x03);
    assert_eq!(cpu.pc(), 0x6006);

    // WAI with I=1: enters waiting, idle cycles while no IRQ, then IRQ wakes WAI
    // and executes the following NOP WITHOUT jumping to IRQ vector!
    assert_eq!(cpu.step(&mut bus), 3); // WAI
    assert!(cpu.waiting());
    assert_eq!(cpu.step(&mut bus), 1); // Idle while waiting
    assert!(cpu.waiting());

    cpu.set_irq_line(true);
    assert_eq!(cpu.step(&mut bus), 2); // Wakes WAI with I=1 and executes NOP!
    assert!(!cpu.waiting());
    assert_eq!(cpu.pc(), 0x6008);

    // CLI while IRQ line is asserted -> 1-instruction delay: NOP at $6008 runs BEFORE IRQ!
    assert_eq!(cpu.step(&mut bus), 2); // CLI
    assert_eq!(cpu.pc(), 0x6009);
    assert_eq!(cpu.step(&mut bus), 2); // NOP runs before IRQ!
    assert_eq!(cpu.pc(), 0x600A);
    assert_eq!(cpu.step(&mut bus), 8); // Now Native IRQ fires!
    assert_eq!(cpu.pc(), 0xA400);
    cpu.set_irq_line(false);
    assert_eq!(cpu.step(&mut bus), 7); // RTI back to $03:600A

    // ABORT priority check (highest over NMI/IRQ); NMI is non-maskable so it nests
    // immediately on entry to the ABORT handler before ABORT's RTI executes.
    cpu.abort();
    cpu.nmi();
    assert_eq!(cpu.step(&mut bus), 8); // ABORT wins first!
    assert_eq!(cpu.pc(), 0xA200);
    assert_eq!(cpu.step(&mut bus), 8); // Pending NMI nests immediately over ABORT handler!
    assert_eq!(cpu.pc(), 0xA300);
    assert_eq!(cpu.step(&mut bus), 7); // RTI from NMI back to $00:A200
    assert_eq!(cpu.pc(), 0xA200);
    assert_eq!(cpu.step(&mut bus), 7); // RTI from ABORT back to $03:600A
    assert_eq!(cpu.pbr(), 0x03);
    assert_eq!(cpu.pc(), 0x600A);

    // STP halts completely until RESET (ignores NMI/IRQ/ABORT!)
    assert_eq!(cpu.step(&mut bus), 3); // STP
    assert!(cpu.stopped());
    cpu.nmi();
    cpu.irq();
    cpu.abort();
    assert_eq!(cpu.step(&mut bus), 1);
    assert!(cpu.stopped());
    assert_eq!(cpu.pc(), 0x600B);

    // Hardware RESET exits STP and enters emulation mode at $00:8000
    cpu.reset(&mut bus);
    assert!(!cpu.stopped());
    assert!(cpu.emulation());
    assert_eq!(cpu.pc(), 0x8000);

    // Emulation-mode IRQ pushes B=0 on stack, whereas BRK pushes B=1!
    cpu.set_flag(flags::I, false);
    cpu.set_s(0x01FF);
    cpu.irq();
    assert_eq!(cpu.step(&mut bus), 7); // Emulation IRQ
    assert_eq!(cpu.pc(), 0xB300);
    assert_eq!(bus.byte(0x00_01FD) & flags::B, 0); // B=0 pushed by hardware IRQ!
    assert_eq!(cpu.step(&mut bus), 6); // Emulation RTI

    bus.load(0x00_8000, &[0x00, 0x00]); // BRK
    assert_eq!(cpu.step(&mut bus), 7); // Emulation BRK
    assert_eq!(cpu.pc(), 0xB300);
    assert_ne!(bus.byte(0x00_01FD) & flags::B, 0); // B=1 pushed by BRK!
}

#[test]
fn index_ops_stack_regs_conditional_branches_bit_and_run_cycles() {
    let mut bus = SparseBus::new();
    bus.write_u16_raw(0x00_0040, 0xC000); // N=1, V=1 in 16-bit BIT!
    bus.load(
        0x00_7000,
        &[
            0xA2, 0xFE, 0x00, // LDX #$00FE (3)
            0xE8, // INX -> $00FF (2)
            0xCA, // DEX -> $00FE (2)
            0xA0, 0x01, 0x00, // LDY #$0001 (3)
            0xC8, // INY -> $0002 (2)
            0x88, // DEY -> $0001 (2)
            0x86, 0x10, // STX $10 (4 in 16-bit X)
            0x84, 0x12, // STY $12 (4 in 16-bit X)
            0xE4, 0x10, // CPX $10 -> Z=1, C=1 (4)
            0xC4, 0x12, // CPY $12 -> Z=1, C=1 (4)
            0xDA, // PHX (4 in 16-bit X)
            0x5A, // PHY (4 in 16-bit X)
            0xFA, // PLX -> X=$0001 (5)
            0x7A, // PLY -> Y=$00FE (5)
            0x0B, // PHD (4)
            0x2B, // PLD -> Z=1 because D=$0000 (5)
            0x4B, // PHK (3) -> pushes $00
            0xAB, // PLB -> DBR=$00, Z=1 (4)
            0x24, 0x40, // BIT $40 ($C000) -> N=1, V=1, Z=1 (A=0) (4 in 16-bit M)
            0x30, 0x02, // BMI +2 (taken: 3)
            0xEA, 0xEA, // skipped
            0x70, 0x02, // BVS +2 (taken: 3)
            0xEA, 0xEA, // skipped
            0xF0, 0x02, // BEQ +2 (taken: 3)
            0xEA, 0xEA, // skipped
            0xB0, 0x02, // BCS +2 (taken: 3)
            0xEA, 0xEA, // skipped
            0x10, 0x05, // BPL +5 (not taken: 2)
            0x50, 0x05, // BVC +5 (not taken: 2)
            0xD0, 0x05, // BNE +5 (not taken: 2)
            0x90, 0x05, // BCC +5 (not taken: 2)
        ],
    );

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(false);
    cpu.set_p(0x00); // M=0, X=0
    cpu.set_s(0x1FFF);
    cpu.set_dbr(0x7E);
    cpu.set_pc(0x7000);

    // Run whole program via run_cycles: total = 3+2+2+3+2+2+4+4+4+4+4+4+5+5+4+5+3+4+4 + 4*3 + 4*2 = 88 cycles
    let elapsed = cpu.run_cycles(&mut bus, 88);
    assert_eq!(elapsed, 88);
    assert_eq!(cpu.x(), 0x0001);
    assert_eq!(cpu.y(), 0x00FE);
    assert_eq!(cpu.dbr(), 0x00);
    assert!(cpu.flag_n() && cpu.flag_v() && cpu.flag_z() && cpu.flag_c());
    assert_eq!(cpu.pc(), 0x7034);
}

#[test]
fn exhaustive_all_256_opcodes_cycles_lengths_bus_events_and_invariants() {
    let mut bus = SparseBus::new();

    for op in 0u8..=255u8 {
        let info = &OPCODE_TABLE[usize::from(op)];
        let is_control_flow = matches!(
            op,
            0x00 | 0x02
                | 0x10
                | 0x20
                | 0x22
                | 0x30
                | 0x40
                | 0x44
                | 0x4C
                | 0x50
                | 0x54
                | 0x5C
                | 0x60
                | 0x6B
                | 0x6C
                | 0x70
                | 0x7C
                | 0x80
                | 0x82
                | 0x90
                | 0xB0
                | 0xD0
                | 0xDC
                | 0xF0
                | 0xFC
        );

        // 1) Native 8-bit mode (E=0, M=1, X=1, DL=0, all operands 0, flags N=V=Z=C=0)
        bus.mem.clear();
        bus.clear_log();
        bus.load(0x00_1000, &[op, 0x00, 0x00, 0x00]);
        let mut cpu = Cpu65816::new();
        cpu.set_emulation(false);
        cpu.set_p(flags::M | flags::X);
        cpu.set_s(0x1FFF);
        cpu.set_pc(0x1000);
        cpu.set_a(0x0000); // MVN/MVP decrements to $FFFF and finishes in 1 step (7 cycles)

        let cyc8 = cpu.step(&mut bus);
        assert_eq!(
            bus.log.len(),
            usize::from(cyc8),
            "1-to-1 bus event mismatch in native 8-bit for opcode {op:#04X} ({})",
            info.mnemonic
        );
        let expected_native8 = match op {
            0x00 | 0x02 => 8,               // BRK / COP native
            0x40 => 7,                      // RTI native
            0x10 | 0x50 | 0x90 | 0xD0 => 3, // BPL/BVC/BCC/BNE taken (N=V=C=Z=0)
            _ => info.base_cycles,
        };
        assert_eq!(
            cyc8, expected_native8,
            "native 8-bit cycle count mismatch for opcode {op:#04X} ({})",
            info.mnemonic
        );
        if !is_control_flow {
            let expected_len = u16::from(info.mode.instruction_len(true, true));
            assert_eq!(
                cpu.pc(),
                0x1000 + expected_len,
                "native 8-bit PC advance mismatch for opcode {op:#04X} ({})",
                info.mnemonic
            );
        }

        // 2) Native 16-bit mode with DL != 0 (E=0, M=0, X=0, D=$0001)
        bus.mem.clear();
        bus.clear_log();
        bus.load(0x00_1000, &[op, 0x00, 0x00, 0x00]);
        let mut cpu16 = Cpu65816::new();
        cpu16.set_emulation(false);
        cpu16.set_p(0x00);
        cpu16.set_d(0x0001);
        cpu16.set_s(0x1FFF);
        cpu16.set_pc(0x1000);
        cpu16.set_a(0x0000);

        let cyc16 = cpu16.step(&mut bus);
        assert_eq!(
            bus.log.len(),
            usize::from(cyc16),
            "1-to-1 bus event mismatch in native 16-bit for opcode {op:#04X} ({})",
            info.mnemonic
        );
        if !is_control_flow {
            let expected_len16 = u16::from(info.mode.instruction_len(false, false));
            assert_eq!(
                cpu16.pc(),
                0x1000 + expected_len16,
                "native 16-bit PC advance mismatch for opcode {op:#04X} ({})",
                info.mnemonic
            );
        }
        if matches!(
            info.mode,
            AddressingMode::DirectPage
                | AddressingMode::DirectPageX
                | AddressingMode::DirectPageY
                | AddressingMode::DirectPageIndirect
                | AddressingMode::DirectPageIndirectX
                | AddressingMode::DirectPageIndirectY
                | AddressingMode::DirectPageIndirectLong
                | AddressingMode::DirectPageIndirectLongY
        ) {
            assert!(
                cyc16 > cyc8,
                "DL!=0 (+1 cycle) missing for DP opcode {op:#04X} ({})",
                info.mnemonic
            );
        }

        // 3) Emulation mode (E=1, M=1, X=1, DL=0, C=1 so XCE stays in E=1)
        bus.mem.clear();
        bus.clear_log();
        bus.load(0x00_1000, &[op, 0x00, 0x00, 0x00]);
        let mut cpue = Cpu65816::new();
        cpue.set_emulation(true);
        cpue.set_p(flags::M | flags::X | flags::C);
        cpue.set_s(0x01FF);
        cpue.set_pc(0x1000);
        cpue.set_a(0x0000);

        let cyce = cpue.step(&mut bus);
        assert_eq!(
            bus.log.len(),
            usize::from(cyce),
            "1-to-1 bus event mismatch in emulation mode for opcode {op:#04X} ({})",
            info.mnemonic
        );
        // Emulation mode invariants MUST hold after every single opcode (with C=1 before XCE).
        assert!(cpue.emulation(), "E cleared unexpectedly on {op:#04X}");
        assert_eq!(
            cpue.p() & 0x30,
            0x30,
            "M/X bits not forced to 1 in emulation mode on {op:#04X}"
        );
        assert_eq!(
            cpue.s() & 0xFF00,
            0x0100,
            "SH not forced to $01 in emulation mode on {op:#04X}"
        );
        assert_eq!(
            cpue.x() & 0xFF00,
            0x0000,
            "XH non-zero in emulation mode on {op:#04X}"
        );
        assert_eq!(
            cpue.y() & 0xFF00,
            0x0000,
            "YH non-zero in emulation mode on {op:#04X}"
        );
    }
}

#[test]
fn snes_master_cycle_wait_state_bus_integration() {
    /// Minimal static-dispatch SNES 5A22 speed model verifying zero-overhead wait states:
    /// - FastROM ($80-$FF:$8000-$FFFF) / Fast MMIO ($2100-$21FF, $4200-$43FF) / internal idle = 6 master cycles
    /// - XSlow I/O ($4000-$41FF) = 12 master cycles
    /// - SlowROM / WRAM = 8 master cycles
    struct SnesSpeedBus {
        mem: HashMap<u32, u8>,
        master_cycles: u64,
    }

    impl SnesSpeedBus {
        fn access_cost(addr: u32) -> u64 {
            let bank = (addr >> 16) as u8;
            let off = addr as u16;
            let sys_bank = bank <= 0x3F || (0x80..=0xBF).contains(&bank);
            let fast_mmio =
                sys_bank && ((0x2100..=0x21FF).contains(&off) || (0x4200..=0x43FF).contains(&off));
            if (bank >= 0x80 && off >= 0x8000) || fast_mmio {
                6
            } else if sys_bank && (0x4000..=0x41FF).contains(&off) {
                12
            } else {
                8
            }
        }
    }

    impl Bus65816 for SnesSpeedBus {
        fn read(&mut self, addr: u32) -> u8 {
            self.master_cycles += Self::access_cost(addr);
            self.mem.get(&(addr & 0x00FF_FFFF)).copied().unwrap_or(0)
        }
        fn write(&mut self, addr: u32, val: u8) {
            self.master_cycles += Self::access_cost(addr);
            self.mem.insert(addr & 0x00FF_FFFF, val);
        }
        fn peek(&self, addr: u32) -> u8 {
            self.mem.get(&(addr & 0x00FF_FFFF)).copied().unwrap_or(0)
        }
        fn idle(&mut self) {
            self.master_cycles += 6;
        }
    }

    let mut bus = SnesSpeedBus {
        mem: HashMap::new(),
        master_cycles: 0,
    };
    // SlowROM NOP at $00:8000 -> 8 (opcode) + 6 (idle) = 14 master cycles
    bus.mem.insert(0x00_8000, 0xEA);
    // FastROM NOP at $80:8000 -> 6 (opcode) + 6 (idle) = 12 master cycles
    bus.mem.insert(0x80_8000, 0xEA);
    // FastROM LDA $4016 (XSlow joypad port) at $80:8001 -> 6 + 6 + 6 + 12 = 30 master cycles
    bus.mem.insert(0x80_8001, 0xAD);
    bus.mem.insert(0x80_8002, 0x16);
    bus.mem.insert(0x80_8003, 0x40);

    let mut cpu = Cpu65816::new();
    cpu.set_pbr(0x00);
    cpu.set_pc(0x8000);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(bus.master_cycles, 14);

    bus.master_cycles = 0;
    cpu.set_pbr(0x80);
    cpu.set_pc(0x8000);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(bus.master_cycles, 12);

    bus.master_cycles = 0;
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(bus.master_cycles, 30);
}

#[test]
fn disassembler_all_modes_and_savestate_roundtrip() {
    // Verify OPCODE_TABLE has 256 valid entries.
    assert_eq!(OPCODE_TABLE.len(), 256);
    for info in &OPCODE_TABLE {
        assert_eq!(info.mnemonic.len(), 3);
        assert!(info.base_cycles >= 2);
    }

    let mut bus = SparseBus::new();
    bus.load(
        0x01_1000,
        &[
            0xEA, // NOP
            0x0A, // ASL A
            0xC2, 0x30, // REP #$30
            0xA9, 0x34, 0x12, // LDA #$1234 (M=0) / LDA #$34 (M=1)
            0xA2, 0x78, 0x56, // LDX #$5678 (X=0)
            0xA5, 0x10, // LDA $10
            0xB5, 0x10, // LDA $10,X
            0xB6, 0x10, // LDX $10,Y
            0xB2, 0x10, // LDA ($10)
            0xA1, 0x10, // LDA ($10,X)
            0xB1, 0x10, // LDA ($10),Y
            0xA7, 0x10, // LDA [$10]
            0xB7, 0x10, // LDA [$10],Y
            0xA3, 0x05, // LDA $05,S
            0xB3, 0x05, // LDA ($05,S),Y
            0xAD, 0x34, 0x12, // LDA $1234
            0xBD, 0x34, 0x12, // LDA $1234,X
            0xB9, 0x34, 0x12, // LDA $1234,Y
            0xAF, 0x56, 0x34, 0x12, // LDA $123456
            0xBF, 0x56, 0x34, 0x12, // LDA $123456,X
            0x6C, 0x00, 0x20, // JMP ($2000)
            0xDC, 0x00, 0x20, // JML [$2000]
            0xFC, 0x00, 0x20, // JSR ($2000,X)
            0x80, 0xFE, // BRA $1039 (self)
            0x82, 0x10, 0x00, // BRL $104E
            0x54, 0x02, 0x01, // MVN $01,$02 (src=$01, dst=$02)
        ],
    );

    let expected: &[(u16, u8, AddressingMode, &str)] = &[
        (0x1000, 1, AddressingMode::Implied, "NOP"),
        (0x1001, 1, AddressingMode::Accumulator, "ASL A"),
        (0x1002, 2, AddressingMode::Immediate8, "REP #$30"),
        (0x1004, 3, AddressingMode::ImmediateM, "LDA #$1234"),
        (0x1007, 3, AddressingMode::ImmediateX, "LDX #$5678"),
        (0x100A, 2, AddressingMode::DirectPage, "LDA $10"),
        (0x100C, 2, AddressingMode::DirectPageX, "LDA $10,X"),
        (0x100E, 2, AddressingMode::DirectPageY, "LDX $10,Y"),
        (0x1010, 2, AddressingMode::DirectPageIndirect, "LDA ($10)"),
        (
            0x1012,
            2,
            AddressingMode::DirectPageIndirectX,
            "LDA ($10,X)",
        ),
        (
            0x1014,
            2,
            AddressingMode::DirectPageIndirectY,
            "LDA ($10),Y",
        ),
        (
            0x1016,
            2,
            AddressingMode::DirectPageIndirectLong,
            "LDA [$10]",
        ),
        (
            0x1018,
            2,
            AddressingMode::DirectPageIndirectLongY,
            "LDA [$10],Y",
        ),
        (0x101A, 2, AddressingMode::StackRelative, "LDA $05,S"),
        (
            0x101C,
            2,
            AddressingMode::StackRelativeIndirectY,
            "LDA ($05,S),Y",
        ),
        (0x101E, 3, AddressingMode::Absolute, "LDA $1234"),
        (0x1021, 3, AddressingMode::AbsoluteX, "LDA $1234,X"),
        (0x1024, 3, AddressingMode::AbsoluteY, "LDA $1234,Y"),
        (0x1027, 4, AddressingMode::AbsoluteLong, "LDA $123456"),
        (0x102B, 4, AddressingMode::AbsoluteLongX, "LDA $123456,X"),
        (0x102F, 3, AddressingMode::AbsoluteIndirect, "JMP ($2000)"),
        (
            0x1032,
            3,
            AddressingMode::AbsoluteIndirectLong,
            "JML [$2000]",
        ),
        (
            0x1035,
            3,
            AddressingMode::AbsoluteIndexedIndirect,
            "JSR ($2000,X)",
        ),
        (0x1038, 2, AddressingMode::Relative8, "BRA $1038"),
        (0x103A, 3, AddressingMode::Relative16, "BRL $104D"),
        (0x103D, 3, AddressingMode::BlockMove, "MVN $01,$02"),
    ];

    for &(pc, len, mode, text) in expected {
        let d = disassemble_at(&bus, 0x01, pc, false, false);
        assert_eq!(d.len, len, "len mismatch at {pc:#06X}");
        assert_eq!(d.mode, mode, "mode mismatch at {pc:#06X}");
        assert_eq!(d.format_text(), text, "text mismatch at {pc:#06X}");
    }

    // Convenience `disassemble(cpu, bus)` honors 8-bit M flag:
    let mut cpu = Cpu65816::new();
    cpu.set_emulation(true);
    cpu.set_pbr(0x01);
    cpu.set_pc(0x1004);
    let d8 = disassemble(&cpu, &bus);
    assert_eq!(d8.len, 2);
    assert_eq!(d8.format_text(), "LDA #$34");

    // Deterministic binary SaveState round-trip
    cpu.set_a(0xCAFE);
    cpu.set_x(0x1234);
    cpu.set_y(0x5678);
    cpu.set_s(0x1E00);
    cpu.set_d(0x0300);
    cpu.set_pc(0x8765);
    cpu.set_pbr(0x7E);
    cpu.set_dbr(0x80);
    cpu.set_p(0xA5);
    cpu.set_emulation(false);
    cpu.set_waiting(true);
    cpu.set_stopped(false);
    cpu.set_nmi_line(true);
    cpu.set_irq_line(true);
    cpu.set_abort_line(true);
    cpu.set_cycles(0x0102_0304_0506_0708);

    let snap = cpu.to_bytes();
    let restored = Cpu65816::from_bytes(&snap);
    assert_eq!(cpu, restored);
    assert_eq!(snap, restored.to_bytes());
}

#[cfg(feature = "serde")]
#[test]
fn serde_roundtrip_cpu_and_trace() {
    let mut bus = SparseBus::new();
    bus.load(0x02_8000, &[0xAF, 0x34, 0x12, 0x7E]);

    let mut cpu = Cpu65816::new();
    cpu.set_emulation(false);
    cpu.set_p(0x21);
    cpu.set_a(0xBEEF);
    cpu.set_x(0x0042);
    cpu.set_y(0x1337);
    cpu.set_s(0x1FFC);
    cpu.set_d(0x0210);
    cpu.set_pbr(0x02);
    cpu.set_dbr(0x7E);
    cpu.set_pc(0x8000);
    cpu.set_cycles(987_654_321);

    let trace = cpu.trace_snapshot(&bus);

    let cpu_json = serde_json::to_string(&cpu).expect("serialize Cpu65816");
    let cpu_back: Cpu65816 = serde_json::from_str(&cpu_json).expect("deserialize Cpu65816");
    assert_eq!(cpu, cpu_back);

    let trace_json = serde_json::to_string(&trace).expect("serialize Cpu65816Trace");
    let trace_back: wasmulator_cpu_65816::Cpu65816Trace =
        serde_json::from_str(&trace_json).expect("deserialize Cpu65816Trace");
    assert_eq!(trace, trace_back);
}

// ============================================================================
// SingleStepTests/65816 JSON Vector Harness
// ============================================================================

/// Fast flat 16 MiB RAM bus reused across all vectors in a `SingleStepTests/65816` JSON file.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FlatCycleKind {
    Opcode,
    Read,
    Write,
    Vector,
    Idle,
}

struct Flat24Bus {
    ram: Vec<u8>,
    dirty: Vec<u32>,
    cycles: Vec<(FlatCycleKind, u32, u8)>,
}

impl Flat24Bus {
    fn new() -> Self {
        Self {
            ram: vec![0u8; 1 << 24],
            dirty: Vec::with_capacity(64),
            cycles: Vec::with_capacity(16),
        }
    }

    fn seed(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        self.ram[a as usize] = val;
        self.dirty.push(a);
    }

    fn reset_dirty(&mut self) {
        for addr in self.dirty.drain(..) {
            self.ram[addr as usize] = 0;
        }
        self.cycles.clear();
    }
}

impl Bus65816 for Flat24Bus {
    fn read(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let v = self.ram[a as usize];
        self.cycles.push((FlatCycleKind::Read, a, v));
        v
    }

    fn write(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        self.ram[a as usize] = val;
        self.dirty.push(a);
        self.cycles.push((FlatCycleKind::Write, a, val));
    }

    fn peek(&self, addr: u32) -> u8 {
        self.ram[(addr & 0x00FF_FFFF) as usize]
    }

    fn idle(&mut self) {
        self.cycles.push((FlatCycleKind::Idle, 0, 0));
    }

    fn read_opcode(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let v = self.ram[a as usize];
        self.cycles.push((FlatCycleKind::Opcode, a, v));
        v
    }

    fn read_vector(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let v = self.ram[a as usize];
        self.cycles.push((FlatCycleKind::Vector, a, v));
        v
    }
}

fn find_single_step_65816_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("WASMULATOR_65816_TESTS_DIR") {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            return Some(p);
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        "../../../local/test-suites/single-step-65816/v1",
        "../../../local/test-suites/single-step-65816",
        "../../../local/test-suites/65816/v1",
    ];
    for rel in candidates {
        let p = manifest_dir.join(rel);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

fn field_u32(obj: &serde_json::Value, key: &str) -> u32 {
    obj.get(key)
        .and_then(serde_json::Value::as_u64)
        .unwrap_or_else(|| panic!("missing integer field `{key}`")) as u32
}

fn run_single_step_65816_json(
    json_text: &str,
    bus: &mut Flat24Bus,
    max_cases: usize,
) -> (usize, usize) {
    let root: serde_json::Value =
        serde_json::from_str(json_text).expect("parse SingleStepTests/65816 JSON");
    let cases = root.as_array().expect("root must be JSON array");
    let mut ran = 0usize;
    let mut verified_cycles = 0usize;

    for case in cases.iter().take(max_cases) {
        let name = case
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("<unnamed>");
        let init = case.get("initial").expect("missing `initial`");
        let fin = case.get("final").expect("missing `final`");
        let expected_cycles = case
            .get("cycles")
            .and_then(serde_json::Value::as_array)
            .expect("missing `cycles`");

        // Validate that `cycles` parser cleanly tolerates `null` data/address values on internal cycles.
        for cyc_entry in expected_cycles {
            let arr = cyc_entry.as_array().expect("cycle entry must be array");
            assert!(
                arr.len() >= 3,
                "malformed cycle entry in {name}: {cyc_entry}"
            );
            assert!(
                arr[0].is_u64() || arr[0].is_null(),
                "unexpected cycle addr in {name}"
            );
            assert!(
                arr[1].is_u64() || arr[1].is_null(),
                "unexpected cycle data in {name}"
            );
        }

        let mut cpu = Cpu65816::new();
        let init_pc = field_u32(init, "pc") as u16;
        let init_pbr = field_u32(init, "pbr") as u8;
        let init_e = field_u32(init, "e") != 0;
        cpu.set_pc(init_pc);
        cpu.set_s(field_u32(init, "s") as u16);
        cpu.set_p(field_u32(init, "p") as u8);
        cpu.set_a(field_u32(init, "a") as u16);
        cpu.set_x(field_u32(init, "x") as u16);
        cpu.set_y(field_u32(init, "y") as u16);
        cpu.set_dbr(field_u32(init, "dbr") as u8);
        cpu.set_d(field_u32(init, "d") as u16);
        cpu.set_pbr(init_pbr);
        // Set `E` last so entering emulation mode enforces WDC 65C816 hardware invariants
        // (`SH = 0x01`, `XH = YH = 0`, `P |= M | X`). Upstream `SingleStepTests/65816` `.e.json`
        // vectors record an unmasked pre-emulation `initial.s` high byte even though the physical
        // W65C816S executes with `SH = 0x01`.
        cpu.set_emulation(init_e);

        let init_ram = init
            .get("ram")
            .and_then(serde_json::Value::as_array)
            .expect("missing `initial.ram`");
        for entry in init_ram {
            let pair = entry.as_array().expect("ram entry must be [addr, val]");
            let addr = pair[0].as_u64().expect("ram addr") as u32 & 0x00FF_FFFF;
            let val = pair[1].as_u64().expect("ram val") as u8;
            bus.seed(addr, val);
        }

        let opcode = bus.peek((u32::from(init_pbr) << 16) | u32::from(init_pc));
        let mut total_cycles = usize::from(cpu.step(bus));

        // MVN ($54) / MVP ($44) move 1 byte per `step()` (7 cycles) so interrupts can be serviced
        // mid-block. If a SingleStepTests vector records the full multi-byte loop, finish stepping.
        if matches!(opcode, 0x44 | 0x54) && expected_cycles.len() > total_cycles {
            while cpu.pc() == init_pc && total_cycles < expected_cycles.len() {
                total_cycles += usize::from(cpu.step(bus));
            }
        }

        assert_eq!(
            total_cycles,
            expected_cycles.len(),
            "cycle count mismatch on {name}"
        );
        assert_eq!(
            bus.cycles.len(),
            expected_cycles.len(),
            "bus cycle log length mismatch on {name}"
        );
        for (i, (&actual, exp)) in bus.cycles.iter().zip(expected_cycles.iter()).enumerate() {
            let arr = exp.as_array().expect("cycle entry must be array");
            let pins = arr[2].as_str().expect("cycle pin string");
            assert!(pins.len() >= 4, "short pin string `{pins}` on {name}");
            let exp_kind = match &pins[0..4] {
                "---r" => FlatCycleKind::Idle,
                "dp-r" => FlatCycleKind::Opcode,
                "d-vr" => FlatCycleKind::Vector,
                "d--w" => FlatCycleKind::Write,
                "-p-r" | "d--r" => FlatCycleKind::Read,
                other => panic!("unexpected bus pin pattern `{other}` on {name} cycle {i}"),
            };
            assert_eq!(
                actual.0, exp_kind,
                "bus cycle kind mismatch on {name} cycle {i} (pins={pins})"
            );
            if exp_kind != FlatCycleKind::Idle {
                let exp_addr = arr[0].as_u64().expect("non-idle cycle addr") as u32 & 0x00FF_FFFF;
                assert_eq!(
                    actual.1, exp_addr,
                    "bus cycle addr mismatch on {name} cycle {i}: actual={:#08X} expected={exp_addr:#08X}",
                    actual.1
                );
                if let Some(exp_val) = arr[1].as_u64() {
                    assert_eq!(
                        actual.2, exp_val as u8,
                        "bus cycle data mismatch on {name} cycle {i}: actual={:#04X} expected={:#04X}",
                        actual.2, exp_val as u8
                    );
                }
            }
        }
        verified_cycles += total_cycles;
        assert_eq!(
            cpu.pc(),
            field_u32(fin, "pc") as u16,
            "PC mismatch on {name}"
        );
        assert_eq!(cpu.s(), field_u32(fin, "s") as u16, "S mismatch on {name}");
        assert_eq!(
            cpu.p(),
            field_u32(fin, "p") as u8,
            "P mismatch on {name}: actual={:#04X} expected={:#04X}",
            cpu.p(),
            field_u32(fin, "p") as u8
        );
        assert_eq!(cpu.a(), field_u32(fin, "a") as u16, "A mismatch on {name}");
        assert_eq!(cpu.x(), field_u32(fin, "x") as u16, "X mismatch on {name}");
        assert_eq!(cpu.y(), field_u32(fin, "y") as u16, "Y mismatch on {name}");
        assert_eq!(
            cpu.dbr(),
            field_u32(fin, "dbr") as u8,
            "DBR mismatch on {name}"
        );
        assert_eq!(cpu.d(), field_u32(fin, "d") as u16, "D mismatch on {name}");
        assert_eq!(
            cpu.pbr(),
            field_u32(fin, "pbr") as u8,
            "PBR mismatch on {name}"
        );
        assert_eq!(
            u32::from(cpu.emulation()),
            field_u32(fin, "e"),
            "E mismatch on {name}"
        );

        let fin_ram = fin
            .get("ram")
            .and_then(serde_json::Value::as_array)
            .expect("missing `final.ram`");
        for entry in fin_ram {
            let pair = entry.as_array().expect("ram entry must be [addr, val]");
            let addr = pair[0].as_u64().expect("ram addr") as u32 & 0x00FF_FFFF;
            let expected_val = pair[1].as_u64().expect("ram val") as u8;
            assert_eq!(
                bus.ram[addr as usize], expected_val,
                "RAM[{addr:#08X}] mismatch on {name}"
            );
        }

        bus.reset_dirty();
        ran += 1;
    }

    (ran, verified_cycles)
}

#[test]
fn set_emulation_enforces_hardware_invariants_without_disturbing_native_setup() {
    let mut cpu = Cpu65816::new();
    // Native setup may set registers in any order before clearing E.
    cpu.set_x(0x1234);
    cpu.set_y(0x5678);
    cpu.set_s(0x36DB);
    cpu.set_p(0x00);
    cpu.set_emulation(false);
    assert!(!cpu.emulation());
    assert_eq!(cpu.x(), 0x1234);
    assert_eq!(cpu.y(), 0x5678);
    assert_eq!(cpu.s(), 0x36DB);
    assert_eq!(cpu.p(), 0x00);

    // Entering emulation mode clamps SH=$01, XH=YH=$00, and forces M=1/X=1.
    cpu.set_emulation(true);
    assert!(cpu.emulation());
    assert_eq!(cpu.x(), 0x0034);
    assert_eq!(cpu.y(), 0x0078);
    assert_eq!(cpu.s(), 0x01DB);
    assert_eq!(cpu.p(), flags::M | flags::X);
}

#[test]
fn single_step_65816_json_parser_self_test() {
    // Embedded clean-room synthetic vectors matching SingleStepTests/65816 JSON schema
    // across both emulation (`e: 1`) and native (`e: 0`) modes, including `null` values
    // in `cycles` entries, an unmasked emulation `initial.s` (`0x36DB` -> `0x01DB`),
    // and a 2-byte `MVN` block move.
    let sample_json = r#"[
      {
        "name": "03 emulation stack-relative with unmasked initial s synthetic",
        "initial": {
          "pc": 12288, "s": 14043, "p": 50, "a": 4613, "x": 16, "y": 32,
          "dbr": 2, "d": 512, "pbr": 1, "e": 1,
          "ram": [[77824, 3], [77825, 255], [730, 160]]
        },
        "final": {
          "pc": 12290, "s": 475, "p": 176, "a": 4773, "x": 16, "y": 32,
          "dbr": 2, "d": 512, "pbr": 1, "e": 1,
          "ram": [[77824, 3], [77825, 255], [730, 160]]
        },
        "cycles": [
          [77824, 3, "dp-remx-"],
          [77825, 255, "-p-remx-"],
          [77825, null, "---remx-"],
          [730, 160, "d--remx-"]
        ]
      },
      {
        "name": "b5 emulation dp,x wrap synthetic",
        "initial": {
          "pc": 4096, "s": 511, "p": 48, "a": 4608, "x": 5, "y": 0,
          "dbr": 0, "d": 512, "pbr": 0, "e": 1,
          "ram": [[4096, 181], [4097, 254], [515, 66]]
        },
        "final": {
          "pc": 4098, "s": 511, "p": 48, "a": 4674, "x": 5, "y": 0,
          "dbr": 0, "d": 512, "pbr": 0, "e": 1,
          "ram": [[4096, 181], [4097, 254], [515, 66]]
        },
        "cycles": [
          [4096, 181, "dp-remx-"],
          [4097, 254, "-p-remx-"],
          [4097, null, "---remx-"],
          [515, 66, "d--remx-"]
        ]
      },
      {
        "name": "69 native 16-bit bcd adc synthetic",
        "initial": {
          "pc": 8192, "s": 8191, "p": 8, "a": 31129, "x": 0, "y": 0,
          "dbr": 1, "d": 0, "pbr": 2, "e": 0,
          "ram": [[139264, 105], [139265, 1], [139266, 0]]
        },
        "final": {
          "pc": 8195, "s": 8191, "p": 200, "a": 32768, "x": 0, "y": 0,
          "dbr": 1, "d": 0, "pbr": 2, "e": 0,
          "ram": [[139264, 105], [139265, 1], [139266, 0]]
        },
        "cycles": [
          [139264, 105, "dp-r----"],
          [139265, 1, "-p-r----"],
          [139266, 0, "-p-r----"]
        ]
      },
      {
        "name": "54 native 2-byte mvn synthetic",
        "initial": {
          "pc": 12288, "s": 8191, "p": 0, "a": 1, "x": 4096, "y": 8192,
          "dbr": 0, "d": 0, "pbr": 0, "e": 0,
          "ram": [[12288, 84], [12289, 2], [12290, 1], [69632, 17], [69633, 34]]
        },
        "final": {
          "pc": 12291, "s": 8191, "p": 0, "a": 65535, "x": 4098, "y": 8194,
          "dbr": 2, "d": 0, "pbr": 0, "e": 0,
          "ram": [[12288, 84], [12289, 2], [12290, 1], [69632, 17], [69633, 34], [139264, 17], [139265, 34]]
        },
        "cycles": [
          [12288, 84, "dp-r----"], [12289, 2, "-p-r----"], [12290, 1, "-p-r----"],
          [69632, 17, "d--r----"], [139264, 17, "d--w----"], [139264, null, "---r----"], [139264, null, "---r----"],
          [12288, 84, "dp-r----"], [12289, 2, "-p-r----"], [12290, 1, "-p-r----"],
          [69633, 34, "d--r----"], [139265, 34, "d--w----"], [139265, null, "---r----"], [139265, null, "---r----"]
        ]
      }
    ]"#;

    let mut bus = Flat24Bus::new();
    let (count, cycles) = run_single_step_65816_json(sample_json, &mut bus, 100);
    assert_eq!(count, 4);
    assert_eq!(cycles, 25);
}

#[test]
fn single_step_tests_65816_if_present() {
    let Some(dir) = find_single_step_65816_dir() else {
        // Optional external vectors under git-ignored `local/test-suites/` not yet fetched.
        return;
    };

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read SingleStepTests/65816 directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                return false;
            };
            name.ends_with(".e.json") || name.ends_with(".n.json") || name.ends_with(".json")
        })
        .collect();
    entries.sort();

    if entries.is_empty() {
        return;
    }

    let mut bus = Flat24Bus::new();
    let file_count = entries.len();
    let mut total_cases = 0usize;
    let mut total_cycles = 0usize;
    for path in entries {
        let text = std::fs::read_to_string(&path).expect("read SingleStepTests/65816 JSON file");
        let (cases, cycles) = run_single_step_65816_json(&text, &mut bus, usize::MAX);
        total_cases += cases;
        total_cycles += cycles;
    }
    println!(
        "SingleStepTests/65816: passed {total_cases} vectors ({total_cycles} verified bus cycles) across {file_count} files"
    );
    assert!(
        total_cases > 0,
        "SingleStepTests/65816 directory contained no test vectors"
    );
}
