// SPDX-License-Identifier: MIT
//! Comprehensive unit tests for Phase 21 `wasmulator-cpu-6502` silicon variants:
//! - Atari 2600 MOS 6507 (13-bit address masking, disabled IRQ/NMI pins, BRK, RDY WSYNC stall)
//! - Atari 7800 6502C "SALLY" (HALT bus-stealing DMA hook completing in-flight writes before yield)
//! - Atari Lynx Mikey WDC 65SC02 CMOS (all 65C02/65SC02 opcodes, Rockwell/WDC bit ops, WAI/STP,
//!   CMOS decimal flags +1 cycle & D clear on interrupts/reset, JMP ($xxFF) fix, CMOS RMW dummy
//!   reads, abs,X shift timing, all 44 CMOS NOP lengths/cycles, and read+write RDY/HALT stalls).

use wasmulator_cpu_6502::{
    disassemble_at_variant, flags, opcode_table_for, vectors, AddressingMode, Bus6502, Cpu6502,
    Cpu6502Config, Cpu6502Variant, OPCODE_TABLE_65SC02, OPCODE_TABLE_GTE_65SC02,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum BusEvent {
    Read(u16, u8),
    Write(u16, u8),
}

struct VariantTestBus {
    ram: [u8; 65536],
    events: Vec<BusEvent>,
    record: bool,
    cycle_ticks: u64,
    halt_ticks: u64,
    rdy_window: Option<(u64, u64)>,
    halt_window: Option<(u64, u64)>,
    /// Remaining MARIA/Suzy DMA halt cycles decremented only inside `on_halt_cycle`.
    halt_budget: u32,
    hijack_nmi: bool,
}

impl VariantTestBus {
    fn new() -> Self {
        Self {
            ram: [0u8; 65536],
            events: Vec::new(),
            record: false,
            cycle_ticks: 0,
            halt_ticks: 0,
            rdy_window: None,
            halt_window: None,
            halt_budget: 0,
            hijack_nmi: false,
        }
    }

    fn load(&mut self, addr: u16, code: &[u8]) {
        for (i, &b) in code.iter().enumerate() {
            self.ram[addr.wrapping_add(i as u16) as usize] = b;
        }
    }

    fn set_vector(&mut self, vec_addr: u16, target: u16) {
        let [lo, hi] = target.to_le_bytes();
        self.ram[vec_addr as usize] = lo;
        self.ram[vec_addr.wrapping_add(1) as usize] = hi;
    }
}

impl Bus6502 for VariantTestBus {
    fn read(&mut self, addr: u16) -> u8 {
        let v = self.ram[addr as usize];
        if self.record {
            self.events.push(BusEvent::Read(addr, v));
        }
        v
    }

    fn write(&mut self, addr: u16, val: u8) {
        self.ram[addr as usize] = val;
        if self.record {
            self.events.push(BusEvent::Write(addr, val));
        }
    }

    fn peek(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn take_nmi_hijack(&mut self) -> bool {
        let h = self.hijack_nmi;
        self.hijack_nmi = false;
        h
    }

    fn on_cycle(&mut self) {
        self.cycle_ticks += 1;
    }

    fn rdy_low(&self) -> bool {
        self.rdy_window
            .is_some_and(|(s, e)| self.cycle_ticks >= s && self.cycle_ticks <= e)
    }

    fn halt_low(&self) -> bool {
        if self.halt_budget > 0 {
            return true;
        }
        self.halt_window
            .is_some_and(|(s, e)| self.cycle_ticks >= s && self.cycle_ticks <= e)
    }

    fn on_halt_cycle(&mut self) {
        self.halt_ticks += 1;
        if self.halt_budget > 0 {
            self.halt_budget -= 1;
        }
    }
}

// =========================================================================
// 1. Atari 2600 MOS 6507 tests
// =========================================================================

#[test]
fn mos_6507_13bit_address_masking_disabled_irq_nmi_and_brk() {
    let mut bus = VariantTestBus::new();
    // Place Atari 2600 reset vector at 13-bit masked $1FFC..=$1FFD pointing to $F000
    // (and leave $FFFC..=$FFFD zeroed to prove masking is enforced!).
    bus.set_vector(0x1FFC, 0xF000);
    // BRK vector at $1FFE..=$1FFF pointing to $F100.
    bus.set_vector(0x1FFE, 0xF100);
    // NMI vector at $1FFA..=$1FFB pointing to $F200 (must never be entered on 6507).
    bus.set_vector(0x1FFA, 0xF200);

    // Code stored at physical $1000 (seen by 6507 at $F000):
    //   CLI               ($58)
    //   LDA $F080         ($AD $80 $F0) -> reads $1080
    //   STA $E084         ($8D $84 $E0) -> writes $0084 (RIOT RAM)
    //   BRK               ($00 $00)     -> vectors via $1FFE -> $F100 (no NMI hijack!)
    bus.load(
        0x1000,
        &[0x58, 0xAD, 0x80, 0xF0, 0x8D, 0x84, 0xE0, 0x00, 0x00],
    );
    bus.ram[0x1080] = 0x5A;
    // BRK handler at $1100 ($F100): LDA #$99; RTI
    bus.load(0x1100, &[0xA9, 0x99, 0x40]);

    let mut cpu = Cpu6502::new_6507();
    assert_eq!(cpu.variant(), Cpu6502Variant::Mos6507);
    assert_eq!(cpu.address_mask(), 0x1FFF);
    assert!(!cpu.interrupts_enabled());
    assert!(cpu.decimal_mode);

    bus.record = true;
    cpu.power_on(&mut bus);
    assert_eq!(cpu.pc, 0xF000);
    assert_eq!(cpu.cycles, 7);
    // Every bus access during reset must be masked to <= 0x1FFF.
    assert!(bus.events.iter().all(|e| match *e {
        BusEvent::Read(a, _) | BusEvent::Write(a, _) => a <= 0x1FFF,
    }));

    // Assert both NMI and IRQ lines; 6507 must ignore external interrupt pins completely.
    cpu.set_nmi_line(true);
    cpu.trigger_nmi();
    cpu.set_irq_line(true);
    assert!(!cpu.nmi_pending());
    assert!(!cpu.nmi_line());
    assert!(!cpu.irq_line());

    // CLI
    assert_eq!(cpu.step(&mut bus), 2);
    assert!(!cpu.get_flag(flags::I));

    // LDA $F080 -> masked to $1080 (no IRQ/NMI taken!)
    let snap = cpu.trace_snapshot(&bus);
    assert_eq!(snap.pc, 0xF001);
    assert_eq!(snap.opcode, 0xAD);
    assert_eq!(snap.bytes, [0xAD, 0x80, 0xF0]);
    let dis = disassemble_at_variant(&bus, 0xF001, Cpu6502Variant::Mos6507);
    assert_eq!(dis.format_text(), "LDA $F080");

    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.a, 0x5A);

    // STA $E084 -> masked to $0084
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(bus.ram[0x0084], 0x5A);
    assert_eq!(bus.ram[0xE084], 0x00);

    // Software BRK still works on 6507 and ignores bus NMI hijack!
    bus.hijack_nmi = true;
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0xF100);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a, 0x99);

    // Every single bus access across the entire run stayed within 13-bit space ($0000..=$1FFF).
    assert!(bus.events.iter().all(|e| match *e {
        BusEvent::Read(a, _) | BusEvent::Write(a, _) => a <= 0x1FFF,
    }));

    // 20-byte snapshot round-trips Mos6507 variant, 13-bit mask, and interrupts_enabled=false.
    let bytes = cpu.to_bytes();
    let restored = Cpu6502::from_bytes(&bytes);
    assert_eq!(restored, cpu);
    assert_eq!(restored.variant(), Cpu6502Variant::Mos6507);
    assert_eq!(restored.address_mask(), 0x1FFF);
    assert!(!restored.interrupts_enabled());
}

#[test]
fn mos_6507_rdy_wsync_stalls_reads_not_writes() {
    struct Atari2600WsyncBus {
        ram: [u8; 8192],
        cycle: u64,
        wsync_release_cycle: u64,
    }

    impl Bus6502 for Atari2600WsyncBus {
        fn read(&mut self, addr: u16) -> u8 {
            assert!(addr <= 0x1FFF);
            self.ram[addr as usize]
        }

        fn write(&mut self, addr: u16, val: u8) {
            assert!(addr <= 0x1FFF);
            self.ram[addr as usize] = val;
            if addr == 0x0002 {
                // TIA WSYNC pulls RDY low until end of scanline (20 cycles later).
                self.wsync_release_cycle = self.cycle + 20;
            }
        }

        fn peek(&self, addr: u16) -> u8 {
            self.ram[(addr & 0x1FFF) as usize]
        }

        fn on_cycle(&mut self) {
            self.cycle += 1;
        }

        fn rdy_low(&self) -> bool {
            self.cycle <= self.wsync_release_cycle
        }
    }

    let mut bus = Atari2600WsyncBus {
        ram: [0u8; 8192],
        cycle: 0,
        wsync_release_cycle: 0,
    };
    bus.ram[0x1FFC] = 0x00;
    bus.ram[0x1FFD] = 0xF0;
    // STA $02 (WSYNC, 3 cycles); LDA #$42 (2 cycles + 20 WSYNC stall cycles)
    bus.ram[0x1000] = 0x85;
    bus.ram[0x1001] = 0x02;
    bus.ram[0x1002] = 0xA9;
    bus.ram[0x1003] = 0x42;

    let mut cpu = Cpu6502::new_6507();
    cpu.power_on(&mut bus);
    assert_eq!(cpu.cycles, 7);

    // STA $02 finishes its write cycle cleanly without stalling.
    assert_eq!(cpu.step_exact(&mut bus), 3);
    assert_eq!(cpu.cycles, 10);
    assert_eq!(bus.wsync_release_cycle, 30);

    // Next instruction's opcode fetch stalls for 20 cycles while RDY is low, then executes LDA #$42.
    assert_eq!(cpu.step_exact(&mut bus), 22);
    assert_eq!(cpu.cycles, 32);
    assert_eq!(cpu.a, 0x42);
}

// =========================================================================
// 2. Atari 7800 6502C "SALLY" HALT / DMA tests
// =========================================================================

#[test]
fn sally_6502c_halt_finishes_writes_then_yields_dma_cycles() {
    let mut bus = VariantTestBus::new();
    bus.set_vector(vectors::RESET, 0x4000);
    bus.ram[0x0040] = 0x20;
    // INC $40 (R op [8], R zp [9], R val [10], W old [11], W new [12])
    // LDA $40 (R op -> stalls on HALT until MARIA finishes 15 DMA cycles, then R zp, R val)
    bus.load(0x4000, &[0xE6, 0x40, 0xA5, 0x40, 0xEA]);

    let mut cpu = Cpu6502::new_sally();
    assert_eq!(cpu.variant(), Cpu6502Variant::Sally6502C);
    assert_eq!(cpu.address_mask(), 0xFFFF);
    assert!(cpu.interrupts_enabled());
    assert!(cpu.decimal_mode);

    cpu.power_on(&mut bus);
    assert_eq!(cpu.cycles, 7);
    assert_eq!(bus.cycle_ticks, 7);

    // MARIA requests HALT for 15 DMA cycles right before INC $40 starts; wait — let's trigger
    // HALT window starting on cycle 11 (INC $40's first write cycle) using halt_window, and also
    // verify halt_budget decrementing strictly inside `on_halt_cycle`.
    bus.halt_window = Some((11, 27)); // cycles 11..=27: 11 & 12 are writes, 13..=27 = 15 read stalls
    bus.record = true;

    let inc_cyc = cpu.step_exact(&mut bus);
    assert_eq!(inc_cyc, 5);
    assert_eq!(bus.cycle_ticks, 12);
    assert_eq!(
        bus.halt_ticks, 0,
        "SALLY must not yield during write cycles"
    );
    assert_eq!(bus.ram[0x0040], 0x21);

    let lda_cyc = cpu.step_exact(&mut bus);
    assert_eq!(lda_cyc, 18); // 15 yielded HALT cycles (13..=27) + 3 LDA cycles (28, 29, 30)
    assert_eq!(bus.halt_ticks, 15);
    assert_eq!(bus.cycle_ticks, 30);
    assert_eq!(cpu.cycles, 30);
    assert_eq!(cpu.a, 0x21);

    // Now test budget-driven DMA: MARIA loads `halt_budget = 10`, decremented only inside
    // `on_halt_cycle()`, and SALLY yields exactly 10 cycles before fetching NOP ($EA).
    bus.halt_window = None;
    bus.halt_ticks = 0;
    bus.halt_budget = 10;
    let nop_cyc = cpu.step_exact(&mut bus);
    assert_eq!(nop_cyc, 12); // 10 DMA halt cycles + 2 NOP cycles
    assert_eq!(bus.halt_ticks, 10);
    assert_eq!(bus.halt_budget, 0);
    assert_eq!(cpu.cycles, 42);

    // Test direct `stall_cycles` helper for instruction-boundary DMA accounting.
    cpu.stall_cycles(&mut bus, 25);
    assert_eq!(cpu.cycles, 67);
    assert_eq!(bus.cycle_ticks, 67);

    // 20-byte snapshot round-trip preserves Sally6502C.
    let snap = cpu.to_bytes();
    let restored = Cpu6502::from_bytes(&snap);
    assert_eq!(restored, cpu);
    assert_eq!(restored.variant(), Cpu6502Variant::Sally6502C);
}

// =========================================================================
// 3. Atari Lynx Mikey WDC 65SC02 CMOS tests
// =========================================================================

#[test]
fn wdc_65sc02_opcode_table_and_disassembler() {
    let official_count = OPCODE_TABLE_65SC02.iter().filter(|o| o.official).count();
    let nop_count = OPCODE_TABLE_65SC02.iter().filter(|o| !o.official).count();
    assert_eq!(official_count, 212);
    assert_eq!(nop_count, 44);
    assert_eq!(
        opcode_table_for(Cpu6502Variant::Wdc65SC02)[0x80].mnemonic,
        "BRA"
    );
    assert_eq!(
        opcode_table_for(Cpu6502Variant::Wdc65SC02)[0x7C].mode,
        AddressingMode::AbsoluteIndexedIndirect
    );
    assert_eq!(
        opcode_table_for(Cpu6502Variant::Wdc65SC02)[0xB2].mode,
        AddressingMode::ZeroPageIndirect
    );
    assert_eq!(
        opcode_table_for(Cpu6502Variant::Wdc65SC02)[0x0F].mode,
        AddressingMode::ZeroPageRelative
    );

    let mut bus = VariantTestBus::new();
    bus.load(
        0x2000,
        &[
            0xB2, 0x40, // LDA ($40)
            0x7C, 0x34, 0x12, // JMP ($1234,X)
            0x0F, 0x20, 0x05, // BBR0 $20,$200D
            0x80, 0xFE, // BRA $2008
            0xCB, // WAI
            0xDB, // STP
            0x5C, 0x00, 0x00, // *NOP $0000 (8-cycle CMOS NOP)
        ],
    );
    let d0 = disassemble_at_variant(&bus, 0x2000, Cpu6502Variant::Wdc65SC02);
    assert_eq!(d0.len, 2);
    assert_eq!(d0.format_text(), "LDA ($40)");

    let d1 = disassemble_at_variant(&bus, 0x2002, Cpu6502Variant::Wdc65SC02);
    assert_eq!(d1.len, 3);
    assert_eq!(d1.format_text(), "JMP ($1234,X)");

    let d2 = disassemble_at_variant(&bus, 0x2005, Cpu6502Variant::Wdc65SC02);
    assert_eq!(d2.len, 3);
    assert_eq!(d2.format_text(), "BBR0 $20,$200D");

    let d3 = disassemble_at_variant(&bus, 0x2008, Cpu6502Variant::Wdc65SC02);
    assert_eq!(d3.format_text(), "BRA $2008");

    let d4 = disassemble_at_variant(&bus, 0x200A, Cpu6502Variant::Wdc65SC02);
    assert_eq!(d4.format_text(), "WAI");

    let d5 = disassemble_at_variant(&bus, 0x200B, Cpu6502Variant::Wdc65SC02);
    assert_eq!(d5.format_text(), "STP");

    let d6 = disassemble_at_variant(&bus, 0x200C, Cpu6502Variant::Wdc65SC02);
    assert_eq!(d6.len, 3);
    assert!(!d6.official);
    assert_eq!(d6.format_text(), "*NOP $0000");
}

#[test]
fn wdc_65sc02_bra_stack_index_inc_dec_a_and_stz() {
    let mut bus = VariantTestBus::new();
    bus.set_vector(vectors::RESET, 0x1000);
    // Program:
    //   $1000: BRA +2        ($80 $02) -> $1004 (same page: 3 cycles)
    //   $1004: LDX #$AB      ($A2 $AB)
    //   $1006: LDY #$CD      ($A0 $CD)
    //   $1008: PHX           ($DA) (3c)
    //   $1009: PHY           ($5A) (3c)
    //   $100A: PLX           ($FA) (4c) -> X = $CD (N=1, Z=0)
    //   $100B: PLY           ($7A) (4c) -> Y = $AB (N=1, Z=0)
    //   $100C: LDA #$FF      ($A9 $FF)
    //   $100E: INC A         ($1A) (2c) -> A = $00 (Z=1, N=0)
    //   $100F: DEC A         ($3A) (2c) -> A = $FF (Z=0, N=1)
    //   $1010: LDX #$02      ($A2 $02)
    //   $1012: STZ $20       ($64 $20) (3c)
    //   $1014: STZ $20,X     ($74 $20) (4c) -> $22
    //   $1016: STZ $2000     ($9C $00 $20) (4c)
    //   $1019: STZ $2000,X   ($9E $00 $20) (5c) -> $2002
    //   $10FC: BRA +4        ($80 $04) -> $1102 (page cross: 4 cycles)
    bus.load(
        0x1000,
        &[
            0x80, 0x02, 0xEA, 0xEA, 0xA2, 0xAB, 0xA0, 0xCD, 0xDA, 0x5A, 0xFA, 0x7A, 0xA9, 0xFF,
            0x1A, 0x3A, 0xA2, 0x02, 0x64, 0x20, 0x74, 0x20, 0x9C, 0x00, 0x20, 0x9E, 0x00, 0x20,
        ],
    );
    bus.load(0x10FC, &[0x80, 0x04]);
    bus.ram[0x0020] = 0xEE;
    bus.ram[0x0022] = 0xEE;
    bus.ram[0x2000] = 0xEE;
    bus.ram[0x2002] = 0xEE;

    let mut cpu = Cpu6502::new_65sc02();
    cpu.power_on(&mut bus);

    assert_eq!(cpu.step(&mut bus), 3); // BRA same page
    assert_eq!(cpu.pc, 0x1004);

    assert_eq!(cpu.step(&mut bus), 2); // LDX #$AB
    assert_eq!(cpu.step(&mut bus), 2); // LDY #$CD
    assert_eq!(cpu.step(&mut bus), 3); // PHX
    assert_eq!(cpu.step(&mut bus), 3); // PHY
    assert_eq!(cpu.step(&mut bus), 4); // PLX -> $CD
    assert_eq!(cpu.x, 0xCD);
    assert!(cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::Z));
    assert_eq!(cpu.step(&mut bus), 4); // PLY -> $AB
    assert_eq!(cpu.y, 0xAB);

    assert_eq!(cpu.step(&mut bus), 2); // LDA #$FF
    assert_eq!(cpu.step(&mut bus), 2); // INC A -> $00
    assert_eq!(cpu.a, 0x00);
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));
    assert_eq!(cpu.step(&mut bus), 2); // DEC A -> $FF
    assert_eq!(cpu.a, 0xFF);
    assert!(!cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N));

    assert_eq!(cpu.step(&mut bus), 2); // LDX #$02
    let p_before_stz = cpu.p;
    assert_eq!(cpu.step(&mut bus), 3); // STZ $20
    assert_eq!(cpu.step(&mut bus), 4); // STZ $20,X
    assert_eq!(cpu.step(&mut bus), 4); // STZ $2000
    assert_eq!(cpu.step(&mut bus), 5); // STZ $2000,X
    assert_eq!(cpu.p, p_before_stz, "STZ must not modify flags");
    assert_eq!(bus.ram[0x0020], 0);
    assert_eq!(bus.ram[0x0022], 0);
    assert_eq!(bus.ram[0x2000], 0);
    assert_eq!(bus.ram[0x2002], 0);

    // BRA page cross -> 4 cycles.
    cpu.pc = 0x10FC;
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.pc, 0x1102);
}

#[test]
fn wdc_65sc02_zp_indirect_all_8_opcodes_and_zp_wrap() {
    let mut bus = VariantTestBus::new();
    bus.set_vector(vectors::RESET, 0x1000);
    // Pointer at $FF..=$00 (tests zero-page wraparound!) -> points to $2345.
    bus.ram[0x00FF] = 0x45;
    bus.ram[0x0000] = 0x23;
    bus.ram[0x2345] = 0x12;

    bus.load(
        0x1000,
        &[
            0xB2, 0xFF, // LDA ($FF) -> A = $12 (5c)
            0x12, 0xFF, // ORA ($FF) -> A = $12 | $30 = $32 (5c)
            0x32, 0xFF, // AND ($FF) -> A = $32 & $0F = $02 (5c)
            0x52, 0xFF, // EOR ($FF) -> A = $02 ^ $FF = $FD (5c)
            0x92, 0xFF, // STA ($FF) -> [$2345] = $FD (5c)
            0xD2, 0xFF, // CMP ($FF) -> $FD == $FD -> Z=1, C=1 (5c)
            0x18, // CLC
            0x72, 0xFF, // ADC ($FF) -> $FD + $05 = $02, C=1 (5c)
            0xF2, 0xFF, // SBC ($FF) -> $02 - $01 = $01, C=1 (5c)
        ],
    );

    let mut cpu = Cpu6502::new_65sc02();
    cpu.power_on(&mut bus);

    assert_eq!(cpu.step(&mut bus), 5); // LDA ($FF)
    assert_eq!(cpu.a, 0x12);

    bus.ram[0x2345] = 0x30;
    assert_eq!(cpu.step(&mut bus), 5); // ORA ($FF)
    assert_eq!(cpu.a, 0x32);

    bus.ram[0x2345] = 0x0F;
    assert_eq!(cpu.step(&mut bus), 5); // AND ($FF)
    assert_eq!(cpu.a, 0x02);

    bus.ram[0x2345] = 0xFF;
    assert_eq!(cpu.step(&mut bus), 5); // EOR ($FF)
    assert_eq!(cpu.a, 0xFD);

    assert_eq!(cpu.step(&mut bus), 5); // STA ($FF)
    assert_eq!(bus.ram[0x2345], 0xFD);

    assert_eq!(cpu.step(&mut bus), 5); // CMP ($FF)
    assert!(cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::C));

    assert_eq!(cpu.step(&mut bus), 2); // CLC
    bus.ram[0x2345] = 0x05;
    assert_eq!(cpu.step(&mut bus), 5); // ADC ($FF) binary
    assert_eq!(cpu.a, 0x02);
    assert!(cpu.get_flag(flags::C));

    bus.ram[0x2345] = 0x01;
    assert_eq!(cpu.step(&mut bus), 5); // SBC ($FF) binary
    assert_eq!(cpu.a, 0x01);
    assert!(cpu.get_flag(flags::C));
}

#[test]
fn wdc_65sc02_tsb_trb_bit_variants_and_cmos_rmw_dummy_read() {
    let mut bus = VariantTestBus::new();
    bus.set_vector(vectors::RESET, 0x1000);
    bus.ram[0x0030] = 0x0F;
    bus.ram[0x2100] = 0xF0;

    bus.load(
        0x1000,
        &[
            0xA9, 0xA0, // LDA #$A0 (N=1, V=0)
            0x04, 0x30, // TSB $30 (5c): A&$0F == 0 -> Z=1, N/V untouched; [$30] = $AF
            0x14, 0x30, // TRB $30 (5c): A&$AF != 0 -> Z=0, N/V untouched; [$30] = $0F
            0x0C, 0x00, 0x21, // TSB $2100 (6c): A&$F0 != 0 -> Z=0; [$2100] = $F0
            0x1C, 0x00, 0x21, // TRB $2100 (6c): A&$F0 != 0 -> Z=0; [$2100] = $50
            0x89, 0x00, // BIT #$00 (2c): Z=1, N and V MUST stay unchanged!
            0x89, 0xC0, // BIT #$C0 (2c): A=$A0 & $C0 = $80 -> Z=0, V MUST stay unchanged!
            0xA2, 0x05, // LDX #$05
            0x34, 0x2B, // BIT $2B,X (4c) -> reads $30 ($0F -> N=0, V=0, Z=1)
            0x3C, 0xFC,
            0x20, // BIT $20FC,X (5c page cross!) -> reads $2101 ($C0 -> N=1, V=1, Z=0)
        ],
    );
    bus.ram[0x2101] = 0xC0;

    let mut cpu = Cpu6502::new_65sc02();
    cpu.power_on(&mut bus);

    assert_eq!(cpu.step(&mut bus), 2); // LDA #$A0
    cpu.set_flag(flags::V, true); // set V=1 to prove TSB/TRB/BIT #imm preserve V!
    assert!(cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::V));

    // Verify CMOS RMW performs read -> dummy read -> write (NO dummy write!).
    bus.events.clear();
    bus.record = true;
    assert_eq!(cpu.step(&mut bus), 5); // TSB $30
    assert_eq!(bus.ram[0x0030], 0xAF);
    assert!(cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N), "TSB must not clobber N");
    assert!(cpu.get_flag(flags::V), "TSB must not clobber V");
    let write_count = bus
        .events
        .iter()
        .filter(|e| matches!(e, BusEvent::Write(0x0030, _)))
        .count();
    assert_eq!(write_count, 1, "CMOS TSB must dummy-read, not dummy-write");
    bus.record = false;

    assert_eq!(cpu.step(&mut bus), 5); // TRB $30
    assert_eq!(bus.ram[0x0030], 0x0F);
    assert!(!cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N), "TRB must not clobber N");
    assert!(cpu.get_flag(flags::V), "TRB must not clobber V");

    assert_eq!(cpu.step(&mut bus), 6); // TSB $2100
    assert_eq!(bus.ram[0x2100], 0xF0);
    assert!(!cpu.get_flag(flags::Z));

    assert_eq!(cpu.step(&mut bus), 6); // TRB $2100
    assert_eq!(bus.ram[0x2100], 0x50);
    assert!(!cpu.get_flag(flags::Z));

    // BIT #$00: Z=1, N=1 and V=1 preserved (NOT cleared to 0 from imm!).
    assert_eq!(cpu.step(&mut bus), 2);
    assert!(cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N), "BIT #imm must preserve N");
    assert!(cpu.get_flag(flags::V), "BIT #imm must preserve V");

    // BIT #$C0 with V=0: Z=0, V stays 0 (NOT set to 1 from imm bit 6!).
    cpu.set_flag(flags::V, false);
    assert_eq!(cpu.step(&mut bus), 2);
    assert!(!cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::V), "BIT #imm must not modify V");

    assert_eq!(cpu.step(&mut bus), 2); // LDX #$05
    assert_eq!(cpu.step(&mut bus), 4); // BIT $2B,X -> [$30]=$0F
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::V));

    assert_eq!(cpu.step(&mut bus), 5); // BIT $20FC,X (page cross: +1c) -> [$2101]=$C0
    assert!(!cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::V));
}

#[test]
fn wdc_65sc02_jmp_indirect_page_boundary_fix_and_jmp_abs_x() {
    let mut bus = VariantTestBus::new();
    bus.set_vector(vectors::RESET, 0x1000);
    // Indirect pointer at page boundary $12FF..=$1300:
    // NMOS would wrongly read hi from $1200 ($99); CMOS reads hi from $1300 ($34) -> $3456!
    bus.ram[0x1200] = 0x99;
    bus.ram[0x12FF] = 0x56;
    bus.ram[0x1300] = 0x34;

    // Jump table at $20FD + X($02) = $20FF..=$2100 -> $4567!
    bus.ram[0x2000] = 0xEE;
    bus.ram[0x20FF] = 0x67;
    bus.ram[0x2100] = 0x45;

    bus.load(0x1000, &[0x6C, 0xFF, 0x12]); // JMP ($12FF) -> 6 cycles on CMOS
    bus.load(0x3456, &[0xA2, 0x02, 0x7C, 0xFD, 0x20]); // LDX #$02; JMP ($20FD,X) -> 6 cycles

    let mut cpu = Cpu6502::new_65sc02();
    cpu.power_on(&mut bus);

    assert_eq!(cpu.step(&mut bus), 6); // JMP ($12FF) takes 6 cycles on CMOS
    assert_eq!(cpu.pc, 0x3456);

    assert_eq!(cpu.step(&mut bus), 2); // LDX #$02
    assert_eq!(cpu.step(&mut bus), 6); // JMP ($20FD,X)
    assert_eq!(cpu.pc, 0x4567);
}

#[test]
fn wdc_65sc02_rmb_smb_bbr_bbs_all_32_opcodes() {
    let mut bus = VariantTestBus::new();
    let mut cpu = Cpu6502::new_65sc02();

    // Test all SMB0..SMB7 ($87..$F7) and RMB0..RMB7 ($07..$77) preserving flags.
    bus.ram[0x0050] = 0x00;
    for bit in 0u8..8 {
        let smb_op = 0x87 | (bit << 4);
        let rmb_op = 0x07 | (bit << 4);
        bus.load(0x1000, &[smb_op, 0x50, rmb_op, 0x50]);
        cpu.pc = 0x1000;
        cpu.p = flags::N | flags::V | flags::C | flags::U;
        let p_saved = cpu.p;

        assert_eq!(cpu.step(&mut bus), 5);
        assert_eq!(bus.ram[0x0050], 1u8 << bit);
        assert_eq!(cpu.p, p_saved, "SMB{bit} must preserve flags");

        assert_eq!(cpu.step(&mut bus), 5);
        assert_eq!(bus.ram[0x0050], 0x00);
        assert_eq!(cpu.p, p_saved, "RMB{bit} must preserve flags");
    }

    // Test all BBR0..BBR7 ($0F..$7F) and BBS0..BBS7 ($8F..$FF) for not-taken (5c),
    // taken same page (6c), and taken page-cross (7c).
    for bit in 0u8..8 {
        let bbr_op = 0x0F | (bit << 4);
        let bbs_op = 0x8F | (bit << 4);
        let mask = 1u8 << bit;

        // 1. BBR taken (bit clear) same page -> 6 cycles; BBS not taken -> 5 cycles.
        bus.ram[0x0060] = !mask;
        bus.load(0x2000, &[bbr_op, 0x60, 0x04]); // -> $2007
        bus.load(0x2007, &[bbs_op, 0x60, 0x04]); // not taken -> $200A
        cpu.pc = 0x2000;
        assert_eq!(cpu.step(&mut bus), 6);
        assert_eq!(cpu.pc, 0x2007);
        assert_eq!(cpu.step(&mut bus), 5);
        assert_eq!(cpu.pc, 0x200A);

        // 2. BBS taken (bit set) across page boundary -> 7 cycles; BBR not taken -> 5 cycles.
        // Placed at $20FA so PC after 3-byte fetch = $20FD, +0x05 = $2102 (crosses $20 -> $21).
        bus.ram[0x0060] = mask;
        bus.load(0x20FA, &[bbs_op, 0x60, 0x05]);
        bus.load(0x2102, &[bbr_op, 0x60, 0x05]);
        cpu.pc = 0x20FA;
        assert_eq!(cpu.step(&mut bus), 7);
        assert_eq!(cpu.pc, 0x2102);
        assert_eq!(cpu.step(&mut bus), 5);
        assert_eq!(cpu.pc, 0x2105);
    }
}

#[test]
fn wdc_65sc02_decimal_mode_flags_timing_and_interrupt_d_clear() {
    let mut bus = VariantTestBus::new();
    bus.set_vector(vectors::RESET, 0x1000);
    bus.set_vector(vectors::IRQ, 0x3000);
    bus.set_vector(vectors::NMI, 0x3100);

    // Test CMOS BCD ADC/SBC (+1 cycle penalty and exact valid N/Z/V/C flags):
    //   SED
    //   CLC; LDA #$50; ADC #$50  -> A=$00, C=1, Z=1, N=0, V=1 (3 cycles on CMOS!)
    //   CLC; LDA #$99; ADC #$01  -> A=$00, C=1, Z=1, N=0, V=0 (3 cycles)
    //   CLC; LDA #$79; ADC #$01  -> A=$80, C=0, Z=0, N=1, V=1 (3 cycles)
    //   SEC; LDA #$10; SBC #$01  -> A=$09, C=1, Z=0, N=0, V=0 (3 cycles)
    //   SEC; LDA #$00; SBC #$01  -> A=$99, C=0, Z=0, N=1, V=0 (3 cycles)
    //   SEC; LDA #$00; SBC #$9A  -> A=$00, C=0, Z=1, N=0, V=0 (Bruce Clark CMOS invalid BCD!)
    //   BRK $00                  -> pushes D=1, clears D=0, enters $3000
    bus.load(
        0x1000,
        &[
            0xF8, // SED
            0x18, 0xA9, 0x50, 0x69, 0x50, // ADC #$50
            0x18, 0xA9, 0x99, 0x69, 0x01, // ADC #$01
            0x18, 0xA9, 0x79, 0x69, 0x01, // ADC #$01
            0x38, 0xA9, 0x10, 0xE9, 0x01, // SBC #$01
            0x38, 0xA9, 0x00, 0xE9, 0x01, // SBC #$01
            0x38, 0xA9, 0x00, 0xE9, 0x9A, // SBC #$9A
            0x00, 0x00, // BRK
        ],
    );
    bus.load(0x3000, &[0xF8, 0x58, 0xEA]); // IRQ/BRK handler: SED; CLI; NOP
    bus.load(0x3100, &[0xEA]); // NMI handler

    let mut cpu = Cpu6502::new_65sc02();
    cpu.power_on(&mut bus);

    assert_eq!(cpu.step(&mut bus), 2); // SED
    assert!(cpu.get_flag(flags::D));

    // $50 + $50 = $00 (C=1, Z=1, N=0, V=1), 3 cycles!
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.a, 0x00);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::V));

    // $99 + $01 = $00 (C=1, Z=1, N=0, V=0), 3 cycles!
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.a, 0x00);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::V));

    // $79 + $01 = $80 (C=0, Z=0, N=1, V=1), 3 cycles!
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.a, 0x80);
    assert!(!cpu.get_flag(flags::C));
    assert!(!cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N));
    assert!(cpu.get_flag(flags::V));

    // $10 - $01 = $09 (C=1, Z=0, N=0, V=0), 3 cycles!
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.a, 0x09);
    assert!(cpu.get_flag(flags::C));
    assert!(!cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::V));

    // $00 - $01 = $99 (C=0, Z=0, N=1, V=0), 3 cycles!
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.a, 0x99);
    assert!(!cpu.get_flag(flags::C));
    assert!(!cpu.get_flag(flags::Z));
    assert!(cpu.get_flag(flags::N));

    // $00 - $9A = $00 (C=0, Z=1, N=0), 3 cycles!
    cpu.step(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!(cpu.a, 0x00);
    assert!(!cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));

    // BRK pushes D=1 on stack, then clears D=0 on CMOS!
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0x3000);
    assert!(!cpu.get_flag(flags::D), "CMOS BRK must clear D");
    let pushed_p = bus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(1))];
    assert_ne!(pushed_p & flags::D, 0, "BRK must push original D=1");

    // NMI clears D=0 after pushing D=1!
    cpu.step(&mut bus); // SED -> D=1
    assert!(cpu.get_flag(flags::D));
    cpu.trigger_nmi();
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0x3100);
    assert!(!cpu.get_flag(flags::D), "CMOS NMI must clear D");
    let pushed_nmi_p = bus.ram[0x0100 | usize::from(cpu.sp.wrapping_add(1))];
    assert_ne!(pushed_nmi_p & flags::D, 0);

    // Hardware RESET also clears D=0 on CMOS!
    cpu.set_flag(flags::D, true);
    cpu.reset(&mut bus);
    assert!(!cpu.get_flag(flags::D), "CMOS RESET must clear D");
}

#[test]
fn wdc_65sc02_wai_stp_and_snapshot_round_trip() {
    let mut bus = VariantTestBus::new();
    bus.set_vector(vectors::RESET, 0x1000);
    bus.set_vector(vectors::IRQ, 0x2000);
    bus.set_vector(vectors::NMI, 0x2100);

    // $1000: SEI; WAI; LDA #$42; CLI; WAI; NOP
    // $2000: LDA #$77; RTI
    // $2100: LDA #$88; STP; LDA #$99
    bus.load(0x1000, &[0x78, 0xCB, 0xA9, 0x42, 0x58, 0xCB, 0xEA]);
    bus.load(0x2000, &[0xA9, 0x77, 0x40]);
    bus.load(0x2100, &[0xA9, 0x88, 0xDB, 0xA9, 0x99]);

    let mut cpu = Cpu6502::new_65sc02();
    cpu.power_on(&mut bus);

    assert_eq!(cpu.step(&mut bus), 2); // SEI (I=1)
    assert_eq!(cpu.step(&mut bus), 3); // WAI
    assert!(cpu.is_waiting());
    assert_eq!(cpu.pc, 0x1002);

    // While waiting with no IRQ/NMI, steps idle 1 cycle each and preserve PC.
    assert_eq!(cpu.step(&mut bus), 1);
    assert_eq!(cpu.step(&mut bus), 1);
    assert!(cpu.is_waiting());
    assert_eq!(cpu.pc, 0x1002);

    // Snapshot preserves `waiting` state cleanly.
    let wait_snap = cpu.to_bytes();
    let wait_restored = Cpu6502::from_bytes(&wait_snap);
    assert_eq!(wait_restored, cpu);
    assert!(wait_restored.is_waiting());

    // Assert IRQ while I=1: WAI wakes and executes LDA #$42 WITHOUT jumping to IRQ vector!
    cpu.set_irq_line(true);
    assert_eq!(cpu.step(&mut bus), 2);
    assert!(!cpu.is_waiting());
    assert_eq!(cpu.a, 0x42);
    assert_eq!(cpu.pc, 0x1004);

    // Deassert IRQ, run CLI, then WAI with I=0.
    cpu.set_irq_line(false);
    assert_eq!(cpu.step(&mut bus), 2); // CLI (I=0, delayed 1 instruction)
    assert_eq!(cpu.step(&mut bus), 3); // WAI
    assert!(cpu.is_waiting());

    // Assert IRQ while I=0: WAI wakes and immediately services IRQ!
    cpu.set_irq_line(true);
    assert_eq!(cpu.step(&mut bus), 7);
    assert!(!cpu.is_waiting());
    assert_eq!(cpu.pc, 0x2000);
    cpu.set_irq_line(false);
    assert_eq!(cpu.step(&mut bus), 2); // LDA #$77
    assert_eq!(cpu.a, 0x77);

    // Trigger NMI -> enters $2100 -> executes LDA #$88 -> STP.
    cpu.trigger_nmi();
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0x2100);
    assert_eq!(cpu.step(&mut bus), 2); // LDA #$88
    assert_eq!(cpu.a, 0x88);
    assert_eq!(cpu.step(&mut bus), 3); // STP
    assert!(cpu.is_stopped());

    // Snapshot preserves `stopped` state cleanly.
    let stop_snap = cpu.to_bytes();
    let stop_restored = Cpu6502::from_bytes(&stop_snap);
    assert_eq!(stop_restored, cpu);
    assert!(stop_restored.is_stopped());

    // STP ignores BOTH IRQ and NMI!
    cpu.set_irq_line(true);
    cpu.trigger_nmi();
    assert_eq!(cpu.step(&mut bus), 1);
    assert_eq!(cpu.step(&mut bus), 1);
    assert!(cpu.is_stopped());
    assert_eq!(cpu.pc, 0x2103);

    // Only RESET clears STP!
    cpu.reset(&mut bus);
    assert!(!cpu.is_stopped());
    assert_eq!(cpu.pc, 0x1000);
}

#[test]
fn wdc_65sc02_all_44_undefined_nops_lengths_and_cycles() {
    let mut bus = VariantTestBus::new();
    let mut cpu = Cpu6502::new_65sc02();

    let mut tested = 0usize;
    for opcode in 0u8..=255 {
        let info = OPCODE_TABLE_65SC02[usize::from(opcode)];
        if info.official {
            continue;
        }
        assert_eq!(
            info.mnemonic, "NOP",
            "opcode {opcode:#04X} must be CMOS NOP"
        );
        bus.load(0x1000, &[opcode, 0x20, 0x30]);
        cpu.pc = 0x1000;
        cpu.a = 0x55;
        cpu.x = 0x04;
        cpu.y = 0xAA;
        cpu.p = flags::C | flags::U;

        let cyc = cpu.step(&mut bus);
        assert_eq!(
            cyc, info.base_cycles,
            "CMOS NOP {opcode:#04X} cycle count mismatch"
        );
        assert_eq!(
            cpu.pc,
            0x1000 + u16::from(info.mode.instruction_len()),
            "CMOS NOP {opcode:#04X} length mismatch"
        );
        assert_eq!(cpu.a, 0x55);
        assert_eq!(cpu.x, 0x04);
        assert_eq!(cpu.y, 0xAA);
        assert_eq!(cpu.p, flags::C | flags::U);
        assert!(!cpu.is_jammed());
        tested += 1;
    }
    assert_eq!(tested, 44);
}

#[test]
fn wdc_65sc02_abs_x_shift_timing_and_rdy_halt_stalls_writes() {
    let mut bus = VariantTestBus::new();
    bus.set_vector(vectors::RESET, 0x1000);
    // Test CMOS ASL/LSR/ROL/ROR abs,X: 6 cycles without page cross, 7 cycles with page cross;
    // INC/DEC abs,X remain 7 cycles without page cross.
    bus.ram[0x2005] = 0x01;
    bus.ram[0x2101] = 0x02;
    bus.load(
        0x1000,
        &[
            0xA2, 0x05, // LDX #$05
            0x1E, 0x00, 0x20, // ASL $2000,X (no page cross -> 6 cycles on CMOS!)
            0x1E, 0xFC, 0x20, // ASL $20FC,X (page cross -> 7 cycles on CMOS!)
            0xFE, 0x00, 0x20, // INC $2000,X (no page cross -> 7 cycles!)
            0x85, 0x40, // STA $40 (write cycle stalls when RDY/HALT asserted on CMOS!)
        ],
    );

    let mut cpu = Cpu6502::new_65sc02();
    cpu.power_on(&mut bus);

    assert_eq!(cpu.step(&mut bus), 2); // LDX #$05
    assert_eq!(cpu.step(&mut bus), 6); // ASL $2000,X (no cross -> 6c!)
    assert_eq!(bus.ram[0x2005], 0x02);
    assert_eq!(cpu.step(&mut bus), 7); // ASL $20FC,X (page cross -> 7c!)
    assert_eq!(bus.ram[0x2101], 0x04);
    assert_eq!(cpu.step(&mut bus), 7); // INC $2000,X (always 7c!)
    assert_eq!(bus.ram[0x2005], 0x03);

    // Assert HALT right on STA $40's WRITE cycle (3rd cycle of STA $40):
    // On CMOS WDC 65SC02 (Lynx Mikey + Suzy DMA), HALT/RDY stalls WRITE cycles too!
    let start_tick = bus.cycle_ticks;
    // STA $40: read opcode (start+1), read zp (start+2), write $40 (start+3.. stalled for 5 cycles!)
    bus.halt_window = Some((start_tick + 3, start_tick + 7));
    let sta_cyc = cpu.step_exact(&mut bus);
    assert_eq!(sta_cyc, 8); // 3 base cycles + 5 write-stall cycles
    assert_eq!(bus.halt_ticks, 5);
    assert_eq!(bus.ram[0x0040], cpu.a);
}

#[test]
fn nmos_2a03_and_6510_snapshot_binary_compatibility() {
    let mut cpu_nes = Cpu6502::new_2a03();
    cpu_nes.a = 0x12;
    cpu_nes.x = 0x34;
    cpu_nes.y = 0x56;
    cpu_nes.pc = 0xC000;
    cpu_nes.cycles = 12345;
    let snap = cpu_nes.to_bytes();
    // Legacy unused bytes 17..=19 and bits 5..=7 of byte 15 remain zero for NES/C64 compatibility.
    assert_eq!(snap[15] & 0xE0, 0);
    assert_eq!(&snap[17..20], &[0, 0, 0]);
    assert_eq!(Cpu6502::from_bytes(&snap), cpu_nes);

    // Also verify default config compatibility.
    let cfg = Cpu6502Config::default();
    assert_eq!(cfg, Cpu6502Config::ricoh_2a03());
}

// =========================================================================
// 4. Phase 21 Real-Hardware QA Regression Tests (P21C-01, P21C-02, P21C-03, LYX-16)
// =========================================================================

#[test]
fn cmos_65sc02_indexed_addressing_dummy_reads_pc_minus_1_never_wrong_page() {
    for variant in [Cpu6502Variant::Wdc65SC02, Cpu6502Variant::Gte65SC02] {
        let mut bus = VariantTestBus::new();
        bus.set_vector(vectors::RESET, 0x1000);

        // Pointer at $0010..=$0011 -> $FCFF (crossing into $FDxx when Y >= 1).
        bus.ram[0x0010] = 0xFF;
        bus.ram[0x0011] = 0xFC;
        // Pointer at $00F5..=$00F6 -> $2345 (used by LDA ($F0,X) with X = $05).
        bus.ram[0x00F5] = 0x45;
        bus.ram[0x00F6] = 0x23;
        bus.ram[0x2345] = 0x7E;
        bus.ram[0xFDB2] = 0x5A;
        bus.ram[0xFDB3] = 0xA5;
        bus.ram[0xFD01] = 0x11;

        let mut cpu = Cpu6502::new(if variant == Cpu6502Variant::Wdc65SC02 {
            Cpu6502Config::wdc_65sc02()
        } else {
            Cpu6502Config::gte_65sc02()
        });
        cpu.power_on(&mut bus);

        // 1. LDA $FCFF,X ($BD $FF $FC) with X = $B3 -> $FDB2 (NMOS partial = $FCB2 = Lynx RCART0!)
        bus.load(0x1000, &[0xBD, 0xFF, 0xFC]);
        cpu.pc = 0x1000;
        cpu.x = 0xB3;
        bus.events.clear();
        bus.record = true;
        assert_eq!(cpu.step(&mut bus), 5);
        assert_eq!(cpu.a, 0x5A);
        assert_eq!(
            bus.events,
            vec![
                BusEvent::Read(0x1000, 0xBD),
                BusEvent::Read(0x1001, 0xFF),
                BusEvent::Read(0x1002, 0xFC),
                BusEvent::Read(0x1002, 0xFC), // CMOS PC-1 dummy read (NOT $FCB2!)
                BusEvent::Read(0xFDB2, 0x5A),
            ],
            "variant {variant:?}: LDA $FCFF,X must dummy-read PC-1"
        );

        // 2. LDA $FCFF,Y ($B9 $FF $FC) with Y = $B4 -> $FDB3 (NMOS partial = $FCB3 = Lynx RCART1!)
        bus.load(0x1010, &[0xB9, 0xFF, 0xFC]);
        cpu.pc = 0x1010;
        cpu.y = 0xB4;
        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 5);
        assert_eq!(cpu.a, 0xA5);
        assert_eq!(
            bus.events,
            vec![
                BusEvent::Read(0x1010, 0xB9),
                BusEvent::Read(0x1011, 0xFF),
                BusEvent::Read(0x1012, 0xFC),
                BusEvent::Read(0x1012, 0xFC), // CMOS PC-1 dummy read (NOT $FCB3!)
                BusEvent::Read(0xFDB3, 0xA5),
            ]
        );

        // 3. STA $FCFF,X ($9D $FF $FC) with X = $02 -> $FD01 (NMOS partial = $FC01!)
        //    and with X = $B3 -> $FDB2 (NMOS partial = $FCB2!)
        for (x_idx, target) in [(0x02u8, 0xFD01u16), (0xB3u8, 0xFDB2u16)] {
            bus.load(0x1020, &[0x9D, 0xFF, 0xFC]);
            cpu.pc = 0x1020;
            cpu.a = 0x3C;
            cpu.x = x_idx;
            bus.events.clear();
            assert_eq!(cpu.step(&mut bus), 5);
            assert_eq!(bus.ram[usize::from(target)], 0x3C);
            assert_eq!(
                bus.events,
                vec![
                    BusEvent::Read(0x1020, 0x9D),
                    BusEvent::Read(0x1021, 0xFF),
                    BusEvent::Read(0x1022, 0xFC),
                    BusEvent::Read(0x1022, 0xFC), // CMOS PC-1 dummy read (zero $FCxx reads!)
                    BusEvent::Write(target, 0x3C),
                ]
            );
        }

        // 4. STA $FCFF,Y ($99 $FF $FC) & STZ $FCFF,X ($9E $FF $FC)
        bus.load(0x1030, &[0x99, 0xFF, 0xFC, 0x9E, 0xFF, 0xFC]);
        cpu.pc = 0x1030;
        cpu.a = 0x66;
        cpu.y = 0x02;
        cpu.x = 0x02;
        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 5);
        assert_eq!(bus.events[3], BusEvent::Read(0x1032, 0xFC));
        assert!(bus
            .events
            .iter()
            .all(|e| !matches!(e, BusEvent::Read(0xFC00..=0xFCFF, _))));

        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 5);
        assert_eq!(bus.events[3], BusEvent::Read(0x1035, 0xFC));
        assert_eq!(bus.ram[0xFD01], 0x00);
        assert!(bus
            .events
            .iter()
            .all(|e| !matches!(e, BusEvent::Read(0xFC00..=0xFCFF, _))));

        // 5. LDA ($10),Y ($B1 $10) page-cross ($FCFF + $B3 = $FDB2): dummy read = PC-1 ($1041)
        bus.ram[0xFDB2] = 0x81;
        bus.load(0x1040, &[0xB1, 0x10]);
        cpu.pc = 0x1040;
        cpu.y = 0xB3;
        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 6);
        assert_eq!(cpu.a, 0x81);
        assert_eq!(
            bus.events,
            vec![
                BusEvent::Read(0x1040, 0xB1),
                BusEvent::Read(0x1041, 0x10),
                BusEvent::Read(0x0010, 0xFF),
                BusEvent::Read(0x0011, 0xFC),
                BusEvent::Read(0x1041, 0x10), // CMOS PC-1 dummy read (NOT $FCB2!)
                BusEvent::Read(0xFDB2, 0x81),
            ]
        );

        // 6. STA ($10),Y ($91 $10) page-cross ($FCFF + $02 = $FD01): dummy read = PC-1 ($1051)
        bus.load(0x1050, &[0x91, 0x10]);
        cpu.pc = 0x1050;
        cpu.a = 0x4D;
        cpu.y = 0x02;
        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 6);
        assert_eq!(bus.ram[0xFD01], 0x4D);
        assert_eq!(
            bus.events,
            vec![
                BusEvent::Read(0x1050, 0x91),
                BusEvent::Read(0x1051, 0x10),
                BusEvent::Read(0x0010, 0xFF),
                BusEvent::Read(0x0011, 0xFC),
                BusEvent::Read(0x1051, 0x10), // CMOS PC-1 dummy read (NOT $FC01!)
                BusEvent::Write(0xFD01, 0x4D),
            ]
        );

        // 7. LDA $F0,X ($B5 $F0) with X = $05: dummy read = PC-1 ($1061), NOT $00F0
        bus.ram[0x00F5] = 0x45;
        bus.load(0x1060, &[0xB5, 0xF0]);
        cpu.pc = 0x1060;
        cpu.x = 0x05;
        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 4);
        assert_eq!(cpu.a, 0x45);
        assert_eq!(
            bus.events,
            vec![
                BusEvent::Read(0x1060, 0xB5),
                BusEvent::Read(0x1061, 0xF0),
                BusEvent::Read(0x1061, 0xF0), // CMOS PC-1 dummy read (NOT $00F0!)
                BusEvent::Read(0x00F5, 0x45),
            ]
        );

        // 8. LDA ($F0,X) ($A1 $F0) with X = $05: dummy read = PC-1 ($1071), NOT $00F0
        bus.load(0x1070, &[0xA1, 0xF0]);
        cpu.pc = 0x1070;
        cpu.x = 0x05;
        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 6);
        assert_eq!(cpu.a, 0x7E);
        assert_eq!(
            bus.events,
            vec![
                BusEvent::Read(0x1070, 0xA1),
                BusEvent::Read(0x1071, 0xF0),
                BusEvent::Read(0x1071, 0xF0), // CMOS PC-1 dummy read (NOT $00F0!)
                BusEvent::Read(0x00F5, 0x45),
                BusEvent::Read(0x00F6, 0x23),
                BusEvent::Read(0x2345, 0x7E),
            ]
        );

        // 9. INC $FCFF,X ($FE $FF $FC) & ASL $FCFF,X ($1E $FF $FC) crossing $FCFF -> $FD01
        bus.ram[0xFD01] = 0x10;
        bus.load(0x1080, &[0xFE, 0xFF, 0xFC, 0x1E, 0xFF, 0xFC]);
        cpu.pc = 0x1080;
        cpu.x = 0x02;
        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 7);
        assert_eq!(bus.ram[0xFD01], 0x11);
        assert_eq!(bus.events[3], BusEvent::Read(0x1082, 0xFC));
        assert!(bus
            .events
            .iter()
            .all(|e| !matches!(e, BusEvent::Read(0xFC00..=0xFCFF, _))));

        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 7);
        assert_eq!(bus.ram[0xFD01], 0x22);
        assert_eq!(bus.events[3], BusEvent::Read(0x1085, 0xFC));
        assert!(bus
            .events
            .iter()
            .all(|e| !matches!(e, BusEvent::Read(0xFC00..=0xFCFF, _))));

        // 10. Page-crossing BRA ($80) at $FCFC (PC after fetch = $FCFE -> $FD02) never dummy-reads
        //     NMOS partial $FC02!
        bus.load(0xFCFC, &[0x80, 0x04]);
        cpu.pc = 0xFCFC;
        bus.events.clear();
        assert_eq!(cpu.step(&mut bus), 4);
        assert_eq!(cpu.pc, 0xFD02);
        assert_eq!(bus.events[3], BusEvent::Read(0xFCFE, bus.ram[0xFCFE]));
        assert!(bus
            .events
            .iter()
            .all(|e| !matches!(e, BusEvent::Read(0xFC02, _))));
        bus.record = false;
    }

    // Contrast check: NMOS 6502 preserves authentic NMOS partial-address dummy read ($FCB2).
    let mut nmos_bus = VariantTestBus::new();
    nmos_bus.load(0x1000, &[0x9D, 0xFF, 0xFC]);
    let mut nmos = Cpu6502::new_6502();
    nmos.pc = 0x1000;
    nmos.a = 0x3C;
    nmos.x = 0xB3;
    nmos_bus.record = true;
    assert_eq!(nmos.step(&mut nmos_bus), 5);
    assert_eq!(nmos_bus.events[3], BusEvent::Read(0xFCB2, 0x00));
}

/// Cycle-polled test bus with programmable IRQ/NMI cycle windows and HALT DMA budget.
struct PolledInterruptDmaBus {
    ram: [u8; 65536],
    cycle: u64,
    halt_ticks: u64,
    halt_budget: u32,
    irq_window: Option<(u64, u64)>,
    nmi_window: Option<(u64, u64)>,
}

impl PolledInterruptDmaBus {
    fn new() -> Self {
        Self {
            ram: [0u8; 65536],
            cycle: 0,
            halt_ticks: 0,
            halt_budget: 0,
            irq_window: None,
            nmi_window: None,
        }
    }

    fn load(&mut self, addr: u16, code: &[u8]) {
        for (i, &b) in code.iter().enumerate() {
            self.ram[addr.wrapping_add(i as u16) as usize] = b;
        }
    }

    fn set_vector(&mut self, vec_addr: u16, target: u16) {
        let [lo, hi] = target.to_le_bytes();
        self.ram[vec_addr as usize] = lo;
        self.ram[vec_addr.wrapping_add(1) as usize] = hi;
    }
}

impl Bus6502 for PolledInterruptDmaBus {
    fn read(&mut self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn write(&mut self, addr: u16, val: u8) {
        self.ram[addr as usize] = val;
    }

    fn peek(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn on_cycle(&mut self) {
        self.cycle += 1;
    }

    fn halt_low(&self) -> bool {
        self.halt_budget > 0
    }

    fn on_halt_cycle(&mut self) {
        self.halt_ticks += 1;
        if self.halt_budget > 0 {
            self.halt_budget -= 1;
        }
    }

    fn poll_irq_line(&self) -> Option<bool> {
        Some(
            self.irq_window
                .is_some_and(|(s, e)| self.cycle >= s && self.cycle <= e),
        )
    }

    fn poll_nmi_line(&self) -> Option<bool> {
        Some(
            self.nmi_window
                .is_some_and(|(s, e)| self.cycle >= s && self.cycle <= e),
        )
    }
}

#[test]
fn wdc_65sc02_wai_stp_honors_halt_low_and_cycle3_polled_irq_nmi() {
    // 1. WAI & STP must yield `on_halt_cycle()` (alongside `on_cycle()`) when `halt_low()` is true.
    {
        let mut bus = PolledInterruptDmaBus::new();
        bus.set_vector(vectors::RESET, 0x1000);
        bus.load(0x1000, &[0xCB, 0xEA]); // WAI; NOP
        bus.load(0x1010, &[0xDB, 0xEA]); // STP; NOP

        let mut cpu = Cpu6502::new_65sc02();
        cpu.power_on(&mut bus);
        assert_eq!(cpu.step_exact(&mut bus), 3); // WAI enters waiting
        assert!(cpu.is_waiting());

        bus.halt_budget = 6;
        let start_cyc = bus.cycle;
        for _ in 0..6 {
            assert_eq!(cpu.step_exact(&mut bus), 1);
            assert!(cpu.is_waiting());
        }
        assert_eq!(bus.cycle - start_cyc, 6);
        assert_eq!(
            bus.halt_ticks, 6,
            "WAI must yield DMA cycles via on_halt_cycle"
        );
        assert_eq!(bus.halt_budget, 0);

        // Verify STP also yields `on_halt_cycle()` when `halt_low()` is asserted.
        cpu.reset(&mut bus);
        cpu.pc = 0x1010;
        bus.halt_ticks = 0;
        assert_eq!(cpu.step_exact(&mut bus), 3); // STP enters stopped
        assert!(cpu.is_stopped());

        bus.halt_budget = 4;
        let stop_start = bus.cycle;
        for _ in 0..4 {
            assert_eq!(cpu.step_exact(&mut bus), 1);
            assert!(cpu.is_stopped());
        }
        assert_eq!(bus.cycle - stop_start, 4);
        assert_eq!(
            bus.halt_ticks, 4,
            "STP must yield DMA cycles via on_halt_cycle"
        );
        assert_eq!(bus.halt_budget, 0);
    }

    // 2. WAI cycle-3 polled IRQ (I=0) wakes immediately AND services IRQ before next opcode!
    {
        let mut bus = PolledInterruptDmaBus::new();
        bus.set_vector(vectors::RESET, 0x1000);
        bus.set_vector(vectors::IRQ, 0x2000);
        // CLI; WAI; LDA #$99 (sentinel must NOT run before IRQ!)
        bus.load(0x1000, &[0x58, 0xCB, 0xA9, 0x99]);
        bus.load(0x2000, &[0xA9, 0x42, 0x40]); // IRQ handler: LDA #$42; RTI

        let mut cpu = Cpu6502::new_65sc02();
        cpu.power_on(&mut bus);
        assert_eq!(cpu.step_exact(&mut bus), 2); // CLI (cycles 8..=9)
        assert!(!cpu.get_flag(flags::I));

        // WAI runs on cycles 10, 11, 12; assert IRQ specifically on cycle 12 (cycle 3 of WAI).
        let wai_cycle3 = bus.cycle + 3;
        bus.irq_window = Some((wai_cycle3, wai_cycle3 + 20));
        assert_eq!(cpu.step_exact(&mut bus), 3);
        assert!(!cpu.is_waiting(), "cycle-3 IRQ must wake WAI immediately");
        assert_eq!(cpu.pc, 0x1002);

        // Next step MUST enter IRQ vector immediately (7 cycles), never executing LDA #$99!
        assert_eq!(cpu.step_exact(&mut bus), 7);
        assert_eq!(cpu.pc, 0x2000);
        assert_ne!(cpu.a, 0x99);
        assert_eq!(cpu.step_exact(&mut bus), 2);
        assert_eq!(cpu.a, 0x42);
    }

    // 3. WAI cycle-3 polled IRQ (I=1) wakes immediately and resumes at the following opcode.
    {
        let mut bus = PolledInterruptDmaBus::new();
        bus.set_vector(vectors::RESET, 0x1000);
        bus.set_vector(vectors::IRQ, 0x2000);
        bus.load(0x1000, &[0xCB, 0xA9, 0x99]); // WAI (with I=1 from reset); LDA #$99

        let mut cpu = Cpu6502::new_65sc02();
        cpu.power_on(&mut bus);
        assert!(cpu.get_flag(flags::I));

        let wai_cycle3 = bus.cycle + 3;
        bus.irq_window = Some((wai_cycle3, wai_cycle3 + 20));
        assert_eq!(cpu.step_exact(&mut bus), 3);
        assert!(!cpu.is_waiting());

        // With I=1, next step executes LDA #$99 rather than jumping to IRQ vector.
        assert_eq!(cpu.step_exact(&mut bus), 2);
        assert_eq!(cpu.a, 0x99);
        assert_eq!(cpu.pc, 0x1003);
    }

    // 4. WAI cycle-3 polled NMI (even with I=1) wakes immediately AND services NMI before next opcode!
    {
        let mut bus = PolledInterruptDmaBus::new();
        bus.set_vector(vectors::RESET, 0x1000);
        bus.set_vector(vectors::NMI, 0x2100);
        bus.load(0x1000, &[0xCB, 0xA9, 0x99]); // WAI; LDA #$99 (sentinel)
        bus.load(0x2100, &[0xA9, 0x77, 0x40]); // NMI handler: LDA #$77; RTI

        let mut cpu = Cpu6502::new_65sc02();
        cpu.power_on(&mut bus);
        let wai_cycle3 = bus.cycle + 3;
        // 1-cycle NMI pulse strictly on cycle 3 of WAI!
        bus.nmi_window = Some((wai_cycle3, wai_cycle3));
        assert_eq!(cpu.step_exact(&mut bus), 3);
        assert!(!cpu.is_waiting(), "cycle-3 NMI must wake WAI immediately");

        assert_eq!(cpu.step_exact(&mut bus), 7);
        assert_eq!(cpu.pc, 0x2100);
        assert_ne!(cpu.a, 0x99);
        assert_eq!(cpu.step_exact(&mut bus), 2);
        assert_eq!(cpu.a, 0x77);
    }

    // 5. 1-cycle NMI pulse arriving during a WAI idle cycle is captured and wakes immediately.
    {
        let mut bus = PolledInterruptDmaBus::new();
        bus.set_vector(vectors::RESET, 0x1000);
        bus.set_vector(vectors::NMI, 0x2100);
        bus.load(0x1000, &[0xCB, 0xA9, 0x99]);
        bus.load(0x2100, &[0xA9, 0x55, 0x40]);

        let mut cpu = Cpu6502::new_65sc02();
        cpu.power_on(&mut bus);
        assert_eq!(cpu.step_exact(&mut bus), 3); // WAI enters waiting
        assert!(cpu.is_waiting());

        let pulse_cycle = bus.cycle + 2;
        bus.nmi_window = Some((pulse_cycle, pulse_cycle));
        assert_eq!(cpu.step_exact(&mut bus), 1); // idle cycle 1 (no NMI yet)
        assert!(cpu.is_waiting());
        assert_eq!(cpu.step_exact(&mut bus), 1); // idle cycle 2 (NMI pulses & is latched)
        assert_eq!(cpu.step_exact(&mut bus), 7); // wakes and enters NMI handler!
        assert!(!cpu.is_waiting());
        assert_eq!(cpu.pc, 0x2100);
        assert_eq!(cpu.step_exact(&mut bus), 2);
        assert_eq!(cpu.a, 0x55);
    }
}

#[test]
fn stall_cycles_polls_nmi_and_irq_lines_during_dma() {
    for cfg in [
        Cpu6502Config::sally_6502c(),
        Cpu6502Config::wdc_65sc02(),
        Cpu6502Config::gte_65sc02(),
    ] {
        // 1. NMI pulse asserted and cleared strictly inside `stall_cycles(bus, 10)` is captured
        //    and serviced on the very next `step_exact()`.
        let mut bus = PolledInterruptDmaBus::new();
        bus.set_vector(vectors::RESET, 0x1000);
        bus.set_vector(vectors::NMI, 0x3000);
        bus.load(0x1000, &[0xA9, 0x99]); // LDA #$99 (must NOT run before NMI!)
        bus.load(0x3000, &[0xA9, 0x42, 0x40]);

        let mut cpu = Cpu6502::new(cfg);
        cpu.power_on(&mut bus);
        let stall_start = bus.cycle;
        // Pulse NMI only on stall cycles 4..=5 (already deasserted before stall finishes at 10).
        bus.nmi_window = Some((stall_start + 4, stall_start + 5));
        cpu.stall_cycles(&mut bus, 10);

        assert_eq!(cpu.cycles, stall_start + 10);
        assert!(cpu.nmi_pending(), "NMI edge during stall_cycles must latch");
        assert!(!cpu.nmi_line(), "NMI line already deasserted by cycle 10");

        assert_eq!(cpu.step_exact(&mut bus), 7);
        assert_eq!(cpu.pc, 0x3000);
        assert_ne!(cpu.a, 0x99);
        assert_eq!(cpu.step_exact(&mut bus), 2);
        assert_eq!(cpu.a, 0x42);

        // 2. IRQ asserted during `stall_cycles(bus, 10)` with I=0 is latched into
        //    `irq_pending_next` and serviced immediately on the next `step_exact()`.
        let mut irq_bus = PolledInterruptDmaBus::new();
        irq_bus.set_vector(vectors::RESET, 0x1000);
        irq_bus.set_vector(vectors::IRQ, 0x3100);
        irq_bus.load(0x1000, &[0x58, 0xA9, 0x99]); // CLI; LDA #$99
        irq_bus.load(0x3100, &[0xA9, 0x66, 0x40]);

        let mut irq_cpu = Cpu6502::new(cfg);
        irq_cpu.power_on(&mut irq_bus);
        assert_eq!(irq_cpu.step_exact(&mut irq_bus), 2); // CLI (I=0)

        let irq_stall_start = irq_bus.cycle;
        irq_bus.irq_window = Some((irq_stall_start + 6, irq_stall_start + 50));
        irq_cpu.stall_cycles(&mut irq_bus, 10);
        assert!(irq_cpu.irq_line());

        assert_eq!(irq_cpu.step_exact(&mut irq_bus), 7);
        assert_eq!(irq_cpu.pc, 0x3100);
        assert_ne!(irq_cpu.a, 0x99);
        assert_eq!(irq_cpu.step_exact(&mut irq_bus), 2);
        assert_eq!(irq_cpu.a, 0x66);
    }

    // 3. MOS 6507 (`interrupts_enabled == false`) ignores NMI/IRQ during `stall_cycles`.
    let mut bus_6507 = PolledInterruptDmaBus::new();
    bus_6507.set_vector(0x1FFC, 0xF000);
    bus_6507.set_vector(0x1FFA, 0xF200);
    bus_6507.load(0x1000, &[0xA9, 0x33]);
    let mut cpu_6507 = Cpu6502::new_6507();
    cpu_6507.power_on(&mut bus_6507);
    let s = bus_6507.cycle;
    bus_6507.nmi_window = Some((s + 1, s + 10));
    bus_6507.irq_window = Some((s + 1, s + 10));
    cpu_6507.stall_cycles(&mut bus_6507, 10);
    assert!(!cpu_6507.nmi_pending());
    assert_eq!(cpu_6507.step_exact(&mut bus_6507), 2);
    assert_eq!(cpu_6507.a, 0x33);
}

#[test]
fn gte_65sc02_variant_treats_rockwell_and_wdc_ops_as_1c_nops() {
    // 1. Opcode table & disassembler metadata: 178 official + 78 CMOS NOPs.
    let official_count = OPCODE_TABLE_GTE_65SC02
        .iter()
        .filter(|o| o.official)
        .count();
    let nop_count = OPCODE_TABLE_GTE_65SC02
        .iter()
        .filter(|o| !o.official)
        .count();
    assert_eq!(official_count, 178);
    assert_eq!(nop_count, 78);
    assert_eq!(
        opcode_table_for(Cpu6502Variant::Gte65SC02)[0xCB].mnemonic,
        "NOP"
    );
    assert_eq!(
        opcode_table_for(Cpu6502Variant::Gte65SC02)[0xDB].mnemonic,
        "NOP"
    );
    assert_eq!(
        opcode_table_for(Cpu6502Variant::Gte65SC02)[0x07].mnemonic,
        "NOP"
    );
    assert_eq!(
        opcode_table_for(Cpu6502Variant::Gte65SC02)[0x0F].mnemonic,
        "NOP"
    );
    assert!(!Cpu6502Variant::Gte65SC02.has_rockwell_wdc_extensions());
    assert!(Cpu6502Variant::Gte65SC02.is_cmos());
    assert!(Cpu6502Variant::Wdc65SC02.has_rockwell_wdc_extensions());

    let mut bus = VariantTestBus::new();
    bus.load(0x2000, &[0xCB, 0xDB, 0x07, 0x87, 0x0F, 0x8F]);
    for off in 0u16..6 {
        let d = disassemble_at_variant(&bus, 0x2000 + off, Cpu6502Variant::Gte65SC02);
        assert_eq!(d.len, 1);
        assert!(!d.official);
        assert_eq!(d.format_text(), "*NOP");
    }

    // 2. All 34 Rockwell/WDC opcodes execute as 1-byte, 1-cycle NOPs without modifying ZP,
    //    registers, flags, `waiting`, or `stopped`.
    let mut cpu = Cpu6502::new_gte_65sc02();
    assert_eq!(cpu.variant(), Cpu6502Variant::Gte65SC02);
    assert_eq!(cpu.address_mask(), 0xFFFF);
    assert!(cpu.interrupts_enabled());

    let mut rockwell_wdc_ops = Vec::new();
    for hi in 0u8..16 {
        rockwell_wdc_ops.push((hi << 4) | 0x07); // RMB0..7, SMB0..7
        rockwell_wdc_ops.push((hi << 4) | 0x0F); // BBR0..7, BBS0..7
    }
    rockwell_wdc_ops.push(0xCB); // WAI
    rockwell_wdc_ops.push(0xDB); // STP
    assert_eq!(rockwell_wdc_ops.len(), 34);

    for &op in &rockwell_wdc_ops {
        bus.ram[0x0040] = 0x5A;
        bus.load(0x1000, &[op, 0x40, 0x05]);
        cpu.pc = 0x1000;
        cpu.a = 0x12;
        cpu.x = 0x34;
        cpu.y = 0x56;
        cpu.p = flags::C | flags::V | flags::U;

        let cyc = cpu.step_exact(&mut bus);
        assert_eq!(cyc, 1, "Gte65SC02 opcode {op:#04X} must take 1 cycle");
        assert_eq!(
            cpu.pc, 0x1001,
            "Gte65SC02 opcode {op:#04X} must advance PC by 1 byte"
        );
        assert_eq!(
            bus.ram[0x0040], 0x5A,
            "Gte65SC02 {op:#04X} must not modify ZP"
        );
        assert_eq!(cpu.a, 0x12);
        assert_eq!(cpu.x, 0x34);
        assert_eq!(cpu.y, 0x56);
        assert_eq!(cpu.p, flags::C | flags::V | flags::U);
        assert!(
            !cpu.is_waiting(),
            "Gte65SC02 {op:#04X} must never enter WAI"
        );
        assert!(
            !cpu.is_stopped(),
            "Gte65SC02 {op:#04X} must never enter STP"
        );
    }

    // 3. Core CMOS 65SC02 opcodes (BRA, STZ, PHX/PLX, INC A, (zp), decimal +1c, HALT write stall)
    //    work identically on Gte65SC02, and 20-byte snapshot round-trips `Gte65SC02`.
    bus.set_vector(vectors::RESET, 0x1200);
    bus.ram[0x0030] = 0xFF;
    bus.load(
        0x1200,
        &[
            0x80, 0x02, 0xEA, 0xEA, // BRA +2 -> $1204 (3c)
            0x64, 0x30, // STZ $30 (3c)
            0xA9, 0x09, // LDA #$09
            0xF8, // SED
            0x18, // CLC
            0x69, 0x01, // ADC #$01 -> $10 (3c CMOS decimal)
            0x85, 0x31, // STA $31 (write stalls on HALT)
        ],
    );
    cpu.power_on(&mut bus);
    assert_eq!(cpu.step(&mut bus), 3); // BRA
    assert_eq!(cpu.pc, 0x1204);
    assert_eq!(cpu.step(&mut bus), 3); // STZ $30
    assert_eq!(bus.ram[0x0030], 0x00);
    assert_eq!(cpu.step(&mut bus), 2); // LDA #$09
    assert_eq!(cpu.step(&mut bus), 2); // SED
    assert_eq!(cpu.step(&mut bus), 2); // CLC
    assert_eq!(cpu.step(&mut bus), 3); // CMOS decimal ADC (+1c)
    assert_eq!(cpu.a, 0x10);

    let start = bus.cycle_ticks;
    bus.halt_ticks = 0;
    bus.halt_window = Some((start + 3, start + 5)); // stall STA $31 write cycle for 3 cycles
    assert_eq!(cpu.step_exact(&mut bus), 6);
    assert_eq!(bus.halt_ticks, 3);
    assert_eq!(bus.ram[0x0031], 0x10);

    let snap = cpu.to_bytes();
    let restored = Cpu6502::from_bytes(&snap);
    assert_eq!(restored, cpu);
    assert_eq!(restored.variant(), Cpu6502Variant::Gte65SC02);
    assert_eq!(Cpu6502Variant::from_u8(4), Some(Cpu6502Variant::Gte65SC02));
}
