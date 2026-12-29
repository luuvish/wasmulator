// SPDX-License-Identifier: MIT
//! Comprehensive unit tests and `SingleStepTests/sm83` JSON vector harness
//! for `wasmulator-cpu-sm83`.

use std::path::{Path, PathBuf};

use wasmulator_cpu_sm83::{
    disassemble_at, disassemble_bytes, flags, interrupts, vectors, BusSm83, CpuSm83, HardwareModel,
    OpcodeSpace, StopOutcome, CGB_DOUBLE_SPEED_CLOCK_HZ, CGB_SPEED_SWITCH_M_CYCLES,
    CPU_SM83_STATE_BYTES, DMG_CLOCK_HZ,
};

// ============================================================================
// Reusable Test Buses
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BusOp {
    Read(u16, u8),
    Write(u16, u8),
    Internal(u16, u8),
}

struct TraceBus {
    ram: [u8; 65536],
    ops: Vec<BusOp>,
    idu_events: Vec<u16>,
    last_addr: u16,
    last_val: u8,
    ie: u8,
    if_reg: u8,
    map_ie_if: bool,
    stop_outcome: StopOutcome,
    stop_wake: bool,
    speed_changes: Vec<bool>,
}

impl TraceBus {
    fn new() -> Self {
        Self {
            ram: [0u8; 65536],
            ops: Vec::with_capacity(16),
            idu_events: Vec::new(),
            last_addr: 0,
            last_val: 0,
            ie: 0,
            if_reg: 0,
            map_ie_if: false,
            stop_outcome: StopOutcome::EnterStop,
            stop_wake: false,
            speed_changes: Vec::new(),
        }
    }

    fn with_mmio_irqs() -> Self {
        let mut bus = Self::new();
        bus.map_ie_if = true;
        bus
    }

    fn load(&mut self, addr: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.ram[addr.wrapping_add(i as u16) as usize] = b;
        }
    }

    fn clear_trace(&mut self) {
        self.ops.clear();
        self.idu_events.clear();
    }
}

impl BusSm83 for TraceBus {
    fn read(&mut self, addr: u16) -> u8 {
        let val = if self.map_ie_if && addr == 0xFFFF {
            self.ie
        } else if self.map_ie_if && addr == 0xFF0F {
            self.if_reg | 0xE0
        } else {
            self.ram[addr as usize]
        };
        self.last_addr = addr;
        self.last_val = val;
        self.ops.push(BusOp::Read(addr, val));
        val
    }

    fn write(&mut self, addr: u16, val: u8) {
        if self.map_ie_if && addr == 0xFFFF {
            self.ie = val;
        } else if self.map_ie_if && addr == 0xFF0F {
            self.if_reg = val & 0x1F;
        }
        self.ram[addr as usize] = val;
        self.last_addr = addr;
        self.last_val = val;
        self.ops.push(BusOp::Write(addr, val));
    }

    fn peek(&self, addr: u16) -> u8 {
        if self.map_ie_if && addr == 0xFFFF {
            self.ie
        } else if self.map_ie_if && addr == 0xFF0F {
            self.if_reg | 0xE0
        } else {
            self.ram[addr as usize]
        }
    }

    fn tick_internal(&mut self) {
        self.ops
            .push(BusOp::Internal(self.last_addr, self.last_val));
    }

    fn pending_interrupts(&self) -> u8 {
        self.ie & self.if_reg & interrupts::ALL
    }

    fn acknowledge_interrupt(&mut self, bit: u8) {
        self.if_reg &= !(1u8 << bit);
        if self.map_ie_if {
            self.ram[0xFF0F] = self.if_reg;
        }
    }

    fn on_stop(&mut self, _double_speed: bool, _pending_irqs: u8) -> StopOutcome {
        self.stop_outcome
    }

    fn stop_wake_requested(&self) -> bool {
        self.stop_wake
    }

    fn on_speed_changed(&mut self, new_double_speed: bool) {
        self.speed_changes.push(new_double_speed);
    }

    fn on_idu_access(&mut self, addr: u16) {
        self.idu_events.push(addr);
    }
}

// ============================================================================
// 1. Register Pairs, Lower-Nibble F Masking, and Post-Boot Presets
// ============================================================================

#[test]
fn post_boot_hardware_model_presets_and_cgb_detection() {
    let dmg0 = CpuSm83::post_boot(HardwareModel::Dmg0);
    assert_eq!(dmg0.af(), 0x0100);
    assert_eq!(dmg0.bc(), 0xFF13);
    assert_eq!(dmg0.de(), 0x00C1);
    assert_eq!(dmg0.hl(), 0x8403);
    assert_eq!(dmg0.sp, 0xFFFE);
    assert_eq!(dmg0.pc, 0x0100);

    let dmg = CpuSm83::new_dmg_post_boot();
    assert_eq!(dmg.af(), 0x01B0);
    assert_eq!(dmg.bc(), 0x0013);
    assert_eq!(dmg.de(), 0x00D8);
    assert_eq!(dmg.hl(), 0x014D);
    assert_eq!(dmg.sp, 0xFFFE);
    assert_eq!(dmg.pc, 0x0100);
    assert_eq!(dmg.clock_hz(), DMG_CLOCK_HZ);
    assert_eq!(dmg.dot_cycles_per_m_cycle(), 4);

    let dmg_zero_cksum = CpuSm83::post_boot_dmg_with_checksum(HardwareModel::Dmg, 0x00);
    assert_eq!(dmg_zero_cksum.f, 0x80);
    let dmg_nz_cksum = CpuSm83::post_boot_dmg_with_checksum(HardwareModel::Dmg, 0x42);
    assert_eq!(dmg_nz_cksum.f, 0xB0);

    let mgb = CpuSm83::post_boot(HardwareModel::Mgb);
    assert_eq!(mgb.af(), 0xFFB0);
    assert_eq!(mgb.bc(), 0x0013);
    assert_eq!(mgb.de(), 0x00D8);
    assert_eq!(mgb.hl(), 0x014D);

    let cgb = CpuSm83::new_cgb_post_boot();
    assert_eq!(cgb.af(), 0x1180);
    assert_eq!(cgb.bc(), 0x0000);
    assert_eq!(cgb.de(), 0xFF56);
    assert_eq!(cgb.hl(), 0x000D);
    assert_eq!(cgb.sp, 0xFFFE);
    assert_eq!(cgb.pc, 0x0100);

    let compat = CpuSm83::post_boot(HardwareModel::CgbDmgCompat);
    assert_eq!(compat.af(), 0x1180);
    assert_eq!(compat.de(), 0x0008);
    assert_eq!(compat.hl(), 0x007C);

    assert_eq!(HardwareModel::from_cgb_flag(0x00), HardwareModel::Dmg);
    assert_eq!(HardwareModel::from_cgb_flag(0x80), HardwareModel::Cgb);
    assert_eq!(HardwareModel::from_cgb_flag(0xC0), HardwareModel::Cgb);
    assert!(!HardwareModel::Dmg.is_cgb());
    assert!(HardwareModel::Cgb.is_cgb());
    assert!(HardwareModel::CgbDmgCompat.is_cgb());
}

#[test]
fn f_register_lower_nibble_always_masked_zero() {
    let mut cpu = CpuSm83::new();
    cpu.set_af(0x12FF);
    assert_eq!(cpu.a, 0x12);
    assert_eq!(cpu.f, 0xF0);
    assert_eq!(cpu.af(), 0x12F0);

    // POP AF must mask lower 4 bits of F to 0.
    let mut bus = TraceBus::new();
    bus.load(0x0100, &[0xF1]); // POP AF
    bus.load(0xFFFC, &[0xFF, 0xAB]);
    cpu.pc = 0x0100;
    cpu.sp = 0xFFFC;
    assert_eq!(cpu.step(&mut bus), 12);
    assert_eq!(cpu.a, 0xAB);
    assert_eq!(cpu.f, 0xF0);
    assert_eq!(cpu.sp, 0xFFFE);
}

// ============================================================================
// 2. Exhaustive DAA, ADD SP e8, LD HL SP+e8, Rotates, and ALU Flags
// ============================================================================

#[test]
fn daa_exhaustive_bcd_add_sub_and_all_states() {
    let mut bus = TraceBus::new();
    let mut cpu = CpuSm83::new();

    // 1. All valid BCD additions (00..=99) + (00..=99) + carry (0..=1)
    for lhs in 0u8..100 {
        let bcd_l = ((lhs / 10) << 4) | (lhs % 10);
        for rhs in 0u8..100 {
            let bcd_r = ((rhs / 10) << 4) | (rhs % 10);
            for cin in 0u8..=1 {
                cpu.a = bcd_l;
                cpu.f = if cin != 0 { flags::C } else { 0 };
                cpu.pc = 0x0200;
                // ADC A, u8 ; DAA
                bus.load(0x0200, &[0xCE, bcd_r, 0x27]);
                assert_eq!(cpu.step(&mut bus), 8);
                assert_eq!(cpu.step(&mut bus), 4);

                let expected = u16::from(lhs) + u16::from(rhs) + u16::from(cin);
                let exp_c = expected >= 100;
                let exp_mod = (expected % 100) as u8;
                let exp_bcd = ((exp_mod / 10) << 4) | (exp_mod % 10);
                assert_eq!(cpu.a, exp_bcd, "BCD ADD {lhs}+{rhs}+{cin}");
                assert_eq!(cpu.get_flag(flags::C), exp_c, "BCD ADD C {lhs}+{rhs}+{cin}");
                assert_eq!(cpu.get_flag(flags::Z), exp_bcd == 0);
                assert!(!cpu.get_flag(flags::N));
                assert!(!cpu.get_flag(flags::H));
            }
        }
    }

    // 2. All valid BCD subtractions (00..=99) - (00..=99) - borrow (0..=1)
    for lhs in 0u8..100 {
        let bcd_l = ((lhs / 10) << 4) | (lhs % 10);
        for rhs in 0u8..100 {
            let bcd_r = ((rhs / 10) << 4) | (rhs % 10);
            for bin in 0u8..=1 {
                cpu.a = bcd_l;
                cpu.f = if bin != 0 { flags::C } else { 0 };
                cpu.pc = 0x0200;
                // SBC A, u8 ; DAA
                bus.load(0x0200, &[0xDE, bcd_r, 0x27]);
                assert_eq!(cpu.step(&mut bus), 8);
                assert_eq!(cpu.step(&mut bus), 4);

                let diff = i16::from(lhs) - i16::from(rhs) - i16::from(bin);
                let exp_c = diff < 0;
                let exp_mod = diff.rem_euclid(100) as u8;
                let exp_bcd = ((exp_mod / 10) << 4) | (exp_mod % 10);
                assert_eq!(cpu.a, exp_bcd, "BCD SUB {lhs}-{rhs}-{bin}");
                assert_eq!(cpu.get_flag(flags::C), exp_c, "BCD SUB C {lhs}-{rhs}-{bin}");
                assert_eq!(cpu.get_flag(flags::Z), exp_bcd == 0);
                assert!(cpu.get_flag(flags::N));
                assert!(!cpu.get_flag(flags::H));
            }
        }
    }

    // 3. Edge case: N=1 with invalid BCD digits never modifies C and always clears H
    for f_bits in 0u8..16 {
        let f_in = f_bits << 4;
        for a_in in 0u8..=255 {
            cpu.a = a_in;
            cpu.f = f_in;
            cpu.pc = 0x0300;
            bus.load(0x0300, &[0x27]);
            cpu.step(&mut bus);
            assert!(!cpu.get_flag(flags::H), "DAA must always clear H");
            assert_eq!(cpu.f & flags::N, f_in & flags::N, "DAA must preserve N");
            assert_eq!(cpu.get_flag(flags::Z), cpu.a == 0);
            if (f_in & flags::N) != 0 {
                assert_eq!(
                    cpu.f & flags::C,
                    f_in & flags::C,
                    "DAA with N=1 must never change C"
                );
            }
        }
    }
}

#[test]
fn add_sp_e8_and_ld_hl_sp_e8_exact_flags_and_m_cycles() {
    let mut bus = TraceBus::new();
    let mut cpu = CpuSm83::new();

    // Negative offset -1 (0xFF) from SP = 0x1001 -> 0x1000:
    // Low byte unsigned add: 0x01 + 0xFF = 0x100 (H=1 because 1+15=16>15, C=1 because 1+255=256>255)
    cpu.sp = 0x1001;
    cpu.f = flags::Z | flags::N; // must be cleared!
    cpu.pc = 0x0100;
    bus.load(0x0100, &[0xE8, 0xFF]); // ADD SP, -1
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 16); // 4 M-cycles
    assert_eq!(cpu.sp, 0x1000);
    assert_eq!(cpu.f, flags::H | flags::C);
    assert_eq!(
        bus.ops,
        vec![
            BusOp::Read(0x0100, 0xE8),
            BusOp::Read(0x0101, 0xFF),
            BusOp::Internal(0x0101, 0xFF),
            BusOp::Internal(0x0101, 0xFF),
        ]
    );

    // LD HL, SP-1 from SP = 0x1000 -> HL = 0x0FFF:
    // Low byte unsigned add: 0x00 + 0xFF = 0xFF -> H=0, C=0!
    cpu.f = flags::Z | flags::N | flags::H | flags::C;
    cpu.pc = 0x0100;
    bus.load(0x0100, &[0xF8, 0xFF]); // LD HL, SP-1
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 12); // 3 M-cycles
    assert_eq!(cpu.sp, 0x1000);
    assert_eq!(cpu.hl(), 0x0FFF);
    assert_eq!(cpu.f, 0x00);
    assert_eq!(
        bus.ops,
        vec![
            BusOp::Read(0x0100, 0xF8),
            BusOp::Read(0x0101, 0xFF),
            BusOp::Internal(0x0101, 0xFF),
        ]
    );
}

#[test]
fn accumulator_rotates_clear_z_while_cb_rotates_set_z_and_bit_hl_is_read_only() {
    let mut bus = TraceBus::new();
    let mut cpu = CpuSm83::new();

    // RLCA / RRCA / RLA / RRA with A = 0 must ALWAYS clear Z on SM83.
    for op in [0x07u8, 0x0F, 0x17, 0x1F] {
        cpu.a = 0x00;
        cpu.f = flags::Z | flags::N | flags::H;
        cpu.pc = 0x0100;
        bus.load(0x0100, &[op]);
        assert_eq!(cpu.step(&mut bus), 4);
        assert_eq!(cpu.f, 0x00, "op {op:#04X} must clear Z, N, H");
    }

    // CB RLC A with A = 0 MUST set Z.
    cpu.a = 0x00;
    cpu.f = flags::N | flags::H | flags::C;
    cpu.pc = 0x0100;
    bus.load(0x0100, &[0xCB, 0x07]); // RLC A
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.f, flags::Z);

    // CB SWAP A
    cpu.a = 0x3A;
    cpu.f = flags::C | flags::N | flags::H;
    cpu.pc = 0x0100;
    bus.load(0x0100, &[0xCB, 0x37]); // SWAP A
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.a, 0xA3);
    assert_eq!(cpu.f, 0x00);

    // CB BIT 3, (HL) must be 3 M-cycles (no write-back) and preserve C.
    cpu.set_hl(0xC050);
    cpu.f = flags::C | flags::N;
    cpu.pc = 0x0100;
    bus.ram[0xC050] = 0b0000_0100; // bit 3 is 0
    bus.load(0x0100, &[0xCB, 0x5E]); // BIT 3, (HL)
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 12);
    assert_eq!(cpu.f, flags::Z | flags::H | flags::C);
    assert_eq!(
        bus.ops,
        vec![
            BusOp::Read(0x0100, 0xCB),
            BusOp::Read(0x0101, 0x5E),
            BusOp::Read(0xC050, 0x04),
        ]
    );

    // CCF on SM83 always clears H (unlike Z80) and preserves Z.
    cpu.f = flags::Z | flags::N | flags::H | flags::C;
    cpu.pc = 0x0100;
    bus.load(0x0100, &[0x3F]); // CCF
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.f, flags::Z);
}

// ============================================================================
// 3. Exact Control-Flow Bus Traces, High-RAM, IDU Events, and Illegal Opcodes
// ============================================================================

#[test]
fn control_flow_and_stack_exact_m_cycle_bus_traces() {
    let mut bus = TraceBus::new();
    let mut cpu = CpuSm83::new();

    // CALL u16: 6 M-cycles = [R(op), R(lo), R(hi), Internal, W(SP-1, hi), W(SP-2, lo)]
    cpu.pc = 0x1234;
    cpu.sp = 0xD000;
    bus.load(0x1234, &[0xCD, 0x78, 0x56]); // CALL $5678
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 24);
    assert_eq!(cpu.pc, 0x5678);
    assert_eq!(cpu.sp, 0xCFFE);
    assert_eq!(
        bus.ops,
        vec![
            BusOp::Read(0x1234, 0xCD),
            BusOp::Read(0x1235, 0x78),
            BusOp::Read(0x1236, 0x56),
            BusOp::Internal(0x1236, 0x56),
            BusOp::Write(0xCFFF, 0x12),
            BusOp::Write(0xCFFE, 0x37),
        ]
    );

    // RET NZ not taken: 2 M-cycles = [R(op), Internal]
    cpu.f = flags::Z;
    bus.load(0x5678, &[0xC0]); // RET NZ
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pc, 0x5679);
    assert_eq!(
        bus.ops,
        vec![BusOp::Read(0x5678, 0xC0), BusOp::Internal(0x5678, 0xC0)]
    );

    // RET Z taken: 5 M-cycles = [R(op), Internal, R(lo), R(hi), Internal]
    bus.load(0x5679, &[0xC8]); // RET Z
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 20);
    assert_eq!(cpu.pc, 0x1237);
    assert_eq!(cpu.sp, 0xD000);
    assert_eq!(
        bus.ops,
        vec![
            BusOp::Read(0x5679, 0xC8),
            BusOp::Internal(0x5679, 0xC8),
            BusOp::Read(0xCFFE, 0x37),
            BusOp::Read(0xCFFF, 0x12),
            BusOp::Internal(0xCFFF, 0x12),
        ]
    );

    // PUSH BC: internal cycle BEFORE stack writes (4 M-cycles)
    cpu.set_bc(0xAABB);
    cpu.pc = 0x2000;
    bus.load(0x2000, &[0xC5]); // PUSH BC
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 16);
    assert_eq!(
        bus.ops,
        vec![
            BusOp::Read(0x2000, 0xC5),
            BusOp::Internal(0x2000, 0xC5),
            BusOp::Write(0xCFFF, 0xAA),
            BusOp::Write(0xCFFE, 0xBB),
        ]
    );

    // LD ($C100), SP: 5 M-cycles, little-endian write
    cpu.sp = 0xCAFE;
    cpu.pc = 0x2001;
    bus.load(0x2001, &[0x08, 0x00, 0xC1]);
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 20);
    assert_eq!(bus.ram[0xC100], 0xFE);
    assert_eq!(bus.ram[0xC101], 0xCA);
    assert_eq!(bus.ops.len(), 5);

    // LDH (u8), A and LDH A, (C)
    cpu.a = 0x77;
    cpu.c = 0x42;
    cpu.pc = 0x2010;
    bus.load(0x2010, &[0xE0, 0x42, 0x3E, 0x00, 0xF2]); // LDH ($FF42), A; LD A, 0; LDH A, (C)
    assert_eq!(cpu.step(&mut bus), 12);
    assert_eq!(bus.ram[0xFF42], 0x77);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.a, 0x00);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.a, 0x77);
}

#[test]
fn illegal_opcodes_lock_cpu_until_reset() {
    let illegals = [
        0xD3, 0xDB, 0xDD, 0xE3, 0xE4, 0xEB, 0xEC, 0xED, 0xF4, 0xFC, 0xFD,
    ];
    let mut bus = TraceBus::new();
    for op in illegals {
        let mut cpu = CpuSm83::new();
        cpu.pc = 0x0100;
        bus.load(0x0100, &[op, 0x3C]); // illegal, then INC A
        assert_eq!(cpu.step(&mut bus), 4);
        assert!(cpu.is_jammed(), "opcode {op:#04X} must jam SM83");
        let pc_after = cpu.pc;
        // Subsequent steps consume 1 M-cycle each without advancing PC or executing INC A.
        assert_eq!(cpu.step(&mut bus), 4);
        assert_eq!(cpu.pc, pc_after);
        assert_eq!(cpu.a, 0);
        // Reset clears jam.
        cpu.power_on();
        assert!(!cpu.is_jammed());
    }
}

// ============================================================================
// 4. EI 1-Instruction Delay, HALT, HALT Bug, EI;HALT, and 5-M-Cycle IE-Push
// ============================================================================

#[test]
fn ei_one_instruction_delay_and_di_cancellation_and_ei_ei() {
    let mut bus = TraceBus::with_mmio_irqs();
    let mut cpu = CpuSm83::new();

    // Case 1: EI ; INC A ; INC B with VBlank already pending -> INC A runs, then VBlank fires before INC B!
    bus.ie = interrupts::VBLANK;
    bus.if_reg = interrupts::VBLANK;
    cpu.pc = 0x0150;
    cpu.sp = 0xFFFE;
    bus.load(0x0150, &[0xFB, 0x3C, 0x04]); // EI; INC A; INC B
    assert_eq!(cpu.step(&mut bus), 4); // EI -> ei_delay=true, ime=false
    assert!(!cpu.ime);
    assert!(cpu.ei_delay);

    assert_eq!(cpu.step(&mut bus), 4); // INC A runs! After INC A, ime becomes true
    assert_eq!(cpu.a, 1);
    assert_eq!(cpu.b, 0);
    assert!(cpu.ime);
    assert!(!cpu.ei_delay);

    // Next step dispatches VBlank (5 M-cycles = 20 T-cycles) before INC B!
    bus.clear_trace();
    assert_eq!(cpu.step(&mut bus), 20);
    assert_eq!(cpu.pc, vectors::VBLANK);
    assert_eq!(cpu.sp, 0xFFFC);
    assert_eq!(cpu.b, 0);
    assert!(!cpu.ime);
    assert_eq!(bus.if_reg, 0);
    assert_eq!(
        u16::from_le_bytes([bus.ram[0xFFFC], bus.ram[0xFFFD]]),
        0x0152
    );
    assert_eq!(
        bus.ops,
        vec![
            BusOp::Internal(0x0151, 0x3C),
            BusOp::Internal(0x0151, 0x3C),
            BusOp::Write(0xFFFD, 0x01),
            BusOp::Write(0xFFFC, 0x52),
            BusOp::Internal(0xFFFC, 0x52),
        ]
    );

    // Case 2: EI ; DI ; INC B with VBlank pending -> DI cancels EI delay, IRQ never fires!
    bus.if_reg = interrupts::VBLANK;
    cpu.pc = 0x0160;
    cpu.ime = false;
    cpu.ei_delay = false;
    bus.load(0x0160, &[0xFB, 0xF3, 0x04]); // EI; DI; INC B
    assert_eq!(cpu.step(&mut bus), 4); // EI
    assert_eq!(cpu.step(&mut bus), 4); // DI
    assert!(!cpu.ime);
    assert!(!cpu.ei_delay);
    assert_eq!(cpu.step(&mut bus), 4); // INC B executes normally
    assert_eq!(cpu.b, 1);
    assert_eq!(cpu.pc, 0x0163);

    // Case 3: EI ; EI ; INC B with VBlank pending -> IRQ fires BEFORE INC B (Mooneye ei_sequence)!
    bus.if_reg = interrupts::VBLANK;
    cpu.pc = 0x0170;
    cpu.b = 0;
    bus.load(0x0170, &[0xFB, 0xFB, 0x04]); // EI; EI; INC B
    assert_eq!(cpu.step(&mut bus), 4); // EI #1
    assert_eq!(cpu.step(&mut bus), 4); // EI #2 -> promotes IME=true from EI #1!
    assert!(cpu.ime);
    assert_eq!(cpu.step(&mut bus), 20); // VBlank fires BEFORE INC B!
    assert_eq!(cpu.pc, vectors::VBLANK);
    assert_eq!(cpu.b, 0);
}

#[test]
fn halt_normal_halt_bug_and_ei_halt_pending_irq_quirk() {
    let mut bus = TraceBus::with_mmio_irqs();
    let mut cpu = CpuSm83::new();

    // 1. Normal HALT with IME = 1: stalls 1 M-cycle/step until IRQ arrives, pushes PC after HALT.
    bus.ie = interrupts::TIMER;
    bus.if_reg = 0;
    cpu.ime = true;
    cpu.pc = 0x0200;
    cpu.sp = 0xFFFE;
    bus.load(0x0200, &[0x76, 0x00]); // HALT; NOP
    assert_eq!(cpu.step(&mut bus), 4); // HALT
    assert!(cpu.is_halted());
    assert_eq!(cpu.pc, 0x0201);
    assert_eq!(cpu.step(&mut bus), 4); // idle while halted
    assert!(cpu.is_halted());

    // Raise Timer IRQ -> wakes and dispatches Timer ($0050), pushing $0201
    bus.if_reg = interrupts::TIMER;
    assert_eq!(cpu.step(&mut bus), 20);
    assert!(!cpu.is_halted());
    assert_eq!(cpu.pc, vectors::TIMER);
    assert_eq!(
        u16::from_le_bytes([bus.ram[0xFFFC], bus.ram[0xFFFD]]),
        0x0201
    );

    // 2. Normal HALT with IME = 0 and no pending IRQ: wakes when IRQ rises without servicing ISR.
    bus.if_reg = 0;
    cpu.ime = false;
    cpu.c = 0;
    cpu.pc = 0x0210;
    bus.load(0x0210, &[0x76, 0x0C]); // HALT; INC C
    assert_eq!(cpu.step(&mut bus), 4); // enters HALT
    assert!(cpu.is_halted());
    assert_eq!(cpu.step(&mut bus), 4); // stays halted
    bus.if_reg = interrupts::TIMER;
    assert_eq!(cpu.step(&mut bus), 4); // wakes and executes INC C once!
    assert!(!cpu.is_halted());
    assert_eq!(cpu.c, 1);
    assert_eq!(cpu.pc, 0x0212);
    assert_eq!(bus.if_reg, interrupts::TIMER); // IF NOT cleared

    // 3. HALT BUG (IME = 0, pending IRQ != 0): next opcode byte fetched twice!
    // 3a) Followed by 1-byte INC C -> C increments TWICE!
    cpu.ime = false;
    cpu.c = 0;
    cpu.pc = 0x0220;
    bus.load(0x0220, &[0x76, 0x0C]); // HALT; INC C
    assert_eq!(cpu.step(&mut bus), 4); // HALT triggers halt_bug
    assert!(!cpu.is_halted());
    assert!(cpu.halt_bug);
    assert_eq!(cpu.step(&mut bus), 4); // 1st INC C (PC fails to increment!)
    assert_eq!(cpu.c, 1);
    assert_eq!(cpu.pc, 0x0221);
    assert_eq!(cpu.step(&mut bus), 4); // 2nd INC C (PC now advances to 0x0222)
    assert_eq!(cpu.c, 2);
    assert_eq!(cpu.pc, 0x0222);

    // 3b) Followed by 2-byte LD A, $42 (3E 42) -> reads 0x3E as immediate, then executes 0x42 (LD B, D)!
    cpu.a = 0;
    cpu.b = 0;
    cpu.d = 0x99;
    cpu.pc = 0x0230;
    bus.load(0x0230, &[0x76, 0x3E, 0x42]); // HALT; LD A, $42
    assert_eq!(cpu.step(&mut bus), 4); // HALT triggers halt_bug
    assert_eq!(cpu.step(&mut bus), 8); // LD A, $3E (PC stalled on 0x3E!)
    assert_eq!(cpu.a, 0x3E);
    assert_eq!(cpu.pc, 0x0232);
    assert_eq!(cpu.step(&mut bus), 4); // Executes $42 = LD B, D!
    assert_eq!(cpu.b, 0x99);

    // 3c) Followed by CB 00 -> fetches 0xCB twice, executing CB CB (SET 1, E)!
    cpu.e = 0x00;
    cpu.pc = 0x0234;
    bus.load(0x0234, &[0x76, 0xCB, 0x00]); // HALT; RLC B
    assert_eq!(cpu.step(&mut bus), 4); // HALT triggers halt_bug
    assert_eq!(cpu.step(&mut bus), 8); // CB CB -> SET 1, E!
    assert_eq!(cpu.e, 0x02);
    assert_eq!(cpu.pc, 0x0236);

    // 3d) Followed by RST $38 (0xFF) -> pushes address of RST itself ($0239), not $023A!
    cpu.pc = 0x0238;
    cpu.sp = 0xFFFE;
    bus.load(0x0238, &[0x76, 0xFF]); // HALT; RST $38
    assert_eq!(cpu.step(&mut bus), 4); // HALT triggers halt_bug
    assert_eq!(cpu.step(&mut bus), 16); // RST $38
    assert_eq!(cpu.pc, 0x0038);
    assert_eq!(
        u16::from_le_bytes([bus.ram[0xFFFC], bus.ram[0xFFFD]]),
        0x0239
    );

    // 4. EI ; HALT with pending IRQ: dispatches ISR with return address = HALT itself!
    bus.ie = interrupts::VBLANK;
    bus.if_reg = interrupts::VBLANK;
    cpu.ime = false;
    cpu.ei_delay = false;
    cpu.pc = 0x0240;
    cpu.sp = 0xFFFE;
    bus.load(0x0240, &[0xFB, 0x76, 0x00]); // EI; HALT; NOP
    bus.load(vectors::VBLANK, &[0xD9]); // RETI
    assert_eq!(cpu.step(&mut bus), 4); // EI
    assert_eq!(cpu.step(&mut bus), 4); // HALT -> promotes IME, backs PC up to 0x0241 (HALT)
    assert!(cpu.ime);
    assert_eq!(cpu.pc, 0x0241);
    assert_eq!(cpu.step(&mut bus), 20); // VBlank ISR pushed 0x0241!
    assert_eq!(cpu.pc, vectors::VBLANK);
    assert_eq!(
        u16::from_le_bytes([bus.ram[0xFFFC], bus.ram[0xFFFD]]),
        0x0241
    );
    assert_eq!(cpu.step(&mut bus), 16); // RETI returns to HALT at 0x0241 with IME=1
    assert_eq!(cpu.pc, 0x0241);
    assert!(cpu.ime);
    assert_eq!(cpu.step(&mut bus), 4); // HALT now enters halted state cleanly (IF=0)
    assert!(cpu.is_halted());
}

#[test]
fn interrupt_priority_and_ie_push_mid_dispatch_cancel_quirks() {
    // Verify hardware priority: VBlank(0) > STAT(1) > Timer(2) > Serial(3) > Joypad(4).
    let expected_vecs = [
        (interrupts::VBLANK, vectors::VBLANK),
        (interrupts::STAT, vectors::STAT),
        (interrupts::TIMER, vectors::TIMER),
        (interrupts::SERIAL, vectors::SERIAL),
        (interrupts::JOYPAD, vectors::JOYPAD),
    ];
    let mut bus = TraceBus::with_mmio_irqs();
    let mut cpu = CpuSm83::new();
    bus.ie = interrupts::ALL;
    bus.if_reg = interrupts::ALL;
    for &(mask, vec_addr) in &expected_vecs {
        cpu.ime = true;
        cpu.pc = 0x1000;
        cpu.sp = 0xFFFE;
        assert_eq!(cpu.step(&mut bus), 20);
        assert_eq!(cpu.pc, vec_addr);
        assert_eq!(bus.if_reg & mask, 0);
    }

    // Mooneye ie_push Case 1: SP = 0x0000, PC = 0x0080.
    // Upper byte push writes PC_hi (0x00) to 0xFFFF (IE), cancelling the VBlank interrupt!
    // Must push PC_lo (0x80) to 0xFFFE, leave IF untouched, clear IME, and jump to $0000.
    bus.ie = interrupts::VBLANK;
    bus.if_reg = interrupts::VBLANK;
    cpu.ime = true;
    cpu.pc = 0x0080;
    cpu.sp = 0x0000;
    assert_eq!(cpu.step(&mut bus), 20);
    assert_eq!(bus.ie, 0x00);
    assert_eq!(bus.ram[0xFFFE], 0x80);
    assert_eq!(cpu.sp, 0xFFFE);
    assert_eq!(cpu.pc, vectors::CANCELLED);
    assert!(!cpu.ime);
    assert_eq!(
        bus.if_reg,
        interrupts::VBLANK,
        "cancelled IRQ must NOT clear IF"
    );

    // Mooneye ie_push Case 2: SP = 0x0000, PC = 0x0480.
    // VBlank and Timer both pending in IF; IE initially enables only VBlank.
    // Upper byte push writes 0x04 (Timer mask!) to 0xFFFF (IE) -> dispatches Timer ($0050)
    // and clears Timer (NOT VBlank) in IF!
    bus.ie = interrupts::VBLANK;
    bus.if_reg = interrupts::VBLANK | interrupts::TIMER;
    cpu.ime = true;
    cpu.pc = 0x0480;
    cpu.sp = 0x0000;
    assert_eq!(cpu.step(&mut bus), 20);
    assert_eq!(bus.ie, interrupts::TIMER);
    assert_eq!(cpu.pc, vectors::TIMER);
    assert_eq!(bus.if_reg, interrupts::VBLANK);

    // Mooneye ie_push Case 3: SP = 0x0001, PC = 0x1200.
    // Upper byte push writes 0x12 to 0x0000 (not IE); lower byte push writes 0x00 to 0xFFFF (IE).
    // Because vector was latched AFTER upper byte push (M3), dispatch is NOT cancelled!
    bus.ie = interrupts::VBLANK;
    bus.if_reg = interrupts::VBLANK;
    cpu.ime = true;
    cpu.pc = 0x1200;
    cpu.sp = 0x0001;
    assert_eq!(cpu.step(&mut bus), 20);
    assert_eq!(bus.ie, 0x00);
    assert_eq!(cpu.sp, 0xFFFF);
    assert_eq!(cpu.pc, vectors::VBLANK);
    assert_eq!(bus.if_reg, 0x00);
}

// ============================================================================
// 5. STOP & CGB Double-Speed (KEY1) Handshake
// ============================================================================

#[test]
fn stop_dmg_low_power_and_cgb_double_speed_switch() {
    let mut bus = TraceBus::new();
    let mut cpu = CpuSm83::new_dmg_post_boot();

    // 1. DMG STOP with skip byte -> sleeps until joypad wake
    bus.stop_outcome = StopOutcome::EnterStopSkipByte;
    bus.load(0x0100, &[0x10, 0x00, 0x3C]); // STOP 0; INC A
    assert_eq!(cpu.step(&mut bus), 4);
    assert!(cpu.is_stopped());
    assert_eq!(cpu.pc, 0x0102);
    assert_eq!(cpu.step(&mut bus), 4); // stays stopped
    assert!(cpu.is_stopped());

    bus.stop_wake = true;
    assert_eq!(cpu.step(&mut bus), 4); // wakes and executes INC A
    assert!(!cpu.is_stopped());
    assert_eq!(cpu.a, 0x02);

    // 2. CGB KEY1 double-speed switch (2050 M-cycle stabilization stall)
    let mut cgb = CpuSm83::new_cgb_post_boot();
    assert!(!cgb.double_speed);
    assert_eq!(cgb.clock_hz(), DMG_CLOCK_HZ);
    assert_eq!(cgb.dot_cycles_per_m_cycle(), 4);

    bus.stop_outcome = StopOutcome::SpeedSwitch {
        skip_byte: true,
        stall_m_cycles: CGB_SPEED_SWITCH_M_CYCLES,
    };
    bus.speed_changes.clear();
    bus.load(0x0100, &[0x10, 0x00, 0x3C, 0x10, 0x00]); // STOP 0; INC A; STOP 0
    assert_eq!(cgb.step(&mut bus), 4);
    assert!(!cgb.is_stopped());
    assert!(cgb.is_switching_speed());
    assert_eq!(cgb.pc, 0x0102);

    // Tick out all 2050 stabilization M-cycles (1 M-cycle per step)
    for i in 0..CGB_SPEED_SWITCH_M_CYCLES {
        assert!(cgb.is_switching_speed(), "expected stall at cycle {i}");
        assert!(!cgb.double_speed);
        assert_eq!(cgb.step(&mut bus), 4);
    }
    assert!(!cgb.is_switching_speed());
    assert!(cgb.double_speed);
    assert_eq!(cgb.clock_hz(), CGB_DOUBLE_SPEED_CLOCK_HZ);
    assert_eq!(cgb.dot_cycles_per_m_cycle(), 2);
    assert_eq!(bus.speed_changes, vec![true]);

    // Next instruction runs at double speed
    assert_eq!(cgb.step(&mut bus), 4); // INC A
    assert_eq!(cgb.a, 0x12);

    // Second STOP switches back to normal speed (with 0-stall fast option)
    bus.stop_outcome = StopOutcome::SpeedSwitch {
        skip_byte: true,
        stall_m_cycles: 0,
    };
    assert_eq!(cgb.step(&mut bus), 4);
    assert!(!cgb.double_speed);
    assert_eq!(cgb.clock_hz(), DMG_CLOCK_HZ);
    assert_eq!(bus.speed_changes, vec![true, false]);

    // 3. STOP EnterHaltSkipByte and Continue outcomes
    let mut cpu2 = CpuSm83::new();
    cpu2.pc = 0x0300;
    bus.load(0x0300, &[0x10, 0x00, 0x10, 0x3C]);
    bus.stop_outcome = StopOutcome::EnterHaltSkipByte;
    assert_eq!(cpu2.step(&mut bus), 4);
    assert!(cpu2.is_halted());
    assert!(!cpu2.is_stopped());
    assert_eq!(cpu2.pc, 0x0302);

    cpu2.halted = false;
    bus.stop_outcome = StopOutcome::Continue;
    assert_eq!(cpu2.step(&mut bus), 4);
    assert!(!cpu2.is_halted());
    assert!(!cpu2.is_stopped());
    assert_eq!(cpu2.pc, 0x0303);
    assert_eq!(cpu2.step(&mut bus), 4); // INC A
    assert_eq!(cpu2.a, 1);
}

#[test]
fn reti_enables_ime_immediately_and_idu_and_run_cycles_work() {
    let mut bus = TraceBus::with_mmio_irqs();
    let mut cpu = CpuSm83::new();

    // RETI enables IME immediately (no 1-instruction delay): pending IRQ fires on very next step.
    bus.ie = interrupts::STAT;
    bus.if_reg = interrupts::STAT;
    cpu.ime = false;
    cpu.pc = 0x0400;
    cpu.sp = 0xFFFC;
    bus.load(0x0400, &[0xD9]); // RETI
    bus.load(0xFFFC, &[0x50, 0x05]); // return to $0550
    bus.load(0x0550, &[0x3C]); // INC A (must NOT run before STAT ISR!)
    assert_eq!(cpu.step(&mut bus), 16);
    assert_eq!(cpu.pc, 0x0550);
    assert!(cpu.ime);
    assert_eq!(cpu.step(&mut bus), 20); // STAT ISR immediately!
    assert_eq!(cpu.pc, vectors::STAT);
    assert_eq!(cpu.a, 0);

    // IDU hooks fire on 16-bit INC/DEC and HL+/HL- accesses (DMG OAM bug hook).
    let mut cpu2 = CpuSm83::new();
    cpu2.pc = 0x0600;
    cpu2.set_hl(0xFE10);
    bus.load(0x0600, &[0x23, 0x22, 0x3A]); // INC HL; LD (HL+), A; LD A, (HL-)
    bus.clear_trace();
    let elapsed = cpu2.run_cycles(&mut bus, 24);
    assert_eq!(elapsed, 24);
    assert_eq!(cpu2.m_cycles(), 6);
    assert_eq!(bus.idu_events, vec![0xFE10, 0xFE11, 0xFE12]);
}

#[cfg(feature = "serde")]
#[test]
fn serde_traits_implemented_on_all_public_state_types() {
    fn assert_serde<T: serde::Serialize + serde::de::DeserializeOwned>() {}
    assert_serde::<CpuSm83>();
    assert_serde::<HardwareModel>();
    assert_serde::<StopOutcome>();
    assert_serde::<OpcodeSpace>();
    assert_serde::<wasmulator_cpu_sm83::DisassembledInstruction>();
    assert_serde::<wasmulator_cpu_sm83::CpuSm83Trace>();
}

// ============================================================================
// 6. Disassembler, Tracing, and Deterministic SaveState Round-Trip
// ============================================================================

#[test]
fn disassembler_covers_all_512_opcodes_without_side_effects() {
    let mut illegal_count = 0usize;
    for op in 0u8..=255 {
        let dis = disassemble_bytes(0x1000, [op, 0x34, 0x12]);
        assert!((1..=3).contains(&dis.len));
        let text = dis.format_text();
        assert!(!text.is_empty());
        if op == 0xCB {
            assert_eq!(dis.space, OpcodeSpace::Cb);
            assert_eq!(dis.len, 2);
        } else {
            assert_eq!(dis.space, OpcodeSpace::Main);
        }
        if !dis.official {
            illegal_count += 1;
            assert!(text.starts_with("*ILLEGAL"));
        }
    }
    assert_eq!(illegal_count, 11);

    for cb_op in 0u8..=255 {
        let dis = disassemble_bytes(0x2000, [0xCB, cb_op, 0x00]);
        assert_eq!(dis.space, OpcodeSpace::Cb);
        assert_eq!(dis.len, 2);
        assert!(dis.official);
        assert!(!dis.format_text().is_empty());
    }

    // Spot-check key SM83 mnemonics via side-effect-free disassemble_at
    let mut bus = TraceBus::new();
    bus.load(
        0x0100,
        &[
            0x21, 0x00, 0xC0, // LD HL, $C000
            0x22, // LD (HL+), A
            0xE0, 0x40, // LDH ($FF40), A
            0xE8, 0xFC, // ADD SP, -$04
            0xF8, 0x08, // LD HL, SP+$08
            0x20, 0xFE, // JR NZ, $010A
            0xCB, 0x36, // SWAP (HL)
            0xCB, 0x7E, // BIT 7, (HL)
        ],
    );
    bus.clear_trace();

    let d0 = disassemble_at(&bus, 0x0100);
    assert_eq!(d0.format_text(), "LD HL, $C000");
    assert_eq!(disassemble_at(&bus, 0x0103).format_text(), "LD (HL+), A");
    assert_eq!(disassemble_at(&bus, 0x0104).format_text(), "LDH ($FF40), A");
    assert_eq!(disassemble_at(&bus, 0x0106).format_text(), "ADD SP, -$04");
    assert_eq!(disassemble_at(&bus, 0x0108).format_text(), "LD HL, SP+$08");
    assert_eq!(disassemble_at(&bus, 0x010A).format_text(), "JR NZ, $010A");
    assert_eq!(disassemble_at(&bus, 0x010C).format_text(), "SWAP (HL)");
    assert_eq!(disassemble_at(&bus, 0x010E).format_text(), "BIT 7, (HL)");

    // Disassembly must NEVER perform bus reads/writes
    assert!(bus.ops.is_empty());

    // Verify step_with_trace captures pre-execution state cleanly
    let mut cpu = CpuSm83::new_dmg_post_boot();
    let (t_cyc, trace) = cpu.step_with_trace(&mut bus);
    assert_eq!(t_cyc, 12);
    assert_eq!(trace.pc, 0x0100);
    assert_eq!(trace.len, 3);
    assert_eq!(trace.bytes, [0x21, 0x00, 0xC0]);
    assert_eq!(trace.hl, 0x014D);
    assert_eq!(cpu.hl(), 0xC000);
}

#[test]
fn savestate_binary_roundtrip_is_bit_exact() {
    let mut cpu = CpuSm83::new_cgb_post_boot();
    cpu.a = 0xDE;
    cpu.set_f(0xA0);
    cpu.set_bc(0x1234);
    cpu.set_de(0x5678);
    cpu.set_hl(0x9ABC);
    cpu.sp = 0xDFEE;
    cpu.pc = 0x4321;
    cpu.ime = true;
    cpu.ei_delay = true;
    cpu.halted = false;
    cpu.halt_bug = true;
    cpu.stopped = false;
    cpu.double_speed = true;
    cpu.speed_switch_remaining = 1234;
    cpu.jammed = false;
    cpu.cycles = 987_654_320;

    let bytes: [u8; CPU_SM83_STATE_BYTES] = cpu.to_bytes();
    let restored = CpuSm83::from_bytes(&bytes);
    assert_eq!(cpu, restored);
    assert_eq!(restored.to_bytes(), bytes);
}

// ============================================================================
// 7. SingleStepTests/sm83 JSON Vector Harness (zero external dev-dependencies)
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
    fn as_opt_u16(&self) -> Option<u16> {
        match self {
            JsonVal::Num(n) => Some(*n as u16),
            JsonVal::Null => None,
            _ => panic!("expected JSON number or null"),
        }
    }
    fn as_u8(&self) -> u8 {
        self.as_u16() as u8
    }
    fn as_opt_u8(&self) -> Option<u8> {
        self.as_opt_u16().map(|v| v as u8)
    }
    fn as_str(&self) -> &str {
        match self {
            JsonVal::Str(s) => s,
            _ => panic!("expected JSON string"),
        }
    }
    fn opt_field(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj().iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn field(&self, key: &str) -> &JsonVal {
        self.opt_field(key)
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
            }
            s.push(self.bytes[self.pos] as char);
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

fn find_single_step_sm83_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("WASMULATOR_SM83_TESTS_DIR") {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            let v1 = p.join("v1");
            return Some(if v1.is_dir() { v1 } else { p });
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        "../../../local/test-suites/gb/single-step-sm83/v1",
        "../../../local/test-suites/gb/single-step-sm83",
        "../../../local/test-suites/single-step-sm83/v1",
    ];
    for rel in candidates {
        let p = manifest_dir.join(rel);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

/// Run all `SingleStepTests/sm83` test cases in a JSON payload, verifying initial/final
/// registers, RAM state, IME/EI state, AND exact per-M-cycle bus traces (`r-m`, `-wm`, `---`).
fn run_single_step_sm83_json(json_text: &str, max_cases: usize) -> (usize, usize) {
    let root = JsonParser::new(json_text).parse_val();
    let cases = root.as_arr();

    let mut bus = TraceBus::new();
    let mut ran_cases = 0usize;
    let mut ran_cycles = 0usize;

    for case in cases.iter().take(max_cases) {
        let name = case.field("name").as_str();
        let init = case.field("initial");
        let fin = case.field("final");
        let expected_cycles = case.field("cycles").as_arr();

        let mut cpu = CpuSm83::new();
        cpu.pc = init.field("pc").as_u16();
        cpu.sp = init.field("sp").as_u16();
        cpu.a = init.field("a").as_u8();
        cpu.f = init.field("f").as_u8();
        cpu.b = init.field("b").as_u8();
        cpu.c = init.field("c").as_u8();
        cpu.d = init.field("d").as_u8();
        cpu.e = init.field("e").as_u8();
        cpu.h = init.field("h").as_u8();
        cpu.l = init.field("l").as_u8();
        cpu.ime = init.field("ime").as_u8() != 0;
        cpu.ei_delay = init.opt_field("ei").is_some_and(|v| v.as_u8() != 0);

        for entry in init.field("ram").as_arr() {
            let pair = entry.as_arr();
            bus.ram[pair[0].as_u16() as usize] = pair[1].as_u8();
        }

        bus.clear_trace();
        let mut total_m = usize::from(cpu.step_m_cycles(&mut bus));

        // `10.json` (STOP) and `76.json` (HALT) record 2 post-halt/post-stop idle M-cycles
        // after the 1-M-cycle instruction fetch.
        while (cpu.is_halted() || cpu.is_stopped()) && total_m < expected_cycles.len() {
            total_m += usize::from(cpu.step_m_cycles(&mut bus));
        }

        assert_eq!(
            total_m,
            expected_cycles.len(),
            "M-cycle count mismatch on {name}: got {total_m}, expected {}",
            expected_cycles.len()
        );
        assert_eq!(
            bus.ops.len(),
            expected_cycles.len(),
            "bus trace length mismatch on {name}"
        );

        // Verify every single M-cycle's bus signals, address, and data byte.
        for (idx, exp_cyc) in expected_cycles.iter().enumerate() {
            let tuple = exp_cyc.as_arr();
            let exp_addr = tuple[0].as_opt_u16();
            let exp_val = tuple[1].as_opt_u8();
            let exp_sig = tuple[2].as_str();
            let actual = bus.ops[idx];

            match exp_sig {
                "r-m" => match actual {
                    BusOp::Read(addr, val) => {
                        if let Some(ea) = exp_addr {
                            assert_eq!(
                                addr, ea,
                                "M-cycle {idx} read addr mismatch on {name}: got {addr:#06X}, expected {ea:#06X}"
                            );
                        }
                        if let Some(ev) = exp_val {
                            assert_eq!(
                                val, ev,
                                "M-cycle {idx} read val mismatch on {name}: got {val:#04X}, expected {ev:#04X}"
                            );
                        }
                    }
                    other => panic!(
                        "M-cycle {idx} kind mismatch on {name}: expected read (r-m), got {other:?}"
                    ),
                },
                "-wm" | "w-m" => match actual {
                    BusOp::Write(addr, val) => {
                        if let Some(ea) = exp_addr {
                            assert_eq!(
                                addr, ea,
                                "M-cycle {idx} write addr mismatch on {name}: got {addr:#06X}, expected {ea:#06X}"
                            );
                        }
                        if let Some(ev) = exp_val {
                            assert_eq!(
                                val, ev,
                                "M-cycle {idx} write val mismatch on {name}: got {val:#04X}, expected {ev:#04X}"
                            );
                        }
                    }
                    other => panic!(
                        "M-cycle {idx} kind mismatch on {name}: expected write ({exp_sig}), got {other:?}"
                    ),
                },
                "---" => match actual {
                    BusOp::Internal(addr, val) => {
                        if let Some(ea) = exp_addr {
                            assert_eq!(
                                addr, ea,
                                "M-cycle {idx} internal held addr mismatch on {name}: got {addr:#06X}, expected {ea:#06X}"
                            );
                        }
                        if let Some(ev) = exp_val {
                            assert_eq!(
                                val, ev,
                                "M-cycle {idx} internal held val mismatch on {name}: got {val:#04X}, expected {ev:#04X}"
                            );
                        }
                    }
                    other => panic!(
                        "M-cycle {idx} kind mismatch on {name}: expected internal (---), got {other:?}"
                    ),
                },
                other => panic!("unexpected SingleStepTests/sm83 cycle signal '{other}' on {name}"),
            }
        }

        // Verify all final CPU registers
        assert_eq!(cpu.pc, fin.field("pc").as_u16(), "PC mismatch on {name}");
        assert_eq!(cpu.sp, fin.field("sp").as_u16(), "SP mismatch on {name}");
        assert_eq!(cpu.a, fin.field("a").as_u8(), "A mismatch on {name}");
        assert_eq!(
            cpu.f,
            fin.field("f").as_u8(),
            "F mismatch on {name}: actual={:#04X}, expected={:#04X}",
            cpu.f,
            fin.field("f").as_u8()
        );
        assert_eq!(cpu.b, fin.field("b").as_u8(), "B mismatch on {name}");
        assert_eq!(cpu.c, fin.field("c").as_u8(), "C mismatch on {name}");
        assert_eq!(cpu.d, fin.field("d").as_u8(), "D mismatch on {name}");
        assert_eq!(cpu.e, fin.field("e").as_u8(), "E mismatch on {name}");
        assert_eq!(cpu.h, fin.field("h").as_u8(), "H mismatch on {name}");
        assert_eq!(cpu.l, fin.field("l").as_u8(), "L mismatch on {name}");
        assert_eq!(
            u8::from(cpu.ime),
            fin.field("ime").as_u8(),
            "IME mismatch on {name}"
        );
        if let Some(fin_ei) = fin.opt_field("ei") {
            assert_eq!(
                u8::from(cpu.ei_delay),
                fin_ei.as_u8(),
                "EI delay mismatch on {name}"
            );
        }

        // Verify all final RAM entries
        for entry in fin.field("ram").as_arr() {
            let pair = entry.as_arr();
            let addr = pair[0].as_u16();
            let val = pair[1].as_u8();
            assert_eq!(
                bus.ram[addr as usize], val,
                "RAM[{addr:#06X}] mismatch on {name}"
            );
        }

        ran_cases += 1;
        ran_cycles += expected_cycles.len();
    }

    (ran_cases, ran_cycles)
}

#[test]
fn single_step_sm83_json_harness_self_test() {
    // Clean-room synthetic vectors matching SingleStepTests/sm83 v1 JSON schema:
    // 1) CALL $5678 (0xCD, 6 M-cycles)
    // 2) CB RLC (HL) (0xCB 0x06, 4 M-cycles)
    // 3) EI (0xFB, 1 M-cycle, sets final.ei = 1)
    // 4) HALT (0x76, 1 fetch + 2 idle M-cycles)
    let sample = r#"[
      {
        "name": "CD synthetic",
        "initial": {
          "pc": 4096, "sp": 53248, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 128,
          "h": 6, "l": 7, "ime": 1, "ie": 0,
          "ram": [[4096, 205], [4097, 120], [4098, 86], [53246, 0], [53247, 0]]
        },
        "final": {
          "pc": 22136, "sp": 53246, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 128,
          "h": 6, "l": 7, "ime": 1,
          "ram": [[4096, 205], [4097, 120], [4098, 86], [53246, 3], [53247, 16]]
        },
        "cycles": [
          [4096, 205, "r-m"], [4097, 120, "r-m"], [4098, 86, "r-m"],
          [4098, 86, "---"], [53247, 16, "-wm"], [53246, 3, "-wm"]
        ]
      },
      {
        "name": "CB 06 synthetic",
        "initial": {
          "pc": 8192, "sp": 65534, "a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 96,
          "h": 192, "l": 16, "ime": 0, "ie": 0,
          "ram": [[8192, 203], [8193, 6], [49168, 129]]
        },
        "final": {
          "pc": 8194, "sp": 65534, "a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 16,
          "h": 192, "l": 16, "ime": 0,
          "ram": [[8192, 203], [8193, 6], [49168, 3]]
        },
        "cycles": [
          [8192, 203, "r-m"], [8193, 6, "r-m"], [49168, 129, "r-m"], [49168, 3, "-wm"]
        ]
      },
      {
        "name": "FB synthetic",
        "initial": {
          "pc": 12288, "sp": 65534, "a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0,
          "h": 0, "l": 0, "ime": 0, "ie": 0,
          "ram": [[12288, 251]]
        },
        "final": {
          "pc": 12289, "sp": 65534, "a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0,
          "h": 0, "l": 0, "ime": 0, "ei": 1,
          "ram": [[12288, 251]]
        },
        "cycles": [
          [12288, 251, "r-m"]
        ]
      },
      {
        "name": "76 synthetic",
        "initial": {
          "pc": 16384, "sp": 65534, "a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0,
          "h": 0, "l": 0, "ime": 0, "ie": 0,
          "ram": [[16384, 118]]
        },
        "final": {
          "pc": 16385, "sp": 65534, "a": 0, "b": 0, "c": 0, "d": 0, "e": 0, "f": 0,
          "h": 0, "l": 0, "ime": 0,
          "ram": [[16384, 118]]
        },
        "cycles": [
          [16384, 118, "r-m"], [16384, 118, "---"], [16384, 118, "---"]
        ]
      }
    ]"#;
    let (cases, cycles) = run_single_step_sm83_json(sample, 100);
    assert_eq!(cases, 4);
    assert_eq!(cycles, 14);
}

#[test]
fn single_step_tests_sm83_if_present() {
    let Some(dir) = find_single_step_sm83_dir() else {
        // Optional external vectors under git-ignored `local/test-suites/` not yet fetched.
        return;
    };

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read SingleStepTests/sm83 directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    entries.sort();

    let file_count = entries.len();
    let mut total_cases = 0usize;
    let mut total_cycles = 0usize;
    for path in entries {
        let text = std::fs::read_to_string(&path).expect("read SingleStepTests/sm83 JSON file");
        let (cases, cycles) = run_single_step_sm83_json(&text, usize::MAX);
        total_cases += cases;
        total_cycles += cycles;
    }
    println!(
        "SingleStepTests/sm83: passed {total_cases} vectors ({total_cycles} verified M-cycles) across {file_count} files"
    );
    assert!(
        total_cases > 0,
        "SingleStepTests/sm83 directory contained no JSON files"
    );
}
