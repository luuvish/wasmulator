// SPDX-License-Identifier: MIT
//! Comprehensive unit tests and `SingleStepTests/65x02/wdc65c02` vector harness
//! for `wasmulator-cpu-huc6280`.

use std::path::{Path, PathBuf};

use wasmulator_cpu_huc6280::{
    disassemble_at, disassemble_bytes, flags, irq, vdc_ports, vectors, AddressingMode, BusHuC6280,
    CpuHuC6280, CPU_HUC6280_STATE_BYTES, HARDWARE_BANK, HARDWARE_BANK_PHYS_BASE,
    HIGH_SPEED_CLOCK_HZ, HIGH_SPEED_MASTER_DIVIDER, LOW_SPEED_CLOCK_HZ, LOW_SPEED_MASTER_DIVIDER,
    OPCODE_TABLE, TIMER_PRESCALER_PERIOD,
};

// ============================================================================
// Reusable 2 MiB Physical Bus for Tests
// ============================================================================

struct TestBus {
    /// Full 21-bit physical address space (2 MiB = 256 x 8 KiB banks).
    mem: Vec<u8>,
    /// Recorded direct VDC writes `(port, val)` from `ST0`/`ST1`/`ST2`.
    vdc_writes: Vec<(u16, u8)>,
    /// Recorded `on_mpr_changed(slot, bank)` callbacks.
    mpr_events: Vec<(u8, u8)>,
    /// Recorded `on_speed_changed(high_speed)` callbacks.
    speed_events: Vec<bool>,
    /// Pull-style external `IRQ1` / `IRQ2` lines.
    ext_irq1: bool,
    ext_irq2: bool,
    /// Counter for `read` calls (to verify `peek` / disassembler is side-effect-free).
    read_count: usize,
    /// Accumulated `(cpu_cycles, master_cycles)` delivered to `on_cycles`.
    total_cpu_cycles_cb: u64,
    total_master_cycles_cb: u64,
    /// Optional log of writes to a specific physical address (for `TIN`/`TIA` port streaming).
    watch_phys_range: Option<(u32, u32)>,
    watched_writes: Vec<(u32, u8)>,
    /// Optional rotating read stream for `TAI` hardware port reading tests.
    port_read_stream: Option<(u32, u32, Vec<u8>, usize)>,
}

impl TestBus {
    fn new() -> Self {
        Self {
            mem: vec![0u8; 1 << 21],
            vdc_writes: Vec::new(),
            mpr_events: Vec::new(),
            speed_events: Vec::new(),
            ext_irq1: false,
            ext_irq2: false,
            read_count: 0,
            total_cpu_cycles_cb: 0,
            total_master_cycles_cb: 0,
            watch_phys_range: None,
            watched_writes: Vec::new(),
            port_read_stream: None,
        }
    }

    fn write_phys(&mut self, phys: u32, val: u8) {
        self.mem[(phys & 0x1F_FFFF) as usize] = val;
    }

    fn read_phys_raw(&self, phys: u32) -> u8 {
        self.mem[(phys & 0x1F_FFFF) as usize]
    }

    fn load_phys(&mut self, phys: u32, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.write_phys(phys.wrapping_add(i as u32), b);
        }
    }

    fn load_bank(&mut self, bank: u8, offset: u16, bytes: &[u8]) {
        let base = (u32::from(bank) << 13) | u32::from(offset & 0x1FFF);
        self.load_phys(base, bytes);
    }

    fn write_vector(&mut self, bank: u8, vector: u16, target: u16) {
        let [lo, hi] = target.to_le_bytes();
        self.load_bank(bank, vector & 0x1FFF, &[lo, hi]);
    }
}

impl BusHuC6280 for TestBus {
    fn read(&mut self, phys_addr: u32) -> u8 {
        self.read_count += 1;
        let phys = phys_addr & 0x1F_FFFF;
        if let Some((lo, hi, ref data, ref mut idx)) = self.port_read_stream {
            if phys >= lo && phys <= hi && !data.is_empty() {
                let val = data[*idx % data.len()];
                *idx += 1;
                return val;
            }
        }
        self.mem[phys as usize]
    }

    fn write(&mut self, phys_addr: u32, val: u8) {
        let phys = phys_addr & 0x1F_FFFF;
        if let Some((lo, hi)) = self.watch_phys_range {
            if phys >= lo && phys <= hi {
                self.watched_writes.push((phys, val));
            }
        }
        self.mem[phys as usize] = val;
    }

    fn peek(&self, phys_addr: u32) -> u8 {
        self.mem[(phys_addr & 0x1F_FFFF) as usize]
    }

    fn write_vdc(&mut self, port: u16, val: u8) {
        self.vdc_writes.push((port, val));
        self.write(HARDWARE_BANK_PHYS_BASE | u32::from(port), val);
    }

    fn irq1_line(&self) -> bool {
        self.ext_irq1
    }

    fn irq2_line(&self) -> bool {
        self.ext_irq2
    }

    fn on_mpr_changed(&mut self, slot: u8, bank: u8) {
        self.mpr_events.push((slot, bank));
    }

    fn on_speed_changed(&mut self, high_speed: bool) {
        self.speed_events.push(high_speed);
    }

    fn on_cycles(&mut self, cpu_cycles: u32, master_cycles: u32) {
        self.total_cpu_cycles_cb += u64::from(cpu_cycles);
        self.total_master_cycles_cb += u64::from(master_cycles);
    }
}

/// Create a standard PCE-like test rig:
/// - `MPR0 = 0xFF` (Hardware I/O bank)
/// - `MPR1 = 0xF8` (8 KiB Work RAM: ZP at `$2000..$20FF`, Stack at `$2100..$21FF`)
/// - `MPR2..=MPR6 = 0x02..=0x06`
/// - `MPR7 = 0x00` (Boot ROM at `$E000..$FFFF`)
/// - `PC = 0xE000`, `SP = 0xFF`, `P = 0x00`, `high_speed = true` (`CSH`).
fn setup_pce_cpu(bus: &mut TestBus) -> CpuHuC6280 {
    let mut cpu = CpuHuC6280::new();
    cpu.mpr = [0xFF, 0xF8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x00];
    cpu.pc = 0xE000;
    cpu.sp = 0xFF;
    cpu.p = 0x00;
    cpu.high_speed = true;
    bus.mpr_events.clear();
    bus.speed_events.clear();
    cpu
}

fn load_code(bus: &mut TestBus, cpu: &CpuHuC6280, logical_addr: u16, code: &[u8]) {
    for (i, &b) in code.iter().enumerate() {
        let addr = logical_addr.wrapping_add(i as u16);
        let phys = cpu.translate(addr);
        bus.write_phys(phys, b);
    }
}

fn write_zp_raw(bus: &mut TestBus, cpu: &CpuHuC6280, zp: u8, val: u8) {
    bus.write_phys(cpu.translate_zp(zp), val);
}

fn read_zp_raw(bus: &TestBus, cpu: &CpuHuC6280, zp: u8) -> u8 {
    bus.read_phys_raw(cpu.translate_zp(zp))
}

// ============================================================================
// 1. Opcode Table & Unimplemented Opcode Invariants
// ============================================================================

#[test]
fn opcode_table_counts_and_unimplemented_nops() {
    let official_count = OPCODE_TABLE.iter().filter(|info| info.official).count();
    let unimp_count = OPCODE_TABLE.iter().filter(|info| !info.official).count();
    assert_eq!(official_count, 234);
    assert_eq!(unimp_count, 22);

    let mut bus = TestBus::new();
    for (op_idx, info) in OPCODE_TABLE.iter().enumerate() {
        let opcode = op_idx as u8;
        assert!((1..=7).contains(&info.mode.instruction_len()));
        assert!(info.base_cycles >= 2);
        if !info.official {
            assert_eq!(info.mnemonic, "NOP");
            assert_eq!(info.mode, AddressingMode::Implied);
            assert_eq!(info.base_cycles, 2);

            let mut cpu = setup_pce_cpu(&mut bus);
            cpu.a = 0xA5;
            cpu.x = 0x5A;
            cpu.y = 0x3C;
            cpu.sp = 0xF0;
            cpu.p = flags::C | flags::V | flags::N | flags::T;
            load_code(&mut bus, &cpu, 0xE000, &[opcode, 0xFF, 0xFF]);

            let cyc = cpu.step(&mut bus);
            assert_eq!(
                cyc, 2,
                "unimplemented opcode {opcode:#04X} must take 2 cycles"
            );
            assert_eq!(
                cpu.pc, 0xE001,
                "unimplemented opcode {opcode:#04X} must be 1 byte"
            );
            assert_eq!(cpu.a, 0xA5);
            assert_eq!(cpu.x, 0x5A);
            assert_eq!(cpu.y, 0x3C);
            assert_eq!(cpu.sp, 0xF0);
            // T flag is cleared, all other flags preserved.
            assert_eq!(cpu.p, flags::C | flags::V | flags::N);
        }
    }
}

// ============================================================================
// 2. Power-On & Reset Sequence
// ============================================================================

#[test]
fn power_on_and_warm_reset_semantics() {
    let mut bus = TestBus::new();
    bus.write_vector(0x00, vectors::RESET, 0xE123);

    let mut cpu = CpuHuC6280::new();
    cpu.power_on(&mut bus);
    assert_eq!(cpu.pc, 0xE123);
    assert_eq!(cpu.sp, 0xFD);
    assert_eq!(cpu.mpr, [0x00; 8]);
    assert!(!cpu.is_high_speed());
    assert_eq!(cpu.clock_hz(), LOW_SPEED_CLOCK_HZ);
    assert_eq!(cpu.master_cycles_per_cpu_cycle(), LOW_SPEED_MASTER_DIVIDER);
    assert!(cpu.get_flag(flags::I));
    assert!(!cpu.get_flag(flags::D));
    assert!(!cpu.get_flag(flags::T));
    assert_eq!(cpu.cycles, 8);
    assert_eq!(cpu.master_cycles, 8 * 12);

    // Mutate state, then perform warm reset: MPR0..=MPR6 preserved, MPR7 forced to 0x00.
    cpu.mpr = [0xFF, 0xF8, 0x11, 0x22, 0x33, 0x44, 0x55, 0x77];
    cpu.high_speed = true;
    cpu.p = flags::D | flags::T | flags::C;
    cpu.set_irq_disable(irq::ALL);
    cpu.timer.write_reload(0x10);
    cpu.timer.write_control(1);
    cpu.trigger_nmi();
    let sp_before = cpu.sp;
    // Mark stack RAM with sentinel bytes to confirm reset does NOT write to stack.
    bus.write_phys(cpu.translate_stack(sp_before), 0xAA);
    bus.write_phys(cpu.translate_stack(sp_before.wrapping_sub(1)), 0xBB);
    bus.write_phys(cpu.translate_stack(sp_before.wrapping_sub(2)), 0xCC);

    cpu.reset(&mut bus);
    assert_eq!(cpu.mpr, [0xFF, 0xF8, 0x11, 0x22, 0x33, 0x44, 0x55, 0x00]);
    assert!(!cpu.is_high_speed());
    assert!(cpu.get_flag(flags::I));
    assert!(!cpu.get_flag(flags::D));
    assert!(!cpu.get_flag(flags::T));
    assert!(cpu.get_flag(flags::C));
    assert!(!cpu.timer.enabled);
    assert_eq!(cpu.irq_disable(), 0);
    assert!(!cpu.nmi_pending());
    assert_eq!(cpu.sp, sp_before.wrapping_sub(3));
    assert_eq!(bus.read_phys_raw(cpu.translate_stack(sp_before)), 0xAA);
    assert_eq!(
        bus.read_phys_raw(cpu.translate_stack(sp_before.wrapping_sub(1))),
        0xBB
    );
    assert_eq!(
        bus.read_phys_raw(cpu.translate_stack(sp_before.wrapping_sub(2))),
        0xCC
    );
    assert_eq!(cpu.pc, 0xE123);
}

// ============================================================================
// 3. MMU (`TAM`/`TMA`), 21-Bit Addressing, `MPR1` ZP/Stack & Dirty-Page Bits
// ============================================================================

#[test]
fn tam_tma_21bit_mmu_and_latch_behavior() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);

    // Put distinct sentinel bytes across distant 21-bit physical banks:
    // Bank 0x42 offset 0x0123 -> 0x08_4123 = 0xDE
    // Bank 0xA7 offset 0x0123 -> 0x14_E123 = 0xAD
    // Bank 0xFE offset 0x1FFF -> 0x1F_DFFF = 0x77
    bus.write_phys((0x42 << 13) | 0x0123, 0xDE);
    bus.write_phys((0xA7 << 13) | 0x0123, 0xAD);
    bus.write_phys((0xFE << 13) | 0x1FFF, 0x77);

    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0xA9, 0x42, // LDA #$42
            0x53, 0x04, // TAM #$04 (MPR2 = $42; latch = $42)
            0xAD, 0x23, 0x41, // LDA $4123 (slot 2 -> bank $42 -> $DE)
            0xA9, 0xA7, // LDA #$A7
            0x53, 0x18, // TAM #$18 (MPR3 = $A7, MPR4 = $A7; latch = $A7)
            0xAD, 0x23, 0x61, // LDA $6123 (slot 3 -> bank $A7 -> $AD)
            0xA9, 0xFE, // LDA #$FE
            0x53, 0x40, // TAM #$40 (MPR6 = $FE; latch = $FE)
            0xAD, 0xFF, 0xDF, // LDA $DFFF (slot 6 -> bank $FE -> $77)
            0xA9, 0x11, // LDA #$11
            0x53, 0x00, // TAM #$00 -> no-op! (MPRs & latch stay $FE)
            0x43, 0x00, // TMA #$00 -> loads last latched MPR ($FE) into A!
            0x43, 0x04, // TMA #$04 -> loads MPR2 ($42) into A, latch = $42
            0x43, 0x0C, // TMA #$0C -> MPR2 | MPR3 = $42 | $A7 = $E7, latch = $E7
            0x43, 0x00, // TMA #$00 -> loads new latch ($E7)
        ],
    );

    assert_eq!(cpu.step(&mut bus), 2); // LDA #$42
    assert_eq!(cpu.step(&mut bus), 5); // TAM #$04
    assert_eq!(cpu.mpr[2], 0x42);
    assert_eq!(cpu.mpr_latch(), 0x42);
    assert_eq!(bus.mpr_events, vec![(2, 0x42)]);

    assert_eq!(cpu.step(&mut bus), 5); // LDA $4123
    assert_eq!(cpu.a, 0xDE);

    assert_eq!(cpu.step(&mut bus), 2); // LDA #$A7
    assert_eq!(cpu.step(&mut bus), 5); // TAM #$18
    assert_eq!(cpu.mpr[3], 0xA7);
    assert_eq!(cpu.mpr[4], 0xA7);
    assert_eq!(cpu.mpr_latch(), 0xA7);

    assert_eq!(cpu.step(&mut bus), 5); // LDA $6123
    assert_eq!(cpu.a, 0xAD);

    assert_eq!(cpu.step(&mut bus), 2); // LDA #$FE
    assert_eq!(cpu.step(&mut bus), 5); // TAM #$40
    assert_eq!(cpu.step(&mut bus), 5); // LDA $DFFF
    assert_eq!(cpu.a, 0x77);

    assert_eq!(cpu.step(&mut bus), 2); // LDA #$11
    let mpr_before = cpu.mpr;
    let events_before = bus.mpr_events.len();
    assert_eq!(cpu.step(&mut bus), 5); // TAM #$00
    assert_eq!(cpu.mpr, mpr_before);
    assert_eq!(bus.mpr_events.len(), events_before);
    assert_eq!(cpu.mpr_latch(), 0xFE);

    assert_eq!(cpu.step(&mut bus), 4); // TMA #$00
    assert_eq!(cpu.a, 0xFE);

    assert_eq!(cpu.step(&mut bus), 4); // TMA #$04
    assert_eq!(cpu.a, 0x42);
    assert_eq!(cpu.mpr_latch(), 0x42);

    assert_eq!(cpu.step(&mut bus), 4); // TMA #$0C (MPR2 | MPR3)
    assert_eq!(cpu.a, 0x42 | 0xA7);
    assert_eq!(cpu.mpr_latch(), 0x42 | 0xA7);

    assert_eq!(cpu.step(&mut bus), 4); // TMA #$00
    assert_eq!(cpu.a, 0x42 | 0xA7);
}

#[test]
fn mpr1_zero_page_and_stack_routing_and_dirty_slots() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);

    // Initially MPR1 = $F8: ZP is physical $1F0000..$1F00FF, Stack is $1F0100..$1F01FF.
    assert_eq!(cpu.translate_zp(0x42), (0xF8 << 13) | 0x0042);
    assert_eq!(cpu.translate_stack(0xFF), (0xF8 << 13) | 0x01FF);

    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0xA9, 0x55, // LDA #$55
            0x85, 0x10, // STA $10 -> bank $F8 offset $0010
            0x48, // PHA -> bank $F8 offset $01FF
            0xA9, 0xF9, // LDA #$F9 (SuperGrafx RAM bank 1!)
            0x53, 0x02, // TAM #$02 -> MPR1 = $F9
            0xA9, 0xAA, // LDA #$AA
            0x85, 0x10, // STA $10 -> bank $F9 offset $0010
            0x48, // PHA -> bank $F9 offset $01FE
            0x8D, 0x00, 0x80, // STA $8000 (slot 4)
        ],
    );

    cpu.clear_dirty_slots();
    cpu.step(&mut bus); // LDA #$55
    cpu.step(&mut bus); // STA $10
    assert_eq!(bus.read_phys_raw((0xF8 << 13) | 0x0010), 0x55);
    assert_eq!(cpu.take_dirty_slots(), 1 << 1);

    cpu.step(&mut bus); // PHA
    assert_eq!(bus.read_phys_raw((0xF8 << 13) | 0x01FF), 0x55);
    assert_eq!(cpu.sp, 0xFE);
    assert_eq!(cpu.take_dirty_slots(), 1 << 1);

    cpu.step(&mut bus); // LDA #$F9
    cpu.step(&mut bus); // TAM #$02
    cpu.step(&mut bus); // LDA #$AA
    cpu.step(&mut bus); // STA $10
    cpu.step(&mut bus); // PHA
    assert_eq!(bus.read_phys_raw((0xF8 << 13) | 0x0010), 0x55); // Bank $F8 untouched!
    assert_eq!(bus.read_phys_raw((0xF9 << 13) | 0x0010), 0xAA); // Bank $F9 written!
    assert_eq!(bus.read_phys_raw((0xF9 << 13) | 0x01FE), 0xAA); // Stack in bank $F9!

    cpu.clear_dirty_slots();
    cpu.step(&mut bus); // STA $8000 (slot 4)
    assert_eq!(cpu.dirty_slots(), 1 << 4);
}

// ============================================================================
// 4. HuC6280 Extensions: ST0/ST1/ST2, CLA/CLX/CLY, SXY/SAX/SAY, TST, RMB/SMB,
//    BBR/BBS, BSR, BRA, JMP (abs)/(abs,X), STZ, TRB/TSB, BIT #imm
// ============================================================================

#[test]
fn st0_st1_st2_bypass_mpr_mapping() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    // Deliberately point ALL MPRs away from $FF (hardware bank)!
    cpu.mpr = [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x00];

    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0x03, 0x05, // ST0 #$05 -> VDC $0000
            0x13, 0x34, // ST1 #$34 -> VDC $0002
            0x23, 0x12, // ST2 #$12 -> VDC $0003
        ],
    );

    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(cpu.step(&mut bus), 4);
    assert_eq!(
        bus.vdc_writes,
        vec![
            (vdc_ports::REG_SELECT, 0x05),
            (vdc_ports::DATA_LO, 0x34),
            (vdc_ports::DATA_HI, 0x12),
        ]
    );
    // Confirm physical bank 0x01 (MPR0) was NOT touched.
    assert_eq!(bus.read_phys_raw(0x01 << 13), 0x00);
    // Default write_vdc also wrote physical bank $FF offsets 0, 2, 3.
    assert_eq!(bus.read_phys_raw(HARDWARE_BANK_PHYS_BASE), 0x05);
    assert_eq!(bus.read_phys_raw(HARDWARE_BANK_PHYS_BASE | 2), 0x34);
    assert_eq!(bus.read_phys_raw(HARDWARE_BANK_PHYS_BASE | 3), 0x12);
}

#[test]
fn cla_clx_cly_and_sxy_sax_say_preserve_flags() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    cpu.a = 0x11;
    cpu.x = 0x22;
    cpu.y = 0x33;
    cpu.p = flags::N | flags::V | flags::C; // Note Z=0, N=1

    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0x02, // SXY -> X=33, Y=22 (3 cyc)
            0x22, // SAX -> A=33, X=11 (3 cyc)
            0x42, // SAY -> A=22, Y=33 (3 cyc)
            0x62, // CLA -> A=00 (2 cyc)
            0x82, // CLX -> X=00 (2 cyc)
            0xC2, // CLY -> Y=00 (2 cyc)
        ],
    );

    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!((cpu.a, cpu.x, cpu.y), (0x11, 0x33, 0x22));
    assert_eq!(cpu.p, flags::N | flags::V | flags::C);

    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!((cpu.a, cpu.x, cpu.y), (0x33, 0x11, 0x22));
    assert_eq!(cpu.p, flags::N | flags::V | flags::C);

    assert_eq!(cpu.step(&mut bus), 3);
    assert_eq!((cpu.a, cpu.x, cpu.y), (0x22, 0x11, 0x33));
    assert_eq!(cpu.p, flags::N | flags::V | flags::C);

    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.a, 0x00);
    assert_eq!(cpu.p, flags::N | flags::V | flags::C); // Z must stay 0, N must stay 1!

    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.x, 0x00);
    assert_eq!(cpu.p, flags::N | flags::V | flags::C);

    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.y, 0x00);
    assert_eq!(cpu.p, flags::N | flags::V | flags::C);
}

#[test]
fn tst_all_four_addressing_modes() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    cpu.a = 0xAA;
    cpu.x = 0x04;
    write_zp_raw(&mut bus, &cpu, 0x10, 0xC1); // N=1, V=1, bit0=1
    write_zp_raw(&mut bus, &cpu, 0x14, 0x42); // N=0, V=1, bit1=1
    bus.write_phys(cpu.translate(0x4500), 0x80); // N=1, V=0, bit7=1
    bus.write_phys(cpu.translate(0x4504), 0x08); // N=0, V=0, bit3=1

    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0x83, 0x02, 0x10, // TST #$02, $10 -> N=1, V=1, Z=1 (7 cyc)
            0xA3, 0x02, 0x10, // TST #$02, $10,X -> $14 -> N=0, V=1, Z=0 (7 cyc)
            0x93, 0x80, 0x00, 0x45, // TST #$80, $4500 -> N=1, V=0, Z=0 (8 cyc)
            0xB3, 0x01, 0x00, 0x45, // TST #$01, $4500,X -> $4504 -> N=0, V=0, Z=1 (8 cyc)
        ],
    );

    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(
        cpu.p & (flags::N | flags::V | flags::Z),
        flags::N | flags::V | flags::Z
    );
    assert_eq!(cpu.a, 0xAA);

    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.p & (flags::N | flags::V | flags::Z), flags::V);

    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.p & (flags::N | flags::V | flags::Z), flags::N);

    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.p & (flags::N | flags::V | flags::Z), flags::Z);
    assert_eq!(cpu.pc, 0xE00E);
}

#[test]
fn rmb_smb_bbr_bbs_all_8_bits() {
    let mut bus = TestBus::new();

    // Test SMB0..7 and RMB0..7 across all 8 bit positions.
    for bit in 0u8..8 {
        let mut cpu = setup_pce_cpu(&mut bus);
        write_zp_raw(&mut bus, &cpu, 0x30, 0x00);
        let smb_op = 0x87 + (bit << 4);
        let rmb_op = 0x07 + (bit << 4);
        cpu.p = flags::C;
        load_code(&mut bus, &cpu, 0xE000, &[smb_op, 0x30, rmb_op, 0x30]);

        assert_eq!(cpu.step(&mut bus), 7);
        assert_eq!(read_zp_raw(&bus, &cpu, 0x30), 1u8 << bit);
        assert_eq!(cpu.p, flags::C);

        assert_eq!(cpu.step(&mut bus), 7);
        assert_eq!(read_zp_raw(&bus, &cpu, 0x30), 0x00);
        assert_eq!(cpu.p, flags::C);
    }

    // Test BBR0..7 and BBS0..7 (both taken and not taken, including negative offset).
    for bit in 0u8..8 {
        let mut cpu = setup_pce_cpu(&mut bus);
        let bbr_op = 0x0F + (bit << 4);
        let bbs_op = 0x8F + (bit << 4);

        // Bit is 0 -> BBR taken (+5 -> E008), BBS not taken.
        write_zp_raw(&mut bus, &cpu, 0x40, !(1u8 << bit));
        load_code(
            &mut bus,
            &cpu,
            0xE000,
            &[
                bbs_op, 0x40, 0x10, // not taken (6 cyc -> E003)
                bbr_op, 0x40, 0x05, // taken (8 cyc -> E006 + 5 = E00B)
            ],
        );
        assert_eq!(cpu.step(&mut bus), 6);
        assert_eq!(cpu.pc, 0xE003);
        assert_eq!(cpu.step(&mut bus), 8);
        assert_eq!(cpu.pc, 0xE00B);

        // Bit is 1 -> BBR not taken, BBS taken (backward -8 -> E00E).
        write_zp_raw(&mut bus, &cpu, 0x40, 1u8 << bit);
        cpu.pc = 0xE010;
        load_code(
            &mut bus,
            &cpu,
            0xE010,
            &[
                bbr_op,
                0x40,
                0x20, // not taken (6 cyc -> E013)
                bbs_op,
                0x40,
                (-8i8) as u8, // taken (8 cyc -> E016 - 8 = E00E)
            ],
        );
        assert_eq!(cpu.step(&mut bus), 6);
        assert_eq!(cpu.pc, 0xE013);
        assert_eq!(cpu.step(&mut bus), 8);
        assert_eq!(cpu.pc, 0xE00E);
    }
}

#[test]
fn bsr_bra_jmp_indirect_and_cmos_ops() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);

    // Test BSR (+14 -> E010), RTS back to E002, then BRA backward.
    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0x44, 0x0E, // E000: BSR $E010 (8 cyc, pushes $E001)
            0xEA, // E002: NOP
        ],
    );
    load_code(
        &mut bus,
        &cpu,
        0xE010,
        &[
            0xA9, 0x77, // LDA #$77
            0x60, // RTS (7 cyc -> $E002)
        ],
    );

    assert_eq!(cpu.step(&mut bus), 8); // BSR
    assert_eq!(cpu.pc, 0xE010);
    assert_eq!(cpu.sp, 0xFD);
    assert_eq!(cpu.step(&mut bus), 2); // LDA #$77
    assert_eq!(cpu.step(&mut bus), 7); // RTS
    assert_eq!(cpu.pc, 0xE002);
    assert_eq!(cpu.a, 0x77);
    assert_eq!(cpu.sp, 0xFF);

    // Test JMP ($40FF) crossing page boundary cleanly (no NMOS page-wrap bug!)
    bus.write_phys(cpu.translate(0x40FF), 0x34);
    bus.write_phys(cpu.translate(0x4100), 0xE2);
    bus.write_phys(cpu.translate(0x4000), 0x99); // NMOS bug trap
    cpu.pc = 0xE020;
    load_code(&mut bus, &cpu, 0xE020, &[0x6C, 0xFF, 0x40]); // JMP ($40FF)
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0xE234);

    // Test JMP ($4200,X)
    cpu.x = 0x06;
    bus.write_phys(cpu.translate(0x4206), 0x78);
    bus.write_phys(cpu.translate(0x4207), 0xE5);
    load_code(&mut bus, &cpu, 0xE234, &[0x7C, 0x00, 0x42]);
    assert_eq!(cpu.step(&mut bus), 7);
    assert_eq!(cpu.pc, 0xE578);

    // Test BIT #imm / TSB / TRB (HuC6280 updates N & V from operand/mem!), plus STZ / PHX / PLX / PHY / PLY / INC A / DEC A.
    cpu.a = 0x0F;
    cpu.x = 0x02;
    cpu.y = 0x99;
    cpu.p = 0x00;
    write_zp_raw(&mut bus, &cpu, 0x50, 0xF0);
    write_zp_raw(&mut bus, &cpu, 0x52, 0xAA);
    bus.write_phys(cpu.translate(0x4300), 0xBB);
    bus.write_phys(cpu.translate(0x4302), 0xCC);
    load_code(
        &mut bus,
        &cpu,
        0xE578,
        &[
            0x89,
            0x60, // BIT #$60 -> Z=1, N=0, V=1 (HuC6280 sets N/V from imm; 2 cyc)
            0x04,
            0x50, // TSB $50 -> Z=1 ($0F & $F0 == 0), N=1, V=1, [$50] = $FF (6 cyc)
            0x14,
            0x50, // TRB $50 -> Z=0 ($0F & $FF != 0), N=1, V=1, [$50] = $F0 (6 cyc)
            0x64,
            0x50, // STZ $50 (4 cyc)
            0x74,
            0x50, // STZ $50,X -> $52 = 0 (4 cyc)
            0x9C,
            0x00,
            0x43, // STZ $4300 (5 cyc)
            0x9E,
            0x00,
            0x43, // STZ $4300,X -> $4302 = 0 (5 cyc)
            0xDA, // PHX (3 cyc)
            0x5A, // PHY (3 cyc)
            0xFA, // PLX -> X = $99 (4 cyc)
            0x7A, // PLY -> Y = $02 (4 cyc)
            0x1A, // INC A -> $10 (2 cyc)
            0x3A, // DEC A -> $0F (2 cyc)
            0x80,
            (-4i8) as u8, // BRA -4 (4 cyc)
        ],
    );

    assert_eq!(cpu.step(&mut bus), 2); // BIT #$60
    assert_eq!(cpu.p, flags::V | flags::Z);
    assert_eq!(cpu.step(&mut bus), 6); // TSB $50
    assert_eq!(read_zp_raw(&bus, &cpu, 0x50), 0xFF);
    assert_eq!(cpu.p, flags::N | flags::V | flags::Z);
    assert_eq!(cpu.step(&mut bus), 6); // TRB $50
    assert_eq!(read_zp_raw(&bus, &cpu, 0x50), 0xF0);
    assert_eq!(cpu.p, flags::N | flags::V);
    assert_eq!(cpu.step(&mut bus), 4); // STZ $50
    assert_eq!(read_zp_raw(&bus, &cpu, 0x50), 0x00);
    assert_eq!(cpu.step(&mut bus), 4); // STZ $50,X
    assert_eq!(read_zp_raw(&bus, &cpu, 0x52), 0x00);
    assert_eq!(cpu.step(&mut bus), 5); // STZ $4300
    assert_eq!(bus.read_phys_raw(cpu.translate(0x4300)), 0x00);
    assert_eq!(cpu.step(&mut bus), 5); // STZ $4300,X
    assert_eq!(bus.read_phys_raw(cpu.translate(0x4302)), 0x00);
    assert_eq!(cpu.step(&mut bus), 3); // PHX
    assert_eq!(cpu.step(&mut bus), 3); // PHY
    assert_eq!(cpu.step(&mut bus), 4); // PLX
    assert_eq!(cpu.x, 0x99);
    assert_eq!(cpu.step(&mut bus), 4); // PLY
    assert_eq!(cpu.y, 0x02);
    assert_eq!(cpu.step(&mut bus), 2); // INC A
    assert_eq!(cpu.a, 0x10);
    assert_eq!(cpu.step(&mut bus), 2); // DEC A
    assert_eq!(cpu.a, 0x0F);
    let pc_before_bra = cpu.pc;
    assert_eq!(cpu.step(&mut bus), 4); // BRA -4
    assert_eq!(cpu.pc, pc_before_bra.wrapping_add(2).wrapping_sub(4));
}

// ============================================================================
// 5. `SET` (`T`-flag) ALU Mode & Clearing Semantics
// ============================================================================

#[test]
fn set_t_flag_alu_mode_all_ops_and_clearing() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);

    // X points to zero-page slot $20; A holds sentinel $EE which must remain untouched!
    cpu.a = 0xEE;
    cpu.x = 0x20;
    cpu.y = 0x02;
    write_zp_raw(&mut bus, &cpu, 0x20, 0x10);
    write_zp_raw(&mut bus, &cpu, 0x30, 0x0F);
    // Pointer at ZP $40 -> $4400
    write_zp_raw(&mut bus, &cpu, 0x40, 0x00);
    write_zp_raw(&mut bus, &cpu, 0x41, 0x44);
    bus.write_phys(cpu.translate(0x4400), 0xA5);
    bus.write_phys(cpu.translate(0x4402), 0x19);

    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0xF4, // SET (2 cyc)
            0x09, 0x05, // ORA #$05 -> ZP[$20] = $10 | $05 = $15 (2 + 3 = 5 cyc)
            0xF4, // SET
            0x25, 0x30, // AND $30 -> ZP[$20] = $15 & $0F = $05 (4 + 3 = 7 cyc)
            0xF4, // SET
            0x52, 0x40, // EOR ($40) -> ZP[$20] = $05 ^ $A5 = $A0 (7 + 3 = 10 cyc)
            0xF4, // SET
            0x71,
            0x40, // ADC ($40),Y -> $4402 ($19) -> ZP[$20] = $A0 + $19 = $B9 (7 + 3 = 10 cyc)
            // Decimal mode + SET + ADC: +3 (T) + 1 (D) = +4 extra cycles!
            0xF8, // SED (2 cyc)
            0x18, // CLC (2 cyc)
            0xF4, // SET (2 cyc)
            0x69, 0x01, // ADC #$01 on ZP[$20] -> let's test valid BCD right below
        ],
    );

    assert_eq!(cpu.step(&mut bus), 2); // SET
    assert!(cpu.get_flag(flags::T));
    assert_eq!(cpu.step(&mut bus), 5); // T-ORA #$05
    assert!(!cpu.get_flag(flags::T));
    assert_eq!(read_zp_raw(&bus, &cpu, 0x20), 0x15);
    assert_eq!(cpu.a, 0xEE);

    assert_eq!(cpu.step(&mut bus), 2); // SET
    assert_eq!(cpu.step(&mut bus), 7); // T-AND $30
    assert_eq!(read_zp_raw(&bus, &cpu, 0x20), 0x05);
    assert_eq!(cpu.a, 0xEE);

    assert_eq!(cpu.step(&mut bus), 2); // SET
    assert_eq!(cpu.step(&mut bus), 10); // T-EOR ($40)
    assert_eq!(read_zp_raw(&bus, &cpu, 0x20), 0xA0);
    assert!(cpu.get_flag(flags::N));
    assert_eq!(cpu.a, 0xEE);

    assert_eq!(cpu.step(&mut bus), 2); // SET
    assert_eq!(cpu.step(&mut bus), 10); // T-ADC ($40),Y
    assert_eq!(read_zp_raw(&bus, &cpu, 0x20), 0xB9);
    assert_eq!(cpu.a, 0xEE);

    // Set ZP[$20] = $99 BCD, run SED; CLC; SET; ADC #$01 -> ZP[$20] = $00, C=1, Z=1, 2+3+1=6 cycles!
    write_zp_raw(&mut bus, &cpu, 0x20, 0x99);
    assert_eq!(cpu.step(&mut bus), 2); // SED
    assert_eq!(cpu.step(&mut bus), 2); // CLC
    assert_eq!(cpu.step(&mut bus), 2); // SET
    assert_eq!(cpu.step(&mut bus), 6); // T-ADC #$01 in BCD!
    assert_eq!(read_zp_raw(&bus, &cpu, 0x20), 0x00);
    assert!(cpu.get_flag(flags::C));
    assert!(cpu.get_flag(flags::Z));
    assert!(!cpu.get_flag(flags::N));
    assert!(!cpu.get_flag(flags::T));
    assert_eq!(cpu.a, 0xEE);

    // Non-T instructions (SBC, NOP, PLP) MUST clear T and NOT route through ZP[X]!
    write_zp_raw(&mut bus, &cpu, 0x20, 0x55);
    cpu.a = 0x30;
    cpu.p = flags::C; // D=0, C=1
    cpu.pc = 0xE100;
    load_code(
        &mut bus,
        &cpu,
        0xE100,
        &[
            0xF4, // SET
            0xE9, 0x10, // SBC #$10 -> modifies A ($20), NOT ZP[$20], takes 2 cycles!
            0xF4, // SET
            0xEA, // NOP -> clears T
            0x09, 0x01, // ORA #$01 -> normal mode on A ($21), NOT ZP[$20]!
            0xF4, // SET
            0x08, // PHP -> pushes P with B=1, T=1, then clears T!
            0x68, // PLA -> A = pushed P (bit 5 set!)
            0xA9, 0xFF, // LDA #$FF
            0x48, // PHA
            0x28, // PLP -> clears T (bit 5) and B (bit 4)!
            0x09, 0x00, // ORA #$00 -> normal mode (2 cyc), not T-mode!
        ],
    );

    assert_eq!(cpu.step(&mut bus), 2); // SET
    assert_eq!(cpu.step(&mut bus), 2); // SBC #$10 (NOT T-mode!)
    assert_eq!(cpu.a, 0x20);
    assert_eq!(read_zp_raw(&bus, &cpu, 0x20), 0x55);
    assert!(!cpu.get_flag(flags::T));

    assert_eq!(cpu.step(&mut bus), 2); // SET
    assert_eq!(cpu.step(&mut bus), 2); // NOP clears T
    assert!(!cpu.get_flag(flags::T));
    assert_eq!(cpu.step(&mut bus), 2); // ORA #$01 normal
    assert_eq!(cpu.a, 0x21);
    assert_eq!(read_zp_raw(&bus, &cpu, 0x20), 0x55);

    assert_eq!(cpu.step(&mut bus), 2); // SET
    assert_eq!(cpu.step(&mut bus), 3); // PHP
    assert!(!cpu.get_flag(flags::T));
    assert_eq!(cpu.step(&mut bus), 4); // PLA
    assert_ne!(cpu.a & flags::T, 0);
    assert_ne!(cpu.a & flags::B, 0);

    assert_eq!(cpu.step(&mut bus), 2); // LDA #$FF
    assert_eq!(cpu.step(&mut bus), 3); // PHA
    assert_eq!(cpu.step(&mut bus), 4); // PLP
    assert!(!cpu.get_flag(flags::T));
    assert!(!cpu.get_flag(flags::B));
    assert_eq!(cpu.step(&mut bus), 2); // ORA #$00 normal (2 cycles)
}

#[test]
fn set_inhibits_irq_until_following_instruction_completes() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    bus.write_vector(0x00, vectors::IRQ1, 0xE500);
    cpu.x = 0x10;
    cpu.a = 0x42;
    write_zp_raw(&mut bus, &cpu, 0x10, 0x01);

    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0xF4, // SET
            0x09, 0x02, // ORA #$02 -> ZP[$10] = 0x03
            0xEA, // NOP
        ],
    );

    assert_eq!(cpu.step(&mut bus), 2); // SET -> T=1
                                       // Assert IRQ1 immediately after SET!
    cpu.set_irq1_line(true);
    // Next step MUST execute ORA #$02 in T-mode rather than interrupting mid-prefix!
    assert_eq!(cpu.step(&mut bus), 5);
    assert_eq!(read_zp_raw(&bus, &cpu, 0x10), 0x03);
    assert_eq!(cpu.a, 0x42);
    assert_eq!(cpu.pc, 0xE003);

    // NOW the IRQ1 fires on the next step!
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pc, 0xE500);
}

// ============================================================================
// 6. All 5 Hardware Block Transfers (`TII`, `TDD`, `TIN`, `TIA`, `TAI`)
// ============================================================================

#[test]
fn all_five_block_transfers_and_64k_len_zero() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    cpu.a = 0xAA;
    cpu.x = 0xBB;
    cpu.y = 0xCC;
    cpu.sp = 0xF0;

    // 1) TII: copy 5 bytes from $4000..$4004 to $6000..$6004
    let src_data = [0x10u8, 0x20, 0x30, 0x40, 0x50];
    load_code(&mut bus, &cpu, 0x4000, &src_data);
    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[0x73, 0x00, 0x40, 0x00, 0x60, 0x05, 0x00], // TII $4000, $6000, $0005
    );
    let cyc = cpu.step(&mut bus);
    assert_eq!(cyc, 17 + 6 * 5);
    assert_eq!(cpu.pc, 0xE007);
    assert_eq!((cpu.a, cpu.x, cpu.y, cpu.sp), (0xAA, 0xBB, 0xCC, 0xF0));
    for (i, &expected) in src_data.iter().enumerate() {
        assert_eq!(
            bus.read_phys_raw(cpu.translate(0x6000 + i as u16)),
            expected
        );
    }
    // Verify stack bytes were actually pushed in Y, A, X order at $F0, $EF, $EE!
    assert_eq!(bus.read_phys_raw(cpu.translate_stack(0xF0)), 0xCC);
    assert_eq!(bus.read_phys_raw(cpu.translate_stack(0xEF)), 0xAA);
    assert_eq!(bus.read_phys_raw(cpu.translate_stack(0xEE)), 0xBB);

    // 2) TDD: reverse-copy 4 bytes from $4004..$4001 down to $6014..$6011
    load_code(
        &mut bus,
        &cpu,
        0xE007,
        &[0xC3, 0x04, 0x40, 0x14, 0x60, 0x04, 0x00], // TDD $4004, $6014, $0004
    );
    assert_eq!(cpu.step(&mut bus), 17 + 6 * 4);
    assert_eq!(bus.read_phys_raw(cpu.translate(0x6014)), 0x50);
    assert_eq!(bus.read_phys_raw(cpu.translate(0x6013)), 0x40);
    assert_eq!(bus.read_phys_raw(cpu.translate(0x6012)), 0x30);
    assert_eq!(bus.read_phys_raw(cpu.translate(0x6011)), 0x20);

    // 3) TIN: stream 4 bytes from $4000..$4003 to fixed port $0002 (bank $FF VDC data lo)
    let vdc_lo = HARDWARE_BANK_PHYS_BASE | 0x0002;
    let vdc_hi = HARDWARE_BANK_PHYS_BASE | 0x0003;
    bus.watch_phys_range = Some((vdc_lo, vdc_hi));
    bus.watched_writes.clear();
    load_code(
        &mut bus,
        &cpu,
        0xE00E,
        &[0xD3, 0x00, 0x40, 0x02, 0x00, 0x04, 0x00], // TIN $4000, $0002, $0004
    );
    assert_eq!(cpu.step(&mut bus), 17 + 6 * 4);
    assert_eq!(
        bus.watched_writes,
        vec![
            (vdc_lo, 0x10),
            (vdc_lo, 0x20),
            (vdc_lo, 0x30),
            (vdc_lo, 0x40)
        ]
    );

    // 4) TIA: stream 5 bytes from $4000..$4004 alternating to $0002, $0003, $0002, $0003, $0002
    bus.watched_writes.clear();
    load_code(
        &mut bus,
        &cpu,
        0xE015,
        &[0xE3, 0x00, 0x40, 0x02, 0x00, 0x05, 0x00], // TIA $4000, $0002, $0005
    );
    assert_eq!(cpu.step(&mut bus), 17 + 6 * 5);
    assert_eq!(
        bus.watched_writes,
        vec![
            (vdc_lo, 0x10),
            (vdc_hi, 0x20),
            (vdc_lo, 0x30),
            (vdc_hi, 0x40),
            (vdc_lo, 0x50),
        ]
    );
    bus.watch_phys_range = None;

    // 5) TAI: read 5 bytes alternating from $0002 / $0003 into $6100..$6104
    bus.port_read_stream = Some((vdc_lo, vdc_hi, vec![0xA1, 0xB2, 0xC3, 0xD4, 0xE5], 0));
    load_code(
        &mut bus,
        &cpu,
        0xE01C,
        &[0xF3, 0x02, 0x00, 0x00, 0x61, 0x05, 0x00], // TAI $0002, $6100, $0005
    );
    assert_eq!(cpu.step(&mut bus), 17 + 6 * 5);
    bus.port_read_stream = None;
    for (i, &exp) in [0xA1, 0xB2, 0xC3, 0xD4, 0xE5].iter().enumerate() {
        assert_eq!(bus.read_phys_raw(cpu.translate(0x6100 + i as u16)), exp);
    }

    // 6) Length = $0000 transfers 65,536 bytes in 17 + 6 * 65536 = 393,233 cycles!
    // Map slot 2 = bank $10, slot 3 = bank $11 (writable RAM, won't hit stack at slot 1).
    cpu.mpr[2] = 0x10;
    cpu.mpr[3] = 0x11;
    bus.write_phys(0x10 << 13, 0x5A);
    cpu.pc = 0xE040;
    // TIN $4000, $6000, $0000 -> reads 65536 logical addresses starting at $4000, writes $6000.
    // Use source $4000, dest $6000 (fixed) so stack at $2100 is untouched.
    load_code(
        &mut bus,
        &cpu,
        0xE040,
        &[0xD3, 0x00, 0x40, 0x00, 0x60, 0x00, 0x00],
    );
    let cyc64k = cpu.step(&mut bus);
    assert_eq!(cyc64k, 17 + 6 * 65_536);
    assert_eq!((cpu.a, cpu.x, cpu.y, cpu.sp), (0xAA, 0xBB, 0xCC, 0xF0));
}

// ============================================================================
// 7. CMOS BCD Decimal `ADC` & `SBC` (Valid & Invalid BCD + +1 Cycle)
// ============================================================================

#[test]
fn cmos_decimal_adc_and_sbc_exact_flags_and_cycle_penalty() {
    let mut bus = TestBus::new();

    // On HuC6280 silicon, decimal ADC/SBC leave V unchanged, update N/Z from final adjusted
    // byte, update C from decimal carry/borrow, and use independent-nibble decimal SBC.
    // (a, rhs, carry_in, init_v, expected_res, expected_c, expected_n, expected_z)
    type BcdCase = (u8, u8, bool, bool, u8, bool, bool, bool);
    let adc_cases: &[BcdCase] = &[
        (0x00, 0x00, false, false, 0x00, false, false, true),
        (0x09, 0x01, false, true, 0x10, false, false, false),
        (0x99, 0x01, false, false, 0x00, true, false, true),
        (0x99, 0x99, true, false, 0x99, true, true, false),
        (0x50, 0x50, false, false, 0x00, true, false, true),
        (0x45, 0x38, true, true, 0x84, false, true, false),
        (0x79, 0x01, false, false, 0x80, false, true, false),
        // Invalid BCD nibbles verified against SingleStepTests/huc6280:
        (0x0F, 0x0F, true, false, 0x15, false, false, false),
        (0xFF, 0xFF, true, true, 0x55, true, false, false),
    ];

    for &(a, rhs, c_in, init_v, exp_val, exp_c, exp_n, exp_z) in adc_cases {
        let mut cpu = setup_pce_cpu(&mut bus);
        cpu.a = a;
        cpu.p = flags::D | if c_in { flags::C } else { 0 } | if init_v { flags::V } else { 0 };
        load_code(&mut bus, &cpu, 0xE000, &[0x69, rhs]); // ADC #imm (2 + 1 = 3 cyc)
        assert_eq!(cpu.step(&mut bus), 3);
        assert_eq!(
            cpu.a, exp_val,
            "BCD ADC {a:#04X} + {rhs:#04X} + {c_in}: got {:#04X}, expected {exp_val:#04X}",
            cpu.a
        );
        assert_eq!(
            cpu.get_flag(flags::C),
            exp_c,
            "C mismatch on ADC {a:#04X}+{rhs:#04X}"
        );
        assert_eq!(
            cpu.get_flag(flags::V),
            init_v,
            "V must stay unchanged in HuC6280 BCD ADC"
        );
        assert_eq!(
            cpu.get_flag(flags::N),
            exp_n,
            "N mismatch on ADC {a:#04X}+{rhs:#04X}"
        );
        assert_eq!(
            cpu.get_flag(flags::Z),
            exp_z,
            "Z mismatch on ADC {a:#04X}+{rhs:#04X}"
        );
    }

    let sbc_cases: &[BcdCase] = &[
        (0x00, 0x00, true, false, 0x00, true, false, true),
        (0x42, 0x42, true, true, 0x00, true, false, true),
        (0x00, 0x01, true, false, 0x99, false, true, false),
        (0x10, 0x09, false, true, 0x00, true, false, true),
        (0x80, 0x01, true, false, 0x79, true, false, false),
        (0x50, 0x25, true, true, 0x25, true, false, false),
        // Invalid BCD nibbles verified against SingleStepTests/huc6280 (`e9 #9`: 0x62 - 0x4C - 1 = 0x1F):
        (0x62, 0x4C, false, false, 0x1F, true, false, false),
        (0x00, 0x0F, true, true, 0x9B, false, true, false),
    ];

    for &(a, rhs, c_in, init_v, exp_val, exp_c, exp_n, exp_z) in sbc_cases {
        let mut cpu = setup_pce_cpu(&mut bus);
        cpu.a = a;
        cpu.p = flags::D | if c_in { flags::C } else { 0 } | if init_v { flags::V } else { 0 };
        load_code(&mut bus, &cpu, 0xE000, &[0xE9, rhs]); // SBC #imm (2 + 1 = 3 cyc)
        assert_eq!(cpu.step(&mut bus), 3);
        assert_eq!(
            cpu.a, exp_val,
            "BCD SBC {a:#04X} - {rhs:#04X} - !{c_in}: got {:#04X}, expected {exp_val:#04X}",
            cpu.a
        );
        assert_eq!(
            cpu.get_flag(flags::C),
            exp_c,
            "C mismatch on SBC {a:#04X}-{rhs:#04X}"
        );
        assert_eq!(
            cpu.get_flag(flags::V),
            init_v,
            "V must stay unchanged in HuC6280 BCD SBC"
        );
        assert_eq!(
            cpu.get_flag(flags::N),
            exp_n,
            "N mismatch on SBC {a:#04X}-{rhs:#04X}"
        );
        assert_eq!(
            cpu.get_flag(flags::Z),
            exp_z,
            "Z mismatch on SBC {a:#04X}-{rhs:#04X}"
        );
    }
}

// ============================================================================
// 8. Clock Speed Switching (`CSH` / `CSL`) & Master Cycle Accounting
// ============================================================================

#[test]
fn csh_csl_clock_speed_and_master_cycles() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    cpu.high_speed = false; // Start in CSL (12 master/cycle)
    bus.speed_events.clear();

    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0xEA, // NOP in CSL: 2 CPU = 24 master
            0xD4, // CSH: 3 CPU = 36 master, then high_speed = true
            0xEA, // NOP in CSH: 2 CPU = 6 master
            0x54, // CSL: 3 CPU = 9 master, then high_speed = false
            0xEA, // NOP in CSL: 2 CPU = 24 master
        ],
    );

    assert_eq!(cpu.step_master_cycles(&mut bus), 24);
    assert!(!cpu.is_high_speed());
    assert_eq!(cpu.clock_hz(), LOW_SPEED_CLOCK_HZ);

    assert_eq!(cpu.step_master_cycles(&mut bus), 36);
    assert!(cpu.is_high_speed());
    assert_eq!(cpu.clock_hz(), HIGH_SPEED_CLOCK_HZ);
    assert_eq!(cpu.master_cycles_per_cpu_cycle(), HIGH_SPEED_MASTER_DIVIDER);

    assert_eq!(cpu.step_master_cycles(&mut bus), 6);
    assert_eq!(cpu.step_master_cycles(&mut bus), 9);
    assert!(!cpu.is_high_speed());
    assert_eq!(cpu.step_master_cycles(&mut bus), 24);

    assert_eq!(cpu.cycles, 12);
    assert_eq!(cpu.master_cycles, 24 + 36 + 6 + 9 + 24);
    assert_eq!(bus.speed_events, vec![true, false]);
    assert_eq!(bus.total_cpu_cycles_cb, cpu.cycles);
    assert_eq!(bus.total_master_cycles_cb, cpu.master_cycles);
}

// ============================================================================
// 9. Internal 7-Bit Timer (`$0C00`/`$0C01`) & Interrupt Controller (`$1402`/`$1403`)
// ============================================================================

#[test]
fn internal_timer_prescaler_in_csh_and_csl_and_tiq_ack() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    bus.write_vector(0x00, vectors::TIQ, 0xE800);

    // Program via physical bank $FF mapped at MPR0 ($0C00/$0C01/$1402/$1403):
    // Reload = 1 -> period = (1 + 1) * 1024 = 2048 high-speed cycles!
    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0xA9,
            0x01, // LDA #$01
            0x8D,
            0x00,
            0x0C, // STA $0C00 (reload = 1)
            0x8D,
            0x01,
            0x0C, // STA $0C01 (start timer: counter = 1, prescaler = 1024)
            0x8D,
            0x01,
            0x0C, // STA $0C01 again while running -> must NOT reset counter!
            0x80,
            (-2i8) as u8, // infinite BRA loop (4 cyc/iter)
        ],
    );
    // TIQ ISR at $E800: acknowledge TIQ by writing $1403, then RTI!
    load_code(
        &mut bus,
        &cpu,
        0xE800,
        &[
            0x8D, 0x03, 0x14, // STA $1403 (acknowledge TIQ)
            0xE8, // INX (count ISR invocations)
            0x40, // RTI
        ],
    );

    cpu.step(&mut bus); // LDA #$01
    cpu.step(&mut bus); // STA $0C00
    assert_eq!(cpu.timer.reload, 1);
    assert!(!cpu.timer.enabled);

    cpu.step(&mut bus); // STA $0C01 (enables timer; advances 5 cyc of this STA -> prescaler 1019)
    assert!(cpu.timer.enabled);
    assert_eq!(cpu.timer.counter, 1);
    assert_eq!(cpu.timer.prescaler, TIMER_PRESCALER_PERIOD - 5);

    cpu.step(&mut bus); // STA $0C01 again -> prescaler keeps ticking (1014), not reloaded!
    assert_eq!(cpu.timer.prescaler, TIMER_PRESCALER_PERIOD - 10);
    assert!(!cpu.tiq_pending());

    // Run until just before 2048 cycles total since enable (~2038 remaining).
    let mut ran = 10u32;
    while ran + 4 < 2048 {
        ran += cpu.step(&mut bus);
        assert!(!cpu.tiq_pending(), "TIQ fired early at {ran} cycles");
    }
    assert_eq!(cpu.timer.counter, 0);

    // Cross the 2048-cycle mark -> TIQ becomes pending and vectors to $E800!
    cpu.step(&mut bus);
    assert!(cpu.tiq_pending());
    assert_eq!(cpu.timer.counter, 1); // Reloaded to 1!

    // Service TIQ ISR!
    assert_eq!(cpu.step(&mut bus), 8); // Hardware TIQ dispatch
    assert_eq!(cpu.pc, 0xE800);
    assert!(cpu.get_flag(flags::I));
    assert_eq!(cpu.step(&mut bus), 5); // STA $1403 clears tiq_pending
    assert!(!cpu.tiq_pending());
    assert_eq!(cpu.step(&mut bus), 2); // INX
    assert_eq!(cpu.x, 1);
    assert_eq!(cpu.step(&mut bus), 7); // RTI
    assert!(!cpu.get_flag(flags::I));

    // Verify timer runs at 4x per CPU cycle in CSL (1.78977 MHz): 1024 hs cycles = 256 CPU cycles!
    cpu.high_speed = false;
    cpu.timer.reset();
    cpu.timer.write_reload(0); // period = 1024 hs cycles = 256 CSL CPU cycles
    cpu.timer.write_control(1);
    cpu.set_flag(flags::I, true);
    cpu.pc = 0xE00B; // BRA -2 (4 CPU cycles = 16 hs cycles)
    for _ in 0..63 {
        cpu.step(&mut bus); // 63 * 16 = 1008 hs cycles
        assert!(!cpu.tiq_pending());
    }
    cpu.step(&mut bus); // 64 * 16 = 1024 hs cycles -> TIQ fires!
    assert!(cpu.tiq_pending());
}

#[test]
fn interrupt_priority_masking_brk_nmi_and_cli_delay() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);

    // Put distinct handlers for all 4 interrupt vectors.
    bus.write_vector(0x00, vectors::IRQ2, 0xE200);
    bus.write_vector(0x00, vectors::IRQ1, 0xE100);
    bus.write_vector(0x00, vectors::TIQ, 0xE300);
    bus.write_vector(0x00, vectors::NMI, 0xE400);

    // Assert ALL THREE maskable IRQs simultaneously: TIQ > IRQ1 > IRQ2!
    cpu.timer.write_reload(0);
    cpu.timer.write_control(1);
    assert!(cpu.timer.tick(1024));
    // Trigger TIQ via memory-mapped timer expiry or directly via timer tick in step.
    // Let's also verify reading $1403 reports raw pending status even when masked via $1402!
    cpu.set_irq1_line(true);
    bus.ext_irq2 = true; // pull-style IRQ2!
    cpu.set_flag(flags::I, true);

    // Map bank $FF at MPR3 ($6000..$7FFF) to verify 21-bit physical decoding of internal I/O!
    cpu.mpr[3] = HARDWARE_BANK;
    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[
            0xA9, 0xA4, // LDA #$A4 (upper bits $A0 for io_buffer test, bit2=1 masks TIQ)
            0x8D, 0x02, 0x74, // STA $7402 (bank $FF $1402 via MPR3!)
            0xAD, 0x03, 0x74, // LDA $7403 (raw pending: IRQ1 | IRQ2 = 0x03, upper bits $A0)
            0x58, // CLI (1-instruction delay before taking IRQ!)
            0xA2, 0x77, // LDX #$77 (MUST execute BEFORE IRQ1 fires!)
            0xEA, // NOP (IRQ1 fires before this!)
        ],
    );

    cpu.step(&mut bus); // LDA #$A4
    cpu.step(&mut bus); // STA $7402 -> irq_disable = 0x04 (TIQ masked), io_buffer = 0xA4
    assert_eq!(cpu.irq_disable(), irq::TIQ);
    cpu.step(&mut bus); // LDA $7403 -> A = (0xA4 & 0xF8) | 0x03 = 0xA3
    assert_eq!(cpu.a, 0xA0 | irq::IRQ1 | irq::IRQ2);

    // CLI has 1-instruction delay: LDX #$77 runs first, THEN IRQ1 ($E100) fires (since TIQ masked & IRQ1 > IRQ2)!
    cpu.step(&mut bus); // CLI
    assert!(!cpu.get_flag(flags::I));
    assert_eq!(cpu.step(&mut bus), 2); // LDX #$77 executes BEFORE IRQ!
    assert_eq!(cpu.x, 0x77);
    assert_eq!(cpu.pc, 0xE00B);

    assert_eq!(cpu.step(&mut bus), 8); // IRQ1 fires!
    assert_eq!(cpu.pc, 0xE100);
    assert!(cpu.get_flag(flags::I));

    // Now test TIQ > IRQ1 > IRQ2 when TIQ is pending and unmasked!
    cpu.set_flag(flags::I, false);
    cpu.set_irq_disable(0);
    // Let timer fire by advancing 1024 cycles via NOPs or triggering underflow on a single step:
    cpu.timer.write_reload(0);
    cpu.timer.write_control(0);
    cpu.timer.write_control(1);
    cpu.timer.prescaler = 2; // Will expire on next 2-cycle instruction!
    cpu.pc = 0xE100;
    load_code(&mut bus, &cpu, 0xE100, &[0xEA, 0xEA]); // NOP, NOP
    cpu.set_flag(flags::I, true); // inhibit IRQ during NOP
    cpu.step(&mut bus); // NOP expires timer -> tiq_pending = true!
    assert!(cpu.tiq_pending());

    cpu.set_flag(flags::I, false);
    assert_eq!(cpu.step(&mut bus), 8); // TIQ beats IRQ1 and IRQ2!
    assert_eq!(cpu.pc, 0xE300);

    // Mask TIQ and IRQ1 -> IRQ2 ($E200) fires!
    cpu.set_irq_disable(irq::TIQ | irq::IRQ1);
    cpu.set_flag(flags::I, false);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pc, 0xE200);

    // NMI beats everything even when I=1 and all maskable IRQs are disabled!
    cpu.set_flag(flags::I, true);
    cpu.set_irq_disable(irq::ALL);
    cpu.set_nmi_line(true);
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pc, 0xE400);
    // Keeping NMI line high does NOT re-trigger (edge-triggered!).
    load_code(&mut bus, &cpu, 0xE400, &[0xEA]);
    assert_eq!(cpu.step(&mut bus), 2);
    assert_eq!(cpu.pc, 0xE401);

    // BRK ($00) vectors through IRQ2 ($FFF6), pushes PC+2 and P|B, clears D and T, sets I=1!
    cpu.set_flag(flags::D, true);
    cpu.set_flag(flags::I, false);
    cpu.sp = 0xFF;
    cpu.pc = 0xE410;
    load_code(&mut bus, &cpu, 0xE410, &[0x00, 0x99]); // BRK #$99
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pc, 0xE200);
    assert!(cpu.get_flag(flags::I));
    assert!(!cpu.get_flag(flags::D));
    assert!(!cpu.get_flag(flags::T));
    let pushed_p = bus.read_phys_raw(cpu.translate_stack(0xFD));
    let pushed_lo = bus.read_phys_raw(cpu.translate_stack(0xFE));
    let pushed_hi = bus.read_phys_raw(cpu.translate_stack(0xFF));
    assert_eq!(u16::from_le_bytes([pushed_lo, pushed_hi]), 0xE412);
    assert_ne!(pushed_p & flags::B, 0);
    assert_ne!(pushed_p & flags::D, 0);
    assert_eq!(pushed_p & flags::T, 0);
}

// ============================================================================
// 10. Disassembler (All 21 Addressing Modes, Side-Effect-Free)
// ============================================================================

#[test]
fn disassembler_covers_all_modes_and_is_side_effect_free() {
    let cases: &[(&[u8], u16, &str, u8)] = &[
        (&[0xEA], 0xE000, "NOP", 1),
        (&[0x0A], 0xE000, "ASL A", 1),
        (&[0xA9, 0x42], 0xE000, "LDA #$42", 2),
        (&[0xA5, 0x10], 0xE000, "LDA $10", 2),
        (&[0xB5, 0x10], 0xE000, "LDA $10,X", 2),
        (&[0xB6, 0x10], 0xE000, "LDX $10,Y", 2),
        (&[0xB2, 0x10], 0xE000, "LDA ($10)", 2),
        (&[0x80, 0xFE], 0xE010, "BRA $E010", 2),
        (&[0x44, 0x10], 0xE000, "BSR $E012", 2),
        (&[0x0F, 0x20, 0x05], 0xE000, "BBR0 $20, $E008", 3),
        (&[0xFF, 0x20, 0xFD], 0xE010, "BBS7 $20, $E010", 3),
        (&[0xAD, 0x34, 0x12], 0xE000, "LDA $1234", 3),
        (&[0xBD, 0x34, 0x12], 0xE000, "LDA $1234,X", 3),
        (&[0xB9, 0x34, 0x12], 0xE000, "LDA $1234,Y", 3),
        (&[0x6C, 0x34, 0x12], 0xE000, "JMP ($1234)", 3),
        (&[0x7C, 0x34, 0x12], 0xE000, "JMP ($1234,X)", 3),
        (&[0xA1, 0x20], 0xE000, "LDA ($20,X)", 2),
        (&[0xB1, 0x20], 0xE000, "LDA ($20),Y", 2),
        (&[0x83, 0x0F, 0x30], 0xE000, "TST #$0F, $30", 3),
        (&[0xA3, 0x0F, 0x30], 0xE000, "TST #$0F, $30,X", 3),
        (&[0x93, 0x80, 0x00, 0x20], 0xE000, "TST #$80, $2000", 4),
        (&[0xB3, 0x80, 0x00, 0x20], 0xE000, "TST #$80, $2000,X", 4),
        (
            &[0x73, 0x00, 0x20, 0x00, 0x40, 0x00, 0x01],
            0xE000,
            "TII $2000, $4000, $0100",
            7,
        ),
        (&[0x53, 0x02], 0xE000, "TAM #$02", 2),
        (&[0x43, 0x01], 0xE000, "TMA #$01", 2),
        (&[0x03, 0x05], 0xE000, "ST0 #$05", 2),
        (&[0xD4], 0xE000, "CSH", 1),
        (&[0x54], 0xE000, "CSL", 1),
        (&[0xF4], 0xE000, "SET", 1),
        (&[0x0B], 0xE000, "*NOP", 1),
    ];

    for &(bytes, addr, expected, exp_len) in cases {
        let dis = disassemble_bytes(addr, bytes);
        assert_eq!(dis.len, exp_len, "len mismatch for {expected}");
        assert_eq!(dis.to_string(), expected);
    }

    // Verify `disassemble_at` translates through MPR and performs zero `bus.read` calls!
    let mut bus = TestBus::new();
    let cpu = setup_pce_cpu(&mut bus);
    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[0xE3, 0x00, 0x30, 0x02, 0x00, 0x20, 0x00],
    );
    bus.read_count = 0;
    let dis = disassemble_at(&cpu, &bus, 0xE000);
    assert_eq!(bus.read_count, 0);
    assert_eq!(dis.to_string(), "TIA $3000, $0002, $0020");
    assert_eq!(dis.len, 7);
}

// ============================================================================
// 11. Deterministic SaveState Serialization & Split-Run Bit-Exactness
// ============================================================================

#[test]
fn savestate_roundtrip_and_split_run_determinism() {
    let mut bus_a = TestBus::new();
    let mut cpu_a = setup_pce_cpu(&mut bus_a);

    // Populate a rich program exercising MMU, SET, BCD, block transfer, timer, and stack.
    let program: &[u8] = &[
        0xD4, // CSH
        0xA9, 0x05, // LDA #$05
        0x8D, 0x00, 0x0C, // STA $0C00 (timer reload = 5)
        0xA9, 0x01, // LDA #$01
        0x8D, 0x01, 0x0C, // STA $0C01 (start timer)
        0xA2, 0x10, // LDX #$10
        0xA9, 0x25, // LDA #$25
        0x85, 0x10, // STA $10
        0xF8, // SED
        0x18, // CLC
        0xF4, // SET
        0x69, 0x37, // T-ADC #$37 -> ZP[$10] = $62 BCD
        0xD8, // CLD
        0x73, 0x00, 0x20, 0x00, 0x40, 0x20, 0x00, // TII $2000, $4000, $0020
        0x03, 0x05, // ST0 #$05
        0x13, 0xAA, // ST1 #$AA
        0x23, 0x55, // ST2 #$55
        0x54, // CSL
        0xEA, // NOP
    ];
    load_code(&mut bus_a, &cpu_a, 0xE000, program);

    let mut bus_b = TestBus::new();
    let mut cpu_b = setup_pce_cpu(&mut bus_b);
    load_code(&mut bus_b, &cpu_b, 0xE000, program);

    // Run CPU A straight through all 16 instructions.
    for _ in 0..16 {
        cpu_a.step(&mut bus_a);
    }

    // Run CPU B for 8 instructions, snapshot bytes, restore into CPU C, continue 8 instructions!
    for _ in 0..8 {
        cpu_b.step(&mut bus_b);
    }
    let snapshot: [u8; CPU_HUC6280_STATE_BYTES] = cpu_b.to_bytes();
    let mut cpu_c = CpuHuC6280::from_bytes(&snapshot);
    assert_eq!(cpu_c, cpu_b);
    for _ in 0..8 {
        cpu_c.step(&mut bus_b);
    }

    assert_eq!(cpu_c, cpu_a);
    assert_eq!(cpu_c.to_bytes(), cpu_a.to_bytes());
    assert_eq!(bus_b.mem, bus_a.mem);
    assert_eq!(bus_b.vdc_writes, bus_a.vdc_writes);
}

#[test]
fn rti_restores_t_flag_sei_plp_delay_and_run_helpers() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    bus.write_vector(0x00, vectors::IRQ1, 0xE700);

    // 1) RTI restores T=1 from stack so the following ORA executes in T-mode on ZP[X]!
    cpu.a = 0xAA;
    cpu.x = 0x15;
    write_zp_raw(&mut bus, &cpu, 0x15, 0x04);
    cpu.sp = 0xFC;
    // Stack frame for RTI: P at $FD, PC_lo at $FE, PC_hi at $FF -> return to $E020 with T=1!
    bus.write_phys(cpu.translate_stack(0xFD), flags::T | flags::C);
    bus.write_phys(cpu.translate_stack(0xFE), 0x20);
    bus.write_phys(cpu.translate_stack(0xFF), 0xE0);
    load_code(&mut bus, &cpu, 0xE000, &[0x40]); // RTI
    load_code(&mut bus, &cpu, 0xE020, &[0x09, 0x03]); // ORA #$03 (T-mode -> ZP[$15] = 0x07, 5 cyc)

    assert_eq!(cpu.step(&mut bus), 7); // RTI
    assert_eq!(cpu.pc, 0xE020);
    assert!(cpu.get_flag(flags::T));
    assert!(cpu.get_flag(flags::C));
    assert_eq!(cpu.step(&mut bus), 5); // T-ORA #$03
    assert_eq!(read_zp_raw(&bus, &cpu, 0x15), 0x07);
    assert_eq!(cpu.a, 0xAA);
    assert!(!cpu.get_flag(flags::T));

    // 2) SEI 1-instruction polling delay: IRQ1 asserted while I=0 still fires right after SEI!
    cpu.p = 0x00;
    cpu.pc = 0xE040;
    load_code(&mut bus, &cpu, 0xE040, &[0x78, 0xEA]); // SEI; NOP
    assert_eq!(cpu.step(&mut bus), 2); // SEI (latches old I=0)
    assert!(cpu.get_flag(flags::I));
    cpu.set_irq1_line(true);
    assert_eq!(cpu.step(&mut bus), 8); // IRQ1 fires using delayed old I=0!
    assert_eq!(cpu.pc, 0xE700);
    cpu.set_irq1_line(false);

    // 3) PLP 1-instruction polling delay when clearing I
    cpu.p = flags::I;
    cpu.sp = 0xFE;
    bus.write_phys(cpu.translate_stack(0xFF), 0x00); // clears I
    cpu.pc = 0xE050;
    load_code(&mut bus, &cpu, 0xE050, &[0x28, 0xA9, 0x99, 0xEA]); // PLP; LDA #$99; NOP
    cpu.set_irq1_line(true);
    assert_eq!(cpu.step(&mut bus), 4); // PLP clears I (latches old I=1)
    assert!(!cpu.get_flag(flags::I));
    assert_eq!(cpu.step(&mut bus), 2); // LDA #$99 executes BEFORE IRQ1!
    assert_eq!(cpu.a, 0x99);
    assert_eq!(cpu.step(&mut bus), 8); // NOW IRQ1 fires!
    assert_eq!(cpu.pc, 0xE700);
    cpu.set_irq1_line(false);

    // 4) step_with_trace, run_cycles, and run_master_cycles
    cpu.p = flags::I;
    cpu.pc = 0xE100;
    load_code(
        &mut bus,
        &cpu,
        0xE100,
        &[0xEA, 0xEA, 0xEA, 0xEA, 0x80, (-2i8) as u8],
    );
    let (c, tr) = cpu.step_with_trace(&mut bus);
    assert_eq!(c, 2);
    assert_eq!(tr.pc, 0xE100);
    assert_eq!(tr.opcode, 0xEA);
    assert_eq!(cpu.run_cycles(&mut bus, 10), 10); // 3 NOPs (6) + 1 BRA (4) = 10
    assert_eq!(cpu.run_master_cycles(&mut bus, 24), 24); // 2 BRA * 4 cyc * 3 master = 24
}

#[test]
fn block_transfer_ticks_internal_timer_and_fires_tiq_after() {
    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    bus.write_vector(0x00, vectors::TIQ, 0xE900);

    // Enable timer with reload=0 (1024 high-speed cycles).
    cpu.timer.write_reload(0);
    cpu.timer.write_control(1);
    cpu.set_flag(flags::I, false);
    for i in 0..200u16 {
        bus.write_phys(cpu.translate(0x4000 + i), (i as u8).wrapping_mul(3));
    }
    // TII $4000, $6000, $00C8 (200 bytes -> 17 + 6*200 = 1217 cycles > 1024!)
    load_code(
        &mut bus,
        &cpu,
        0xE000,
        &[0x73, 0x00, 0x40, 0x00, 0x60, 0xC8, 0x00, 0xEA],
    );

    assert_eq!(cpu.step(&mut bus), 17 + 6 * 200);
    assert_eq!(cpu.pc, 0xE007);
    assert!(cpu.tiq_pending());
    for i in 0..200u16 {
        assert_eq!(
            bus.read_phys_raw(cpu.translate(0x6000 + i)),
            (i as u8).wrapping_mul(3)
        );
    }
    // Very next step services TIQ!
    assert_eq!(cpu.step(&mut bus), 8);
    assert_eq!(cpu.pc, 0xE900);
}

#[test]
fn all_256_opcodes_execute_with_exact_base_cycles() {
    let mut bus = TestBus::new();
    let mut covered = [false; 256];

    for op_idx in 0..256usize {
        let opcode = op_idx as u8;
        let info = &OPCODE_TABLE[op_idx];
        let mut cpu = setup_pce_cpu(&mut bus);
        cpu.a = 0x35;
        cpu.x = 0x04;
        cpu.y = 0x02;
        cpu.sp = 0xF0;
        // Set flags so conditional branches are NOT taken on their default pass (exact base_cycles),
        // while keeping D=0 and T=0 and I=1.
        cpu.p = match opcode {
            0x10 => flags::N | flags::I, // BPL not taken
            0x30 => flags::I,            // BMI not taken
            0x50 => flags::V | flags::I, // BVC not taken
            0x70 => flags::I,            // BVS not taken
            0x90 => flags::C | flags::I, // BCC not taken
            0xB0 => flags::I,            // BCS not taken
            0xD0 => flags::Z | flags::I, // BNE not taken
            0xF0 => flags::I,            // BEQ not taken
            _ => flags::I,
        };

        // Initialize ZP pointers ($20 -> $4200, $24 -> $4200) and BBR/BBS bit values (not taken).
        write_zp_raw(&mut bus, &cpu, 0x20, 0x00);
        write_zp_raw(&mut bus, &cpu, 0x21, 0x42);
        write_zp_raw(&mut bus, &cpu, 0x24, 0x00);
        write_zp_raw(&mut bus, &cpu, 0x25, 0x42);
        if (opcode & 0x0F) == 0x0F {
            // BBR0..7 need bit=1 to not branch; BBS0..7 need bit=0 to not branch.
            write_zp_raw(
                &mut bus,
                &cpu,
                0x20,
                if opcode < 0x80 { 0xFF } else { 0x00 },
            );
        }

        // Stack frame for RTS / RTI and vectors for BRK.
        bus.write_phys(cpu.translate_stack(0xF1), 0x04);
        bus.write_phys(cpu.translate_stack(0xF2), 0x00);
        bus.write_phys(cpu.translate_stack(0xF3), 0xE2);
        bus.write_vector(0x00, vectors::IRQ2, 0xE300);

        // Indirect jump target at $4200 and $4204 -> $E400.
        bus.write_phys(cpu.translate(0x4200), 0x00);
        bus.write_phys(cpu.translate(0x4201), 0xE4);
        bus.write_phys(cpu.translate(0x4204), 0x00);
        bus.write_phys(cpu.translate(0x4205), 0xE4);

        let instr: Vec<u8> = match info.mode {
            AddressingMode::Implied | AddressingMode::Accumulator => vec![opcode],
            AddressingMode::Immediate => vec![opcode, 0x04],
            AddressingMode::ZeroPage
            | AddressingMode::ZeroPageX
            | AddressingMode::ZeroPageY
            | AddressingMode::ZeroPageIndirect
            | AddressingMode::IndirectX
            | AddressingMode::IndirectY => vec![opcode, 0x20],
            AddressingMode::Relative => vec![opcode, 0x06],
            AddressingMode::ZeroPageRelative => vec![opcode, 0x20, 0x06],
            AddressingMode::Absolute
            | AddressingMode::AbsoluteX
            | AddressingMode::AbsoluteY
            | AddressingMode::Indirect
            | AddressingMode::AbsoluteIndexedIndirect => vec![opcode, 0x00, 0x42],
            AddressingMode::ImmediateZeroPage | AddressingMode::ImmediateZeroPageX => {
                vec![opcode, 0x0F, 0x20]
            }
            AddressingMode::ImmediateAbsolute | AddressingMode::ImmediateAbsoluteX => {
                vec![opcode, 0x0F, 0x00, 0x42]
            }
            AddressingMode::BlockTransfer => vec![opcode, 0x00, 0x40, 0x00, 0x60, 0x02, 0x00],
        };
        assert_eq!(instr.len(), usize::from(info.mode.instruction_len()));
        load_code(&mut bus, &cpu, 0xE000, &instr);

        let cyc = cpu.step(&mut bus);
        let expected_cyc = if info.mode == AddressingMode::BlockTransfer {
            17 + 6 * 2
        } else {
            u32::from(info.base_cycles)
        };
        assert_eq!(
            cyc, expected_cyc,
            "cycle count mismatch for opcode {opcode:#04X} ({} {:?})",
            info.mnemonic, info.mode
        );

        // Verify PC advanced cleanly for non-control-flow instructions.
        if !matches!(
            opcode,
            0x00 | 0x20 | 0x40 | 0x44 | 0x4C | 0x60 | 0x6C | 0x7C | 0x80
        ) {
            assert_eq!(
                cpu.pc,
                0xE000u16.wrapping_add(u16::from(info.mode.instruction_len())),
                "PC len mismatch for opcode {opcode:#04X} ({})",
                info.mnemonic
            );
        }

        // Also test every conditional branch in its TAKEN state (4 cycles)!
        if matches!(
            opcode,
            0x10 | 0x30 | 0x50 | 0x70 | 0x90 | 0xB0 | 0xD0 | 0xF0
        ) {
            cpu.pc = 0xE000;
            cpu.p ^= match opcode {
                0x10 | 0x30 => flags::N,
                0x50 | 0x70 => flags::V,
                0x90 | 0xB0 => flags::C,
                _ => flags::Z,
            };
            assert_eq!(
                cpu.step(&mut bus),
                4,
                "taken branch {opcode:#04X} must take 4 cycles"
            );
            assert_eq!(cpu.pc, 0xE008);
        }

        covered[op_idx] = true;
    }

    assert!(covered.iter().all(|&c| c));
}

#[cfg(feature = "serde")]
#[test]
fn serde_roundtrip_all_state() {
    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
    assert_serde::<CpuHuC6280>();
    assert_serde::<wasmulator_cpu_huc6280::HuC6280Timer>();
    assert_serde::<wasmulator_cpu_huc6280::CpuHuC6280Trace>();
    assert_serde::<AddressingMode>();

    let mut bus = TestBus::new();
    let mut cpu = setup_pce_cpu(&mut bus);
    cpu.a = 0x12;
    cpu.x = 0x34;
    cpu.y = 0x56;
    cpu.sp = 0x78;
    cpu.p = flags::N | flags::D | flags::C;
    cpu.timer.write_reload(0x3F);
    cpu.timer.write_control(1);
    cpu.set_irq_disable(irq::IRQ1);
    cpu.set_irq2_line(true);
    let trace = cpu.trace_snapshot(&bus);
    assert_eq!(trace.pc, 0xE000);

    let bytes = cpu.to_bytes();
    let restored = CpuHuC6280::from_bytes(&bytes);
    assert_eq!(restored, cpu);
}

// ============================================================================
// 12. SingleStepTests/65x02 (`wdc65c02/v1`) Zero-Dep JSON Vector Harness
// ============================================================================

#[derive(Debug)]
enum JsonVal {
    Num(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
    Null,
}

impl JsonVal {
    fn as_u8(&self) -> u8 {
        match self {
            JsonVal::Num(n) => *n as u8,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }

    fn as_u16(&self) -> u16 {
        match self {
            JsonVal::Num(n) => *n as u16,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            JsonVal::Str(s) => s.as_str(),
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[JsonVal] {
        match self {
            JsonVal::Arr(v) => v.as_slice(),
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn field(&self, key: &str) -> &JsonVal {
        match self {
            JsonVal::Obj(entries) => entries
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("missing JSON field '{key}'")),
            other => panic!("expected JSON object, got {other:?}"),
        }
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
            b'"' => JsonVal::Str(self.parse_str()),
            b'[' => self.parse_arr(),
            b'{' => self.parse_obj(),
            b'n' => {
                self.pos += 4;
                JsonVal::Null
            }
            b't' => {
                self.pos += 4;
                JsonVal::Num(1)
            }
            b'f' => {
                self.pos += 5;
                JsonVal::Num(0)
            }
            _ => JsonVal::Num(self.parse_num()),
        }
    }

    fn parse_str(&mut self) -> String {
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

/// Returns `true` if `opcode` has identical ISA semantics on WDC 65C02 and HuC6280
/// (excluding HuC6280-exclusive extensions that were NOPs on WDC 65C02, WDC-only
/// `WAI`/`STP`, multi-byte WDC NOPs that are 1-byte NOPs on HuC6280, and `BRK` which
/// vectors through `$FFF6` on HuC6280 vs `$FFFE` on WDC 65C02).
fn is_wdc65c02_shared_opcode(opcode: u8) -> bool {
    if !OPCODE_TABLE[usize::from(opcode)].official {
        return false;
    }
    !matches!(
        opcode,
        // BRK vectors to $FFF6 on HuC6280 vs $FFFE on WDC 65C02.
        0x00
        // HuC6280-exclusive instructions (were NOPs on WDC 65C02):
        | 0x02 // SXY
        | 0x03 // ST0
        | 0x13 // ST1
        | 0x22 // SAX
        | 0x23 // ST2
        | 0x42 // SAY
        | 0x43 // TMA
        | 0x44 // BSR
        | 0x53 // TAM
        | 0x54 // CSL
        | 0x62 // CLA
        | 0x73 // TII
        | 0x82 // CLX
        | 0x83 // TST zp
        | 0x93 // TST abs
        | 0xA3 // TST zp,X
        | 0xB3 // TST abs,X
        | 0xC2 // CLY
        | 0xC3 // TDD
        | 0xD3 // TIN
        | 0xD4 // CSH
        | 0xE3 // TIA
        | 0xF3 // TAI
        | 0xF4 // SET
    )
}

/// Flat 64 KiB RAM bus for `SingleStepTests/65x02/wdc65c02` verification.
///
/// With `mpr = [0, 0, 2, 3, 4, 5, 6, 7]`, HuC6280 zero-page (`MPR1` `$2000..$20FF`) and
/// stack (`MPR1` `$2100..$21FF`) map cleanly onto physical `$0000..$00FF` and `$0100..$01FF`!
struct Flat64kBus {
    ram: [u8; 65536],
}

impl Flat64kBus {
    fn new() -> Self {
        Self { ram: [0u8; 65536] }
    }
}

impl BusHuC6280 for Flat64kBus {
    fn read(&mut self, phys_addr: u32) -> u8 {
        self.ram[(phys_addr & 0xFFFF) as usize]
    }

    fn write(&mut self, phys_addr: u32, val: u8) {
        self.ram[(phys_addr & 0xFFFF) as usize] = val;
    }

    fn peek(&self, phys_addr: u32) -> u8 {
        self.ram[(phys_addr & 0xFFFF) as usize]
    }
}

fn find_single_step_wdc65c02_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("WASMULATOR_WDC65C02_TESTS_DIR") {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            let v1 = p.join("v1");
            return Some(if v1.is_dir() { v1 } else { p });
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        "../../../local/test-suites/pce/wdc65c02/v1",
        "../../../local/test-suites/pce/single-step-wdc65c02/v1",
        "../../../local/test-suites/pce/single-step-wdc65c02",
        "../../../local/test-suites/pce/wdc65c02",
        "../../../local/test-suites/wdc65c02/v1",
    ];
    for rel in candidates {
        let p = manifest_dir.join(rel);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

/// Run `SingleStepTests/65x02/wdc65c02` vectors for a single shared opcode, returning
/// `(ran_cases, skipped_mpr1_window_cases)`.
fn run_wdc65c02_json(opcode: u8, json_text: &str, max_cases: usize) -> (usize, usize) {
    let root = JsonParser::new(json_text).parse_val();
    let cases = root.as_arr();
    let mut bus = Flat64kBus::new();
    let mut ran = 0usize;
    let mut skipped = 0usize;

    for case in cases.iter().take(max_cases) {
        let name = case.field("name").as_str();
        let init = case.field("initial");
        let fin = case.field("final");

        let init_pc = init.field("pc").as_u16();
        let init_ram = init.field("ram").as_arr();
        let fin_ram = fin.field("ram").as_arr();

        // Skip only the subset of vectors whose logical addresses fall in `$2000..=$3FFF`,
        // because HuC6280 routes ZP/stack through `MPR1` (`$2000..=$3FFF`) which aliases
        // bank 0 (`$0000..=$1FFF`) when `mpr = [0, 0, 2, 3, 4, 5, 6, 7]`.
        let touches_slot1 = (0x2000..=0x3FFF).contains(&init_pc)
            || init_ram
                .iter()
                .chain(fin_ram.iter())
                .any(|e| (0x2000..=0x3FFF).contains(&e.as_arr()[0].as_u16()));
        if touches_slot1 {
            skipped += 1;
            continue;
        }

        let mut cpu = CpuHuC6280::new();
        cpu.mpr = [0, 0, 2, 3, 4, 5, 6, 7];
        cpu.high_speed = true;
        cpu.pc = init_pc;
        cpu.sp = init.field("s").as_u8();
        cpu.a = init.field("a").as_u8();
        cpu.x = init.field("x").as_u8();
        cpu.y = init.field("y").as_u8();
        // WDC 65C02 keeps bit 5 always 1 (unused), whereas HuC6280 uses bit 5 for T-flag!
        cpu.p = init.field("p").as_u8() & !(flags::T | flags::B);

        for entry in init_ram {
            let pair = entry.as_arr();
            bus.ram[pair[0].as_u16() as usize] = pair[1].as_u8();
        }

        let is_decimal = cpu.get_flag(flags::D);
        let is_adc = matches!(
            opcode,
            0x61 | 0x65 | 0x69 | 0x6D | 0x71 | 0x72 | 0x75 | 0x79 | 0x7D
        );
        let is_sbc = matches!(
            opcode,
            0xE1 | 0xE5 | 0xE9 | 0xED | 0xF1 | 0xF2 | 0xF5 | 0xF9 | 0xFD
        );
        let is_nv_divergent = matches!(opcode, 0x04 | 0x0C | 0x14 | 0x1C | 0x89);

        // On invalid BCD nibbles (`0xA..=0xF`), WDC 65C02 `SBC` double-borrows into the high
        // nibble whereas HuC6280 adjusts nibbles independently (verified by SingleStepTests/huc6280).
        // Skip only invalid-BCD `SBC` cases in the WDC 65C02 harness.
        if is_decimal && is_sbc {
            let init_a = cpu.a;
            let rhs = match opcode {
                0xE9 => bus.ram[init_pc.wrapping_add(1) as usize],
                0xF2 => {
                    let zp = bus.ram[init_pc.wrapping_add(1) as usize];
                    let ptr = u16::from_le_bytes([
                        bus.ram[zp as usize],
                        bus.ram[zp.wrapping_add(1) as usize],
                    ]);
                    bus.ram[ptr as usize]
                }
                _ => 0,
            };
            let invalid_bcd =
                (init_a & 0x0F) > 9 || (init_a >> 4) > 9 || (rhs & 0x0F) > 9 || (rhs >> 4) > 9;
            if invalid_bcd {
                skipped += 1;
                continue;
            }
        }

        let _ = cpu.step(&mut bus);

        assert_eq!(cpu.pc, fin.field("pc").as_u16(), "PC mismatch on {name}");
        assert_eq!(cpu.sp, fin.field("s").as_u8(), "SP mismatch on {name}");
        assert_eq!(cpu.a, fin.field("a").as_u8(), "A mismatch on {name}");
        assert_eq!(cpu.x, fin.field("x").as_u8(), "X mismatch on {name}");
        assert_eq!(cpu.y, fin.field("y").as_u8(), "Y mismatch on {name}");

        let mut flag_mask = !(flags::T | flags::B);
        if is_nv_divergent {
            // HuC6280 updates N & V on TSB/TRB/BIT #imm; WDC 65C02 leaves N & V unchanged.
            flag_mask &= !(flags::N | flags::V);
        }
        if is_decimal && (is_adc || is_sbc) {
            // HuC6280 leaves V unchanged in decimal mode; WDC 65C02 updates V.
            flag_mask &= !flags::V;
        }
        assert_eq!(
            cpu.p & flag_mask,
            fin.field("p").as_u8() & flag_mask,
            "P mismatch on {name} (op {opcode:#04X}): actual={:#04X}, expected={:#04X}",
            cpu.p,
            fin.field("p").as_u8()
        );

        for entry in fin_ram {
            let pair = entry.as_arr();
            let addr = pair[0].as_u16();
            let expected = pair[1].as_u8();
            let actual = bus.ram[addr as usize];
            if opcode == 0x08 && addr == (0x0100 | u16::from(init.field("s").as_u8())) {
                // `PHP` pushes bit 5 = 0 on HuC6280 (T=0) vs bit 5 = 1 on WDC 65C02.
                assert_eq!(
                    actual & !flags::T,
                    expected & !flags::T,
                    "PHP stacked P mismatch on {name}"
                );
            } else {
                assert_eq!(
                    actual, expected,
                    "RAM[{addr:#06X}] mismatch on {name} (op {opcode:#04X})"
                );
            }
        }

        ran += 1;
    }

    (ran, skipped)
}

#[test]
fn single_step_wdc65c02_json_harness_self_test() {
    // Clean-room synthetic vectors matching SingleStepTests/65x02/wdc65c02 v1 schema:
    // 1) ADC #$19 in CMOS BCD mode (`69`, D=1, C=1: $45 + $19 + 1 = $65)
    // 2) SBC #$0F in CMOS BCD mode (`E9`, D=1, C=1: $00 - $0F = $8B, C=0, N=1)
    // 3) TSB $40 (`04`, A=$0F, [$40]=$F0 -> Z=1, [$40]=$FF)
    let sample_adc = r#"[
      {
        "name": "69 bcd synthetic",
        "initial": {
          "pc": 4096, "s": 250, "a": 69, "x": 1, "y": 2, "p": 41,
          "ram": [[4096, 105], [4097, 25]]
        },
        "final": {
          "pc": 4098, "s": 250, "a": 101, "x": 1, "y": 2, "p": 40,
          "ram": [[4096, 105], [4097, 25]]
        },
        "cycles": []
      }
    ]"#;
    let (ran, skipped) = run_wdc65c02_json(0x69, sample_adc, 10);
    assert_eq!((ran, skipped), (1, 0));

    // 2) SBC #$09 in CMOS BCD mode (`E9`, D=1, C=1: $10 - $09 = $01, C=1)
    let sample_sbc = r#"[
      {
        "name": "e9 bcd valid synthetic",
        "initial": {
          "pc": 4096, "s": 250, "a": 16, "x": 0, "y": 0, "p": 41,
          "ram": [[4096, 233], [4097, 9]]
        },
        "final": {
          "pc": 4098, "s": 250, "a": 1, "x": 0, "y": 0, "p": 41,
          "ram": [[4096, 233], [4097, 9]]
        },
        "cycles": []
      }
    ]"#;
    let (ran, skipped) = run_wdc65c02_json(0xE9, sample_sbc, 10);
    assert_eq!((ran, skipped), (1, 0));

    let sample_tsb = r#"[
      {
        "name": "04 tsb synthetic",
        "initial": {
          "pc": 4096, "s": 250, "a": 15, "x": 0, "y": 0, "p": 32,
          "ram": [[4096, 4], [4097, 64], [64, 240]]
        },
        "final": {
          "pc": 4098, "s": 250, "a": 15, "x": 0, "y": 0, "p": 34,
          "ram": [[4096, 4], [4097, 64], [64, 255]]
        },
        "cycles": []
      }
    ]"#;
    let (ran, skipped) = run_wdc65c02_json(0x04, sample_tsb, 10);
    assert_eq!((ran, skipped), (1, 0));
}

#[test]
fn single_step_tests_wdc65c02_if_present() {
    let Some(dir) = find_single_step_wdc65c02_dir() else {
        // Optional external vectors under git-ignored `local/test-suites/pce/` not yet fetched.
        return;
    };

    let mut entries: Vec<(u8, PathBuf)> = std::fs::read_dir(&dir)
        .expect("read SingleStepTests/65x02/wdc65c02 directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .filter_map(|p| {
            let stem = p.file_stem()?.to_str()?;
            let op = u8::from_str_radix(stem, 16).ok()?;
            Some((op, p))
        })
        .collect();
    entries.sort_by_key(|(op, _)| *op);

    let mut tested_opcodes = 0usize;
    let mut total_ran = 0usize;
    let mut total_skipped = 0usize;
    for (op, path) in entries {
        if !is_wdc65c02_shared_opcode(op) {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read wdc65c02 JSON file");
        let (ran, skipped) = run_wdc65c02_json(op, &text, usize::MAX);
        tested_opcodes += 1;
        total_ran += ran;
        total_skipped += skipped;
    }

    println!(
        "SingleStepTests/wdc65c02: passed {total_ran} vectors across {tested_opcodes} shared opcodes (skipped {total_skipped} MPR1-window cases)"
    );
    assert!(
        tested_opcodes > 0 && total_ran > 0,
        "SingleStepTests/wdc65c02 directory contained no compatible JSON vectors"
    );
}

// ============================================================================
// 13. SingleStepTests/huc6280 (`v1/*.json.bin`) Native Binary Vector Harness
// ============================================================================

fn find_single_step_huc6280_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("WASMULATOR_HUC6280_TESTS_DIR") {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            let v1 = p.join("v1");
            return Some(if v1.is_dir() { v1 } else { p });
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        "../../../local/test-suites/pce/single-step-huc6280/v1",
        "../../../local/test-suites/pce/single-step-huc6280",
        "../../../local/test-suites/huc6280/v1",
    ];
    for rel in candidates {
        let p = manifest_dir.join(rel);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

#[derive(Debug)]
struct HuC6280TestState {
    a: u8,
    x: u8,
    y: u8,
    s: u8,
    p: u8,
    pc: u16,
    mpr: [u8; 8],
    ram: Vec<(u32, u8)>,
}

fn read_le_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_le_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn parse_huc6280_bin_state(buf: &[u8], start: usize) -> (usize, HuC6280TestState) {
    let full_sz = read_le_u32(buf, start) as usize;
    let mut ptr = start + 4;
    let a = buf[ptr];
    let x = buf[ptr + 1];
    let y = buf[ptr + 2];
    let s = buf[ptr + 3];
    let p = buf[ptr + 4];
    ptr += 5;
    let pc = read_le_u16(buf, ptr);
    ptr += 2;
    let mut mpr = [0u8; 8];
    mpr.copy_from_slice(&buf[ptr..ptr + 8]);
    ptr += 8;
    let num_ram = read_le_u32(buf, ptr) as usize;
    ptr += 4;
    let mut ram = Vec::with_capacity(num_ram);
    for _ in 0..num_ram {
        let addr = read_le_u32(buf, ptr);
        let val = buf[ptr + 4];
        ptr += 5;
        ram.push((addr, val));
    }
    (
        full_sz,
        HuC6280TestState {
            a,
            x,
            y,
            s,
            p,
            pc,
            mpr,
            ram,
        },
    )
}

/// 2 MiB raw physical bus for `SingleStepTests/huc6280` vectors.
struct Raw2MBus {
    mem: Vec<u8>,
    touched: Vec<u32>,
}

impl Raw2MBus {
    fn new() -> Self {
        Self {
            mem: vec![0u8; 1 << 21],
            touched: Vec::with_capacity(64),
        }
    }

    fn set_ram(&mut self, entries: &[(u32, u8)]) {
        for &(addr, val) in entries {
            let idx = addr & 0x1F_FFFF;
            self.mem[idx as usize] = val;
            self.touched.push(idx);
        }
    }

    fn clear_touched(&mut self) {
        for idx in self.touched.drain(..) {
            self.mem[idx as usize] = 0;
        }
    }
}

impl BusHuC6280 for Raw2MBus {
    fn read(&mut self, phys_addr: u32) -> u8 {
        self.mem[(phys_addr & 0x1F_FFFF) as usize]
    }

    fn write(&mut self, phys_addr: u32, val: u8) {
        let idx = phys_addr & 0x1F_FFFF;
        self.mem[idx as usize] = val;
        self.touched.push(idx);
    }

    fn peek(&self, phys_addr: u32) -> u8 {
        self.mem[(phys_addr & 0x1F_FFFF) as usize]
    }
}

/// Run all test vectors in a `SingleStepTests/huc6280` `.json.bin` file.
/// Returns `(ran_cases, skipped_internal_io_cases)`.
fn run_huc6280_bin(opcode: u8, buf: &[u8], max_cases: usize) -> (usize, usize) {
    let num_tests = (read_le_u32(buf, 0) as usize).min(max_cases);
    let mut bus = Raw2MBus::new();
    let mut ptr = 4usize;
    let mut ran = 0usize;
    let mut skipped = 0usize;

    for _ in 0..num_tests {
        let test_sz = read_le_u32(buf, ptr) as usize;
        let rec_start = ptr;
        ptr += 4;

        let name_end = buf[ptr..ptr + 50]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(50);
        let name = std::str::from_utf8(&buf[ptr..ptr + name_end])
            .unwrap_or("<non-utf8>")
            .trim();
        ptr += 50;

        let _rec_op = read_le_u32(buf, ptr);
        ptr += 4;

        let (init_sz, init) = parse_huc6280_bin_state(buf, ptr);
        ptr += init_sz;
        let (fin_sz, fin) = parse_huc6280_bin_state(buf, ptr);
        ptr += fin_sz;
        let expected_cycles = read_le_u32(buf, ptr);
        let rec_cycles = read_le_u32(buf, ptr + 4);
        ptr = rec_start + test_sz;

        // `SingleStepTests/huc6280` treats bank `$FF` `$0C00..=$0FFF` / `$1400..=$17FF` as raw RAM
        // in flat captures (except `ST0`/`ST1`/`ST2` at `$1FE000..=$1FE003`), whereas `CpuHuC6280`
        // decodes internal Timer and IRQ controller registers there. Skip only random vectors
        // whose RAM entries collide with internal Timer/IRQ registers.
        let hits_internal_io = init.ram.iter().chain(fin.ram.iter()).any(|&(addr, _)| {
            let p = addr & 0x1F_FFFF;
            (0x1FEC00..=0x1FEFFF).contains(&p) || (0x1FF400..=0x1FF7FF).contains(&p)
        });
        if hits_internal_io {
            skipped += 1;
            continue;
        }

        // `SingleStepTests/huc6280` does not record the pre-test internal `mpr_latch` in `init`,
        // so `TMA #$00` depends on unrecorded prior setup state; verify all non-zero `TMA` masks.
        if opcode == 0x43 {
            let imm_addr = init.pc.wrapping_add(1);
            let imm_phys = (u32::from(init.mpr[(imm_addr >> 13) as usize]) << 13)
                | u32::from(imm_addr & 0x1FFF);
            let imm = init
                .ram
                .iter()
                .find(|&&(a, _)| (a & 0x1F_FFFF) == imm_phys)
                .map(|&(_, v)| v)
                .unwrap_or(0);
            if imm == 0 {
                skipped += 1;
                continue;
            }
        }

        let is_block = matches!(opcode, 0x73 | 0xC3 | 0xD3 | 0xE3 | 0xF3);
        let truncated_block = is_block && expected_cycles > rec_cycles;

        let mut cpu = CpuHuC6280::new();
        cpu.a = init.a;
        cpu.x = init.x;
        cpu.y = init.y;
        cpu.sp = init.s;
        cpu.p = init.p;
        cpu.pc = init.pc;
        cpu.mpr = init.mpr;
        cpu.high_speed = true;

        bus.set_ram(&init.ram);
        let actual_cycles = cpu.step(&mut bus);

        assert_eq!(
            actual_cycles, expected_cycles,
            "cycle count mismatch on op {opcode:#04X} ({name}): actual={actual_cycles}, expected={expected_cycles}, init={init:?}"
        );
        assert_eq!(cpu.pc, fin.pc, "PC mismatch on op {opcode:#04X} ({name})");
        assert_eq!(cpu.sp, fin.s, "SP mismatch on op {opcode:#04X} ({name})");
        assert_eq!(
            cpu.p & !flags::B,
            fin.p & !flags::B,
            "P mismatch on op {opcode:#04X} ({name}): actual={:#04X}, expected={:#04X}, init_p={:#04X}",
            cpu.p,
            fin.p,
            init.p
        );
        assert_eq!(
            cpu.mpr, fin.mpr,
            "MPR mismatch on op {opcode:#04X} ({name})"
        );

        // On truncated block transfer captures (`expected_cycles > rec_cycles`), the hardware
        // capture rig only recorded the first 500 cycles / 499 RAM bytes, so unrecorded source
        // bytes (and any stack overwrites from them) are absent from `init.ram`. On all
        // untruncated vectors, verify A, X, Y, and every single final RAM byte!
        if !truncated_block {
            assert_eq!(cpu.a, fin.a, "A mismatch on op {opcode:#04X} ({name})");
            assert_eq!(cpu.x, fin.x, "X mismatch on op {opcode:#04X} ({name})");
            assert_eq!(cpu.y, fin.y, "Y mismatch on op {opcode:#04X} ({name})");

            for &(addr, exp_val) in &fin.ram {
                let actual_val = bus.mem[(addr & 0x1F_FFFF) as usize];
                assert_eq!(
                    actual_val, exp_val,
                    "RAM[{addr:#08X}] mismatch on op {opcode:#04X} ({name}): actual={actual_val:#04X}, expected={exp_val:#04X}"
                );
            }
        }

        bus.clear_touched();
        ran += 1;
    }

    (ran, skipped)
}

#[test]
fn single_step_huc6280_bin_harness_self_test() {
    // Build a clean-room synthetic SingleStepTests/huc6280 `.json.bin` payload for `TAM #$04`:
    let mut payload = Vec::new();
    payload.extend_from_slice(&1u32.to_le_bytes()); // num_tests = 1

    let encode_state =
        |a: u8, x: u8, y: u8, s: u8, p: u8, pc: u16, mpr: [u8; 8], ram: &[(u32, u8)]| -> Vec<u8> {
            let mut st = Vec::new();
            st.extend_from_slice(&0u32.to_le_bytes());
            st.extend_from_slice(&[a, x, y, s, p]);
            st.extend_from_slice(&pc.to_le_bytes());
            st.extend_from_slice(&mpr);
            st.extend_from_slice(&(ram.len() as u32).to_le_bytes());
            for &(addr, val) in ram {
                st.extend_from_slice(&addr.to_le_bytes());
                st.push(val);
            }
            let sz = st.len() as u32;
            st[0..4].copy_from_slice(&sz.to_le_bytes());
            st
        };

    let init_st = encode_state(
        0x42,
        0x10,
        0x20,
        0xFF,
        0x00,
        0xE000,
        [0, 1, 2, 3, 4, 5, 6, 0],
        &[(0x0000, 0x53), (0x0001, 0x04)],
    );
    let fin_st = encode_state(
        0x42,
        0x10,
        0x20,
        0xFF,
        0x00,
        0xE002,
        [0, 1, 0x42, 3, 4, 5, 6, 0],
        &[(0x0000, 0x53), (0x0001, 0x04)],
    );

    let mut rec = Vec::new();
    rec.extend_from_slice(&0u32.to_le_bytes()); // full_sz placeholder
    let mut name = [b' '; 50];
    name[..14].copy_from_slice(b"53 tam syntest");
    rec.extend_from_slice(&name);
    rec.extend_from_slice(&0x53u32.to_le_bytes());
    rec.extend_from_slice(&init_st);
    rec.extend_from_slice(&fin_st);
    rec.extend_from_slice(&5u32.to_le_bytes()); // num_cycles = 5
    rec.extend_from_slice(&0u32.to_le_bytes()); // rec_cycles = 0
    let rec_sz = rec.len() as u32;
    rec[0..4].copy_from_slice(&rec_sz.to_le_bytes());
    payload.extend_from_slice(&rec);

    let (ran, skipped) = run_huc6280_bin(0x53, &payload, 10);
    assert_eq!((ran, skipped), (1, 0));
}

#[test]
fn single_step_tests_huc6280_if_present() {
    let Some(dir) = find_single_step_huc6280_dir() else {
        // Optional external vectors under git-ignored `local/test-suites/pce/` not yet fetched.
        return;
    };

    let mut entries: Vec<(u8, PathBuf)> = std::fs::read_dir(&dir)
        .expect("read SingleStepTests/huc6280 directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter_map(|p| {
            let fname = p.file_name()?.to_str()?;
            let stem = fname.strip_suffix(".json.bin")?;
            let op = u8::from_str_radix(stem, 16).ok()?;
            Some((op, p))
        })
        .collect();
    entries.sort_by_key(|(op, _)| *op);

    let mut tested_opcodes = 0usize;
    let mut total_ran = 0usize;
    let mut total_skipped = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (op, path) in entries {
        let bytes = std::fs::read(&path).expect("read huc6280 .json.bin file");
        let res = std::panic::catch_unwind(|| run_huc6280_bin(op, &bytes, usize::MAX));
        match res {
            Ok((ran, skipped)) => {
                tested_opcodes += 1;
                total_ran += ran;
                total_skipped += skipped;
            }
            Err(err) => {
                let msg = err
                    .downcast_ref::<String>()
                    .map(|s| s.as_str())
                    .or_else(|| err.downcast_ref::<&str>().copied())
                    .unwrap_or("<non-string panic>");
                failures.push(format!("op {op:#04X}: {msg}"));
            }
        }
    }

    if !failures.is_empty() {
        for f in &failures {
            eprintln!("FAIL {f}");
        }
        panic!(
            "SingleStepTests/huc6280: {} opcode file(s) failed ({tested_opcodes} passed, {total_ran} vectors ok)",
            failures.len()
        );
    }

    println!(
        "SingleStepTests/huc6280: passed {total_ran} vectors across {tested_opcodes} opcodes (skipped {total_skipped} bank-$FF internal-IO cases)"
    );
    assert!(
        tested_opcodes > 0 && total_ran > 0,
        "SingleStepTests/huc6280 directory contained no .json.bin vectors"
    );
}
