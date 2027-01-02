// SPDX-License-Identifier: MIT
//! Comprehensive 8086/8088 + NEC V30 unit tests, disassembler checks, and
//! SingleStepTests JSON (and uncompressed MOO) schema hardware QA harness.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use wasmulator_cpu_x86::{
    disassemble_bytes, eflags, reg, seg, CpuModel, SegmentReg, X86Bus, X86Cpu, X86InterpreterCpu,
    X86State,
};

struct FlatBus {
    ram: Vec<u8>,
    io: BTreeMap<u16, u8>,
    irq_queue: Vec<u8>,
    nmi: bool,
    bios_calls: Vec<(u8, u16)>,
    hlt_count: u32,
}

impl FlatBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0; size],
            io: BTreeMap::new(),
            irq_queue: Vec::new(),
            nmi: false,
            bios_calls: Vec::new(),
            hlt_count: 0,
        }
    }

    fn load(&mut self, addr: u32, bytes: &[u8]) {
        let a = addr as usize;
        self.ram[a..a + bytes.len()].copy_from_slice(bytes);
    }

    fn read16_raw(&self, addr: u32) -> u16 {
        let a = addr as usize;
        u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
    }
}

impl X86Bus for FlatBus {
    fn read8(&mut self, phys_addr: u32) -> u8 {
        self.ram.get(phys_addr as usize).copied().unwrap_or(0xFF)
    }

    fn write8(&mut self, phys_addr: u32, val: u8) {
        if let Some(slot) = self.ram.get_mut(phys_addr as usize) {
            *slot = val;
        }
    }

    fn peek8(&self, phys_addr: u32) -> u8 {
        self.ram.get(phys_addr as usize).copied().unwrap_or(0xFF)
    }

    fn io_read8(&mut self, port: u16) -> u8 {
        self.io.get(&port).copied().unwrap_or(0xFF)
    }

    fn io_write8(&mut self, port: u16, val: u8) {
        self.io.insert(port, val);
    }

    fn irq_ack(&mut self) -> Option<u8> {
        if self.irq_queue.is_empty() {
            None
        } else {
            Some(self.irq_queue.remove(0))
        }
    }

    fn nmi_pending(&mut self) -> bool {
        let p = self.nmi;
        self.nmi = false;
        p
    }

    fn on_hlt(&mut self) {
        self.hlt_count += 1;
    }

    fn on_bios_int(&mut self, vector: u8, cpu: &mut X86State) -> bool {
        if vector == 0x18 {
            self.bios_calls.push((vector, cpu.reg16(reg::AX)));
            cpu.set_reg16(reg::AX, 0x4242);
            return true;
        }
        false
    }
}

fn setup_real(model: CpuModel, cs: u16, ip: u16) -> X86InterpreterCpu {
    let mut cpu = X86InterpreterCpu::new(model);
    cpu.state.segs[seg::CS] = SegmentReg::new_real(cs);
    cpu.state.segs[seg::DS] = SegmentReg::new_real(0);
    cpu.state.segs[seg::ES] = SegmentReg::new_real(0);
    cpu.state.segs[seg::SS] = SegmentReg::new_real(0);
    cpu.state.eip = u32::from(ip);
    cpu.state.set_reg16(reg::SP, 0x2000);
    cpu
}

#[test]
fn test_8086_quirks_push_sp_shifts_wraparound_div_and_cpu_detect() {
    // 1. PUSH SP pushes decremented SP on 8086/8088, original SP on V30/286/386.
    for (model, expect_decremented) in [
        (CpuModel::I8086, true),
        (CpuModel::I8088, true),
        (CpuModel::NecV30, false),
        (CpuModel::I80286, false),
        (CpuModel::I80386, false),
    ] {
        let mut bus = FlatBus::new(0x20000);
        let mut cpu = setup_real(model, 0, 0x1000);
        cpu.state.set_reg16(reg::SP, 0x0400);
        bus.load(0x1000, &[0x54]); // PUSH SP
        cpu.step(&mut bus);
        assert_eq!(cpu.state.reg16(reg::SP), 0x03FE);
        let pushed = bus.read16_raw(0x03FE);
        assert_eq!(
            pushed,
            if expect_decremented { 0x03FE } else { 0x0400 },
            "PUSH SP mismatch for {model:?}"
        );
    }

    // 2. Shift count unmasked on 8086 vs masked (& 0x1F) on V30/286/386.
    {
        let mut bus = FlatBus::new(0x20000);
        let mut cpu86 = setup_real(CpuModel::I8086, 0, 0x1000);
        let mut cpuv30 = setup_real(CpuModel::NecV30, 0, 0x1000);
        bus.load(0x1000, &[0xD2, 0xE0]); // SHL AL, CL
        cpu86.state.set_reg8(0, 0x01);
        cpu86.state.set_reg8(1, 33); // CL = 33
        cpuv30.state.set_reg8(0, 0x01);
        cpuv30.state.set_reg8(1, 33);
        cpu86.step(&mut bus);
        cpuv30.step(&mut bus);
        assert_eq!(cpu86.state.reg8(0), 0x00, "8086 must NOT mask shift count");
        assert_eq!(
            cpuv30.state.reg8(0),
            0x02,
            "V30 must mask shift count & 0x1F"
        );
    }

    // 3. 8086 0xFFFF segment offset wraparound for 16-bit read & write.
    {
        let mut bus = FlatBus::new(0x100000);
        let mut cpu = setup_real(CpuModel::I8086, 0, 0x1000);
        cpu.state.segs[seg::DS] = SegmentReg::new_real(0x2000);
        bus.write8(0x20000 + 0xFFFF, 0x34);
        bus.write8(0x20000, 0x12);
        // MOV AX, [0xFFFF] -> A1 FF FF
        bus.load(0x1000, &[0xA1, 0xFF, 0xFF]);
        cpu.step(&mut bus);
        assert_eq!(cpu.state.reg16(reg::AX), 0x1234);
    }

    // 4. IDIV -128 faults on 8086 (and pushes next IP) vs succeeds on V30!
    {
        let mut bus = FlatBus::new(0x20000);
        // IVT[0] -> 0000:0500
        bus.load(0x0000, &[0x00, 0x05, 0x00, 0x00]);
        // F6 F9 = IDIV CL
        bus.load(0x1000, &[0xF6, 0xF9]);
        let mut cpu86 = setup_real(CpuModel::I8086, 0, 0x1000);
        cpu86.state.set_reg16(reg::AX, (-128i16) as u16);
        cpu86.state.set_reg8(1, 1);
        cpu86.step(&mut bus);
        assert_eq!(cpu86.state.eip, 0x0500, "8086 IDIV -128 must raise #DE");
        assert_eq!(
            bus.read16_raw(cpu86.state.reg16(reg::SP) as u32),
            0x1002,
            "8086 #DE must push IP of NEXT instruction"
        );

        let mut cpuv30 = setup_real(CpuModel::NecV30, 0, 0x1000);
        cpuv30.state.set_reg16(reg::AX, (-128i16) as u16);
        cpuv30.state.set_reg8(1, 1);
        cpuv30.step(&mut bus);
        assert_eq!(cpuv30.state.eip, 0x1002);
        assert_eq!(cpuv30.state.reg8(0) as i8, -128);
        assert_eq!(cpuv30.state.reg8(4), 0);
    }

    // 5. Canonical Intel PUSHF/POPF CPU family detection sequence!
    let detect_prog: &[u8] = &[
        0x9C, // PUSHF
        0x58, // POP AX
        0x0D, 0x00, 0xF0, // OR AX, 0xF000
        0x50, // PUSH AX
        0x9D, // POPF
        0x9C, // PUSHF
        0x58, // POP AX
    ];
    for (model, expected_hi) in [
        (CpuModel::I8086, 0xF000u16),
        (CpuModel::I80286, 0x0000u16),
        (CpuModel::I80386, 0x7000u16),
    ] {
        let mut bus = FlatBus::new(0x20000);
        bus.load(0x1000, detect_prog);
        let mut cpu = setup_real(model, 0, 0x1000);
        for _ in 0..7 {
            cpu.step(&mut bus);
        }
        assert_eq!(
            cpu.state.reg16(reg::AX) & 0xF000,
            expected_hi,
            "CPU detection FLAGS bits 15..12 mismatch for {model:?}"
        );
    }
}

#[test]
fn test_nec_v30_186_and_0f_extensions() {
    let mut bus = FlatBus::new(0x20000);
    let mut cpu = setup_real(CpuModel::NecV30, 0, 0x1000);

    // Program exercising:
    // - PUSHA / POPA, PUSH imm8/16, IMUL r16, r/m16, imm8
    // - ENTER 4, 0 / LEAVE
    // - V30 0F 1C (SET1), 0F 18 (TEST1), 0F 1A (CLR1), 0F 1E (NOT1)
    // - V30 0F 28 (ROL4), 0F 2A (ROR4)
    // - V30 0F 20 (ADD4S), 0F 22 (SUB4S), 0F 26 (CMP4S)
    // - V30 0F 39 (INS), 0F 3B (EXT)
    let code: &[u8] = &[
        0x68, 0x34, 0x12, // PUSH 0x1234
        0x58, // POP AX (AX = 0x1234)
        0x6B, 0xD8, 0xFE, // IMUL BX, AX, -2 (BX = -0x2468 = 0xDB98)
        0x60, // PUSHA
        0xB8, 0x00, 0x00, // MOV AX, 0
        0x61, // POPA (restores AX = 0x1234)
        0xC8, 0x04, 0x00, 0x00, // ENTER 4, 0
        0xC9, // LEAVE
        // V30 bit ops on DL (0x00 -> set bit 3 -> test bit 3 -> not bit 3 -> test -> set bit 0 -> clr bit 0)
        0xB2, 0x00, // MOV DL, 0
        0x0F, 0x1C, 0xC2, 0x03, // SET1 DL, 3 -> DL = 0x08
        0x0F, 0x18, 0xC2, 0x03, // TEST1 DL, 3 -> ZF = 0
        0x0F, 0x1E, 0xC2, 0x03, // NOT1 DL, 3 -> DL = 0x00
        0x0F, 0x1C, 0xC2, 0x05, // SET1 DL, 5 -> DL = 0x20
        0x0F, 0x1A, 0xC2, 0x05, // CLR1 DL, 5 -> DL = 0x00
        // ROL4 / ROR4 through AL
        0xB0, 0x0A, // MOV AL, 0x0A
        0xB3, 0x35, // MOV BL, 0x35
        0x0F, 0x28, 0xC3, // ROL4 BL -> AL = 0x03, BL = 0x5A
        0x0F, 0x2A, 0xC3, // ROR4 BL -> AL = 0x0A, BL = 0x35
        // ADD4S: ES:[0x3000] (1234) += DS:[0x3100] (5678) -> 6912 (CL=4 digits)
        0xBE, 0x00, 0x31, // MOV SI, 0x3100
        0xBF, 0x00, 0x30, // MOV DI, 0x3000
        0xB1, 0x04, // MOV CL, 4
        0x0F, 0x20, // ADD4S
        // SUB4S: ES:[0x3000] (6912) -= DS:[0x3100] (5678) -> 1234
        0x0F, 0x22, // SUB4S
        // INS / EXT bitfield (insert 10 bits of AX=0x02AB at bit 12 of ES:[0x3200], then EXT back)
        0xB8, 0xAB, 0x02, // MOV AX, 0x02AB
        0xBF, 0x00, 0x32, // MOV DI, 0x3200
        0xB1, 0x0C, // MOV CL, 12
        0x0F, 0x39, 0xC1, 0x09, // INS CL, 9 (width = 10 bits; new bit=22 -> DI+=2, CL=6)
        0xBE, 0x00, 0x32, // MOV SI, 0x3200
        0xB5, 0x0C, // MOV CH, 12
        0xB8, 0x00, 0x00, // MOV AX, 0
        0x0F, 0x3B, 0xC5, 0x09, // EXT CH, 9 -> AX = 0x02AB, SI += 2, CH = 6
        0xF4, // HLT
    ];
    bus.load(0x1000, code);
    // Packed BCD little-endian: 1234 -> [0x34, 0x12], 5678 -> [0x78, 0x56]
    bus.load(0x3000, &[0x34, 0x12]);
    bus.load(0x3100, &[0x78, 0x56]);

    let mut steps = 0;
    while !cpu.state.halted && steps < 100 {
        cpu.step(&mut bus);
        steps += 1;
    }
    assert!(cpu.state.halted);
    assert_eq!(cpu.state.reg16(reg::BX) & 0xFF, 0x35);
    assert_eq!(cpu.state.reg8(2), 0x00); // DL
    assert_eq!(bus.ram[0x3000], 0x34);
    assert_eq!(bus.ram[0x3001], 0x12);
    assert_eq!(cpu.state.reg16(reg::AX), 0x02AB);
    assert_eq!(cpu.state.reg16(reg::DI), 0x3202);
    assert_eq!(cpu.state.reg8(1), 6); // CL
    assert_eq!(cpu.state.reg16(reg::SI), 0x3202);
    assert_eq!(cpu.state.reg8(5), 6); // CH

    // Also test BOUND raising #BR (vector 5).
    bus.load(5 * 4, &[0x00, 0x06, 0x00, 0x00]); // IVT[5] -> 0000:0600
    bus.load(0x4000, &[0x05, 0x00, 0x0A, 0x00]); // [5, 10]
    bus.load(0x1500, &[0x62, 0x06, 0x00, 0x40]); // BOUND AX, [0x4000]
    let mut cpu2 = setup_real(CpuModel::NecV30, 0, 0x1500);
    cpu2.state.set_reg16(reg::AX, 12); // out of bounds!
    cpu2.step(&mut bus);
    assert_eq!(cpu2.state.eip, 0x0600, "BOUND out-of-range must raise #BR");

    // Also test V30 REP OUTSB / REP INSB and NMI waking HLT!
    bus.load(2 * 4, &[0x00, 0x08, 0x00, 0x00]); // IVT[2] (NMI) -> 0000:0800
    bus.load(0x0800, &[0xB8, 0x77, 0x99, 0xCF]); // MOV AX, 0x9977; IRET
    bus.load(0x4100, &[0xA1, 0xB2, 0xC3]);
    bus.load(
        0x1600,
        &[
            0xBA, 0x50, 0x00, // MOV DX, 0x0050
            0xBE, 0x00, 0x41, // MOV SI, 0x4100
            0xB9, 0x03, 0x00, // MOV CX, 3
            0xF3, 0x6E, // REP OUTSB (writes last byte 0xC3 to port 0x50)
            0xBF, 0x00, 0x42, // MOV DI, 0x4200
            0xB9, 0x01, 0x00, // MOV CX, 1
            0xF3, 0x6C, // REP INSB (reads 0xC3 from port 0x50 into [0x4200])
            0xF4, // HLT
            0x90, // NOP (resumed after NMI IRET!)
        ],
    );
    let mut cpu3 = setup_real(CpuModel::NecV30, 0, 0x1600);
    for _ in 0..12 {
        if cpu3.state.halted {
            break;
        }
        cpu3.step(&mut bus);
    }
    assert!(cpu3.state.halted);
    assert_eq!(bus.ram[0x4200], 0xC3);
    bus.nmi = true;
    cpu3.step(&mut bus); // NMI wakes HLT -> jumps to 0x0800
    assert!(!cpu3.state.halted);
    assert_eq!(cpu3.state.eip, 0x0800);
    cpu3.step(&mut bus); // MOV AX, 0x9977
    cpu3.step(&mut bus); // IRET -> back to NOP after HLT!
    assert_eq!(cpu3.state.reg16(reg::AX), 0x9977);
}

#[test]
fn test_bcd_string_bios_hook_and_irq_shadow() {
    let mut bus = FlatBus::new(0x20000);
    // IVT[0x20] -> 0000:0700 (IRQ handler sets DX=0xCAFE and IRETs)
    bus.load(0x20 * 4, &[0x00, 0x07, 0x00, 0x00]);
    bus.load(0x0700, &[0xBA, 0xFE, 0xCA, 0xCF]); // MOV DX, 0xCAFE; IRET

    let code: &[u8] = &[
        0xCD, 0x18, // INT 18h -> intercepted by HLE on_bios_int (sets AX=0x4242)
        0xFB, // STI (sets 1-instruction IRQ shadow!)
        0xB9, 0x34, 0x12, // MOV CX, 0x1234 (MUST execute BEFORE IRQ 0x20 fires!)
        0x90, // NOP (IRQ fires BEFORE this instruction!)
        0xF4, // HLT
    ];
    bus.load(0x1000, code);
    let mut cpu = setup_real(CpuModel::I8086, 0, 0x1000);
    cpu.state.set_reg16(reg::AX, 0x0A00);
    cpu.state.set_flag(eflags::IF, false);
    bus.irq_queue.push(0x20);

    // Step 1: INT 18h HLE BIOS hook
    cpu.step(&mut bus);
    assert_eq!(bus.bios_calls, vec![(0x18, 0x0A00)]);
    assert_eq!(cpu.state.reg16(reg::AX), 0x4242);

    // Step 2: STI
    cpu.step(&mut bus);
    assert!(cpu.state.flag(eflags::IF));
    assert_eq!(cpu.state.reg16(reg::DX), 0);

    // Step 3: MOV CX, 0x1234 executes under STI shadow (IRQ must NOT fire yet!)
    cpu.step(&mut bus);
    assert_eq!(cpu.state.reg16(reg::CX), 0x1234);
    assert_eq!(cpu.state.reg16(reg::DX), 0);

    // Step 4: Now IRQ 0x20 fires before NOP!
    cpu.step(&mut bus);
    assert_eq!(cpu.state.eip, 0x0700);
    cpu.step(&mut bus); // MOV DX, 0xCAFE
    cpu.step(&mut bus); // IRET
    assert_eq!(cpu.state.reg16(reg::DX), 0xCAFE);
    cpu.step(&mut bus); // NOP
    cpu.step(&mut bus); // HLT
    assert!(cpu.state.halted);
    assert_eq!(bus.hlt_count, 1);
}

#[test]
fn test_disassembler_16_32_v30_and_x87() {
    let cases: &[(&[u8], CpuModel, bool, &str)] = &[
        (&[0x01, 0xD8], CpuModel::I8086, false, "add ax, bx"),
        (&[0x66, 0x01, 0xD8], CpuModel::I80386, false, "add eax, ebx"),
        (
            &[0x8B, 0x44, 0x8B, 0x10],
            CpuModel::I80386,
            true,
            "mov eax, [ebx+ecx*4+0x10]",
        ),
        (&[0x0F, 0x20], CpuModel::NecV30, false, "add4s"),
        (&[0xD9, 0xEB], CpuModel::I80386, true, "fldpi"),
        (&[0xDF, 0xE0], CpuModel::I80386, true, "fnstsw ax"),
        (&[0x0F, 0xB6, 0xC3], CpuModel::I80386, true, "movzx eax, bl"),
    ];
    for &(bytes, model, def32, expected) in cases {
        let d = disassemble_bytes(bytes, 0x100, model, def32).expect("decode failed");
        assert_eq!(d.len as usize, bytes.len());
        assert_eq!(d.format_text(), expected);
    }
}

// ============================================================================
// SingleStepTests JSON (and MOO) Harness
// ============================================================================

struct SparseBus {
    mem: BTreeMap<u32, u8>,
}

impl SparseBus {
    fn from_ram(ram: &[(u32, u8)]) -> Self {
        let mut mem = BTreeMap::new();
        for &(addr, val) in ram {
            mem.insert(addr, val);
        }
        Self { mem }
    }
}

impl X86Bus for SparseBus {
    fn read8(&mut self, phys_addr: u32) -> u8 {
        self.mem.get(&phys_addr).copied().unwrap_or(0)
    }

    fn write8(&mut self, phys_addr: u32, val: u8) {
        self.mem.insert(phys_addr, val);
    }

    fn peek8(&self, phys_addr: u32) -> u8 {
        self.mem.get(&phys_addr).copied().unwrap_or(0)
    }
}

fn json_u32(v: &Value, key: &str) -> Option<u32> {
    v.get(key).and_then(|x| x.as_u64()).map(|n| n as u32)
}

fn load_sst_state(cpu: &mut X86Cpu, regs: &Value) {
    let set16 = |cpu: &mut X86Cpu, idx: usize, k: &str| {
        if let Some(v) = json_u32(regs, k) {
            cpu.state.set_reg16(idx, v as u16);
        }
    };
    let set32 = |cpu: &mut X86Cpu, idx: usize, k: &str| {
        if let Some(v) = json_u32(regs, k) {
            cpu.state.set_reg32(idx, v);
        }
    };
    set16(cpu, reg::AX, "ax");
    set16(cpu, reg::BX, "bx");
    set16(cpu, reg::CX, "cx");
    set16(cpu, reg::DX, "dx");
    set16(cpu, reg::SP, "sp");
    set16(cpu, reg::BP, "bp");
    set16(cpu, reg::SI, "si");
    set16(cpu, reg::DI, "di");
    set32(cpu, reg::EAX, "eax");
    set32(cpu, reg::EBX, "ebx");
    set32(cpu, reg::ECX, "ecx");
    set32(cpu, reg::EDX, "edx");
    set32(cpu, reg::ESP, "esp");
    set32(cpu, reg::EBP, "ebp");
    set32(cpu, reg::ESI, "esi");
    set32(cpu, reg::EDI, "edi");

    for (idx, name) in [
        (seg::CS, "cs"),
        (seg::DS, "ds"),
        (seg::ES, "es"),
        (seg::SS, "ss"),
        (seg::FS, "fs"),
        (seg::GS, "gs"),
    ] {
        if let Some(sel) = json_u32(regs, name) {
            cpu.state.segs[idx] = SegmentReg::new_real(sel as u16);
        }
    }
    if let Some(ip) = json_u32(regs, "eip").or_else(|| json_u32(regs, "ip")) {
        cpu.state.eip = ip;
    }
    if let Some(fl) = json_u32(regs, "eflags").or_else(|| json_u32(regs, "flags")) {
        cpu.state.eflags = cpu.state.normalize_eflags(fl);
    }
}

fn parse_ram(v: &Value) -> Vec<(u32, u8)> {
    v.as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|pair| {
                    let p = pair.as_array()?;
                    Some((p.first()?.as_u64()? as u32, p.get(1)?.as_u64()? as u8))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn run_sst_json_vectors(model: CpuModel, json_str: &str) -> usize {
    let root: Value = serde_json::from_str(json_str).expect("valid SingleStepTests JSON");
    let tests = root.as_array().expect("top-level JSON array");
    let mut executed = 0usize;

    for test in tests {
        let name = test
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("<unnamed>");
        let initial = &test["initial"];
        let final_st = &test["final"];
        let flags_mask = json_u32(test, "flags_mask").unwrap_or(0x0FD5);

        let mut cpu = X86Cpu::new(model);
        load_sst_state(&mut cpu, &initial["regs"]);
        let mut bus = SparseBus::from_ram(&parse_ram(&initial["ram"]));

        cpu.step(&mut bus);

        let fregs = &final_st["regs"];
        let check16 = |actual: u16, key: &str| {
            if let Some(exp) = json_u32(fregs, key) {
                assert_eq!(actual, exp as u16, "[{name}] {key} mismatch");
            }
        };
        let check32 = |actual: u32, key: &str| {
            if let Some(exp) = json_u32(fregs, key) {
                assert_eq!(actual, exp, "[{name}] {key} mismatch");
            }
        };

        check16(cpu.state.reg16(reg::AX), "ax");
        check16(cpu.state.reg16(reg::BX), "bx");
        check16(cpu.state.reg16(reg::CX), "cx");
        check16(cpu.state.reg16(reg::DX), "dx");
        check16(cpu.state.reg16(reg::SP), "sp");
        check16(cpu.state.reg16(reg::BP), "bp");
        check16(cpu.state.reg16(reg::SI), "si");
        check16(cpu.state.reg16(reg::DI), "di");
        check32(cpu.state.reg32(reg::EAX), "eax");
        check32(cpu.state.reg32(reg::EBX), "ebx");
        check32(cpu.state.reg32(reg::ECX), "ecx");
        check32(cpu.state.reg32(reg::EDX), "edx");
        check32(cpu.state.reg32(reg::ESP), "esp");
        check32(cpu.state.reg32(reg::EBP), "ebp");
        check32(cpu.state.reg32(reg::ESI), "esi");
        check32(cpu.state.reg32(reg::EDI), "edi");
        check16(cpu.state.segs[seg::CS].selector, "cs");
        check16(cpu.state.segs[seg::DS].selector, "ds");
        check16(cpu.state.segs[seg::ES].selector, "es");
        check16(cpu.state.segs[seg::SS].selector, "ss");
        if let Some(exp_ip) = json_u32(fregs, "eip").or_else(|| json_u32(fregs, "ip")) {
            assert_eq!(cpu.state.eip, exp_ip, "[{name}] ip/eip mismatch");
        }
        if let Some(exp_fl) = json_u32(fregs, "eflags").or_else(|| json_u32(fregs, "flags")) {
            assert_eq!(
                cpu.state.eflags & flags_mask,
                exp_fl & flags_mask,
                "[{name}] flags mismatch: got {:#06x}, want {:#06x} (mask {:#06x})",
                cpu.state.eflags,
                exp_fl,
                flags_mask
            );
        }
        for (addr, exp_byte) in parse_ram(&final_st["ram"]) {
            let got = bus.peek8(addr);
            assert_eq!(got, exp_byte, "[{name}] RAM[{addr:#x}] mismatch");
        }
        executed += 1;
    }

    executed
}

#[test]
fn test_single_step_json_embedded_and_external_suite() {
    // Embedded SingleStepTests-schema vectors (ALWAYS exercised in CI!)
    let embedded_8086 = r#"[
      {
        "name": "add ax, bx (carry + overflow + parity)",
        "initial": {
          "regs": {"ax": 32767, "bx": 1, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 1], [257, 216]]
        },
        "final": {
          "regs": {"ax": 32768, "bx": 1, "cs": 0, "ip": 258, "flags": 63638},
          "ram": []
        }
      },
      {
        "name": "daa 0x99 + 0x01 -> 0x00 with CF+AF+ZF+PF",
        "initial": {
          "regs": {"ax": 154, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 39]]
        },
        "final": {
          "regs": {"ax": 0, "cs": 0, "ip": 257, "flags": 61527},
          "ram": []
        }
      },
      {
        "name": "das 0x15 - 0x09 (al=0x0C) -> 0x06 with AF+PF",
        "initial": {
          "regs": {"ax": 12, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 47]]
        },
        "final": {
          "regs": {"ax": 6, "cs": 0, "ip": 257, "flags": 61462},
          "ram": []
        }
      },
      {
        "name": "aaa al=0x0f -> ax=0x0105 CF+AF",
        "flags_mask": 17,
        "initial": {
          "regs": {"ax": 15, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 55]]
        },
        "final": {
          "regs": {"ax": 261, "cs": 0, "ip": 257, "flags": 61459},
          "ram": []
        }
      },
      {
        "name": "aam 10 (al=97 -> ah=9, al=7)",
        "initial": {
          "regs": {"ax": 97, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 212], [257, 10]]
        },
        "final": {
          "regs": {"ax": 2311, "cs": 0, "ip": 258, "flags": 61442},
          "ram": []
        }
      },
      {
        "name": "aad 10 (ax=0x0907 -> ax=97, 0x07+0x5A sets AF)",
        "initial": {
          "regs": {"ax": 2311, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 213], [257, 10]]
        },
        "final": {
          "regs": {"ax": 97, "cs": 0, "ip": 258, "flags": 61458},
          "ram": []
        }
      },
      {
        "name": "mul bl (0x10 * 0x20 = 0x0200, CF=1, OF=1)",
        "flags_mask": 2049,
        "initial": {
          "regs": {"ax": 16, "bx": 32, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 246], [257, 227]]
        },
        "final": {
          "regs": {"ax": 512, "cs": 0, "ip": 258, "flags": 63491},
          "ram": []
        }
      },
      {
        "name": "push sp (8088 pushes sp-2)",
        "initial": {
          "regs": {"sp": 1024, "ss": 0, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 84]]
        },
        "final": {
          "regs": {"sp": 1022, "cs": 0, "ip": 257, "flags": 61442},
          "ram": [[1022, 254], [1023, 3]]
        }
      },
      {
        "name": "rcr al, 1 with CF=1 (0x01 -> 0x80, CF=1, OF=1)",
        "flags_mask": 2049,
        "initial": {
          "regs": {"ax": 1, "cs": 0, "ip": 256, "flags": 61443},
          "ram": [[256, 208], [257, 216]]
        },
        "final": {
          "regs": {"ax": 128, "cs": 0, "ip": 258, "flags": 63491},
          "ram": []
        }
      },
      {
        "name": "movsb DF=0",
        "initial": {
          "regs": {"si": 512, "di": 768, "ds": 0, "es": 0, "cs": 0, "ip": 256, "flags": 61442},
          "ram": [[256, 164], [512, 171]]
        },
        "final": {
          "regs": {"si": 513, "di": 769, "cs": 0, "ip": 257, "flags": 61442},
          "ram": [[768, 171]]
        }
      }
    ]"#;

    let count86 = run_sst_json_vectors(CpuModel::I8088, embedded_8086);
    assert_eq!(count86, 10);

    // Embedded 80386 32-bit SingleStepTests-schema vectors
    let embedded_386 = r#"[
      {
        "name": "66 add eax, ebx (32-bit operand override in real mode)",
        "initial": {
          "regs": {"eax": 305419896, "ebx": 2271560481, "cs": 0, "eip": 256, "eflags": 2},
          "ram": [[256, 102], [257, 1], [258, 216]]
        },
        "final": {
          "regs": {"eax": 2576980377, "ebx": 2271560481, "eip": 259},
          "ram": []
        }
      },
      {
        "name": "66 shld eax, ebx, 4 (bit 28 shifted out -> CF=1)",
        "flags_mask": 1,
        "initial": {
          "regs": {"eax": 268435456, "ebx": 2863311530, "cs": 0, "eip": 256, "eflags": 2},
          "ram": [[256, 102], [257, 15], [258, 164], [259, 216], [260, 4]]
        },
        "final": {
          "regs": {"eax": 10, "eip": 261, "eflags": 3},
          "ram": []
        }
      },
      {
        "name": "66 bsr eax, ebx (0x00100000 -> 20)",
        "flags_mask": 64,
        "initial": {
          "regs": {"eax": 0, "ebx": 1048576, "cs": 0, "eip": 256, "eflags": 66},
          "ram": [[256, 102], [257, 15], [258, 189], [259, 195]]
        },
        "final": {
          "regs": {"eax": 20, "eip": 260, "eflags": 2},
          "ram": []
        }
      },
      {
        "name": "66 movsx eax, bl (0x80 -> 0xFFFFFF80)",
        "initial": {
          "regs": {"eax": 0, "ebx": 128, "cs": 0, "eip": 256, "eflags": 2},
          "ram": [[256, 102], [257, 15], [258, 190], [259, 195]]
        },
        "final": {
          "regs": {"eax": 4294967168, "eip": 260},
          "ram": []
        }
      }
    ]"#;

    let count386 = run_sst_json_vectors(CpuModel::I80386, embedded_386);
    assert_eq!(count386, 4);

    // Optional external SingleStepTests directory discovery:
    // Checks `WASMULATOR_X86_SST_DIR` or `local/test-suites/single-step-x86/`.
    let external_dir = env::var_os("WASMULATOR_X86_SST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("local/test-suites/single-step-x86"));

    if external_dir.is_dir() {
        run_external_json_dir(&external_dir);
    }
}

fn run_external_json_dir(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            run_external_json_dir(&path);
        } else {
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let model = infer_model_from_path(&path);
            if fname.ends_with(".json") {
                let content =
                    fs::read_to_string(&path).expect("read external SingleStepTests JSON");
                let n = run_sst_json_vectors(model, &content);
                assert!(n > 0, "expected >=1 vector in {}", path.display());
            } else if fname.ends_with(".moo.gz") {
                let gz = fs::read(&path).expect("read external MOO.gz");
                let raw = gunzip(&gz).expect("gunzip external MOO.gz");
                let n = run_moo_bytes(&raw, Some(model));
                assert!(n > 0, "expected >=1 MOO test in {}", path.display());
            } else if fname.ends_with(".moo") {
                let raw = fs::read(&path).expect("read external MOO");
                let n = run_moo_bytes(&raw, Some(model));
                assert!(n > 0, "expected >=1 MOO test in {}", path.display());
            }
        }
    }
}

fn infer_model_from_path(path: &Path) -> CpuModel {
    let s = path.to_string_lossy();
    if s.contains("80386") || s.contains("386") {
        CpuModel::I80386
    } else if s.contains("80286") || s.contains("286") {
        CpuModel::I80286
    } else if s.contains("v30") || s.contains("V30") {
        CpuModel::NecV30
    } else if s.contains("8086") {
        CpuModel::I8086
    } else {
        CpuModel::I8088
    }
}

// ============================================================================
// Pure-Rust `#![forbid(unsafe_code)]` SingleStepTests MOO v1.x + `.MOO.gz` Reader
// ============================================================================

/// Pure-Rust RFC 1952 Gzip decoder backed by workspace-vetted `miniz_oxide`.
fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 18 || data[0] != 0x1F || data[1] != 0x8B || data[2] != 8 {
        return Err("invalid gzip header".to_string());
    }
    let flg = data[3];
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        if pos + 2 > data.len() {
            return Err("truncated gzip FEXTRA".to_string());
        }
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2 + xlen;
    }
    if (flg & 0x08) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x10) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x02) != 0 {
        pos += 2;
    }
    if pos + 8 > data.len() {
        return Err("truncated gzip payload".to_string());
    }
    let deflate = &data[pos..data.len() - 8];
    miniz_oxide::inflate::decompress_to_vec(deflate).map_err(|e| format!("inflate error: {e:?}"))
}

/// Pure-Rust RFC 1952 Gzip encoder used to self-test the `.MOO.gz` reader in CI.
fn gzip_compress(raw: &[u8]) -> Vec<u8> {
    let deflated = miniz_oxide::deflate::compress_to_vec(raw, 6);
    let crc = crc32_ieee(raw);
    let mut out = Vec::with_capacity(10 + deflated.len() + 8);
    out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF]);
    out.extend_from_slice(&deflated);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[derive(Default, Clone, Debug)]
struct MooCpuState {
    is_32: bool,
    // 16-bit order: ax, bx, cx, dx, cs, ss, ds, es, sp, bp, si, di, ip, flags
    regs16: [Option<u16>; 14],
    mask16: [Option<u16>; 14],
    // 32-bit order: cr0, cr3, eax, ebx, ecx, edx, esi, edi, ebp, esp, cs, ds, es, fs, gs, ss, eip, eflags, dr6, dr7
    regs32: [Option<u32>; 20],
    mask32: [Option<u32>; 20],
    ram: Vec<(u32, u8)>,
}

#[derive(Default, Clone, Debug)]
struct MooTestCase {
    name: String,
    init: MooCpuState,
    fina: MooCpuState,
}

fn read_u16_le(buf: &[u8], pos: &mut usize) -> Option<u16> {
    let slice = buf.get(*pos..*pos + 2)?;
    *pos += 2;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let slice = buf.get(*pos..*pos + 4)?;
    *pos += 4;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_moo_state_chunks(payload: &[u8]) -> MooCpuState {
    let mut st = MooCpuState::default();
    let mut pos = 0usize;
    while pos + 8 <= payload.len() {
        let fourcc = &payload[pos..pos + 4];
        pos += 4;
        let len = read_u32_le(payload, &mut pos).unwrap_or(0) as usize;
        if pos + len > payload.len() {
            break;
        }
        let body = &payload[pos..pos + len];
        pos += len;

        match fourcc {
            b"REGS" => {
                let mut p = 0;
                if let Some(bitmask) = read_u16_le(body, &mut p) {
                    for i in 0..14 {
                        if (bitmask & (1u16 << i)) != 0 {
                            st.regs16[i] = read_u16_le(body, &mut p);
                        }
                    }
                }
            }
            b"RMSK" => {
                let mut p = 0;
                if let Some(bitmask) = read_u16_le(body, &mut p) {
                    for i in 0..14 {
                        if (bitmask & (1u16 << i)) != 0 {
                            st.mask16[i] = read_u16_le(body, &mut p);
                        }
                    }
                }
            }
            b"RG32" => {
                st.is_32 = true;
                let mut p = 0;
                if let Some(bitmask) = read_u32_le(body, &mut p) {
                    for i in 0..20 {
                        if (bitmask & (1u32 << i)) != 0 {
                            st.regs32[i] = read_u32_le(body, &mut p);
                        }
                    }
                }
            }
            b"RM32" => {
                st.is_32 = true;
                let mut p = 0;
                if let Some(bitmask) = read_u32_le(body, &mut p) {
                    for i in 0..20 {
                        if (bitmask & (1u32 << i)) != 0 {
                            st.mask32[i] = read_u32_le(body, &mut p);
                        }
                    }
                }
            }
            b"RAM " => {
                let mut p = 0;
                if let Some(count) = read_u32_le(body, &mut p) {
                    for _ in 0..count {
                        let Some(addr) = read_u32_le(body, &mut p) else {
                            break;
                        };
                        let Some(&val) = body.get(p) else {
                            break;
                        };
                        p += 1;
                        st.ram.push((addr, val));
                    }
                }
            }
            _ => {}
        }
    }
    st
}

fn parse_moo_file(data: &[u8]) -> (CpuModel, Vec<MooTestCase>) {
    let mut model = CpuModel::I8088;
    let mut tests = Vec::new();
    let mut pos = 0usize;

    while pos + 8 <= data.len() {
        let fourcc = &data[pos..pos + 4];
        pos += 4;
        let len = read_u32_le(data, &mut pos).unwrap_or(0) as usize;
        if pos + len > data.len() {
            break;
        }
        let body = &data[pos..pos + len];
        pos += len;

        match fourcc {
            b"MOO " => {
                if body.len() >= 12 {
                    let cpu_tag = core::str::from_utf8(&body[8..body.len().min(16)]).unwrap_or("");
                    if cpu_tag.contains("386") {
                        model = CpuModel::I80386;
                    } else if cpu_tag.contains("286") {
                        model = CpuModel::I80286;
                    } else if cpu_tag.contains("V30") || cpu_tag.contains("v30") {
                        model = CpuModel::NecV30;
                    } else if cpu_tag.contains("8086") {
                        model = CpuModel::I8086;
                    } else {
                        model = CpuModel::I8088;
                    }
                }
            }
            b"TEST" => {
                let mut p = 4usize; // skip u32 test_index
                let mut tc = MooTestCase::default();
                while p + 8 <= body.len() {
                    let sub = &body[p..p + 4];
                    p += 4;
                    let slen = read_u32_le(body, &mut p).unwrap_or(0) as usize;
                    if p + slen > body.len() {
                        break;
                    }
                    let sbody = &body[p..p + slen];
                    p += slen;
                    match sub {
                        b"NAME" => {
                            if sbody.len() >= 4 {
                                let nlen =
                                    u32::from_le_bytes([sbody[0], sbody[1], sbody[2], sbody[3]])
                                        as usize;
                                let text = sbody.get(4..4 + nlen).unwrap_or(&sbody[4..]);
                                tc.name = String::from_utf8_lossy(text).into_owned();
                            }
                        }
                        b"INIT" => tc.init = parse_moo_state_chunks(sbody),
                        b"FINA" => tc.fina = parse_moo_state_chunks(sbody),
                        _ => {}
                    }
                }
                tests.push(tc);
            }
            _ => {}
        }
    }
    (model, tests)
}

fn run_moo_bytes(data: &[u8], model_override: Option<CpuModel>) -> usize {
    let (header_model, tests) = parse_moo_file(data);
    let model = model_override.unwrap_or(header_model);

    for tc in &tests {
        let mut cpu = X86Cpu::new(model);
        let mut bus = SparseBus::from_ram(&tc.init.ram);

        if tc.init.is_32 {
            let r = &tc.init.regs32;
            if let Some(v) = r[0] {
                cpu.state.cr0 = v;
            }
            if let Some(v) = r[1] {
                cpu.state.cr3 = v;
            }
            if let Some(v) = r[2] {
                cpu.state.set_reg32(reg::EAX, v);
            }
            if let Some(v) = r[3] {
                cpu.state.set_reg32(reg::EBX, v);
            }
            if let Some(v) = r[4] {
                cpu.state.set_reg32(reg::ECX, v);
            }
            if let Some(v) = r[5] {
                cpu.state.set_reg32(reg::EDX, v);
            }
            if let Some(v) = r[6] {
                cpu.state.set_reg32(reg::ESI, v);
            }
            if let Some(v) = r[7] {
                cpu.state.set_reg32(reg::EDI, v);
            }
            if let Some(v) = r[8] {
                cpu.state.set_reg32(reg::EBP, v);
            }
            if let Some(v) = r[9] {
                cpu.state.set_reg32(reg::ESP, v);
            }
            if let Some(v) = r[10] {
                cpu.state.segs[seg::CS] = SegmentReg::new_real_code(v as u16);
            }
            if let Some(v) = r[11] {
                cpu.state.segs[seg::DS] = SegmentReg::new_real(v as u16);
            }
            if let Some(v) = r[12] {
                cpu.state.segs[seg::ES] = SegmentReg::new_real(v as u16);
            }
            if let Some(v) = r[13] {
                cpu.state.segs[seg::FS] = SegmentReg::new_real(v as u16);
            }
            if let Some(v) = r[14] {
                cpu.state.segs[seg::GS] = SegmentReg::new_real(v as u16);
            }
            if let Some(v) = r[15] {
                cpu.state.segs[seg::SS] = SegmentReg::new_real(v as u16);
            }
            if let Some(v) = r[16] {
                cpu.state.eip = v;
            }
            if let Some(v) = r[17] {
                cpu.state.eflags = cpu.state.normalize_eflags(v);
            }
        } else {
            let r = &tc.init.regs16;
            if let Some(v) = r[0] {
                cpu.state.set_reg16(reg::AX, v);
            }
            if let Some(v) = r[1] {
                cpu.state.set_reg16(reg::BX, v);
            }
            if let Some(v) = r[2] {
                cpu.state.set_reg16(reg::CX, v);
            }
            if let Some(v) = r[3] {
                cpu.state.set_reg16(reg::DX, v);
            }
            if let Some(v) = r[4] {
                cpu.state.segs[seg::CS] = SegmentReg::new_real_code(v);
            }
            if let Some(v) = r[5] {
                cpu.state.segs[seg::SS] = SegmentReg::new_real(v);
            }
            if let Some(v) = r[6] {
                cpu.state.segs[seg::DS] = SegmentReg::new_real(v);
            }
            if let Some(v) = r[7] {
                cpu.state.segs[seg::ES] = SegmentReg::new_real(v);
            }
            if let Some(v) = r[8] {
                cpu.state.set_reg16(reg::SP, v);
            }
            if let Some(v) = r[9] {
                cpu.state.set_reg16(reg::BP, v);
            }
            if let Some(v) = r[10] {
                cpu.state.set_reg16(reg::SI, v);
            }
            if let Some(v) = r[11] {
                cpu.state.set_reg16(reg::DI, v);
            }
            if let Some(v) = r[12] {
                cpu.state.eip = u32::from(v);
            }
            if let Some(v) = r[13] {
                cpu.state.eflags = cpu.state.normalize_eflags(u32::from(v));
            }
        }

        cpu.step(&mut bus);

        if tc.fina.is_32 || tc.init.is_32 {
            let actual = [
                cpu.state.cr0,
                cpu.state.cr3,
                cpu.state.reg32(reg::EAX),
                cpu.state.reg32(reg::EBX),
                cpu.state.reg32(reg::ECX),
                cpu.state.reg32(reg::EDX),
                cpu.state.reg32(reg::ESI),
                cpu.state.reg32(reg::EDI),
                cpu.state.reg32(reg::EBP),
                cpu.state.reg32(reg::ESP),
                u32::from(cpu.state.segs[seg::CS].selector),
                u32::from(cpu.state.segs[seg::DS].selector),
                u32::from(cpu.state.segs[seg::ES].selector),
                u32::from(cpu.state.segs[seg::FS].selector),
                u32::from(cpu.state.segs[seg::GS].selector),
                u32::from(cpu.state.segs[seg::SS].selector),
                cpu.state.eip,
                cpu.state.eflags,
                cpu.state.dr[6],
                cpu.state.dr[7],
            ];
            for (i, &got) in actual.iter().enumerate() {
                if let Some(exp) = tc.fina.regs32[i] {
                    let mask = tc.fina.mask32[i].unwrap_or(0xFFFF_FFFF);
                    assert_eq!(
                        got & mask,
                        exp & mask,
                        "[MOO32:{}] reg[{i}] mismatch: got {got:#x}, want {exp:#x} (mask {mask:#x})",
                        tc.name
                    );
                }
            }
        } else {
            let actual = [
                cpu.state.reg16(reg::AX),
                cpu.state.reg16(reg::BX),
                cpu.state.reg16(reg::CX),
                cpu.state.reg16(reg::DX),
                cpu.state.segs[seg::CS].selector,
                cpu.state.segs[seg::SS].selector,
                cpu.state.segs[seg::DS].selector,
                cpu.state.segs[seg::ES].selector,
                cpu.state.reg16(reg::SP),
                cpu.state.reg16(reg::BP),
                cpu.state.reg16(reg::SI),
                cpu.state.reg16(reg::DI),
                cpu.state.eip as u16,
                cpu.state.eflags as u16,
            ];
            for (i, &got) in actual.iter().enumerate() {
                if let Some(exp) = tc.fina.regs16[i] {
                    let mask = tc.fina.mask16[i].unwrap_or(0xFFFF);
                    assert_eq!(
                        got & mask,
                        exp & mask,
                        "[MOO16:{}] reg[{i}] mismatch: got {got:#x}, want {exp:#x} (mask {mask:#x})",
                        tc.name
                    );
                }
            }
        }

        for &(addr, exp_b) in &tc.fina.ram {
            assert_eq!(
                bus.peek8(addr),
                exp_b,
                "[MOO:{}] RAM[{addr:#x}] mismatch",
                tc.name
            );
        }
    }
    tests.len()
}

fn push_chunk(out: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
}

#[test]
fn test_moo_v12_gzip_binary_reader_8088_and_80386() {
    // 1. Build a real MOO v1.2 binary stream for 8088 (`ADD AX, BX` with `RMSK` flags mask),
    // gzip-compress it with RFC 1952 header, decompress via `gunzip`, and run through `run_moo_bytes`!
    let mut moo16 = Vec::new();
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&[1, 2, 0, 0]); // v1.2
    hdr.extend_from_slice(&1u32.to_le_bytes()); // 1 test
    hdr.extend_from_slice(b"8088    ");
    push_chunk(&mut moo16, b"MOO ", &hdr);

    let mut test_body = Vec::new();
    test_body.extend_from_slice(&0u32.to_le_bytes()); // test index 0
    let mut name_p = Vec::new();
    name_p.extend_from_slice(&10u32.to_le_bytes());
    name_p.extend_from_slice(b"add ax, bx");
    push_chunk(&mut test_body, b"NAME", &name_p);

    // INIT chunk: AX=0x1234, BX=0x0006, CS=0, IP=0x0100, FLAGS=0xF002; RAM[0x100..0x102]=[0x01, 0xD8]
    let mut init_p = Vec::new();
    let mut regs_i = Vec::new();
    let init_mask: u16 = (1 << 0) | (1 << 1) | (1 << 4) | (1 << 12) | (1 << 13);
    regs_i.extend_from_slice(&init_mask.to_le_bytes());
    for v in [0x1234u16, 0x0006, 0x0000, 0x0100, 0xF002] {
        regs_i.extend_from_slice(&v.to_le_bytes());
    }
    push_chunk(&mut init_p, b"REGS", &regs_i);
    let mut ram_i = Vec::new();
    ram_i.extend_from_slice(&2u32.to_le_bytes());
    ram_i.extend_from_slice(&0x0100u32.to_le_bytes());
    ram_i.push(0x01);
    ram_i.extend_from_slice(&0x0101u32.to_le_bytes());
    ram_i.push(0xD8);
    push_chunk(&mut init_p, b"RAM ", &ram_i);
    push_chunk(&mut test_body, b"INIT", &init_p);

    // FINA chunk: AX=0x123A, IP=0x0102, FLAGS=0xF006 (PF=1), RMSK flags=0x0FD5
    let mut fina_p = Vec::new();
    let mut regs_f = Vec::new();
    let fina_mask: u16 = (1 << 0) | (1 << 12) | (1 << 13);
    regs_f.extend_from_slice(&fina_mask.to_le_bytes());
    for v in [0x123Au16, 0x0102, 0xF006] {
        regs_f.extend_from_slice(&v.to_le_bytes());
    }
    push_chunk(&mut fina_p, b"REGS", &regs_f);
    let mut rmsk = Vec::new();
    rmsk.extend_from_slice(&(1u16 << 13).to_le_bytes());
    rmsk.extend_from_slice(&0x0FD5u16.to_le_bytes());
    push_chunk(&mut fina_p, b"RMSK", &rmsk);
    push_chunk(&mut test_body, b"FINA", &fina_p);
    push_chunk(&mut moo16, b"TEST", &test_body);

    let gz16 = gzip_compress(&moo16);
    let raw16 = gunzip(&gz16).expect("gunzip MOO16");
    assert_eq!(run_moo_bytes(&raw16, None), 1);

    // 2. Build a MOO v1.2 `RG32` / `RM32` 80386 binary test (`66 BSWAP EAX`: `66 0F C8`), gzip roundtrip!
    let mut moo32 = Vec::new();
    let mut hdr32 = Vec::new();
    hdr32.extend_from_slice(&[1, 2, 0, 0]);
    hdr32.extend_from_slice(&1u32.to_le_bytes());
    hdr32.extend_from_slice(b"386EX   ");
    push_chunk(&mut moo32, b"MOO ", &hdr32);

    let mut tb32 = Vec::new();
    tb32.extend_from_slice(&0u32.to_le_bytes());
    let mut init32 = Vec::new();
    let mut rg32_i = Vec::new();
    // Bits: eax(2), cs(10), eip(16), eflags(17)
    let m32_i: u32 = (1 << 2) | (1 << 10) | (1 << 16) | (1 << 17);
    rg32_i.extend_from_slice(&m32_i.to_le_bytes());
    for v in [0x1122_3344u32, 0, 0x0200, 0x0002] {
        rg32_i.extend_from_slice(&v.to_le_bytes());
    }
    push_chunk(&mut init32, b"RG32", &rg32_i);
    let mut ram32_i = Vec::new();
    ram32_i.extend_from_slice(&3u32.to_le_bytes());
    for (addr, byte) in [(0x200u32, 0x66u8), (0x201, 0x0F), (0x202, 0xC8)] {
        ram32_i.extend_from_slice(&addr.to_le_bytes());
        ram32_i.push(byte);
    }
    push_chunk(&mut init32, b"RAM ", &ram32_i);
    push_chunk(&mut tb32, b"INIT", &init32);

    let mut fina32 = Vec::new();
    let mut rg32_f = Vec::new();
    let m32_f: u32 = (1 << 2) | (1 << 16);
    rg32_f.extend_from_slice(&m32_f.to_le_bytes());
    for v in [0x4433_2211u32, 0x0203] {
        rg32_f.extend_from_slice(&v.to_le_bytes());
    }
    push_chunk(&mut fina32, b"RG32", &rg32_f);
    push_chunk(&mut tb32, b"FINA", &fina32);
    push_chunk(&mut moo32, b"TEST", &tb32);

    let gz32 = gzip_compress(&moo32);
    let raw32 = gunzip(&gz32).expect("gunzip MOO32");
    assert_eq!(run_moo_bytes(&raw32, None), 1);
}

#[test]
fn v30mz_nops_no_legacy_v30_ext_and_salc() {
    // 1. NEC V30MZ executes 0x63..=0x67 as 1-byte, 1-cycle NOPs (does NOT eat 0x64/0x65 as
    //    prefixes and does NOT fault #UD on 0x63/0x66/0x67), and supports 80186 + SALC (`0xD6`).
    let mut bus = FlatBus::new(0x10_0000);
    let mut cpu = setup_real(CpuModel::NecV30Mz, 0x0000, 0x1000);
    #[rustfmt::skip]
    let code: &[u8] = &[
        0x63,       // V30MZ 1-byte NOP
        0x64,       // V30MZ 1-byte NOP (NOT REPNC prefix!)
        0x65,       // V30MZ 1-byte NOP (NOT REPC prefix!)
        0x66,       // V30MZ 1-byte NOP
        0x67,       // V30MZ 1-byte NOP
        0xF9,       // STC (CF=1)
        0xD6,       // SALC -> AL = 0xFF
        0x6A, 0x42, // PUSH 0x0042 (80186 extension)
        0x5B,       // POP BX
    ];
    bus.load(0x1000, code);
    for (idx, &op) in [0x63u8, 0x64, 0x65, 0x66, 0x67].iter().enumerate() {
        let res = cpu.step(&mut bus);
        assert_eq!(res.cycles, 1, "V30MZ opcode 0x{op:02X} must be 1 cycle");
        assert_eq!(
            cpu.state.eip,
            0x1001 + idx as u32,
            "V30MZ opcode 0x{op:02X} must advance IP by 1 byte"
        );
    }
    cpu.step(&mut bus); // STC
    cpu.step(&mut bus); // SALC
    assert_eq!(cpu.state.reg8(0), 0xFF, "V30MZ must support SALC (0xD6)");
    cpu.step(&mut bus); // PUSH 0x42
    cpu.step(&mut bus); // POP BX
    assert_eq!(cpu.state.reg16(reg::BX), 0x0042);

    // 2. Legacy V30 `0x0F` extensions (e.g. `0x0F 0x20` ADD4S) MUST raise `#UD` (vector 6) on V30MZ!
    let mut bus_ud = FlatBus::new(0x10_0000);
    // Install vector 6 (#UD) handler at 0000:2000 (IVT entry at 0x0018)
    bus_ud.write16(0x0018, 0x2000);
    bus_ud.write16(0x001A, 0x0000);
    bus_ud.load(0x1000, &[0x0F, 0x20]);
    let mut cpu_mz = setup_real(CpuModel::NecV30Mz, 0x0000, 0x1000);
    cpu_mz.step(&mut bus_ud);
    assert_eq!(
        cpu_mz.state.eip, 0x2000,
        "NecV30Mz must reject legacy V30 0x0F opcode with #UD (vector 6)"
    );

    // 3. Disassembler formats 0x63..=0x67 as `nop` on V30MZ
    for op in 0x63u8..=0x67 {
        let ins = disassemble_bytes(&[op], 0, CpuModel::NecV30Mz, false).unwrap();
        assert_eq!(ins.len, 1);
        assert_eq!(ins.format_text(), "nop");
    }
}

#[test]
fn rep_string_preempted_by_irq_between_slices_with_block_parity() {
    #[derive(Clone)]
    struct IrqBus {
        ram: Vec<u8>,
        pending_irq: Option<u8>,
        irq_delivered: u32,
    }
    impl X86Bus for IrqBus {
        fn read8(&mut self, phys_addr: u32) -> u8 {
            self.ram[(phys_addr as usize) & 0xF_FFFF]
        }
        fn write8(&mut self, phys_addr: u32, val: u8) {
            self.ram[(phys_addr as usize) & 0xF_FFFF] = val;
        }
        fn peek8(&self, phys_addr: u32) -> u8 {
            self.ram[(phys_addr as usize) & 0xF_FFFF]
        }
        fn irq_ack(&mut self) -> Option<u8> {
            let v = self.pending_irq.take();
            if v.is_some() {
                self.irq_delivered += 1;
            }
            v
        }
    }

    let mut bus0 = IrqBus {
        ram: vec![0u8; 0x10_0000],
        pending_irq: None,
        irq_delivered: 0,
    };
    // Vector 0x20 ISR at 0000:2000: `inc word [0x0100]; iret`
    bus0.ram[0x0080..0x0084].copy_from_slice(&[0x00, 0x20, 0x00, 0x00]);
    bus0.ram[0x2000..0x2005].copy_from_slice(&[0xFF, 0x06, 0x00, 0x01, 0xCF]);
    // Main at 0000:1000: `sti; cld; mov ax, 0xBEEF; mov di, 0x3000; mov cx, 200; rep stosw; hlt`
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xFB, 0xFC,             // sti; cld
        0xB8, 0xEF, 0xBE,       // mov ax, 0xBEEF
        0xBF, 0x00, 0x30,       // mov di, 0x3000
        0xB9, 0xC8, 0x00,       // mov cx, 200
        0xF3, 0xAB,             // rep stosw (at IP = 0x100B)
        0xF4,                   // hlt
    ];
    bus0.ram[0x1000..0x1000 + code.len()].copy_from_slice(code);
    let mut bus1 = bus0.clone();

    let mut interp = setup_real(CpuModel::NecV30Mz, 0x0000, 0x1000);
    let mut block = X86Cpu::new(CpuModel::NecV30Mz);
    block.state = interp.state.clone();

    // Slice 1 (64 cycles): enters `REP STOSW`, executes partial chunk, yields with CX > 0 and IP == 0x100B!
    let c0 = interp.step_block(&mut bus0, 64);
    let c1 = block.step_block(&mut bus1, 64);
    assert_eq!(c0, c1);
    assert_eq!(interp.state.eip, 0x100B);
    assert_eq!(block.state.eip, 0x100B);
    let mid_cx = interp.state.reg16(reg::CX);
    assert!(
        mid_cx > 0 && mid_cx < 200,
        "REP STOSW must yield mid-transfer (cx={mid_cx})"
    );
    assert_eq!(interp.snapshot(), block.snapshot());

    // Raise hardware IRQ 0x20 BEFORE Slice 2 -> MUST preempt REP STOSW, run ISR, IRET to 0x100B, and finish!
    bus0.pending_irq = Some(0x20);
    bus1.pending_irq = Some(0x20);
    for _ in 0..20 {
        let a = interp.step_block(&mut bus0, 64);
        let b = block.step_block(&mut bus1, 64);
        assert_eq!(a, b);
    }

    assert_eq!(bus0.irq_delivered, 1);
    assert_eq!(bus1.irq_delivered, 1);
    assert_eq!(u16::from_le_bytes([bus0.ram[0x0100], bus0.ram[0x0101]]), 1);
    assert_eq!(interp.state.reg16(reg::CX), 0);
    assert!(interp.state.halted);
    assert_eq!(interp.snapshot(), block.snapshot());
    assert_eq!(bus0.ram, bus1.ram);
    for w in 0..200usize {
        let v = u16::from_le_bytes([bus0.ram[0x3000 + w * 2], bus0.ram[0x3000 + w * 2 + 1]]);
        assert_eq!(v, 0xBEEF, "word {w} mismatch after IRQ preemption");
    }
}

#[test]
fn test_dos26_popf_tf_1_to_0_db_and_sti_shadow_when_if_already_set() {
    // 1. POPF clearing TF `1 -> 0` must STILL raise single-step #DB (INT 1) immediately after POPF!
    {
        let mut bus = FlatBus::new(0x20000);
        // IVT[1] (#DB) -> 0000:0500 (`INC BX; IRET`)
        bus.load(4, &[0x00, 0x05, 0x00, 0x00]);
        bus.load(0x0500, &[0x43, 0xCF]); // INC BX; IRET

        // Program at 0000:1000:
        //   PUSH 0x0002 (TF=0)
        //   POPF        (executed while TF=1 -> clears TF 1->0, MUST raise #DB before NOP!)
        //   NOP         (executed after #DB IRET with TF=0 -> NO further #DB!)
        //   HLT
        bus.load(
            0x1000,
            &[
                0xB8, 0x02, 0x00, // MOV AX, 0x0002 (TF=0)
                0x50, // PUSH AX
                0x9D, // POPF (at IP=0x1004)
                0x90, // NOP  (at IP=0x1005)
                0xF4, // HLT
            ],
        );

        let mut cpu = setup_real(CpuModel::I80386, 0, 0x1000);
        cpu.state.set_reg16(reg::BX, 0);
        // Start with TF=0 for MOV AX / PUSH AX, then enable TF=1 right before POPF.
        cpu.step(&mut bus); // MOV AX, 0x0002
        cpu.step(&mut bus); // PUSH AX
        assert_eq!(cpu.state.eip, 0x1004);
        cpu.state.set_flag(eflags::TF, true);

        // Execute POPF (TF 1 -> 0): flag becomes 0, trap_pending must become true!
        cpu.step(&mut bus);
        assert!(!cpu.state.flag(eflags::TF), "POPF must clear TF to 0");
        assert!(
            cpu.state.trap_pending,
            "POPF clearing TF 1->0 must preserve prev_tf and arm #DB"
        );

        // Next step dispatches #DB to 0000:0500!
        cpu.step(&mut bus);
        assert_eq!(cpu.state.eip, 0x0500);
        cpu.step(&mut bus); // INC BX -> BX = 1
        cpu.step(&mut bus); // IRET -> back to 0x1005 (NOP) with TF=0
        assert_eq!(cpu.state.eip, 0x1005);
        assert_eq!(cpu.state.reg16(reg::BX), 1);

        cpu.step(&mut bus); // NOP (TF=0 -> no more #DB)
        assert!(!cpu.state.trap_pending);
        cpu.step(&mut bus); // HLT
        assert!(cpu.state.halted);
        assert_eq!(cpu.state.reg16(reg::BX), 1);
    }

    // 2. STI executed when IF is ALREADY 1 must STILL create a 1-instruction IRQ shadow!
    {
        let mut bus = FlatBus::new(0x20000);
        // IVT[0x20] -> 0000:0700 (`MOV DX, 0xCAFE; IRET`)
        bus.load(0x20 * 4, &[0x00, 0x07, 0x00, 0x00]);
        bus.load(0x0700, &[0xBA, 0xFE, 0xCA, 0xCF]);

        bus.load(
            0x1000,
            &[
                0xFB, // STI (with IF ALREADY 1!)
                0xB9, 0x34, 0x12, // MOV CX, 0x1234 (must execute BEFORE pending IRQ 0x20!)
                0x90, // NOP (IRQ 0x20 fires here!)
                0xF4, // HLT
            ],
        );
        let mut cpu = setup_real(CpuModel::I80386, 0, 0x1000);
        cpu.state.set_reg16(reg::DX, 0);
        cpu.state.set_flag(eflags::IF, true); // IF ALREADY 1!

        // Step 1: STI with IF=1 arms shadow (inhibit_irq = 2 -> decremented to 1).
        cpu.step(&mut bus);
        assert!(cpu.state.flag(eflags::IF));
        assert_eq!(cpu.state.inhibit_irq, 1);

        // Queue maskable IRQ right after STI.
        bus.irq_queue.push(0x20);

        // Step 2: MOV CX, 0x1234 MUST execute under STI shadow before IRQ fires!
        cpu.step(&mut bus);
        assert_eq!(cpu.state.reg16(reg::CX), 0x1234);
        assert_eq!(cpu.state.reg16(reg::DX), 0);
        assert_eq!(cpu.state.eip, 0x1004);
        assert_eq!(cpu.state.inhibit_irq, 0);

        // Step 3: Now IRQ 0x20 fires before NOP!
        cpu.step(&mut bus);
        assert_eq!(cpu.state.eip, 0x0700);
        cpu.step(&mut bus); // MOV DX, 0xCAFE
        cpu.step(&mut bus); // IRET
        assert_eq!(cpu.state.reg16(reg::DX), 0xCAFE);
    }
}
