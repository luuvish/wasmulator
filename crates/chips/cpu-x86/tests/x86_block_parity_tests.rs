// SPDX-License-Identifier: MIT
//! 100% bit-exact parity tests between single-step [`InterpreterExecutor`] and
//! Stage 1 [`DecodedBlockCache`] across 8086 real mode, NEC V30, 80286 PM,
//! 80386 PM + 4 KiB paging + x87 FPU, self-modifying code (SMC), cross-page
//! instructions, `serde` SaveState round-trip, and `jit_lower` ABI checks.

#![forbid(unsafe_code)]

use wasmulator_cpu_x86::{
    cr0, ctx_off, lower_block_to_jit_ir, reg, seg, BlockKey, CpuModel, DecodedBlockCache,
    DescriptorTableReg, JitIrOp, SegmentReg, X86Bus, X86Cpu, X86InterpreterCpu, X86JitContext,
    X86Snapshot,
};

#[derive(Clone, PartialEq, Eq)]
struct ParityBus {
    ram: Vec<u8>,
    io_log: Vec<(u16, u8)>,
    idle_total: u32,
}

impl ParityBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0; size],
            io_log: Vec::new(),
            idle_total: 0,
        }
    }

    fn load(&mut self, addr: u32, bytes: &[u8]) {
        let a = addr as usize;
        self.ram[a..a + bytes.len()].copy_from_slice(bytes);
    }

    fn w32(&mut self, addr: u32, v: u32) {
        self.load(addr, &v.to_le_bytes());
    }

    fn w64(&mut self, addr: u32, v: u64) {
        self.load(addr, &v.to_le_bytes());
    }
}

impl X86Bus for ParityBus {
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

    fn io_write8(&mut self, port: u16, val: u8) {
        self.io_log.push((port, val));
    }

    fn idle_cycles(&mut self, cycles: u32) {
        self.idle_total = self.idle_total.wrapping_add(cycles);
    }
}

fn assert_bit_exact_parity(
    label: &str,
    model: CpuModel,
    bus_init: ParityBus,
    init_state: impl Fn(&mut wasmulator_cpu_x86::X86State),
    chunks: &[u32],
) -> (X86Cpu, ParityBus) {
    let mut interp = X86InterpreterCpu::new(model);
    let mut cached = X86Cpu::new(model);
    init_state(&mut interp.state);
    init_state(&mut cached.state);

    let mut bus_i = bus_init.clone();
    let mut bus_c = bus_init;

    for (ci, &budget) in chunks.iter().enumerate() {
        let ci_cycles = interp.step_block(&mut bus_i, budget);
        let cc_cycles = cached.step_block(&mut bus_c, budget);
        assert_eq!(
            ci_cycles, cc_cycles,
            "[{label}] chunk {ci} returned cycle mismatch"
        );
        assert_eq!(
            interp.snapshot(),
            cached.snapshot(),
            "[{label}] chunk {ci} X86Snapshot divergence!"
        );
        assert_eq!(
            bus_i.ram, bus_c.ram,
            "[{label}] chunk {ci} guest RAM divergence!"
        );
        assert_eq!(
            bus_i.io_log, bus_c.io_log,
            "[{label}] chunk {ci} I/O log divergence!"
        );
    }

    (cached, bus_c)
}

#[test]
fn test_parity_real_mode_v30_smc_and_idle_spin() {
    // 1. 8086 real-mode loop + SMC patching immediate INSIDE THE SAME BASIC BLOCK + tight JMP $ spin!
    let mut bus = ParityBus::new(0x10000);
    // Code at 0x1000:
    //   0x1000: MOV CX, 5          (B9 05 00)
    //   0x1003: XOR AX, AX         (31 C0)
    //   0x1005: INC BYTE [0x100B]  (FE 06 0B 10) -> modifies the imm8 of ADD AL, imm8 at 0x100A!
    //   0x1009: NOP                (90)
    //   0x100A: ADD AL, 0x00       (04 00)       -> SMC changes 0x00 -> 1, 2, 3, 4, 5!
    //   0x100C: LOOP 0x1005        (E2 F7)
    //   0x100E: MOV [0x2000], AX   (A3 00 20)
    //   0x1011: JMP $              (EB FE)       -> idle self-spin loop!
    bus.load(
        0x1000,
        &[
            0xB9, 0x05, 0x00, 0x31, 0xC0, 0xFE, 0x06, 0x0B, 0x10, 0x90, 0x04, 0x00, 0xE2, 0xF7,
            0xA3, 0x00, 0x20, 0xEB, 0xFE,
        ],
    );

    let (cpu, final_bus) = assert_bit_exact_parity(
        "8086_smc_and_spin",
        CpuModel::I8086,
        bus,
        |s| {
            for i in 0..4 {
                s.segs[i] = SegmentReg::new_real(0);
            }
            s.eip = 0x1000;
            s.set_reg16(reg::SP, 0x4000);
        },
        &[50, 50, 120, 200],
    );
    // 1 + 2 + 3 + 4 + 5 = 15!
    assert_eq!(
        cpu.state.reg16(reg::AX),
        15,
        "SMC must produce sum 1..=5 = 15"
    );
    assert_eq!(final_bus.ram[0x2000], 15);
    assert!(
        cpu.executor.hits() > 0,
        "DecodedBlockCache should record cache hits"
    );

    // 2. NEC V30 workload parity (PUSHA/POPA, ENTER/LEAVE, ADD4S, SET1, ROL4)
    let mut bus_v30 = ParityBus::new(0x10000);
    bus_v30.load(0x3000, &[0x25, 0x00]); // BCD 25
    bus_v30.load(0x3100, &[0x17, 0x00]); // BCD 17
    bus_v30.load(
        0x1000,
        &[
            0xBE, 0x00, 0x31, // MOV SI, 0x3100
            0xBF, 0x00, 0x30, // MOV DI, 0x3000
            0xB1, 0x04, // MOV CL, 4
            0x0F, 0x20, // ADD4S (25 + 17 = 42)
            0xB0, 0x09, // MOV AL, 9
            0xB3, 0x42, // MOV BL, 0x42
            0x0F, 0x28, 0xC3, // ROL4 BL
            0x0F, 0x1C, 0xC2, 0x04, // SET1 DL, 4
            0xF4, // HLT
        ],
    );
    let (v30_cpu, v30_bus) = assert_bit_exact_parity(
        "nec_v30_workload",
        CpuModel::NecV30,
        bus_v30,
        |s| {
            for i in 0..4 {
                s.segs[i] = SegmentReg::new_real(0);
            }
            s.eip = 0x1000;
            s.set_reg16(reg::SP, 0x4000);
        },
        &[40, 200],
    );
    assert_eq!(v30_bus.ram[0x3000], 0x42);
    assert_eq!(v30_cpu.state.reg8(2), 0x10);
    assert!(v30_cpu.state.halted);
}

#[test]
fn test_parity_386_pm_paging_cross_page_fpu_and_savestate_split_run() {
    const fn make_seg(base: u32, limit: u32, acc: u8, gran: u8) -> u64 {
        (limit as u64 & 0xFFFF)
            | ((base as u64 & 0xFFFF) << 16)
            | (((base as u64 >> 16) & 0xFF) << 32)
            | ((acc as u64) << 40)
            | ((((gran as u64) & 0xF0) | ((limit as u64 >> 16) & 0x0F)) << 48)
            | (((base as u64 >> 24) & 0xFF) << 56)
    }

    let mut bus = ParityBus::new(0x40000);
    // GDT at 0x1000
    bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0));
    bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0));

    // Page directory at 0x2000 -> PT0 at 0x3000 identity mapping pages 0..32 (128 KiB)
    bus.w32(0x2000, 0x3000 | 0x07);
    for i in 0..32u32 {
        bus.w32(0x3000 + i * 4, (i * 0x1000) | 0x03);
    }

    // Place a 32-bit PM + Paging + x87 FPU program straddling a 4 KiB page boundary!
    // Put code at 0x4FF8 so `ADD EAX, 0x01020304` straddles 0x4FFE..0x5002!
    bus.load(
        0x4FF0,
        &[
            0xB8, 0x00, 0x20, 0x00, 0x00, // 4FF0: MOV EAX, 0x2000
            0x0F, 0x22, 0xD8, // 4FF5: MOV CR3, EAX
            0x0F, 0x20, 0xC0, // 4FF8: MOV EAX, CR0
            0x0D, 0x00, 0x00, 0x00, 0x80, // 4FFB: OR EAX, 0x80000000 (straddles 4FFF->5000!)
            0x0F, 0x22, 0xC0, // 5000: MOV CR0, EAX (enables paging!)
            0x31, 0xC0, // 5003: XOR EAX, EAX
            0xB9, 0x08, 0x00, 0x00, 0x00, // 5005: MOV ECX, 8
            // Loop at 0x500A: accumulate integer & x87 FPU sum!
            0x01, 0xC8, // 500A: ADD EAX, ECX
            0xD9, 0xE8, // 500C: FLD1
            0xD8, 0xC1, // 500E: FADD ST(0), ST(1) (wait: start with FLDZ before loop!)
            0xE2, 0xFA, // LOOP
            0xF4, // HLT
        ],
    );
    // Cleanly initialize FPU with FLDZ before loop!
    bus.load(
        0x5000,
        &[
            0x0F, 0x22, 0xC0, // 5000: MOV CR0, EAX
            0xDB, 0xE3, // 5003: FNINIT
            0xD9, 0xEE, // 5005: FLDZ
            0x31, 0xC0, // 5007: XOR EAX, EAX
            0xB9, 0x08, 0x00, 0x00, 0x00, // 5009: MOV ECX, 8
            // Loop @ 0x500E:
            0x01, 0xC8, // 500E: ADD EAX, ECX
            0xD9, 0xE8, // 5010: FLD1
            0xDE, 0xC1, // 5012: FADDP ST(1), ST(0)
            0xE2, 0xF8, // 5014: LOOP 0x500E
            0xDB, 0x1D, 0x00, 0x60, 0x00, 0x00, // 5016: FISTP DWORD PTR [0x6000]
            0xA3, 0x04, 0x60, 0x00, 0x00, // 501C: MOV [0x6004], EAX
            0xF4, // 5021: HLT
        ],
    );

    let cs_desc = SegmentReg::from_descriptor(0x08, make_seg(0, 0xF_FFFF, 0x9A, 0xC0), true);
    let ds_desc = SegmentReg::from_descriptor(0x10, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);
    let setup = |s: &mut wasmulator_cpu_x86::X86State| {
        s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
        s.cr0 = cr0::PE | cr0::ET;
        s.cpl = 0;
        s.segs[seg::CS] = cs_desc;
        s.segs[seg::DS] = ds_desc;
        s.segs[seg::ES] = ds_desc;
        s.segs[seg::SS] = ds_desc;
        s.eip = 0x4FF0;
        s.set_reg32(reg::ESP, 0x9000);
    };

    let (full_cpu, full_bus) = assert_bit_exact_parity(
        "386_pm_paging_fpu_crosspage",
        CpuModel::I80386,
        bus.clone(),
        setup,
        &[30, 80, 120, 400],
    );

    // Sum 1..=8 = 36, FPU count = 8
    let fpu_out = u32::from_le_bytes(full_bus.ram[0x6000..0x6004].try_into().unwrap());
    let int_out = u32::from_le_bytes(full_bus.ram[0x6004..0x6008].try_into().unwrap());
    assert_eq!(fpu_out, 8);
    assert_eq!(int_out, 36);
    assert!(full_cpu.state.halted);

    // Split-run serde SaveState determinism test:
    // Run 110 cycles -> serialize X86Snapshot to JSON -> restore into brand-new X86Cpu -> run remaining 520 cycles!
    let mut split_cpu = X86Cpu::new(CpuModel::I80386);
    setup(&mut split_cpu.state);
    let mut split_bus = bus;
    let c1 = split_cpu.step_block(&mut split_bus, 30);
    let c2 = split_cpu.step_block(&mut split_bus, 80);
    let snap = split_cpu.snapshot();
    let serialized = serde_json::to_string(&snap).expect("serialize X86Snapshot");
    let deserialized: X86Snapshot =
        serde_json::from_str(&serialized).expect("deserialize X86Snapshot");
    assert_eq!(snap, deserialized);

    let mut resumed_cpu = X86Cpu::new(CpuModel::I80386);
    resumed_cpu.restore(&deserialized);
    let c3 = resumed_cpu.step_block(&mut split_bus, 120);
    let c4 = resumed_cpu.step_block(&mut split_bus, 400);

    assert_eq!(c1 + c2 + c3 + c4, full_cpu.cycles() as u32);
    assert_eq!(resumed_cpu.snapshot(), full_cpu.snapshot());
    assert_eq!(split_bus.ram, full_bus.ram);
}

#[test]
fn test_jit_context_abi_and_ir_lowering() {
    assert_eq!(core::mem::size_of::<X86JitContext>(), ctx_off::SIZE);

    let mut cpu = X86Cpu::new(CpuModel::I80386);
    cpu.state.set_reg32(reg::EAX, 0x1122_3344);
    cpu.state.set_reg32(reg::EDI, 0xAABB_CCDD);
    cpu.state.eip = 0x0040_1234;
    cpu.state.cr3 = 0x0002_0000;

    let ctx = X86JitContext::from_state(&cpu.state, 0x0040_1000);
    let bytes = ctx.to_le_bytes();
    let decoded = X86JitContext::from_le_bytes(&bytes);
    assert_eq!(ctx, decoded);

    // Lower a straight-line 32-bit register ALU block into Wave 2 JIT IR!
    let mut bus = ParityBus::new(0x10000);
    // MOV EAX, 0x10; MOV EBX, 0x20; ADD EAX, EBX; INC EAX; NOP
    bus.load(
        0x1000,
        &[
            0xB8, 0x10, 0x00, 0x00, 0x00, 0xBB, 0x20, 0x00, 0x00, 0x00, 0x01, 0xD8, 0x40, 0x90,
            0xF4,
        ],
    );
    let cs32 = SegmentReg {
        selector: 0x08,
        base: 0,
        limit: 0xFFFF_FFFF,
        access: 0x9A,
        gran: 0xC0,
        valid: true,
    };
    cpu.state.segs[seg::CS] = cs32;
    cpu.state.cr0 = cr0::PE | cr0::ET;
    cpu.state.eip = 0x1000;

    let mut cache = DecodedBlockCache::new();
    let key = BlockKey::new(0x1000, cpu.state.mode_key(true));
    let slot = cache.lookup_or_decode(&cpu.state, &bus, key, 0x1000);
    let lowered = lower_block_to_jit_ir(cache.block_at(slot));
    assert!(!lowered.fully_lowered); // stops at HLT bailout after 5 lowered register ops
    assert!(matches!(
        lowered.ops[0],
        JitIrOp::MovImm {
            dst: 0,
            imm: 0x10,
            ..
        }
    ));
    assert!(matches!(
        lowered.ops[2],
        JitIrOp::MovImm {
            dst: 3,
            imm: 0x20,
            ..
        }
    ));
    assert!(matches!(
        lowered.ops[4],
        JitIrOp::AluReg {
            alu_op: 0,
            dst: 0,
            src: 3,
            ..
        }
    ));
    assert!(matches!(
        lowered.ops[6],
        JitIrOp::IncDec {
            dst: 0,
            is_dec: false,
            ..
        }
    ));
    assert!(matches!(lowered.ops[8], JitIrOp::Nop { .. }));
    assert!(matches!(
        lowered.ops[10],
        JitIrOp::InterpreterBailout {
            raw_opcode: 0xF4,
            is_0f: false
        }
    ));
}

#[test]
fn test_parity_80286_pm_and_386_page_fault_restart() {
    const fn make_seg(base: u32, limit: u32, acc: u8, gran: u8) -> u64 {
        (limit as u64 & 0xFFFF)
            | ((base as u64 & 0xFFFF) << 16)
            | (((base as u64 >> 16) & 0xFF) << 32)
            | ((acc as u64) << 40)
            | ((((gran as u64) & 0xF0) | ((limit as u64 >> 16) & 0x0F)) << 48)
            | (((base as u64 >> 24) & 0xFF) << 56)
    }
    const fn make_gate(sel: u16, off: u32, acc: u8) -> u64 {
        (off as u64 & 0xFFFF)
            | ((sel as u64) << 16)
            | ((acc as u64) << 40)
            | (((off as u64 >> 16) & 0xFFFF) << 48)
    }

    // 1. 80286 Protected Mode transition + far JMP + loop parity!
    let mut bus286 = ParityBus::new(0x40000);
    bus286.w64(0x1008, make_seg(0x010000, 0xFFFF, 0x9A, 0));
    bus286.w64(0x1010, make_seg(0x020000, 0xFFFF, 0x92, 0));
    bus286.load(0x0500, &[0x17, 0x00, 0x00, 0x10, 0x00, 0x00]); // GDTR
    bus286.load(
        0x0600,
        &[
            0x0F, 0x01, 0x16, 0x00, 0x05, // LGDT [0x0500]
            0x0F, 0x01, 0xE0, // SMSW AX
            0x0D, 0x01, 0x00, // OR AX, 1
            0x0F, 0x01, 0xF0, // LMSW AX
            0xEA, 0x00, 0x00, 0x08, 0x00, // JMP FAR 0x0008:0x0000
        ],
    );
    bus286.load(
        0x010000,
        &[
            0xB8, 0x10, 0x00, // MOV AX, 0x10
            0x8E, 0xD8, // MOV DS, AX
            0xB9, 0x04, 0x00, // MOV CX, 4
            0x31, 0xC0, // XOR AX, AX
            0x01, 0xC8, // ADD AX, CX
            0xE2, 0xFC, // LOOP
            0xA3, 0x00, 0x00, // MOV [0], AX -> writes 10 to phys 0x020000!
            0xF4, // HLT
        ],
    );
    let (c286, b286) = assert_bit_exact_parity(
        "80286_pm_parity",
        CpuModel::I80286,
        bus286,
        |s| {
            s.segs[seg::CS] = SegmentReg::new_real_code(0);
            s.segs[seg::DS] = SegmentReg::new_real(0);
            s.segs[seg::SS] = SegmentReg::new_real(0);
            s.eip = 0x0600;
        },
        &[40, 200],
    );
    assert!(c286.state.halted);
    assert_eq!(b286.ram[0x020000], 10);

    // 2. 80386 #PF page-fault restart + MOV CR3 TLB flush parity!
    let mut bus386 = ParityBus::new(0x40000);
    bus386.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0));
    bus386.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0));
    bus386.w64(0x1800 + 14 * 8, make_gate(0x0008, 0x5000, 0x8E));
    bus386.w32(0x2000, 0x3000 | 0x07);
    bus386.w32(0x2004, 0x4000 | 0x07);
    for i in 0..16u32 {
        bus386.w32(0x3000 + i * 4, (i * 0x1000) | 0x03);
    }
    bus386.w32(0x4000, 0); // unmapped -> #PF!
    bus386.load(
        0x5000,
        &[
            0x83, 0xC4, 0x04, // ADD ESP, 4
            0xC7, 0x05, 0x00, 0x40, 0x00, 0x00, 0x03, 0x00, 0x02,
            0x00, // map PT1[0] -> 0x20000
            0xB8, 0x00, 0x20, 0x00, 0x00, // MOV EAX, 0x2000
            0x0F, 0x22, 0xD8, // MOV CR3, EAX (flush TLB!)
            0xCF, // IRETD
        ],
    );
    bus386.load(
        0x7000,
        &[
            0xB8, 0x00, 0x20, 0x00, 0x00, // MOV EAX, 0x2000
            0x0F, 0x22, 0xD8, // MOV CR3, EAX
            0x0F, 0x20, 0xC0, // MOV EAX, CR0
            0x0D, 0x00, 0x00, 0x00, 0x80, // OR EAX, PG
            0x0F, 0x22, 0xC0, // MOV CR0, EAX
            0xC7, 0x05, 0x00, 0x00, 0x40, 0x00, 0x78, 0x56, 0x34,
            0x12, // MOV [0x0040_0000], 0x12345678
            0x8B, 0x1D, 0x00, 0x00, 0x40, 0x00, // MOV EBX, [0x0040_0000]
            0xF4, // HLT
        ],
    );
    let cs32 = SegmentReg::from_descriptor(0x08, make_seg(0, 0xF_FFFF, 0x9A, 0xC0), true);
    let ds32 = SegmentReg::from_descriptor(0x10, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);
    let (c386, b386) = assert_bit_exact_parity(
        "80386_pf_restart_parity",
        CpuModel::I80386,
        bus386,
        |s| {
            s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
            s.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
            s.cr0 = cr0::PE | cr0::ET;
            s.cpl = 0;
            s.segs[seg::CS] = cs32;
            s.segs[seg::DS] = ds32;
            s.segs[seg::ES] = ds32;
            s.segs[seg::SS] = ds32;
            s.eip = 0x7000;
            s.set_reg32(reg::ESP, 0x9000);
        },
        &[30, 60, 200],
    );
    assert!(c386.state.halted);
    assert_eq!(c386.state.reg32(reg::EBX), 0x1234_5678);
    assert_eq!(
        u32::from_le_bytes(b386.ram[0x20000..0x20004].try_into().unwrap()),
        0x1234_5678
    );
}

#[cfg(feature = "jit-wasm")]
#[test]
fn test_three_way_bit_exact_parity_interpreter_stage1_stage2_runtime_jit() {
    use wasmulator_cpu_x86::{CpuX86, WasmJitExecutor};

    const fn make_seg(base: u32, limit: u32, acc: u8, gran: u8) -> u64 {
        (limit as u64 & 0xFFFF)
            | ((base as u64 & 0xFFFF) << 16)
            | (((base as u64 >> 16) & 0xFF) << 32)
            | ((acc as u64) << 40)
            | ((((gran as u64) & 0xF0) | ((limit as u64 >> 16) & 0x0F)) << 48)
            | (((base as u64 >> 24) & 0xFF) << 56)
    }

    // Exercise a hot 32-bit protected-mode integer + branch + ALU + ADC/SBB + TEST + SMC + bailout
    // workload across ALL THREE executors simultaneously:
    //   1. InterpreterExecutor
    //   2. Stage 1 DecodedBlockCache
    //   3. Stage 2 WasmJitExecutor (backed by wasmulator-jit-wasm::BlockCodeCache<EmbeddedWasmRunner>)
    let mut bus = ParityBus::new(0x40000);
    bus.w64(0x1008, make_seg(0, 0xF_FFFF, 0x9A, 0xC0));
    bus.w64(0x1010, make_seg(0, 0xF_FFFF, 0x92, 0xC0));

    // Hot 32-bit compute loop at 0x2000 (runs 64 iterations -> promotes to Stage 2 WASM-JIT!):
    //   2000: MOV EAX, 0x12345678    (B8 78 56 34 12)
    //   2005: MOV EBX, 0x00000007    (BB 07 00 00 00)
    //   200A: MOV ECX, 64            (B9 40 00 00 00)
    //   200F: XOR EDX, EDX           (31 D2)
    // loop_top (0x2011):
    //   2011: ADD EAX, EBX           (01 D8)
    //   2013: ADC EDX, 0x13          (83 D2 13)
    //   2016: XOR EAX, EDX           (31 D0)
    //   2018: SUB EBX, 3             (83 EB 03)
    //   201B: SBB EAX, 1             (83 D8 01)
    //   201E: INC EBX                (43)
    //   201F: XCHG EAX, ESI          (96)
    //   2020: ADD ESI, 5             (83 C6 05)
    //   2023: XCHG EAX, ESI          (96)
    //   2024: TEST AL, 1             (A8 01)
    //   2026: JZ +2 (skip INC EDX)   (74 02)
    //   2028: INC EDX                (42)
    //   2029: NOP                    (90)
    //   202A: DEC ECX                (49)
    //   202B: JNZ loop_top (-0x1C)   (75 E4)
    //   202D: MOV [0x6000], EAX      (A3 00 60 00 00) -> partial-block bailout after register ops!
    //   2032: MOV [0x6004], EDX      (89 15 04 60 00 00)
    //   2038: MOV ECX, 24            (B9 18 00 00 00)
    // smc_loop (0x203D):
    //   203D: ADD EAX, 1             (83 C0 01) -> promoted to Stage 2, then SMC-modified!
    //   2040: INC BYTE PTR [0x203F]  (FE 05 3F 20 00 00) -> SMC modifies imm8 in same page!
    //   2046: LOOP smc_loop (-11=F5) (E2 F5)
    //   2048: MOV [0x6008], EAX      (A3 08 60 00 00)
    //   204D: HLT                    (F4)
    bus.load(
        0x2000,
        &[
            0xB8, 0x78, 0x56, 0x34, 0x12, // MOV EAX, 0x12345678
            0xBB, 0x07, 0x00, 0x00, 0x00, // MOV EBX, 7
            0xB9, 0x40, 0x00, 0x00, 0x00, // MOV ECX, 64
            0x31, 0xD2, // XOR EDX, EDX
            // 0x2011:
            0x01, 0xD8, // ADD EAX, EBX
            0x83, 0xD2, 0x13, // ADC EDX, 0x13
            0x31, 0xD0, // XOR EAX, EDX
            0x83, 0xEB, 0x03, // SUB EBX, 3
            0x83, 0xD8, 0x01, // SBB EAX, 1
            0x43, // INC EBX
            0x96, // XCHG EAX, ESI
            0x83, 0xC6, 0x05, // ADD ESI, 5
            0x96, // XCHG EAX, ESI
            0xA8, 0x01, // TEST AL, 1
            0x74, 0x02, // JZ +2 -> 0x202A
            0x42, // INC EDX
            0x90, // NOP
            0x49, // DEC ECX
            0x75, 0xE4, // JNZ 0x2011 (0x202D - 0x1C = 0x2011)
            // 0x202D:
            0xA3, 0x00, 0x60, 0x00, 0x00, // MOV [0x6000], EAX
            0x89, 0x15, 0x04, 0x60, 0x00, 0x00, // MOV [0x6004], EDX
            0xB9, 0x18, 0x00, 0x00, 0x00, // MOV ECX, 24
            // 0x203D:
            0x83, 0xC0, 0x01, // ADD EAX, 1 (imm8 @ 0x203F)
            0xFE, 0x05, 0x3F, 0x20, 0x00, 0x00, // INC BYTE PTR [0x203F] (SMC!)
            0xE2, 0xF5, // LOOP 0x203D (0x2048 - 11 = 0x203D)
            0xA3, 0x08, 0x60, 0x00, 0x00, // MOV [0x6008], EAX
            0xF4, // HLT
        ],
    );

    let cs32 = SegmentReg::from_descriptor(0x08, make_seg(0, 0xF_FFFF, 0x9A, 0xC0), true);
    let ds32 = SegmentReg::from_descriptor(0x10, make_seg(0, 0xF_FFFF, 0x92, 0xC0), true);
    let setup = |s: &mut wasmulator_cpu_x86::X86State| {
        s.gdtr = DescriptorTableReg::new(0x1000, 0x18);
        s.cr0 = cr0::PE | cr0::ET;
        s.cpl = 0;
        s.segs[seg::CS] = cs32;
        s.segs[seg::DS] = ds32;
        s.segs[seg::ES] = ds32;
        s.segs[seg::SS] = ds32;
        s.eip = 0x2000;
        s.set_reg32(reg::ESP, 0x9000);
    };

    let mut interp = X86InterpreterCpu::new(CpuModel::I80386);
    let mut stage1 = X86Cpu::new(CpuModel::I80386);
    let mut stage2 = CpuX86 {
        state: wasmulator_cpu_x86::X86State::new(CpuModel::I80386),
        executor: WasmJitExecutor::with_hot_threshold(4),
    };
    setup(&mut interp.state);
    setup(&mut stage1.state);
    setup(&mut stage2.state);

    let mut bus_i = bus.clone();
    let mut bus_1 = bus.clone();
    let mut bus_2 = bus;

    // Deliberately vary odd/prime cycle budgets to test partial-block tail stopping parity!
    let budgets = [17u32, 31, 53, 97, 131, 211, 307, 509, 1009, 2003, 4096];
    for (ci, &budget) in budgets.iter().enumerate() {
        let cyc_i = interp.step_block(&mut bus_i, budget);
        let cyc_1 = stage1.step_block(&mut bus_1, budget);
        let cyc_2 = stage2.step_block(&mut bus_2, budget);

        assert_eq!(cyc_i, cyc_1, "chunk {ci}: interp != stage1 cycles");
        assert_eq!(cyc_i, cyc_2, "chunk {ci}: interp != stage2 JIT cycles");
        assert_eq!(
            interp.snapshot(),
            stage1.snapshot(),
            "chunk {ci}: interp != stage1 snapshot"
        );
        assert_eq!(
            interp.snapshot(),
            stage2.snapshot(),
            "chunk {ci}: interp != stage2 JIT snapshot"
        );
        assert_eq!(bus_i.ram, bus_1.ram, "chunk {ci}: interp != stage1 RAM");
        assert_eq!(bus_i.ram, bus_2.ram, "chunk {ci}: interp != stage2 JIT RAM");
    }

    assert!(stage2.state.halted, "workload must reach HLT");
    let stats = stage2.executor.jit_stats();
    assert!(
        stats.blocks_compiled >= 2,
        "Stage 2 WASM-JIT must compile hot blocks, got {stats:?}"
    );
    assert!(
        stats.blocks_executed >= 50,
        "Stage 2 WASM-JIT must execute compiled WASM blocks, got {stats:?}"
    );
    assert!(
        stats.smc_invalidations >= 1,
        "Stage 2 WASM-JIT must record SMC page invalidations, got {stats:?}"
    );
}

#[cfg(feature = "jit-wasm")]
#[test]
fn test_three_way_parity_rep_stos_movs_fastpath_and_bios_rom_trap() {
    use wasmulator_cpu_x86::{CpuX86, WasmJitExecutor};
    #[derive(Clone)]
    struct TrapTestBus {
        ram: Vec<u8>,
        trap_hits: u32,
    }
    impl X86Bus for TrapTestBus {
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
        fn on_bios_trap(
            &mut self,
            cs: u16,
            ip: u32,
            cpu: &mut wasmulator_cpu_x86::X86State,
        ) -> bool {
            if cs == 0xF800 && ip == 0x0058 {
                self.trap_hits += 1;
                let ax = cpu.reg16(reg::AX);
                cpu.set_reg16(reg::AX, ax.wrapping_add(0x0101));
                true
            } else {
                false
            }
        }
    }

    let mut bus = TrapTestBus {
        ram: vec![0u8; 0x10_0000],
        trap_hits: 0,
    };
    // Place HLE ROM trap stub `0xC4 0xC4; IRET` at `0xF800:0058` (phys `0xF8058`).
    bus.ram[0xF8058..0xF805B].copy_from_slice(&[0xC4, 0xC4, 0xCF]);
    // Program at `0x0000:1000`:
    //   CLD; MOV AX, 0x5A5A; MOV DI, 0x2000; MOV CX, 32; REP STOSW
    //   MOV SI, 0x2000; MOV DI, 0x2200; MOV CX, 32; REP MOVSW
    //   PUSHF; CALL FAR 0xF800:0058; HLT
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xFC,                               // CLD
        0xB8, 0x5A, 0x5A,                   // MOV AX, 0x5A5A
        0xBF, 0x00, 0x20,                   // MOV DI, 0x2000
        0xB9, 0x20, 0x00,                   // MOV CX, 32
        0xF3, 0xAB,                         // REP STOSW
        0xBE, 0x00, 0x20,                   // MOV SI, 0x2000
        0xBF, 0x00, 0x22,                   // MOV DI, 0x2200
        0xB9, 0x20, 0x00,                   // MOV CX, 32
        0xF3, 0xA5,                         // REP MOVSW
        0x9C,                               // PUSHF
        0x9A, 0x58, 0x00, 0x00, 0xF8,       // CALL FAR 0xF800:0058
        0xF4,                               // HLT
    ];
    bus.ram[0x1000..0x1000 + code.len()].copy_from_slice(code);

    let init = |s: &mut wasmulator_cpu_x86::X86State| {
        s.segs[seg::CS] = SegmentReg::new_real_code(0);
        s.segs[seg::DS] = SegmentReg::new_real(0);
        s.segs[seg::ES] = SegmentReg::new_real(0);
        s.segs[seg::SS] = SegmentReg::new_real(0);
        s.eip = 0x1000;
        s.set_reg16(reg::SP, 0x0800);
    };

    let mut interp = X86InterpreterCpu::new(CpuModel::I80386);
    let mut stage1 = X86Cpu::new(CpuModel::I80386);
    let mut stage2 = CpuX86 {
        state: wasmulator_cpu_x86::X86State::new(CpuModel::I80386),
        executor: WasmJitExecutor::with_hot_threshold(2),
    };
    init(&mut interp.state);
    init(&mut stage1.state);
    init(&mut stage2.state);

    let mut b0 = bus.clone();
    let mut b1 = bus.clone();
    let mut b2 = bus;

    let c0 = interp.step_block(&mut b0, 2000);
    let c1 = stage1.step_block(&mut b1, 2000);
    let c2 = stage2.step_block(&mut b2, 2000);

    assert_eq!(c0, c1);
    assert_eq!(c0, c2);
    assert_eq!(interp.snapshot(), stage1.snapshot());
    assert_eq!(interp.snapshot(), stage2.snapshot());
    assert_eq!(b0.ram, b1.ram);
    assert_eq!(b0.ram, b2.ram);
    assert_eq!(b0.trap_hits, 1);
    assert_eq!(b1.trap_hits, 1);
    assert_eq!(b2.trap_hits, 1);
    assert_eq!(interp.state.reg16(reg::AX), 0x5B5B);
    assert_eq!(&b0.ram[0x2200..0x2240], &[0x5Au8; 64]);
}

#[cfg(feature = "jit-wasm")]
#[test]
fn test_dos01_hle_int_trap_and_dma_smc_invalidation_across_interp_stage1_stage2a() {
    use wasmulator_cpu_x86::{CpuX86, WasmJitExecutor};

    // Simulates a 2-stage DOS MBR -> VBR chainload over 0000:7C00:
    // - Stage 1 (MBR at 0000:7C00) runs a hot loop (promoting 0x7C00 into Stage 1 & Stage 2A WASM JIT),
    //   then jumps to a loader at 0000:0600 which invokes `INT 13h` (HLE `on_bios_int`).
    // - `on_bios_int(0x13)` overwrites `ram[0x7C00..0x7C10]` with VBR code (`MOV AX, 0xBEEF; HLT`)
    //   and calls `cpu.mark_smc_range(0x7C00, 512)`.
    // - The loader immediately jumps back to `0000:7C00` IN THE SAME `step_block` call!
    // - All executors MUST execute the new VBR (`AX = 0xBEEF`), never stale cached MBR code.
    #[derive(Clone)]
    struct MbrBus {
        ram: Vec<u8>,
        vbr_loaded: bool,
    }

    impl X86Bus for MbrBus {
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
        fn on_bios_int(&mut self, vector: u8, cpu: &mut wasmulator_cpu_x86::X86State) -> bool {
            if vector == 0x13 {
                // Overwrite 0x7C00 with VBR: `MOV AX, 0xBEEF; HLT`
                self.ram[0x7C00..0x7C04].copy_from_slice(&[0xB8, 0xEF, 0xBE, 0xF4]);
                self.vbr_loaded = true;
                cpu.mark_smc_range(0x7C00, 512);
                true
            } else {
                false
            }
        }
        fn on_bios_trap(
            &mut self,
            _cs: u16,
            _ip: u32,
            cpu: &mut wasmulator_cpu_x86::X86State,
        ) -> bool {
            // Overwrite 0x7C00 via HLE trap with `MOV AX, 0xCAFE; HLT`
            self.ram[0x7C00..0x7C04].copy_from_slice(&[0xB8, 0xFE, 0xCA, 0xF4]);
            cpu.mark_smc_page(0x7C00);
            true
        }
    }

    // MBR at 0000:7C00: hot loop `DEC CX; JNZ 0x7C00; JMP 0x0600`
    // 0x7C00: 49          DEC CX
    // 0x7C01: 75 FD       JNZ -3 (-> 0x7C00)
    // 0x7C03: E9 FA 89    JMP rel16 (0x0600 - 0x7C06 = 0x89FA)
    // Loader at 0000:0600: `INT 13h; JMP 0x7C00`
    let mut bus = MbrBus {
        ram: vec![0u8; 0x20000],
        vbr_loaded: false,
    };
    bus.ram[0x7C00..0x7C06].copy_from_slice(&[0x49, 0x75, 0xFD, 0xE9, 0xFA, 0x89]);
    // 0x0600: CD 13 (INT 13h); E9 FB 75 (JMP 0x7C00: 0x7C00 - 0x0605 = 0x75FB)
    bus.ram[0x0600..0x0605].copy_from_slice(&[0xCD, 0x13, 0xE9, 0xFB, 0x75]);

    let init = |s: &mut wasmulator_cpu_x86::X86State| {
        for seg_i in 0..6 {
            s.segs[seg_i] = SegmentReg::new_real(0);
        }
        s.segs[seg::CS] = SegmentReg::new_real_code(0);
        s.eip = 0x7C00;
        s.set_reg16(reg::CX, 16);
        s.set_reg16(reg::SP, 0x7000);
    };

    let mut interp = X86InterpreterCpu::new(CpuModel::I80386);
    let mut stage1 = X86Cpu::new(CpuModel::I80386);
    let mut stage2a = CpuX86 {
        state: wasmulator_cpu_x86::X86State::new(CpuModel::I80386),
        executor: WasmJitExecutor::with_hot_threshold(2),
    };
    init(&mut interp.state);
    init(&mut stage1.state);
    init(&mut stage2a.state);

    let mut b0 = bus.clone();
    let mut b1 = bus.clone();
    let mut b2 = bus;

    let c0 = interp.step_block(&mut b0, 2000);
    let c1 = stage1.step_block(&mut b1, 2000);
    let c2 = stage2a.step_block(&mut b2, 2000);

    assert_eq!(c0, c1);
    assert_eq!(c0, c2);
    assert!(interp.state.halted && stage1.state.halted && stage2a.state.halted);
    assert_eq!(interp.state.reg16(reg::AX), 0xBEEF);
    assert_eq!(stage1.state.reg16(reg::AX), 0xBEEF);
    assert_eq!(stage2a.state.reg16(reg::AX), 0xBEEF);

    // Also test pre-slice external DMA write + mark_smc_page before step_block!
    b1.ram[0x7C00..0x7C04].copy_from_slice(&[0xB8, 0x34, 0x12, 0xF4]); // MOV AX, 0x1234; HLT
    b2.ram[0x7C00..0x7C04].copy_from_slice(&[0xB8, 0x34, 0x12, 0xF4]);
    stage1.state.halted = false;
    stage1.state.eip = 0x7C00;
    stage1.state.mark_smc_page(0x7C00);
    stage2a.state.halted = false;
    stage2a.state.eip = 0x7C00;
    stage2a.state.mark_smc_page(0x7C00);
    stage1.step_block(&mut b1, 200);
    stage2a.step_block(&mut b2, 200);
    assert_eq!(stage1.state.reg16(reg::AX), 0x1234);
    assert_eq!(stage2a.state.reg16(reg::AX), 0x1234);

    // Also test HLE trap (`0xC4 0xC4`) with `mark_smc_page`!
    b1.ram[0x0700..0x0705].copy_from_slice(&[0xC4, 0xC4, 0xE9, 0xFB, 0x74]); // trap; JMP 0x7C00
    b2.ram[0x0700..0x0705].copy_from_slice(&[0xC4, 0xC4, 0xE9, 0xFB, 0x74]);
    stage1.state.halted = false;
    stage1.state.eip = 0x0700;
    stage2a.state.halted = false;
    stage2a.state.eip = 0x0700;
    stage1.step_block(&mut b1, 200);
    stage2a.step_block(&mut b2, 200);
    assert_eq!(stage1.state.reg16(reg::AX), 0xCAFE);
    assert_eq!(stage2a.state.reg16(reg::AX), 0xCAFE);
}
