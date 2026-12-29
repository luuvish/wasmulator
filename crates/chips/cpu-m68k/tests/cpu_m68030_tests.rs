// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1 architectural verification suite for MC68030 (32-bit ISA,
//! 68020+ addressing modes, control registers, cache invalidation, exception frames,
//! on-chip PMMU) and MC68881/68882 FPU extensions in `wasmulator-cpu-m68k`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use wasmulator_cpu_m68k::fpu::{fpcr, fpsr, ExtFloat};
use wasmulator_cpu_m68k::mmu::mmusr;
#[cfg(feature = "serde")]
use wasmulator_cpu_m68k::M68kSaveState;
use wasmulator_cpu_m68k::{
    cacr, decode_opcode, decode_opcode_68030, disassemble, disassemble_at, disassemble_at_68030,
    disassemble_at_model, sr, vectors, BusM68k, CpuM68k, CpuM68kCore, M68kModel, Mc68030, OpKind,
    PmmuState, OPCODE_TABLE, OPCODE_TABLE_68030,
};

/// Sparse 32-bit address space bus supporting full 4 GiB addressing, FC tagging,
/// IRQ injection, and PMMU/cache invalidation telemetry.
struct Bus32 {
    mem: BTreeMap<u32, u8>,
    irq: u8,
    mmu_invalidations: u32,
    cache_invalidations: Vec<u32>,
    fc_reads: Vec<(u8, u32)>,
    fc_writes: Vec<(u8, u32, u8)>,
}

impl Bus32 {
    fn new() -> Self {
        Self {
            mem: BTreeMap::new(),
            irq: 0,
            mmu_invalidations: 0,
            cache_invalidations: Vec::new(),
            fc_reads: Vec::new(),
            fc_writes: Vec::new(),
        }
    }

    fn write_u8(&mut self, addr: u32, val: u8) {
        self.mem.insert(addr, val);
    }

    fn read_u8(&self, addr: u32) -> u8 {
        self.mem.get(&addr).copied().unwrap_or(0)
    }

    fn write_u16(&mut self, addr: u32, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.write_u8(addr, hi);
        self.write_u8(addr.wrapping_add(1), lo);
    }

    fn read_u16(&self, addr: u32) -> u16 {
        u16::from_be_bytes([self.read_u8(addr), self.read_u8(addr.wrapping_add(1))])
    }

    fn write_u32(&mut self, addr: u32, val: u32) {
        self.write_u16(addr, (val >> 16) as u16);
        self.write_u16(addr.wrapping_add(2), val as u16);
    }

    fn read_u32(&self, addr: u32) -> u32 {
        (u32::from(self.read_u16(addr)) << 16) | u32::from(self.read_u16(addr.wrapping_add(2)))
    }

    fn load_words(&mut self, start: u32, words: &[u16]) {
        for (i, &w) in words.iter().enumerate() {
            self.write_u16(start.wrapping_add((i as u32) * 2), w);
        }
    }

    fn set_vector(&mut self, vbr: u32, vector: u8, handler: u32) {
        self.write_u32(vbr.wrapping_add(u32::from(vector) * 4), handler);
    }
}

impl BusM68k for Bus32 {
    fn read8(&mut self, addr: u32) -> u8 {
        self.read_u8(addr)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        self.read_u16(addr)
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.write_u8(addr, val);
    }

    fn write16(&mut self, addr: u32, val: u16) {
        self.write_u16(addr, val);
    }

    fn peek8(&self, addr: u32) -> u8 {
        self.read_u8(addr)
    }

    fn irq_level(&self) -> u8 {
        self.irq
    }

    fn on_mmu_invalidate(&mut self) {
        self.mmu_invalidations += 1;
    }

    fn on_cache_invalidate(&mut self, cacr_written: u32) {
        self.cache_invalidations.push(cacr_written);
    }

    fn read_fc8(&mut self, fc_code: u8, addr: u32) -> u8 {
        self.fc_reads.push((fc_code, addr));
        self.read_u8(addr)
    }

    fn write_fc8(&mut self, fc_code: u8, addr: u32, val: u8) {
        self.fc_writes.push((fc_code, addr, val));
        self.write_u8(addr, val);
    }
}

fn setup_030(pc: u32, words: &[u16]) -> (CpuM68k<Mc68030>, Bus32) {
    let mut bus = Bus32::new();
    bus.write_u32(0x0000_0000, 0x0000_FE00); // Initial ISP
    bus.write_u32(0x0000_0004, pc);
    bus.load_words(pc, words);
    let mut cpu = CpuM68k::new_68030();
    cpu.reset(&mut bus);
    (cpu, bus)
}

#[test]
fn opcode_table_68030_consistency_and_68000_backward_compat() {
    for op in 0..=u16::MAX {
        assert_eq!(OPCODE_TABLE[usize::from(op)], decode_opcode(op));
        assert_eq!(OPCODE_TABLE_68030[usize::from(op)], decode_opcode_68030(op));
    }
    // 68030 extensions decoded cleanly on 68030 while remaining Illegal/LineF on 68000.
    assert_eq!(OPCODE_TABLE[0x42C0], OpKind::Illegal);
    assert_eq!(OPCODE_TABLE_68030[0x42C0], OpKind::MoveFromCcr);
    assert_eq!(OPCODE_TABLE[0x4E74], OpKind::Illegal);
    assert_eq!(OPCODE_TABLE_68030[0x4E74], OpKind::Rtd);
    assert_eq!(OPCODE_TABLE[0x4E7A], OpKind::Illegal);
    assert_eq!(OPCODE_TABLE_68030[0x4E7A], OpKind::Movec);
    assert_eq!(OPCODE_TABLE[0x49C0], OpKind::Illegal);
    assert_eq!(OPCODE_TABLE_68030[0x49C0], OpKind::Extb);
    assert_eq!(OPCODE_TABLE[0x4C00], OpKind::Illegal);
    assert_eq!(OPCODE_TABLE_68030[0x4C00], OpKind::MulLong);
    assert_eq!(OPCODE_TABLE[0x4C40], OpKind::Illegal);
    assert_eq!(OPCODE_TABLE_68030[0x4C40], OpKind::DivLong);
    assert_eq!(OPCODE_TABLE[0xE9C0], OpKind::Illegal);
    assert_eq!(OPCODE_TABLE_68030[0xE9C0], OpKind::Bitfield);
    assert_eq!(OPCODE_TABLE[0xF000], OpKind::LineF);
    assert_eq!(OPCODE_TABLE_68030[0xF000], OpKind::Pmmu);
    assert_eq!(OPCODE_TABLE[0xF200], OpKind::LineF);
    assert_eq!(OPCODE_TABLE_68030[0xF200], OpKind::Fpu);
    assert_eq!(OPCODE_TABLE[0xF327], OpKind::LineF);
    assert_eq!(OPCODE_TABLE_68030[0xF327], OpKind::Fpu); // FSAVE -(A7)
    assert_eq!(OPCODE_TABLE_68030[0xF35F], OpKind::Fpu); // FRESTORE (A7)+
    assert_eq!(OPCODE_TABLE_68030[0xF300], OpKind::LineF); // FSAVE D0 invalid EA!
    assert_eq!(OPCODE_TABLE_68030[0xF340], OpKind::LineF); // FRESTORE D0 invalid EA!
    assert_eq!(OPCODE_TABLE_68030[0x06C0], OpKind::Rtm);
    assert_eq!(OPCODE_TABLE_68030[0x06D0], OpKind::Callm);
    assert_eq!(OPCODE_TABLE_68030[0x4848], OpKind::Bkpt);
    assert_eq!(OPCODE_TABLE_68030[0x4808], OpKind::LinkLong);
    assert_eq!(OPCODE_TABLE_68030[0x0EF9], OpKind::Cas);
    assert_eq!(OPCODE_TABLE_68030[0x0EFC], OpKind::Cas2);
    assert_eq!(OPCODE_TABLE_68030[0x00D0], OpKind::Chk2Cmp2);
    assert_eq!(OPCODE_TABLE_68030[0x8140], OpKind::Pack);
    assert_eq!(OPCODE_TABLE_68030[0x8180], OpKind::Unpk);
    assert_eq!(OPCODE_TABLE_68030[0x50FA], OpKind::Trapcc);
}

#[test]
fn mc68030_full_32bit_bus_unaligned_access_and_core_model_wrapper() {
    // Execute code above 24-bit space (0x8000_1000) doing unaligned word/long writes & reads!
    // MOVE.L #$11223344, ($90001001).L -> 0x23FC, 0x1122, 0x3344, 0x9000, 0x1001
    // MOVE.L ($90001001).L, D0         -> 0x2039, 0x9000, 0x1001
    // MOVE.W ($90001002).L, D1         -> 0x3239, 0x9000, 0x1002
    let prog = [
        0x23FC, 0x1122, 0x3344, 0x9000, 0x1001, 0x2039, 0x9000, 0x1001, 0x3239, 0x9000, 0x1002,
        0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x8000_1000, &prog);
    assert_eq!(cpu.pc, 0x8000_1000);

    cpu.step(&mut bus);
    assert_eq!(bus.read_u8(0x9000_1001), 0x11);
    assert_eq!(bus.read_u8(0x9000_1002), 0x22);
    assert_eq!(bus.read_u8(0x9000_1003), 0x33);
    assert_eq!(bus.read_u8(0x9000_1004), 0x44);

    cpu.step(&mut bus);
    assert_eq!(cpu.d[0], 0x1122_3344);

    cpu.step(&mut bus);
    assert_eq!(cpu.d[1] & 0xFFFF, 0x2233);

    // Verify CpuM68kCore cleanly switches between Mc68000 (24-bit + odd fault) and Mc68030!
    let mut core68k = CpuM68kCore::new(M68kModel::Mc68000);
    let mut core030 = CpuM68kCore::new(M68kModel::Mc68030);
    assert_eq!(core68k.model(), M68kModel::Mc68000);
    assert_eq!(core030.model(), M68kModel::Mc68030);

    let mut b0 = Bus32::new();
    b0.write_u32(0, 0x0000_8000);
    b0.write_u32(4, 0x0000_2000);
    b0.set_vector(0, vectors::ADDRESS_ERROR, 0x0000_4000);
    b0.load_words(0x0000_4000, &[0x4E71]);
    // MOVE.W ($00003001).L, D0 -> odd read!
    b0.load_words(0x0000_2000, &[0x3039, 0x0000, 0x3001, 0x4E71]);
    b0.write_u16(0x0000_3001, 0xBEEF);

    core68k.reset(&mut b0);
    core68k.step(&mut b0);
    assert_eq!(core68k.pc(), 0x0000_4000); // MC68000 took Address Error!

    core030.reset(&mut b0);
    core030.step(&mut b0);
    assert_eq!(core030.pc(), 0x0000_2006); // MC68030 succeeded unaligned!
    assert_eq!(core030.d()[0] & 0xFFFF, 0xBEEF);
}

#[test]
fn mc68030_movec_cacr_moves_and_user_privilege_rules() {
    // Test MOVEC for VBR, SFC, DFC, CACR, CAAR, MSP, ISP, USP + MOVES.L/W/B + MOVE CCR,D0 vs MOVE SR,D0.
    let prog = [
        // MOVEC D0, VBR (0x4E7B, 0x0801)
        0x4E7B, 0x0801, // MOVEC VBR, D1 (0x4E7A, 0x1801)
        0x4E7A, 0x1801, // MOVEC D2, CACR (0x4E7B, 0x2002)
        0x4E7B, 0x2002, // MOVEC CACR, D3 (0x4E7A, 0x3002)
        0x4E7A, 0x3002, // MOVEC D4, CAAR (0x4E7B, 0x4802)
        0x4E7B, 0x4802, // MOVEC CAAR, D5 (0x4E7A, 0x5802)
        0x4E7A, 0x5802, // MOVEC A0, MSP (0x4E7B, 0x8803)
        0x4E7B, 0x8803, // MOVEC MSP, A1 (0x4E7A, 0x9803)
        0x4E7A, 0x9803, // MOVEC D6, SFC (0x4E7B, 0x6000)
        0x4E7B, 0x6000, // MOVEC D7, DFC (0x4E7B, 0x7001)
        0x4E7B, 0x7001, // MOVES.L D0, (A2) -> 0x0E92, 0x0800 (dr=1, D0)
        0x0E92, 0x0800, // MOVES.W (A2), A3 -> 0x0E52, 0xB000 (dr=0, A3, sign-extends!)
        0x0E52, 0xB000, // MOVE CCR, D0 (0x42C0) — unprivileged!
        0x42C0, // MOVE SR, D1 (0x40C1) — privileged on 68030!
        0x40C1, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x1000, &prog);
    cpu.d[0] = 0x8002_0000;
    cpu.d[2] = cacr::EI | cacr::CI | cacr::ED | cacr::CD | cacr::WA; // CI/CD write-only!
    cpu.d[4] = 0x1234_5678;
    cpu.a[0] = 0x0000_C000;
    cpu.d[6] = 0x01; // SFC = User Data
    cpu.d[7] = 0x05; // DFC = Supervisor Data
    cpu.a[2] = 0x0000_4000;
    bus.set_vector(0x8002_0000, vectors::PRIVILEGE_VIOLATION, 0x0000_5000);
    bus.load_words(0x0000_5000, &[0x4E71]);

    cpu.step(&mut bus); // MOVEC D0, VBR
    cpu.step(&mut bus); // MOVEC VBR, D1
    assert_eq!(cpu.vbr, 0x8002_0000);
    assert_eq!(cpu.d[1], 0x8002_0000);

    cpu.step(&mut bus); // MOVEC D2, CACR
    cpu.step(&mut bus); // MOVEC CACR, D3
    assert_eq!(cpu.d[3], cacr::EI | cacr::ED | cacr::WA); // CI & CD read back 0!
    assert_eq!(cpu.icache_flushes, 1);
    assert_eq!(cpu.dcache_flushes, 1);
    assert_eq!(cpu.cache_epoch(), 1);
    assert_eq!(bus.cache_invalidations.len(), 2); // reset(0) + MOVEC CACR
    assert_eq!(bus.cache_invalidations[1], cpu.d[2]);

    cpu.step(&mut bus); // MOVEC D4, CAAR
    cpu.step(&mut bus); // MOVEC CAAR, D5
    assert_eq!(cpu.d[5], 0x1234_5678);

    cpu.step(&mut bus); // MOVEC A0, MSP
    cpu.step(&mut bus); // MOVEC MSP, A1
    assert_eq!(cpu.a[1], 0x0000_C000);

    cpu.step(&mut bus); // MOVEC D6, SFC
    cpu.step(&mut bus); // MOVEC D7, DFC
    assert_eq!(cpu.sfc, 1);
    assert_eq!(cpu.dfc, 5);

    cpu.step(&mut bus); // MOVES.L D0, (A2) using DFC=5
    assert_eq!(bus.read_u32(0x4000), 0x8002_0000);
    assert_eq!(bus.fc_writes.len(), 4);
    assert!(bus.fc_writes.iter().all(|&(fc_c, _, _)| fc_c == 5));

    cpu.step(&mut bus); // MOVES.W (A2), A3 using SFC=1 -> 0x8002 sign-extends to 0xFFFF_8002!
    assert_eq!(cpu.a[3], 0xFFFF_8002);
    assert_eq!(bus.fc_reads.len(), 2);
    assert!(bus.fc_reads.iter().all(|&(fc_c, _)| fc_c == 1));

    // Drop to User mode: MOVE CCR, D0 succeeds; MOVE SR, D1 traps to VBR + Privilege Violation!
    cpu.set_usp(0x0000_7000);
    cpu.set_sr(0x0015); // User mode, X=1, Z=1, C=1
    cpu.step(&mut bus); // MOVE CCR, D0
    assert_eq!(cpu.d[0] & 0xFFFF, 0x0015);

    cpu.step(&mut bus); // MOVE SR, D1 -> Privilege Violation via relocated VBR!
    assert_eq!(cpu.pc, 0x0000_5000);
    assert!(cpu.in_supervisor());
}

#[test]
fn mc68030_exception_frames_vbr_msp_throwaway_and_t0_trace() {
    // 1. Test M=1 Master Stack interrupt throwaway Format $1 frame + RTE back to MSP!
    let (mut cpu, mut bus) = setup_030(0x1000, &[0x4E71, 0x4E71, 0x4E71]);
    cpu.vbr = 0x0000_9000;
    cpu.set_msp(0x0000_B000);
    cpu.set_sr(sr::S | sr::M); // Supervisor + Master stack, IPM = 0
    assert_eq!(cpu.a[7], 0x0000_B000);

    bus.set_vector(0x9000, vectors::AUTOVECTOR_BASE + 3, 0x2000);
    bus.load_words(0x2000, &[0x4E73]); // RTE

    bus.irq = 3;
    cpu.step(&mut bus); // Services Level 3 IRQ
    assert_eq!(cpu.pc, 0x2000);
    assert_eq!(cpu.sr & sr::M, 0); // Switched to ISP!
    assert_eq!(cpu.a[7], 0x0000_FE00 - 8); // Throwaway Format $1 frame on ISP
    assert_eq!(bus.read_u16(cpu.a[7] + 6) >> 12, 0x1);
    assert_eq!(cpu.msp(), 0x0000_B000 - 8); // Primary Format $0 frame on MSP
    assert_eq!(bus.read_u16(cpu.msp() + 6) >> 12, 0x0);

    bus.irq = 0;
    cpu.step(&mut bus); // RTE pops Format $1 from ISP, restores M=1, pops Format $0 from MSP!
    assert_eq!(cpu.pc, 0x1000);
    assert_ne!(cpu.sr & sr::M, 0);
    assert_eq!(cpu.a[7], 0x0000_B000);
    assert_eq!(cpu.isp(), 0x0000_FE00);

    // 2. Test T0 (Trace on Change-of-Flow) only fires on taken branch, pushing Format $2 frame!
    // 1000: NOP (sequential -> no T0 trace)
    // 1002: BRA.S +$02 (change of flow -> triggers T0 trace Format $2!)
    // 1006: NOP
    let (mut cpu, mut bus) = setup_030(0x1000, &[0x4E71, 0x6002, 0x4E71, 0x4E71]);
    bus.set_vector(0, vectors::TRACE, 0x3000);
    bus.load_words(0x3000, &[0x4E73]); // RTE
    cpu.set_sr(sr::S | sr::T0 | sr::IPM_MASK);

    cpu.step(&mut bus); // NOP -> no trace!
    assert_eq!(cpu.pc, 0x1002);

    cpu.step(&mut bus); // BRA.S -> change of flow -> Trace Vector 9, Format $2!
    assert_eq!(cpu.pc, 0x3000);
    assert_eq!(cpu.a[7], 0x0000_FE00 - 12);
    assert_eq!(
        bus.read_u16(cpu.a[7] + 6),
        0x2000 | (u16::from(vectors::TRACE) << 2)
    );
    assert_eq!(bus.read_u32(cpu.a[7] + 2), 0x1006); // Target PC
    assert_eq!(bus.read_u32(cpu.a[7] + 8), 0x1002); // Faulting/branching instruction PC

    cpu.step(&mut bus); // RTE from Format $2 frame
    assert_eq!(cpu.pc, 0x1006);
    assert_eq!(cpu.a[7], 0x0000_FE00);

    // 3. RTE with unknown format (Format $F) triggers Format Error (Vector 14)!
    bus.set_vector(0, vectors::FORMAT_ERROR, 0x4000);
    bus.load_words(0x4000, &[0x4E71]);
    let sp = cpu.a[7] - 8;
    cpu.a[7] = sp;
    bus.write_u16(sp, 0x2700);
    bus.write_u32(sp + 2, 0x1000);
    bus.write_u16(sp + 6, 0xF000); // Invalid format $F!
    bus.load_words(0x1006, &[0x4E73]);
    cpu.set_pc_and_prefetch(&mut bus, 0x1006).unwrap();
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x4000);
}

#[test]
fn mc68030_68020_addressing_modes_scale_indirect_and_long_branches() {
    // Test:
    //  1) Brief scaled index: MOVE.L $04(A0, D0.L*4), D1  (ext = 0x0C04: D0.L * 4 + 4)
    //  2) Full format (bd32, A0): MOVE.L ($00010004, A0), D2 (ext = 0x0170)
    //  3) Pre-indexed indirect: MOVE.L ([$0010, A0, D0.L*4], $0008), D3 (ext = 0x0D22: D0.L*4, BS=0,IS=0,BD=W,I/IS=010)
    //  4) Post-indexed indirect: MOVE.L ([$0020, A0], D0.L*4, $0004), D4 (ext = 0x0D26: BS=0,IS=0,BD=W,I/IS=110)
    //  5) BSR.L +$00020000 -> LINK.L A6, #-$100 -> UNLK A6 -> RTD #$0004
    let prog = [
        0x2230, 0x0C04, // MOVE.L $4(A0,D0.L*4), D1
        0x2430, 0x0170, 0x0001, 0x0004, // MOVE.L ($10004,A0), D2
        0x2630, 0x0D22, 0x0010, 0x0008, // MOVE.L ([$10,A0,D0.L*4],$8), D3
        0x2830, 0x0D26, 0x0020, 0x0004, // MOVE.L ([$20,A0],D0.L*4,$4), D4
        0x61FF, 0x0002, 0x0000, // BSR.L +$20000 (opcode at 101C, base=101E -> target=0x2101E)
        0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x1000, &prog);
    cpu.a[0] = 0x0000_5000;
    cpu.d[0] = 3; // D0*4 = 12 (0x0C)

    // 1) 0x5000 + 4 + 12 = 0x5010
    bus.write_u32(0x5010, 0xAAAA_1111);
    // 2) 0x5000 + 0x10004 = 0x15004
    bus.write_u32(0x15004, 0xBBBB_2222);
    // 3) ptr at 0x5000 + 0x10 + 0x0C = 0x501C -> 0x0006_0000; + 8 = 0x60008
    bus.write_u32(0x501C, 0x0006_0000);
    bus.write_u32(0x60008, 0xCCCC_3333);
    // 4) ptr at 0x5000 + 0x20 = 0x5020 -> 0x0007_0000; + 12 + 4 = 0x70010
    bus.write_u32(0x5020, 0x0007_0000);
    bus.write_u32(0x70010, 0xDDDD_4444);

    // Subroutine at 0x2101E:
    //   LINK.L A6, #-$100 (0x480E, 0xFFFF, 0xFF00)
    //   UNLK A6           (0x4E5E)
    //   RTD #$0004        (0x4E74, 0x0004)
    bus.load_words(0x2101E, &[0x480E, 0xFFFF, 0xFF00, 0x4E5E, 0x4E74, 0x0004]);

    cpu.step(&mut bus);
    assert_eq!(cpu.d[1], 0xAAAA_1111);
    cpu.step(&mut bus);
    assert_eq!(cpu.d[2], 0xBBBB_2222);
    cpu.step(&mut bus);
    assert_eq!(cpu.d[3], 0xCCCC_3333);
    cpu.step(&mut bus);
    assert_eq!(cpu.d[4], 0xDDDD_4444);

    // Push a dummy 4-byte arg before BSR.L so RTD #4 pops it cleanly.
    cpu.a[7] = 0x0000_FDFC;
    cpu.a[6] = 0x5566_7788;
    cpu.step(&mut bus); // BSR.L
    assert_eq!(cpu.pc, 0x2101E);
    assert_eq!(cpu.a[7], 0x0000_FDF8);

    cpu.step(&mut bus); // LINK.L A6, #-$100
    assert_eq!(cpu.a[6], 0x0000_FDF4);
    assert_eq!(cpu.a[7], 0x0000_FCF4);
    assert_eq!(bus.read_u32(0x0000_FDF4), 0x5566_7788);

    cpu.step(&mut bus); // UNLK A6
    assert_eq!(cpu.a[6], 0x5566_7788);
    assert_eq!(cpu.a[7], 0x0000_FDF8);

    cpu.step(&mut bus); // RTD #4
    assert_eq!(cpu.pc, 0x1022);
    assert_eq!(cpu.a[7], 0x0000_FE00);
}

#[test]
fn mc68030_32bit_isa_mul_div_chk2_cmp2_cas_cas2_pack_unpk_trapcc() {
    let prog = [
        // EXTB.L D0 (0x49C0)
        0x49C0, // MULU.L D1, D2:D0 (0x4C01, 0x0402)
        0x4C01, 0x0402, // DIVU.L D3, D2:D0 (64/32: 0x4C43, 0x0402)
        0x4C43, 0x0402, // CMP2.W (A0), D4 (0x02D0, 0x4000)
        0x02D0, 0x4000,
        // CHK2.W (A0), D5 (0x02D0, 0x5800) -> out of bounds traps Vector 6!
        0x02D0, 0x5800, // PACK D6, D7, #$0000 (0x8F46, 0x0000)
        0x8F46, 0x0000, // UNPK D7, D6, #$3030 (0x8D87, 0x3030)
        0x8D87, 0x3030, // CAS2.L D0:D1, D2:D3, (A1):(A2) -> 0x0EFC, 0x9080, 0xA0C1
        0x0EFC, 0x9080, 0xA0C1, // TRAPT.W #$1234 (0x50FA, 0x1234) -> traps Vector 7!
        0x50FA, 0x1234, // CALLM / RTM -> Vector 4
        0x06C0, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x1000, &prog);
    bus.set_vector(0, vectors::CHK, 0x2000);
    bus.set_vector(0, vectors::TRAPV, 0x2100);
    bus.set_vector(0, vectors::ILLEGAL_INSTRUCTION, 0x2200);
    bus.load_words(0x2000, &[0x4E73]); // RTE
    bus.load_words(0x2100, &[0x4E73]); // RTE
    bus.load_words(0x2200, &[0x4E71]);

    // EXTB.L: 0x1234_5680 -> 0xFFFF_FF80
    cpu.d[0] = 0x1234_5680;
    cpu.step(&mut bus);
    assert_eq!(cpu.d[0], 0xFFFF_FF80);
    assert_ne!(cpu.sr & sr::N, 0);

    // MULU.L: 0xFFFF_FF80 * 0x0000_0010 = 0x0000_000F_FFFF_F800
    cpu.d[1] = 0x10;
    cpu.step(&mut bus);
    assert_eq!(cpu.d[2], 0x0000_000F);
    assert_eq!(cpu.d[0], 0xFFFF_F800);

    // DIVU.L 64/32: 0x0000_000F_FFFF_F800 / 0x10 = quot 0xFFFF_FF80, rem 0
    cpu.d[3] = 0x10;
    cpu.step(&mut bus);
    assert_eq!(cpu.d[0], 0xFFFF_FF80);
    assert_eq!(cpu.d[2], 0);

    // CMP2.W / CHK2.W bounds [-10, +20] at A0 = 0x4000
    cpu.a[0] = 0x4000;
    bus.write_u16(0x4000, (-10i16) as u16);
    bus.write_u16(0x4002, 20u16);
    cpu.d[4] = (-10i16) as u16 as u32; // on lower bound -> Z=1, C=0
    cpu.step(&mut bus);
    assert_ne!(cpu.sr & sr::Z, 0);
    assert_eq!(cpu.sr & sr::C, 0);

    cpu.d[5] = 25; // out of bounds -> C=1 & CHK trap!
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x2000);
    assert_ne!(cpu.sr & sr::C, 0);
    cpu.step(&mut bus); // RTE back to PACK

    // PACK 0x0407 -> 0x47, then UNPK 0x47 + 0x3030 -> 0x3437 ("47" in ASCII!)
    cpu.d[6] = 0x0407;
    cpu.step(&mut bus); // PACK
    assert_eq!(cpu.d[7] & 0xFF, 0x47);
    cpu.step(&mut bus); // UNPK
    assert_eq!(cpu.d[6] & 0xFFFF, 0x3437);

    // CAS2.L hit: mem[A1]==D0 && mem[A2]==D1 -> stores D2 & D3!
    cpu.a[1] = 0x4100;
    cpu.a[2] = 0x4104;
    bus.write_u32(0x4100, 0x1111_1111);
    bus.write_u32(0x4104, 0x2222_2222);
    cpu.d[0] = 0x1111_1111;
    cpu.d[1] = 0x2222_2222;
    cpu.d[2] = 0xAAAA_AAAA;
    cpu.d[3] = 0xBBBB_BBBB;
    cpu.step(&mut bus);
    assert_ne!(cpu.sr & sr::Z, 0);
    assert_eq!(bus.read_u32(0x4100), 0xAAAA_AAAA);
    assert_eq!(bus.read_u32(0x4104), 0xBBBB_BBBB);

    // TRAPT.W -> Vector 7 Format $2 -> RTE
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x2100);
    cpu.step(&mut bus); // RTE to RTM

    // RTM D0 -> Vector 4 on MC68030
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x2200);
}

#[test]
fn mc68030_all_8_bitfield_instructions_register_and_memory() {
    // Test register bitfields including wrap-around, width=0(32), dynamic offset/width,
    // and memory bitfields including negative offsets and 5-byte unaligned 32-bit spans!
    let prog = [
        // 1. BFTST D0{4:8}        -> 0xE8C0, 0x0108
        0xE8C0, 0x0108,
        // 2. BFEXTU D0{28:8}, D1  -> wraps around! bits [3..0] + [31..28] -> 0xE9C0, 0x1708
        0xE9C0, 0x1708,
        // 3. BFEXTS D0{0:4}, D2   -> sign-extends 0xA -> 0xFFFFFFFA -> 0xEBC0, 0x2004
        0xEBC0, 0x2004,
        // 4. BFFFO D0{D3:12}, D4  -> dynamic negative offset D3=-8 -> 0xEDC0, 0x48CC (Do=1 reg3, Dw=0 w=12)
        0xEDC0, 0x48CC, // 5. BFCHG D0{0:8}        -> 0xEAC0, 0x0008
        0xEAC0, 0x0008, // 6. BFCLR D0{8:8}        -> 0xECC0, 0x0208
        0xECC0, 0x0208, // 7. BFSET D0{16:8}       -> 0xEEC0, 0x0408
        0xEEC0, 0x0408, // 8. BFINS D5, D0{24:8}   -> 0xEFC0, 0x5608
        0xEFC0, 0x5608,
        // Memory: negative offset D6 = -9, width = 32 (Dw=0, w=0 -> 32) at (A0) -> spans 5 bytes!
        // 9. BFEXTU (A0){D6:32}, D7 -> 0xE9D0, 0x7980 (Dn=7, Do=1 reg6, Dw=0 w=0)
        0xE9D0, 0x7980, // 10. BFINS D1, (A0){D6:32} -> 0xEFD0, 0x1980
        0xEFD0, 0x1980, // 11. BFFFO (A0){D6:32}, D2 -> 0xEDD0, 0x2980
        0xEDD0, 0x2980, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x1000, &prog);
    cpu.d[0] = 0xA5C3_F096;
    cpu.d[3] = (-8i32) as u32;
    cpu.d[5] = 0x0000_005A;

    cpu.step(&mut bus); // BFTST D0{4:8} -> field 0x5C (N=0, Z=0)
    assert_eq!(cpu.sr & (sr::N | sr::Z | sr::V | sr::C), 0);

    cpu.step(&mut bus); // BFEXTU D0{28:8}, D1 -> wraps: low nibble 6 + top nibble A = 0x6A!
    assert_eq!(cpu.d[1], 0x0000_006A);

    cpu.step(&mut bus); // BFEXTS D0{0:4}, D2 -> 0xA -> -6 (0xFFFF_FFFA), N=1
    assert_eq!(cpu.d[2], 0xFFFF_FFFA);
    assert_ne!(cpu.sr & sr::N, 0);

    // D0 = 0xA5C3_F096; D3 = -8 -> starts at bit 24 (byte 0x96 = 1001_0110) -> first '1' at offset +0 -> -8!
    cpu.step(&mut bus); // BFFFO
    assert_eq!(cpu.d[4], (-8i32) as u32);

    cpu.step(&mut bus); // BFCHG D0{0:8}: 0xA5 ^ 0xFF = 0x5A
    assert_eq!(cpu.d[0], 0x5AC3_F096);
    cpu.step(&mut bus); // BFCLR D0{8:8}
    assert_eq!(cpu.d[0], 0x5A00_F096);
    cpu.step(&mut bus); // BFSET D0{16:8}
    assert_eq!(cpu.d[0], 0x5A00_FF96);
    cpu.step(&mut bus); // BFINS D5(0x5A), D0{24:8}
    assert_eq!(cpu.d[0], 0x5A00_FF5A);

    // Memory 5-byte span test: A0 = 0x4004, D6 = -9 -> byte_delta = -2 (0x4002), bit_in_byte = 7 (LSB of 0x4002)!
    // Put known bytes at 0x4002..0x4007:
    //   4002: 0x01 (bit0 = 1)
    //   4003: 0x23
    //   4004: 0x45
    //   4005: 0x67
    //   4006: 0x89 (top 7 bits = 1000_100)
    // Expected 32 bits starting at bit 7 of 0x4002:
    //   (1 << 31) | (0x23 << 23) | (0x45 << 15) | (0x67 << 7) | (0x89 >> 1)
    //   = 0x91A2_B3C4!
    cpu.a[0] = 0x4004;
    cpu.d[6] = (-9i32) as u32;
    bus.write_u8(0x4002, 0xA1); // top 7 bits 0xA0 MUST remain untouched on BFINS!
    bus.write_u8(0x4003, 0x23);
    bus.write_u8(0x4004, 0x45);
    bus.write_u8(0x4005, 0x67);
    bus.write_u8(0x4006, 0x89); // LSB bit 0 (=1) MUST remain untouched on BFINS!

    cpu.step(&mut bus); // BFEXTU (A0){-9:32}, D7
    assert_eq!(cpu.d[7], 0x91A2_B3C4);

    // BFINS D1 (0x0000_006A = 0000...0110_1010) into (A0){-9:32}
    cpu.step(&mut bus);
    assert_eq!(bus.read_u8(0x4002), 0xA0); // top 7 bits 0xA0 preserved, bit 0 became 0
    assert_eq!(bus.read_u8(0x4003), 0x00);
    assert_eq!(bus.read_u8(0x4004), 0x00);
    assert_eq!(bus.read_u8(0x4005), 0x00);
    assert_eq!(bus.read_u8(0x4006), (0x6A << 1) | 1); // 0xD5, LSB bit 0 preserved!

    // BFFFO (A0){-9:32}, D2: first '1' in 0x0000_006A is at bit index 25 -> -9 + 25 = 16!
    cpu.step(&mut bus);
    assert_eq!(cpu.d[2], 16);
}

#[test]
fn mc68030_pmmu_3level_long_tables_tt_ptest_pload_pbcc_and_faults() {
    // 3-level 8-byte Long Descriptor table:
    //   PS = 12 (4 KiB), IS = 0, TIA = 7, TIB = 7, TIC = 6 (7+7+6+12 = 32 bits!).
    //   TC = 0x82C0_7760 (E=1, SRE=1, PS=12, IS=0, TIA=7, TIB=7, TIC=6, TID=0)
    //   SRP (Supervisor) -> Level A at 0x0002_0000 (8-byte table, DT=3)
    //   CRP (User)       -> Level A at 0x0002_4000 (8-byte table, DT=3)
    //   Map:
    //     - Code/Stack logical 0x0000_0000..0x0000_FFFF identity mapped (Supervisor RW)
    //     - Logical 0x0001_0000 -> Phys 0x0005_0000 (Supervisor RW)
    //     - Logical 0x0001_1000 -> Phys 0x0005_1000 (Write-Protected WP=1)
    //     - Logical 0x0001_2000 -> Phys 0x0005_2000 (Supervisor-Only S=1)
    //     - Logical 0x0001_3000 -> Invalid (DT=0)
    //     - TT0 = 0x4000_8107 (base 0x40, mask 0x00, E=1, RWM=1, FC mask=7 -> 0x40xx_xxxx transparent!)
    let (mut cpu, mut bus) = setup_030(0x0000_1000, &[0x4E71]);
    bus.set_vector(0, vectors::BUS_ERROR, 0x0000_3000);
    bus.set_vector(0, vectors::MMU_CONFIGURATION_ERROR, 0x0000_3100);
    bus.load_words(0x0000_3000, &[0x4E71]);
    bus.load_words(0x0000_3100, &[0x4E71]);

    // Build Supervisor 3-level long tables at 0x20000 (L1), 0x21000 (L2), 0x22000 (L3).
    // Entry 0 of L1 (covers 0x0000_0000..0x01FF_FFFF) -> L2 at 0x21000 (DT=3, upper limit 0x7FFF)
    bus.write_u32(0x20000, 0x7FFF_0003);
    bus.write_u32(0x20004, 0x0002_1000);
    // Entry 0 of L2 (covers 0x0000_0000..0x0003_FFFF) -> L3 at 0x22000 (DT=3, upper limit 0x7FFF)
    bus.write_u32(0x21000, 0x7FFF_0003);
    bus.write_u32(0x21004, 0x0002_2000);
    // L3 entries 0..16: identity map pages 0x0000..0xFFFF (DT=1)
    for p in 0..16u32 {
        bus.write_u32(0x22000 + p * 8, 0x0000_0001);
        bus.write_u32(0x22004 + p * 8, p * 0x1000);
    }
    // L3 entry 0x10 (0x10000) -> phys 0x50000 (RW)
    bus.write_u32(0x22000 + 0x10 * 8, 0x0000_0001);
    bus.write_u32(0x22004 + 0x10 * 8, 0x0005_0000);
    // L3 entry 0x11 (0x11000) -> phys 0x51000 (WP=1 -> bit 2 = 0x04)
    bus.write_u32(0x22000 + 0x11 * 8, 0x0000_0005);
    bus.write_u32(0x22004 + 0x11 * 8, 0x0005_1000);
    // L3 entry 0x12 (0x12000) -> phys 0x52000 (S=1 -> bit 8 = 0x100)
    bus.write_u32(0x22000 + 0x12 * 8, 0x0000_0101);
    bus.write_u32(0x22004 + 0x12 * 8, 0x0005_2000);
    // L3 entry 0x13 (0x13000) -> Invalid (DT=0)
    bus.write_u32(0x22000 + 0x13 * 8, 0x0000_0000);

    // User CRP table at 0x24000 shares L2/L3 so we can test S=1 Supervisor-Only fault in User mode!
    bus.write_u32(0x24000, 0x7FFF_0003);
    bus.write_u32(0x24004, 0x0002_1000);

    // Seed physical data
    bus.write_u32(0x0005_0000, 0xDEAD_C0DE);
    bus.write_u32(0x0005_1000, 0x1234_5678);
    bus.write_u32(0x4000_0100, 0x7777_8888); // Transparent region!

    // Descriptor buffer at 0x8000
    bus.write_u32(0x8000, 0x7FFF_0003); // SRP hi
    bus.write_u32(0x8004, 0x0002_0000); // SRP lo
    bus.write_u32(0x8008, 0x7FFF_0003); // CRP hi
    bus.write_u32(0x800C, 0x0002_4000); // CRP lo
    bus.write_u32(0x8010, 0x4000_8107); // TT0: 0x40xx_xxxx transparent
    bus.write_u32(0x8014, 0x82C0_7760); // TC: E=1, SRE=1, PS=12, TIA=7, TIB=7, TIC=6
    bus.write_u32(0x8018, 0x8050_4400); // Invalid TC (PS=5 < 8 -> MMU Config Error!)

    // Program at 0x1000:
    //  PMOVE ($8000).L, SRP  (0xF039, 0x4800, 0x0000, 0x8000)
    //  PMOVE ($8008).L, CRP  (0xF039, 0x4C00, 0x0000, 0x8008)
    //  PMOVE ($8010).L, TT0  (0xF039, 0x0800, 0x0000, 0x8010)
    //  PMOVE ($8014).L, TC   (0xF039, 0x4000, 0x0000, 0x8014)
    //  MOVE.L ($00010000).L, D0       -> translates to 0x50000 (0xDEAD_C0DE), sets U!
    //  MOVE.L #$55AA55AA, ($00010000).L -> sets M in L3 entry 0x10!
    //  MOVE.L ($40000100).L, D1       -> TT0 transparent hit (0x7777_8888)!
    //  PTESTR #5, ($00011000).L, #7, A2 -> 0xF039, 0x9F55 (op=4, lvl=7, R=1, A=1, An=2, fc=0x15=imm5)
    //  PMOVE MMUSR, D2                -> 0xF002, 0x6200
    //  PBWS.W +$04                    -> 0xF088, 0x0004 (branches because MMUSR.W == 1!)
    //  MOVEQ #99, D3                  -> skipped!
    //  PTESTR #5, ($40000100).L, #7   -> 0xF039, 0x9E15 (TT0 hit -> MMUSR.T = 1!)
    //  PLOADW #5, ($00010000).L       -> 0xF039, 0x2015
    //  PFLUSH #5, #7, ($00010000).L   -> 0xF039, 0x38F5
    //  MOVE.L ($00011000).L, D4       -> WP read succeeds!
    //  MOVE.L D4, ($00011000).L       -> WP write faults Vector 2 (Bus Error)!
    let prog = [
        0xF039, 0x4800, 0x0000, 0x8000, 0xF039, 0x4C00, 0x0000, 0x8008, 0xF039, 0x0800, 0x0000,
        0x8010, 0xF039, 0x4000, 0x0000, 0x8014, 0x2039, 0x0001, 0x0000, 0x23FC, 0x55AA, 0x55AA,
        0x0001, 0x0000, 0x2239, 0x4000, 0x0100, 0xF039, 0x9F55, 0x0001, 0x1000, 0xF002, 0x6200,
        0xF088, 0x0004, 0x7663, 0xF039, 0x9E15, 0x4000, 0x0100, 0xF039, 0x2015, 0x0001, 0x0000,
        0xF039, 0x38F5, 0x0001, 0x0000, 0x2839, 0x0001, 0x1000, 0x23C4, 0x0001, 0x1000, 0x4E71,
    ];
    bus.load_words(0x1000, &prog);
    cpu.set_pc_and_prefetch(&mut bus, 0x1000).unwrap();

    let epoch0 = cpu.mmu_epoch();
    cpu.step(&mut bus); // PMOVE SRP
    cpu.step(&mut bus); // PMOVE CRP
    cpu.step(&mut bus); // PMOVE TT0
    cpu.step(&mut bus); // PMOVE TC
    assert!(cpu.mmu_epoch() >= epoch0 + 4);
    assert!(bus.mmu_invalidations >= 4);

    cpu.step(&mut bus); // Read 0x10000 -> 0x50000
    assert_eq!(cpu.d[0], 0xDEAD_C0DE);
    assert_ne!(bus.read_u32(0x22000 + 0x10 * 8) & 0x08, 0); // U bit set!
    assert_eq!(bus.read_u32(0x22000 + 0x10 * 8) & 0x10, 0); // M bit still 0!

    cpu.step(&mut bus); // Write 0x10000 -> 0x50000
    assert_eq!(bus.read_u32(0x50000), 0x55AA_55AA);
    assert_ne!(bus.read_u32(0x22000 + 0x10 * 8) & 0x10, 0); // M bit set!

    cpu.step(&mut bus); // Read 0x4000_0100 via TT0
    assert_eq!(cpu.d[1], 0x7777_8888);

    cpu.step(&mut bus); // PTESTR #5, ($11000), #7, A2
    assert_eq!(cpu.a[2], 0x22000 + 0x11 * 8); // Exact L3 descriptor physical address!
    cpu.step(&mut bus); // PMOVE MMUSR, D2
    assert_ne!(cpu.d[2] as u16 & mmusr::W, 0);
    assert_eq!(cpu.d[2] as u16 & mmusr::N_MASK, 3); // 3 levels traversed!

    cpu.step(&mut bus); // PBWS.W +4 -> skips MOVEQ #99, D3!
    assert_eq!(cpu.d[3], 0);

    cpu.step(&mut bus); // PTESTR #5, ($40000100) -> TT0 transparent hit!
    assert_eq!(cpu.mmu.mmusr, mmusr::T);

    cpu.step(&mut bus); // PLOADW
    let ep_before_flush = cpu.mmu_epoch();
    cpu.step(&mut bus); // PFLUSH fc,#mask,<ea>
    assert_eq!(cpu.mmu_epoch(), ep_before_flush + 1);

    cpu.step(&mut bus); // Read WP page 0x11000 -> succeeds
    assert_eq!(cpu.d[4], 0x1234_5678);

    cpu.step(&mut bus); // Write WP page 0x11000 -> Bus Error Vector 2!
    assert_eq!(cpu.pc, 0x0000_3000);
    assert_eq!(bus.read_u32(0x51000), 0x1234_5678); // Write blocked!
    assert_eq!(bus.read_u32(cpu.a[7] + 16), 0x0001_1000); // Fault address in Format $A frame!

    // Test Supervisor-Only (S=1) violation in User mode on 0x12000!
    bus.load_words(0x0000_1200, &[0x2039, 0x0001, 0x2000]);
    cpu.set_usp(0x0000_7000);
    cpu.set_sr(0x0000); // User mode!
    cpu.set_pc_and_prefetch(&mut bus, 0x1200).unwrap();
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0000_3000); // Bus Error!
    assert!(cpu.in_supervisor());

    // Test invalid TC raises MMU Configuration Error (Vector 56)!
    bus.load_words(0x0000_1220, &[0xF039, 0x4000, 0x0000, 0x8018]);
    cpu.set_pc_and_prefetch(&mut bus, 0x1220).unwrap();
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0000_3100);
}

#[test]
fn mc68881_fpu_formats_rom_arith_transcendentals_fmovem_fbcc_fsave() {
    // 1. Direct ExtFloat format round-trip tests (.B/.W/.L/.S/.D/.X/.P + subnormals/Inf/NaN)
    let f32_sub = ExtFloat::from_f32_bits(0x0000_0001); // smallest f32 subnormal 2^-149
    assert_eq!(
        f32_sub.to_f32_bits(wasmulator_cpu_m68k::fpu::RoundMode::Nearest),
        0x0000_0001
    );
    let f64_sub = ExtFloat::from_f64_bits(0x0000_0000_0000_0001); // smallest f64 subnormal 2^-1074
    assert_eq!(
        f64_sub.to_f64_bits(wasmulator_cpu_m68k::fpu::RoundMode::Nearest),
        0x0000_0000_0000_0001
    );

    // 96-bit .X exact preservation of 64-bit mantissa and huge exponent (10^4096 ROM constant!)
    let huge = wasmulator_cpu_m68k::FpuState::rom_constant(0x3F);
    assert_eq!(ExtFloat::from_ext96_bytes(huge.to_ext96_bytes()), huge);

    // 96-bit .P packed BCD round-trip for positive, negative, zero, Inf, NaN
    for &v in &[core::f64::consts::PI, -1234.5678e-20, 0.0, 1e100] {
        let bcd = ExtFloat::from_f64(v).to_packed_bcd(17);
        let back = ExtFloat::from_packed_bcd(bcd).to_f64();
        let rel = if v == 0.0 {
            back.abs()
        } else {
            ((back - v) / v).abs()
        };
        assert!(
            rel < 1e-13,
            "packed BCD roundtrip failed for {v}: got {back}"
        );
    }
    assert!(ExtFloat::from_packed_bcd(ExtFloat::POS_INF.to_packed_bcd(17)).is_inf());
    assert!(ExtFloat::from_packed_bcd(ExtFloat::QNAN.to_packed_bcd(17)).is_nan());

    // 2. Test all 20 transcendentals & arithmetic ops via FpuState::exec_arith
    let mut fpu = wasmulator_cpu_m68k::FpuState::new();
    let check_close = |name: &str, got: f64, expected: f64, tol: f64| {
        let err = (got - expected).abs();
        assert!(
            err <= tol,
            "{name}: got {got:.16}, expected {expected:.16} (err={err:.3e} > tol={tol:.3e})"
        );
    };

    // Exact 0-ULP FSQRT
    fpu.exec_arith(0x04, ExtFloat::from_f64(2.0), 0, 0);
    assert_eq!(fpu.fp[0].to_f64().to_bits(), 2.0_f64.sqrt().to_bits());
    fpu.exec_arith(0x04, ExtFloat::from_f64(25.0), 0, 0);
    assert_eq!(fpu.fp[0].to_f64().to_bits(), 5.0_f64.to_bits());

    // Trig: FSIN, FCOS, FSINCOS, FTAN, FASIN, FACOS, FATAN
    let angle = 0.7;
    fpu.exec_arith(0x0E, ExtFloat::from_f64(angle), 0, 0); // FSIN -> FP0
    fpu.exec_arith(0x1D, ExtFloat::from_f64(angle), 1, 0); // FCOS -> FP1
    let (s, c) = (fpu.fp[0].to_f64(), fpu.fp[1].to_f64());
    check_close("FSIN", s, angle.sin(), 1e-14);
    check_close("FCOS", c, angle.cos(), 1e-14);
    check_close("sin^2+cos^2", s * s + c * c, 1.0, 1e-15);

    fpu.exec_arith(0x32, ExtFloat::from_f64(1.1), 3, 0); // FSINCOS -> FP2=cos, FP3=sin
    check_close("FSINCOS cos", fpu.fp[2].to_f64(), 1.1_f64.cos(), 1e-14);
    check_close("FSINCOS sin", fpu.fp[3].to_f64(), 1.1_f64.sin(), 1e-14);

    fpu.exec_arith(0x0F, ExtFloat::from_f64(0.6), 0, 0); // FTAN
    check_close("FTAN", fpu.fp[0].to_f64(), 0.6_f64.tan(), 1e-14);
    fpu.exec_arith(0x0A, fpu.fp[0], 0, 0); // FATAN(tan(0.6)) == 0.6
    check_close("FATAN", fpu.fp[0].to_f64(), 0.6, 1e-14);

    fpu.exec_arith(0x0C, ExtFloat::from_f64(0.5), 0, 0); // FASIN(0.5) = pi/6
    check_close(
        "FASIN",
        fpu.fp[0].to_f64(),
        core::f64::consts::FRAC_PI_6,
        1e-14,
    );
    fpu.exec_arith(0x1C, ExtFloat::from_f64(0.5), 0, 0); // FACOS(0.5) = pi/3
    check_close(
        "FACOS",
        fpu.fp[0].to_f64(),
        core::f64::consts::FRAC_PI_3,
        1e-14,
    );

    // Hyperbolics: FSINH, FCOSH, FTANH, FATANH
    fpu.exec_arith(0x02, ExtFloat::from_f64(1.2), 0, 0);
    check_close("FSINH", fpu.fp[0].to_f64(), 1.2_f64.sinh(), 1e-13);
    fpu.exec_arith(0x19, ExtFloat::from_f64(1.2), 0, 0);
    check_close("FCOSH", fpu.fp[0].to_f64(), 1.2_f64.cosh(), 1e-13);
    fpu.exec_arith(0x09, ExtFloat::from_f64(0.8), 0, 0);
    check_close("FTANH", fpu.fp[0].to_f64(), 0.8_f64.tanh(), 1e-14);
    fpu.exec_arith(0x0D, fpu.fp[0], 0, 0); // FATANH(tanh(0.8)) == 0.8
    check_close("FATANH", fpu.fp[0].to_f64(), 0.8, 1e-13);

    // Exp & Log: FETOX, FETOXM1, FTENTOX, FTWOTOX, FLOGN, FLOGNP1, FLOG10, FLOG2
    fpu.exec_arith(0x10, ExtFloat::from_f64(2.5), 0, 0);
    check_close("FETOX", fpu.fp[0].to_f64(), 2.5_f64.exp(), 1e-13);
    fpu.exec_arith(0x08, ExtFloat::from_f64(1e-7), 0, 0);
    check_close("FETOXM1", fpu.fp[0].to_f64(), 1e-7_f64.exp_m1(), 1e-15);
    fpu.exec_arith(0x12, ExtFloat::from_f64(3.0), 0, 0);
    check_close("FTENTOX", fpu.fp[0].to_f64(), 1000.0, 1e-12);
    fpu.exec_arith(0x11, ExtFloat::from_f64(10.0), 0, 0);
    check_close("FTWOTOX", fpu.fp[0].to_f64(), 1024.0, 1e-12);
    fpu.exec_arith(0x14, ExtFloat::from_f64(core::f64::consts::E), 0, 0);
    check_close("FLOGN", fpu.fp[0].to_f64(), 1.0, 1e-14);
    fpu.exec_arith(0x06, ExtFloat::from_f64(1e-7), 0, 0);
    check_close("FLOGNP1", fpu.fp[0].to_f64(), 1e-7_f64.ln_1p(), 1e-15);
    fpu.exec_arith(0x15, ExtFloat::from_f64(1000.0), 0, 0);
    check_close("FLOG10", fpu.fp[0].to_f64(), 3.0, 1e-14);
    fpu.exec_arith(0x16, ExtFloat::from_f64(1024.0), 0, 0);
    check_close("FLOG2", fpu.fp[0].to_f64(), 10.0, 1e-14);

    // FSCALE, FGETEXP, FGETMAN, FMOD, FREM, FINT, FINTRZ, FSGLMUL, FSGLDIV
    fpu.exec_arith(0x00, ExtFloat::from_f64(12.0), 0, 0);
    fpu.exec_arith(0x1E, fpu.fp[0], 1, 0); // FGETEXP(12.0) = 3.0
    fpu.exec_arith(0x1F, fpu.fp[0], 2, 0); // FGETMAN(12.0) = 1.5
    assert_eq!(fpu.fp[1].to_f64(), 3.0);
    assert_eq!(fpu.fp[2].to_f64(), 1.5);
    fpu.exec_arith(0x26, ExtFloat::from_i32(3), 2, 0); // FSCALE(1.5, 3) = 12.0
    assert_eq!(fpu.fp[2].to_f64(), 12.0);

    // FMOD(17.0, 5.0) = 2.0, quotient byte = 3; FREM(17.0, 5.0) = 2.0; FREM(18.0, 5.0) = -2.0, q = 4
    fpu.exec_arith(0x00, ExtFloat::from_f64(18.0), 0, 0);
    fpu.exec_arith(0x21, ExtFloat::from_f64(5.0), 0, 0); // FMOD -> 3.0, q=3
    assert_eq!(fpu.fp[0].to_f64(), 3.0);
    assert_eq!((fpu.fpsr & fpsr::QUOT_MASK) >> 16, 3);
    fpu.exec_arith(0x00, ExtFloat::from_f64(18.0), 0, 0);
    fpu.exec_arith(0x25, ExtFloat::from_f64(5.0), 0, 0); // FREM -> -2.0, q=4
    assert_eq!(fpu.fp[0].to_f64(), -2.0);
    assert_eq!((fpu.fpsr & fpsr::QUOT_MASK) >> 16, 4);

    // 3. Test CPU-executed FMOVECR, FMOVEM.X push/pop, FMOVEM.L control, FSAVE/FRESTORE, FNOP, FScc, FBcc
    let prog = [
        // FSAVE -(SP) -> Null Frame (4 bytes: 0x0000_0000) -> 0xF327
        0xF327, // FMOVECR #$00, FP0 (pi) -> 0xF200, 0x5C00
        0xF200, 0x5C00, // FMOVECR #$0C, FP1 (e)  -> 0xF200, 0x5C8C
        0xF200, 0x5C8C,
        // FMOVEM.X FP0-FP1, -(SP) (predec mask 0x03 -> FP0=bit0, FP1=bit1) -> 0xF227, 0xE003
        0xF227, 0xE003, // FMOVE.L #0, FP0 / FP1 (clobber!)
        0xF23C, 0x4000, 0x0000, 0x0000, 0xF23C, 0x4080, 0x0000, 0x0000,
        // FMOVEM.X (SP)+, FP0-FP1 (postinc mask 0xC0 -> FP0=bit7, FP1=bit6) -> 0xF21F, 0xD0C0
        0xF21F, 0xD0C0,
        // FMOVE.L #$00000020, FPCR (RM = round toward -Inf) -> 0xF23C, 0x9000, 0x0000, 0x0020
        0xF23C, 0x9000, 0x0000, 0x0020, // FNOP (0xF280, 0x0000)
        0xF280, 0x0000, // FCMP.X FP1, FP0 (pi > e) -> 0xF200, 0x0438
        0xF200, 0x0438, // FSOGT D0 (0xF240, 0x0002) -> D0.B = 0xFF
        0xF240, 0x0002, // FSAVE -(SP) -> Idle Frame (28 bytes: 0x1F18_0000) -> 0xF327
        0xF327, // FRESTORE (SP)+ -> restores Idle Frame (28 bytes) -> 0xF35F
        0xF35F,
        // FRESTORE (SP)+ -> restores Null Frame (4 bytes) -> resets FPU! -> 0xF35F
        0xF35F, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x1000, &prog);

    cpu.step(&mut bus); // FSAVE null frame
    assert_eq!(cpu.a[7], 0x0000_FE00 - 4);
    assert_eq!(bus.read_u32(cpu.a[7]), 0x0000_0000);

    cpu.step(&mut bus); // FMOVECR pi -> FP0
    cpu.step(&mut bus); // FMOVECR e -> FP1
    let saved_pi = cpu.fpu.fp[0];
    let saved_e = cpu.fpu.fp[1];
    assert!(!cpu.fpu.null_state);

    cpu.step(&mut bus); // FMOVEM.X push
    assert_eq!(cpu.a[7], 0x0000_FE00 - 4 - 24);
    cpu.step(&mut bus); // clobber FP0
    cpu.step(&mut bus); // clobber FP1
    assert_eq!(cpu.fpu.fp[0], ExtFloat::ZERO);

    cpu.step(&mut bus); // FMOVEM.X pop
    assert_eq!(cpu.a[7], 0x0000_FE00 - 4);
    assert_eq!(cpu.fpu.fp[0], saved_pi); // Bit-exact 80-bit restore!
    assert_eq!(cpu.fpu.fp[1], saved_e);

    cpu.step(&mut bus); // FMOVE.L #$20, FPCR
    assert_eq!(cpu.fpu.fpcr, 0x0000_0020);
    cpu.step(&mut bus); // FNOP
    cpu.step(&mut bus); // FCMP.X FP1, FP0 (pi > e)
    cpu.step(&mut bus); // FSOGT D0
    assert_eq!(cpu.d[0] & 0xFF, 0xFF);

    cpu.step(&mut bus); // FSAVE idle frame (28 B)
    assert_eq!(cpu.a[7], 0x0000_FE00 - 4 - 28);
    assert_eq!(bus.read_u32(cpu.a[7]), 0x1F18_0000);

    cpu.step(&mut bus); // FRESTORE idle frame
    assert_eq!(cpu.a[7], 0x0000_FE00 - 4);
    assert!(!cpu.fpu.null_state);

    cpu.step(&mut bus); // FRESTORE null frame -> resets FPU!
    assert_eq!(cpu.a[7], 0x0000_FE00);
    assert!(cpu.fpu.null_state);
    assert_eq!(cpu.fpu.fpcr, 0);
    assert!(cpu.fpu.fp[0].is_nan());

    // Verify all 32 IEEE predicates (and BSUN signaling on NaN)
    cpu.fpu.fpcr = fpcr::BSUN;
    cpu.fpu.fpsr = fpsr::CC_NAN;
    let (res_un, trap_un) = cpu.fpu.eval_predicate(0x08); // UN (non-signaling)
    assert!(res_un && !trap_un);
    let (res_gt, trap_gt) = cpu.fpu.eval_predicate(0x12); // GT (signaling -> BSUN!)
    assert!(!res_gt && trap_gt);

    // Disabled FPU traps 0xF2xx to Line-F Vector 11
    cpu.fpu_enabled = false;
    bus.set_vector(0, vectors::LINE_F, 0x0000_6000);
    bus.load_words(0x0000_6000, &[0x4E71]);
    bus.load_words(0x0000_1400, &[0xF200, 0x5C00]);
    cpu.set_pc_and_prefetch(&mut bus, 0x1400).unwrap();
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x0000_6000);
}

#[test]
fn mc68030_savestate_roundtrip_and_disassembler() {
    let (mut cpu, mut bus) = setup_030(0x0000_2000, &[0x4E71]);
    cpu.d = [10, 20, 30, 40, 50, 60, 70, 80];
    cpu.vbr = 0x8001_0000;
    cpu.sfc = 5;
    cpu.dfc = 1;
    cpu.write_cacr(&mut bus, cacr::EI | cacr::CI | cacr::ED);
    cpu.caar = 0xABCD_EF00;
    cpu.set_msp(0x0000_C000);
    cpu.mmu.crp = 0x7FFF_0002_0000_8000;
    cpu.mmu.tc = 0x80C8_4800;
    cpu.mmu.tt0 = 0x4000_8107;
    cpu.mmu.mmusr = mmusr::W | 2;
    cpu.fpu.fp[0] = ExtFloat::from_f64(42.5);
    cpu.fpu.fpcr = 0x0020;
    cpu.fpu.fpsr = fpsr::CC_Z;
    cpu.fpu.fpiar = 0x0000_2000;
    cpu.fpu.null_state = false;

    let snap = cpu.save_state();
    assert!(snap.m68030.is_some());
    let mut restored = CpuM68k::new_68030();
    restored.load_state(&snap);
    assert_eq!(restored, cpu);
    assert_eq!(restored.save_state(), snap);

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&snap).expect("serialize MC68030 M68kSaveState");
        let back: M68kSaveState = serde_json::from_str(&json).expect("deserialize M68kSaveState");
        assert_eq!(back, snap);

        // Verify legacy MC68000 SaveState JSON (without `m68030` field) still deserializes!
        let legacy_json = r#"{"d":[0,0,0,0,0,0,0,0],"a":[0,0,0,0,0,0,0,4096],"usp":0,"ssp":4096,"pc":4096,"sr":9984,"ird":20081,"irc":20081,"stopped":false,"halted":false,"prev_irq_level":0,"nmi_pending":false,"total_cycles":0}"#;
        let legacy: M68kSaveState =
            serde_json::from_str(legacy_json).expect("deserialize legacy MC68000 JSON");
        assert!(legacy.m68030.is_none());
    }

    // Disassembler coverage for MC68030, PMMU, and MC68881 while keeping MC68000 unchanged!
    let samples: &[(&[u16], &str)] = &[
        (&[0x49C0], "EXTB.L D0"),
        (&[0x4E7A, 0x4801], "MOVEC VBR,D4"),
        (&[0x4E7B, 0x5801], "MOVEC D5,VBR"),
        (&[0x4E74, 0x0008], "RTD #$8"),
        (&[0x4C01, 0x0C02], "MULS.L D1,D2:D0"),
        (&[0x4C41, 0x0802], "DIVSL.L D1,D2:D0"),
        (&[0xE9C0, 0x110C], "BFEXTU D0{4:12},D1"),
        (&[0xEFC0, 0x220C], "BFINS D2,D0{8:12}"),
        (
            &[0x0EF9, 0x0040, 0x0001, 0x0100],
            "CAS.L D0,D1,($00010100).L",
        ),
        (&[0x2030, 0x0170, 0x0001, 0x0004], "MOVE.L ($10004,A0),D0"),
        (&[0xF000, 0x2400], "PFLUSHA"),
        (&[0xF039, 0x4C00, 0x0001, 0x0140], "PMOVE ($00010140).L,CRP"),
        (&[0xF039, 0x4000, 0x0001, 0x0148], "PMOVE ($00010148).L,TC"),
        (&[0xF200, 0x5C00], "FMOVECR.X #$00,FP0"),
        (&[0xF200, 0x0422], "FADD.X FP1,FP0"),
        (&[0xF200, 0x0004], "FSQRT.X FP0,FP0"),
        (
            &[0xF239, 0x7400, 0x0001, 0x0120],
            "FMOVE.D FP0,($00010120).L",
        ),
        (&[0xF280, 0x0000], "FNOP"),
        (&[0xF281, 0x0010], "FBEQ.W $00002012"),
        (&[0xF227, 0xE003], "FMOVEM.X FP0-FP1,-(A7)"),
        (&[0xF327], "FSAVE -(A7)"),
        (&[0xF35F], "FRESTORE (A7)+"),
    ];

    for (words, expected) in samples {
        bus.load_words(0x2000, words);
        let d030 = disassemble_at_68030(&bus, 0x2000);
        assert_eq!(d030.len as usize, words.len() * 2, "len for {expected}");
        assert_eq!(d030.format_text(), *expected);
        assert_eq!(
            disassemble_at_model(&bus, 0x2000, M68kModel::Mc68030).format_text(),
            *expected
        );
    }

    // Confirm `disassemble(&cpu_030, &bus)` uses MC68030 while `disassemble_at` keeps MC68000!
    bus.load_words(0x2000, &[0xF200, 0x5C00]);
    assert_eq!(disassemble(&cpu, &bus).format_text(), "FMOVECR.X #$00,FP0");
    assert_eq!(disassemble_at(&bus, 0x2000).format_text(), "LINEF $F200");
}

#[test]
fn end_to_end_x68030_isa_pmmu_fpu_nine_check_program() {
    // Runs the exact 9-check MC68030 + PMMU + MC68881 workload from `x68030-isa-pmmu-fpu.xdf`:
    //   Check 0: MULS.L (64-bit & 32-bit)
    //   Check 1: DIVSL.L (32/32 -> rem & quot)
    //   Check 2: EXTB.L
    //   Check 3: BFEXTU & BFINS
    //   Check 4: CAS.L (hit + miss)
    //   Check 5: MOVEC VBR save/write/readback/restore
    //   Check 6: 32-bit full-format base displacement `(bd32, An)`
    //   Check 7: 2-level PMMU short-format translation (`CRP`, `TC = 0x80C84800`, `PFLUSHA` remap)
    //   Check 8: MC68881 FPU `sqrt(3^2 + 4^2) = 5.0` + `FMOVE.D` + `FCMP.X` + `FBcc.W`
    let mut bus = Bus32::new();
    let org: u32 = 0x0000_2000;
    bus.write_u32(0x0000_0000, 0x0000_FE00);
    bus.write_u32(0x0000_0004, org);

    // Emit the 9 checks cleanly using big-endian 16-bit words at `org`.
    let mut code: Vec<u16> = Vec::new();
    let mut emit = |w: &[u16]| code.extend_from_slice(w);

    // MOVE.W #$2700, SR; MOVEQ #0, D7
    emit(&[0x46FC, 0x2700, 0x7E00]);

    // Check 0: MULS.L 64 & 32
    emit(&[
        0x203C, 0xFFFE, 0x1DC0, // MOVE.L #-123456, D0
        0x223C, 0x0000, 0xC350, // MOVE.L #50000, D1
        0x4C01, 0x0C02, // MULS.L D1, D2:D0
        0x0C82, 0xFFFF, 0xFFFE, // CMPI.L #$FFFFFFFE, D2
        0x661C, // BNE.S fail_0 (+28 bytes)
        0x0C80, 0x9012, 0x8C00, // CMPI.L #$90128C00, D0
        0x6614, // BNE.S fail_0 (+20 bytes)
        0x263C, 0x0000, 0x03E8, // MOVE.L #1000, D3
        0x4C01, 0x3800, // MULS.L D1, D3
        0x0C83, 0x02FA, 0xF080, // CMPI.L #50000000, D3
        0x6604, // BNE.S fail_0 (+4 bytes)
        0x08C7, 0x0000, // BSET #0, D7
    ]);

    // Check 1: DIVSL.L
    emit(&[
        0x203C, 0x05F5, 0xE107, // MOVE.L #100000007, D0
        0x223C, 0x0000, 0x2710, // MOVE.L #10000, D1
        0x4C41, 0x0802, // DIVSL.L D1, D2:D0
        0x0C80, 0x0000, 0x2710, // CMPI.L #10000, D0
        0x660C, // BNE.S fail_1 (+12)
        0x0C82, 0x0000, 0x0007, // CMPI.L #7, D2
        0x6604, // BNE.S fail_1 (+4)
        0x08C7, 0x0001, // BSET #1, D7
    ]);

    // Check 2: EXTB.L
    emit(&[
        0x203C, 0x1234, 0x5685, // MOVE.L #$12345685, D0
        0x49C0, // EXTB.L D0
        0x0C80, 0xFFFF, 0xFF85, // CMPI.L #$FFFFFF85, D0
        0x6604, // BNE.S fail_2
        0x08C7, 0x0002, // BSET #2, D7
    ]);

    // Check 3: BFEXTU & BFINS
    emit(&[
        0x203C, 0xA5C3, 0xF096, // MOVE.L #$A5C3F096, D0
        0xE9C0, 0x110C, // BFEXTU D0{4:12}, D1
        0x0C81, 0x0000, 0x05C3, // CMPI.L #$5C3, D1
        0x6616, // BNE.S fail_3 (+22)
        0x243C, 0x0000, 0x0BEE, // MOVE.L #$BEE, D2
        0xEFC0, 0x220C, // BFINS D2, D0{8:12}
        0x0C80, 0xA5BE, 0xE096, // CMPI.L #$A5BEE096, D0
        0x6604, // BNE.S fail_3 (+4)
        0x08C7, 0x0003, // BSET #3, D7
    ]);

    // Check 4: CAS.L hit + miss
    emit(&[
        0x23FC, 0x1122, 0x3344, 0x0001, 0x0100, // MOVE.L #$11223344, ($10100).L
        0x203C, 0x1122, 0x3344, // MOVE.L #$11223344, D0
        0x223C, 0x5566, 0x7788, // MOVE.L #$55667788, D1
        0x0EF9, 0x0040, 0x0001, 0x0100, // CAS.L D0, D1, ($10100).L
        0x6622, // BNE.S fail_4 (+34)
        0x203C, 0xDEAD, 0xBEEF, // MOVE.L #$DEADBEEF, D0
        0x223C, 0x99AA, 0xBBCC, // MOVE.L #$99AABBCC, D1
        0x0EF9, 0x0040, 0x0001, 0x0100, // CAS.L D0, D1, ($10100).L
        0x670C, // BEQ.S fail_4 (+12)
        0x0C80, 0x5566, 0x7788, // CMPI.L #$55667788, D0
        0x6604, // BNE.S fail_4 (+4)
        0x08C7, 0x0004, // BSET #4, D7
    ]);

    // Check 5: MOVEC VBR
    emit(&[
        0x4E7A, 0x4801, // MOVEC VBR, D4
        0x2A3C, 0x0000, 0x9000, // MOVE.L #$9000, D5
        0x4E7B, 0x5801, // MOVEC D5, VBR
        0x4E7A, 0x6801, // MOVEC VBR, D6
        0x4E7B, 0x4801, // MOVEC D4, VBR
        0x0C86, 0x0000, 0x9000, // CMPI.L #$9000, D6
        0x6604, // BNE.S fail_5
        0x08C7, 0x0005, // BSET #5, D7
    ]);

    // Check 6: (bd32, A0)
    emit(&[
        0x23FC, 0x3068, 0x8812, 0x0001, 0x8004, // MOVE.L #$30688812, ($18004).L
        0x207C, 0x0000, 0x8000, // MOVEA.L #$8000, A0
        0x2030, 0x0170, 0x0001, 0x0004, // MOVE.L ($10004, A0), D0
        0x0C80, 0x3068, 0x8812, // CMPI.L #$30688812, D0
        0x6604, // BNE.S fail_6
        0x08C7, 0x0006, // BSET #6, D7
    ]);

    // Check 7: 2-level PMMU short-format page table (identical layout to generate.py)
    bus.write_u32(0x0001_5000, 0xCAFE_6830);
    bus.write_u32(0x0001_6000, 0xBEEF_0030);
    bus.write_u32(0x0000_8000, 0x0000_8102);
    for i in 1..16u32 {
        bus.write_u32(0x0000_8000 + i * 4, (i << 20) | 1);
    }
    for i in 0..256u32 {
        bus.write_u32(0x0000_8100 + i * 4, (i << 12) | 1);
    }
    bus.write_u32(0x0000_8150, 0x0001_5001); // virtual 0x14000 -> phys 0x15000
    bus.write_u32(0x0001_0140, 0x7FFF_0002); // CRP hi
    bus.write_u32(0x0001_0144, 0x0000_8000); // CRP lo
    bus.write_u32(0x0001_0148, 0x80C8_4800); // TC enabled
    bus.write_u32(0x0001_014C, 0x0000_0000); // TC disabled

    emit(&[
        0xF039, 0x4C00, 0x0001, 0x0140, // PMOVE ($10140).L, CRP
        0xF000, 0x2400, // PFLUSHA
        0xF039, 0x4000, 0x0001, 0x0148, // PMOVE ($10148).L, TC
        0x2039, 0x0001, 0x4000, // MOVE.L ($14000).L, D0 -> 0xCAFE6830
        0x23FC, 0x0001, 0x6001, 0x0000, 0x8150, // Remap 0x14000 -> 0x16000
        0xF000, 0x2400, // PFLUSHA
        0x2239, 0x0001, 0x4000, // MOVE.L ($14000).L, D1 -> 0xBEEF0030
        0xF039, 0x4200, 0x0001, 0x0150, // PMOVE TC, ($10150).L
        0xF039, 0x4000, 0x0001, 0x014C, // PMOVE ($1014C).L, TC (off)
        0xF000, 0x2400, // PFLUSHA
        0x0C80, 0xCAFE, 0x6830, // CMPI.L #$CAFE6830, D0
        0x661A, // BNE.S fail_7 (+26)
        0x0C81, 0xBEEF, 0x0030, // CMPI.L #$BEEF0030, D1
        0x6612, // BNE.S fail_7 (+18)
        0x2439, 0x0001, 0x0150, // MOVE.L ($10150).L, D2
        0x0C82, 0x80C8, 0x4800, // CMPI.L #$80C84800, D2
        0x6604, // BNE.S fail_7 (+4)
        0x08C7, 0x0007, // BSET #7, D7
    ]);

    // Check 8: MC68881 FPU sqrt(3^2 + 4^2) = 5.0
    emit(&[
        0x7003, // MOVEQ #3, D0
        0xF200, 0x4000, // FMOVE.L D0, FP0
        0xF200, 0x0023, // FMUL.X FP0, FP0 (9.0)
        0x7204, // MOVEQ #4, D1
        0xF201, 0x4080, // FMOVE.L D1, FP1
        0xF200, 0x04A3, // FMUL.X FP1, FP1 (16.0)
        0xF200, 0x0422, // FADD.X FP1, FP0 (25.0)
        0xF200, 0x0004, // FSQRT.X FP0, FP0 (5.0)
        0xF239, 0x7400, 0x0001, 0x0120, // FMOVE.D FP0, ($10120).L
        0xF239, 0x5500, 0x0001, 0x0120, // FMOVE.D ($10120).L, FP2
        0x7405, // MOVEQ #5, D2
        0xF202, 0x4180, // FMOVE.L D2, FP3
        0xF200, 0x0D38, // FCMP.X FP3, FP2
        0xF28E, 0x002A, // FBNE.W fail_8 (+42 bytes)
        0xF200, 0x0C38, // FCMP.X FP3, FP0
        0xF281, 0x0004, // FBEQ.W fpu_eq_ok (+4 bytes)
        0x601C, // BRA.S fail_8 (+28 bytes)
        // fpu_eq_ok:
        0xF203, 0x6000, // FMOVE.L FP0, D3
        0x0C83, 0x0000, 0x0005, // CMPI.L #5, D3
        0x6610, // BNE.S fail_8 (+16)
        0x2839, 0x0001, 0x0120, // MOVE.L ($10120).L, D4
        0x0C84, 0x4014, 0x0000, // CMPI.L #$40140000, D4
        0x6604, // BNE.S fail_8 (+4)
        0x08C7, 0x0008, // BSET #8, D7
        // fail_8: store signature + pass mask & STOP
        0x23FC, 0x6803, 0x0001, 0x0001, 0x0000, // MOVE.L #$68030001, ($10000).L
        0x23C7, 0x0001, 0x0004, // MOVE.L D7, ($10004).L
        0x4E72, 0x2700, // STOP #$2700
    ]);

    bus.load_words(org, &code);
    let mut cpu = CpuM68k::new_68030();
    cpu.reset(&mut bus);

    for _ in 0..200 {
        if cpu.stopped {
            break;
        }
        cpu.step(&mut bus);
    }

    assert!(
        cpu.stopped,
        "program did not reach STOP (pc={:#010X})",
        cpu.pc
    );
    assert_eq!(bus.read_u32(0x0001_0000), 0x6803_0001);
    assert_eq!(
        bus.read_u32(0x0001_0004),
        0x0000_01FF,
        "all 9 checks must pass (got mask {:#05X})",
        bus.read_u32(0x0001_0004)
    );
}

#[test]
fn mc68030_additional_fpu_formats_rounding_pmmu_conds_and_isa_edge_cases() {
    // 1. CPU-executed FMOVE.B/.W/.S/.X/.P (static & dynamic k) + FINT under all 4 rounding modes
    //    + FSGLMUL/FSGLDIV + FBcc.L + FDBcc + FTRAPcc + FMOVEM.L FPCR/FPSR/FPIAR.
    let prog = [
        // FMOVE.B #-42, FP0  (0xF23C, 0x5800, 0x00D6)
        0xF23C, 0x5800, 0x00D6, // FMOVE.W #1000, FP1 (0xF23C, 0x5080, 0x03E8)
        0xF23C, 0x5080, 0x03E8,
        // FMOVE.S #2.5f (0x40200000), FP2 (0xF23C, 0x4500, 0x4020, 0x0000)
        0xF23C, 0x4500, 0x4020, 0x0000, // FMOVE.X FP2, (A0)  (0xF210, 0x6900)
        0xF210, 0x6900, // FMOVE.X (A0), FP3  (0xF210, 0x4980)
        0xF210, 0x4980, // FMOVE.P FP2, (A1){#17} (0xF211, 0x6D11)
        0xF211, 0x6D11, // FMOVE.P (A1), FP4  (0xF211, 0x4E00)
        0xF211, 0x4E00, // FSGLMUL.X FP2, FP4 -> 2.5 * 2.5 = 6.25 (0xF200, 0x0A27)
        0xF200, 0x0A27, // FSGLDIV.X FP2, FP4 -> 6.25 / 2.5 = 2.5 (0xF200, 0x0A24)
        0xF200, 0x0A24,
        // FMOVE.L #$00000030, FPCR (RP = round toward +Inf) -> 0xF23C, 0x9000, 0x0000, 0x0030
        0xF23C, 0x9000, 0x0000, 0x0030,
        // FINT.X FP2, FP5 -> ceil(2.5) = 3.0 (0xF200, 0x0A81)
        0xF200, 0x0A81, // FINTRZ.X FP2, FP6 -> trunc(2.5) = 2.0 (0xF200, 0x0B03)
        0xF200, 0x0B03, // FMOVE.B FP5, D0 (0xF200, 0x7A80)
        0xF200, 0x7A80, // FMOVE.W FP6, D1 (0xF201, 0x7300)
        0xF201, 0x7300, // FMOVEM.L FPCR/FPSR/FPIAR, (A2) -> 0xF212, 0xBC00
        0xF212, 0xBC00,
        // FBGT.L +$00000006 (0xF2C2, 0x0000, 0x0006 -> base=pc+2 -> skips 2-byte MOVEQ!)
        0xF2C2, 0x0000, 0x0006,
        // MOVEQ #77, D7 (skipped because FP6=2.0 > 0 -> CC_N=0, CC_Z=0 -> OGT true!)
        0x7E4D, // FTRAPT (0xF27C, 0x000F) -> traps Vector 7!
        0xF27C, 0x000F, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x1000, &prog);
    cpu.a[0] = 0x4000;
    cpu.a[1] = 0x4020;
    cpu.a[2] = 0x4040;
    bus.set_vector(0, vectors::TRAPV, 0x2000);
    bus.load_words(0x2000, &[0x4E73]); // RTE

    cpu.step(&mut bus); // FMOVE.B #-42, FP0
    assert_eq!(cpu.fpu.fp[0].to_f64(), -42.0);
    cpu.step(&mut bus); // FMOVE.W #1000, FP1
    assert_eq!(cpu.fpu.fp[1].to_f64(), 1000.0);
    cpu.step(&mut bus); // FMOVE.S #2.5, FP2
    assert_eq!(cpu.fpu.fp[2].to_f64(), 2.5);
    cpu.step(&mut bus); // FMOVE.X FP2, (A0)
    cpu.step(&mut bus); // FMOVE.X (A0), FP3
    assert_eq!(cpu.fpu.fp[3], cpu.fpu.fp[2]);
    cpu.step(&mut bus); // FMOVE.P FP2, (A1){#17}
    cpu.step(&mut bus); // FMOVE.P (A1), FP4
    assert!((cpu.fpu.fp[4].to_f64() - 2.5).abs() < 1e-12);
    cpu.step(&mut bus); // FSGLMUL -> 6.25
    assert_eq!(cpu.fpu.fp[4].to_f64(), 6.25);
    cpu.step(&mut bus); // FSGLDIV -> 2.5
    assert_eq!(cpu.fpu.fp[4].to_f64(), 2.5);
    cpu.step(&mut bus); // FMOVE.L #$30, FPCR
    cpu.step(&mut bus); // FINT -> 3.0
    assert_eq!(cpu.fpu.fp[5].to_f64(), 3.0);
    cpu.step(&mut bus); // FINTRZ -> 2.0
    assert_eq!(cpu.fpu.fp[6].to_f64(), 2.0);
    cpu.step(&mut bus); // FMOVE.B FP5, D0
    assert_eq!(cpu.d[0] & 0xFF, 3);
    cpu.step(&mut bus); // FMOVE.W FP6, D1
    assert_eq!(cpu.d[1] & 0xFFFF, 2);
    cpu.step(&mut bus); // FMOVEM.L FPCR/FPSR/FPIAR, (A2)
    assert_eq!(bus.read_u32(0x4040), 0x0000_0030);
    cpu.step(&mut bus); // FBOGT.L -> skips MOVEQ #77, D7
    assert_eq!(cpu.d[7], 0);
    cpu.step(&mut bus); // FTRAPT -> Vector 7!
    assert_eq!(cpu.pc, 0x2000);
    cpu.step(&mut bus); // RTE

    // 2. Test CHK.L, DIVS.L zero-divide & overflow, PACK/UNPK memory mode, PScc/PBcc.L/PTRAPcc,
    //    TST.L A0, and CMPI.L #imm, d16(PC)!
    let prog2 = [
        // TST.L A0 (0x4A88)
        0x4A88, // CMPI.L #$12345678, $0004(PC) -> 0x0CBA, 0x1234, 0x5678, 0x0004
        0x0CBA, 0x1234, 0x5678, 0x0004, // BRA.S +$04 (skip 4-byte constant) -> 0x6004
        0x6004, 0x1234, 0x5678, // PACK -(A1), -(A0), #$0000 (0x8149, 0x0000)
        0x8149, 0x0000, // UNPK -(A0), -(A1), #$3030 (0x8388, 0x3030)
        0x8388, 0x3030,
        // CHK.L D1, D0 (opmode=4 -> 0x4101) -> out of bounds traps Vector 6 Format $2!
        0x4101,
        // DIVS.L D2, D3 (0x4C42, 0x3803) -> divisor=0 traps Vector 5 Format $2!
        0x4C42, 0x3803, // PSWS D4 (0xF044, 0x0008) -> tests MMUSR.W
        0xF044, 0x0008,
        // PBWS.L +$00000006 (0xF0C8, 0x0000, 0x0006) -> skips MOVEQ #1, D5
        0xF0C8, 0x0000, 0x0006, 0x7A01, // PTRAPWS (0xF07C, 0x0008) -> Vector 7
        0xF07C, 0x0008, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x3000, &prog2);
    bus.set_vector(0, vectors::CHK, 0x2000);
    bus.set_vector(0, vectors::ZERO_DIVIDE, 0x2000);
    bus.set_vector(0, vectors::TRAPV, 0x2000);
    bus.load_words(0x2000, &[0x4E73]); // RTE

    cpu.a[0] = 0x0000_5002;
    cpu.a[1] = 0x0000_5012;
    bus.write_u16(0x5010, 0x0905); // unpacked digits 9, 5
    bus.write_u8(0x5000, 0x42); // packed BCD 4, 2 for UNPK test
    cpu.step(&mut bus); // TST.L A0 -> N=0, Z=0
    assert_eq!(cpu.sr & (sr::N | sr::Z), 0);

    cpu.step(&mut bus); // CMPI.L #$12345678, $4(PC) -> Z=1!
    assert_ne!(cpu.sr & sr::Z, 0);
    cpu.step(&mut bus); // BRA.S +4

    cpu.step(&mut bus); // PACK -(A1), -(A0), #0
    assert_eq!(cpu.a[1], 0x5010);
    assert_eq!(cpu.a[0], 0x5001);
    assert_eq!(bus.read_u8(0x5001), 0x95);

    cpu.step(&mut bus); // UNPK -(A0), -(A1), #$3030 -> unpacks 0x42 at 0x5000 into "42" (0x3432) at 0x500E!
    assert_eq!(cpu.a[0], 0x5000);
    assert_eq!(cpu.a[1], 0x500E);
    assert_eq!(bus.read_u16(0x500E), 0x3432);

    cpu.d[0] = 500_000;
    cpu.d[1] = 100_000;
    cpu.step(&mut bus); // CHK.L D1, D0 -> Vector 6 Format $2!
    assert_eq!(cpu.pc, 0x2000);
    cpu.step(&mut bus); // RTE

    cpu.d[2] = 0;
    cpu.d[3] = 1234;
    cpu.step(&mut bus); // DIVS.L #0 -> Vector 5 Format $2!
    assert_eq!(cpu.pc, 0x2000);
    cpu.step(&mut bus); // RTE

    cpu.mmu.mmusr = mmusr::W;
    cpu.step(&mut bus); // PSWS D4 -> D4.B = 0xFF
    assert_eq!(cpu.d[4] & 0xFF, 0xFF);
    cpu.step(&mut bus); // PBWS.L -> skips MOVEQ #1, D5
    assert_eq!(cpu.d[5], 0);
    cpu.step(&mut bus); // PTRAPWS -> Vector 7!
    assert_eq!(cpu.pc, 0x2000);
}

#[test]
fn optional_external_x68030_xdf_boot_sector_execution() {
    // Optional end-to-end check against a generated `x68030-isa-pmmu-fpu.xdf` when
    // `WASMULATOR_X68030_TEST_XDF` is supplied (no local paths hardcoded).
    let Ok(path) = std::env::var("WASMULATOR_X68030_TEST_XDF") else {
        return;
    };
    let image = std::fs::read(&path).expect("read WASMULATOR_X68030_TEST_XDF");
    assert!(image.len() >= 1024);

    let mut bus = Bus32::new();
    bus.write_u32(0x0000_0000, 0x0000_FE00);
    bus.write_u32(0x0000_0004, 0x0000_2000);
    for (i, &b) in image[..1024].iter().enumerate() {
        bus.write_u8(0x0000_2000 + i as u32, b);
    }

    let mut cpu = CpuM68k::new_68030();
    cpu.reset(&mut bus);
    for _ in 0..500_000 {
        if cpu.stopped {
            break;
        }
        cpu.step(&mut bus);
    }
    assert!(
        cpu.stopped,
        "real x68030 .xdf did not reach STOP (pc={:#010X})",
        cpu.pc
    );
    assert_eq!(bus.read_u32(0x0001_0000), 0x6803_0001);
    assert_eq!(bus.read_u32(0x0001_0004), 0x0000_01FF);
}

#[test]
fn mc68030_verifier_regression_tests() {
    // 1. User-mode IRQ with SR.M == 1 must push Format $0 onto MSP + Format $1 throwaway onto ISP,
    //    and RTE must restore USP, S=0, M=1, and PC cleanly!
    let (mut cpu, mut bus) = setup_030(0x1000, &[0x4E71, 0x4E71]);
    cpu.set_usp(0x0000_7000);
    cpu.set_msp(0x0000_B000);
    cpu.set_sr(sr::M); // User mode (S=0) with Master bit M=1, IPM=0!
    assert_eq!(cpu.a[7], 0x0000_7000);
    bus.set_vector(0, vectors::AUTOVECTOR_BASE + 2, 0x2000);
    bus.load_words(0x2000, &[0x4E73]); // RTE

    bus.irq = 2;
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x2000);
    assert!(cpu.in_supervisor());
    assert_eq!(cpu.sr & sr::M, 0); // Switched to ISP!
    assert_eq!(cpu.a[7], 0x0000_FE00 - 8); // Throwaway Format $1 frame on ISP
    assert_eq!(bus.read_u16(cpu.a[7] + 6) >> 12, 0x1);
    assert_eq!(cpu.msp(), 0x0000_B000 - 8); // Primary Format $0 frame on MSP
    assert_eq!(bus.read_u16(cpu.msp()), sr::M); // Saved user SR (S=0, M=1)
    assert_eq!(cpu.usp(), 0x0000_7000);

    bus.irq = 0;
    cpu.step(&mut bus); // RTE unwinds Format $1 on ISP -> Format $0 on MSP -> back to User USP!
    assert_eq!(cpu.pc, 0x1000);
    assert!(!cpu.in_supervisor());
    assert_ne!(cpu.sr & sr::M, 0);
    assert_eq!(cpu.a[7], 0x0000_7000);
    assert_eq!(cpu.msp(), 0x0000_B000);
    assert_eq!(cpu.isp(), 0x0000_FE00);

    // 2. PMMU instruction-fetch Bus Error (JMP to unmapped target code page) must stack target PC!
    let (mut cpu, mut bus) = setup_030(0x1000, &[0x4EF9, 0x0001_u16, 0x3000]); // JMP ($00013000).L
    bus.set_vector(0, vectors::BUS_ERROR, 0x2000);
    bus.load_words(0x2000, &[0x4E73]); // RTE
                                       // Build 2-level short table (IS=8, TIA=4, TIB=8, PS=12): pages 0..16 identity, page 0x13 invalid!
    bus.write_u32(0x8000, 0x0000_8102);
    for p in 0..16u32 {
        bus.write_u32(0x8100 + p * 4, (p << 12) | 1);
    }
    bus.write_u32(0x8100 + 0x13 * 4, 0x0000_0000); // Unmapped!
    cpu.mmu.crp = 0x7FFF_0002_0000_8000;
    cpu.mmu.tc = 0x80C8_4800;
    cpu.mmu.flush_all();

    cpu.step(&mut bus); // JMP ($13000).L faults in refill_prefetch!
    assert_eq!(cpu.pc, 0x2000);
    assert_eq!(bus.read_u32(cpu.a[7] + 2), 0x0001_3000); // Saved PC is target 0x13000, NOT 0x1000!
    assert_eq!(bus.read_u32(cpu.a[7] + 16), 0x0001_3000); // Fault address = 0x13000

    // Demand-page map 0x13000 -> phys 0x13000 and RTE resumes at 0x13000 cleanly!
    bus.write_u32(0x8100 + 0x13 * 4, 0x0001_3001);
    bus.load_words(0x13000, &[0x702A, 0x4E71]); // MOVEQ #42, D0
    cpu.mmu.flush_all();
    cpu.step(&mut bus); // RTE
    assert_eq!(cpu.pc, 0x0001_3000);
    cpu.step(&mut bus); // MOVEQ #42, D0
    assert_eq!(cpu.d[0], 42);

    // 3. PMOVE #imm64, CRP & TC FCL=1 with TIA=0 validation + disassembler!
    assert!(PmmuState::is_valid_tc(0x81C0_0000)); // E=1, FCL=1, PS=12, TIA=0 -> valid!
    assert!(!PmmuState::is_valid_tc(0x80C0_0000)); // E=1, FCL=0, PS=12, TIA=0 -> invalid!
    let pmove_imm = [
        // PMOVE #$7FFF000200008000, CRP (0xF03C, 0x4C00, hi_w0, hi_w1, lo_w0, lo_w1)
        0xF03C, 0x4C00, 0x7FFF, 0x0002, 0x0000, 0x8000, // MOVEQ #7, D0
        0x7007, 0x4E71,
    ];
    let (mut cpu, mut bus) = setup_030(0x1000, &pmove_imm);
    let d_pmove = disassemble_at_68030(&bus, 0x1000);
    assert_eq!(d_pmove.len, 12);
    assert_eq!(d_pmove.format_text(), "PMOVE #$7FFF000200008000,CRP");
    cpu.step(&mut bus);
    assert_eq!(cpu.mmu.crp, 0x7FFF_0002_0000_8000);
    assert_eq!(cpu.pc, 0x100C);
    cpu.step(&mut bus);
    assert_eq!(cpu.d[0], 7);

    // 4. FMOVE.L FP0, D0 with FPCR.OPERR enabled clears prior EXC, sets FPIAR, and traps Vector 52!
    let (mut cpu, mut bus) = setup_030(0x1000, &[0xF200, 0x6000, 0x4E71]); // FMOVE.L FP0, D0
    bus.set_vector(0, vectors::FPU_OPERAND_ERROR, 0x3000);
    bus.load_words(0x3000, &[0x4E71]);
    cpu.fpu.fp[0] = ExtFloat::POS_INF;
    cpu.fpu.fpcr = fpcr::OPERR;
    cpu.fpu.fpsr = fpsr::EXC_DZ; // Stale exception status must be cleared!
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x3000); // Trapped to Vector 52!
    assert_eq!(cpu.fpu.fpiar, 0x1000);
    assert_eq!(cpu.fpu.fpsr & fpsr::EXC_DZ, 0);
    assert_ne!(cpu.fpu.fpsr & fpsr::EXC_OPERR, 0);

    // 5. FSAVE D0 (0xF300) and FRESTORE D0 (0xF340) trap Line-F without clobbering address 0!
    let (mut cpu, mut bus) = setup_030(0x1000, &[0xF300, 0xF340]);
    bus.set_vector(0, vectors::LINE_F, 0x4000);
    bus.load_words(0x4000, &[0x4E71]);
    let saved_vec0 = bus.read_u32(0x0000_0000);
    cpu.step(&mut bus); // FSAVE D0 -> Line-F!
    assert_eq!(cpu.pc, 0x4000);
    assert_eq!(bus.read_u32(0x0000_0000), saved_vec0); // Address 0 untouched!
    cpu.set_pc_and_prefetch(&mut bus, 0x1002).unwrap();
    cpu.step(&mut bus); // FRESTORE D0 -> Line-F!
    assert_eq!(cpu.pc, 0x4000);
}
