// SPDX-License-Identifier: MIT
//! Comprehensive NEC VR4300i COP0 register, 32-entry dual-page variable-PageMask
//! TLB, 64-bit addressing segments, TLB exceptions, Fastmem invalidation hooks,
//! `Count`/`Compare` PClock/2 timer IRQ, and I-Cache/D-Cache coherency tests.

mod common;

use common::*;
use wasmulator_cpu_mips_vr4300i::cop0::{
    cause, reg as c0, status, AccessType, ExceptionCode, ExceptionVectorKind,
};
use wasmulator_cpu_mips_vr4300i::{sext32, Vr4300Cpu};

#[test]
fn test_cop0_registers_prid_wired_random_and_64bit_access() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // PRId must be NEC VR4300i 0x0000_0B22 and strictly read-only.
    assert_eq!(cpu.cop0().prid(), 0x0000_0B22);
    cpu.set_gpr(1, 0xFFFF_FFFF);
    cpu.set_gpr(2, 8); // Wired = 8
    cpu.set_gpr(3, 0x1234_5678_9ABC_DEF0);

    let prog = [
        mtc0(1, c0::PRID as u32),   // ignored
        mfc0(4, c0::PRID as u32),   // must still be 0x0000_0B22
        mtc0(2, c0::WIRED as u32),  // sets Wired = 8 and resets Random = 31
        mfc0(5, c0::RANDOM as u32), // Random decremented by 1 from 31 on prior cycle -> 30
        dmtc0(3, c0::EPC as u32),   // full 64-bit EPC
        dmfc0(6, c0::EPC as u32),   // full 64-bit readback
        mfc0(7, c0::EPC as u32),    // 32-bit readback sign-extended
        dmtc0(3, c0::ERROR_EPC as u32),
        dmfc0(8, c0::ERROR_EPC as u32),
        mtc0(1, c0::WATCH_LO as u32),
        mfc0(9, c0::WATCH_LO as u32),
        mtc0(1, c0::WATCH_HI as u32),
        mfc0(10, c0::WATCH_HI as u32),
        mtc0(1, c0::PERR as u32),
        mfc0(11, c0::PERR as u32),
        mfc0(12, c0::CACHE_ERR as u32),
    ];
    bus.load_program(0x0400, &prog);
    cpu.step_block(&mut bus, prog.len() as u32);

    assert_eq!(cpu.gpr(4), 0x0000_0B22);
    assert_eq!(cpu.cop0().wired(), 8);
    assert_eq!(cpu.gpr(5), 30);
    assert_eq!(cpu.gpr(6), 0x1234_5678_9ABC_DEF0);
    assert_eq!(cpu.gpr(7), sext32(0x9ABC_DEF0));
    assert_eq!(cpu.gpr(8), 0x1234_5678_9ABC_DEF0);
    assert_eq!(cpu.gpr(9), sext32(0xFFFF_FFFB)); // bit 2 hardwired 0
    assert_eq!(cpu.gpr(10), 0x0000_000F); // bits 3..0 only
    assert_eq!(cpu.gpr(11), 0x0000_00FF); // bits 7..0 only
    assert_eq!(cpu.gpr(12), 0); // CacheErr always 0
}

#[test]
fn test_tlb_all_7_variable_pagemasks_even_odd_and_tlbr_tlbp() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // All 7 VR4300i variable PageMask encodings (4 KiB .. 16 MiB).
    let page_configs: [(u32, u32); 7] = [
        (0x0000_0000, 4 * 1024),
        (0x0000_6000, 16 * 1024),
        (0x0001_E000, 64 * 1024),
        (0x0007_E000, 256 * 1024),
        (0x001F_E000, 1024 * 1024),
        (0x007F_E000, 4 * 1024 * 1024),
        (0x01FF_E000, 16 * 1024 * 1024),
    ];

    for (slot, &(pmask, page_size)) in page_configs.iter().enumerate() {
        let vpn2_base: u64 = 0x1000_0000u64 + (slot as u64) * 0x0400_0000;
        let even_pfn: u32 = 0x0200 + (slot as u32) * 0x2000; // aligned to 32 MiB

        // Align PFN to page_size so masked PFN bits are clean.
        let pfn_align = page_size >> 12;
        let even_pfn = (even_pfn + pfn_align - 1) & !(pfn_align - 1);
        let odd_pfn = even_pfn + pfn_align;

        // Program TLB via COP0 instructions (TLBWI).
        cpu.cop0_mut().write32(c0::INDEX, slot as u32);
        cpu.cop0_mut().write32(c0::PAGE_MASK, pmask);
        cpu.cop0_mut().write64(c0::ENTRY_HI, vpn2_base | 0x05); // ASID = 5
        // EntryLo0/1: PFN<<6 | C=3<<3 | D=1<<2 | V=1<<1 | G=0
        cpu.cop0_mut()
            .write32(c0::ENTRY_LO0, (even_pfn << 6) | (3 << 3) | 0x06);
        cpu.cop0_mut()
            .write32(c0::ENTRY_LO1, (odd_pfn << 6) | (3 << 3) | 0x06);
        bus.load_program(0x0400, &[tlbwi(), tlbp(), tlbr()]);
        cpu.set_pc32(0x8000_0400);
        cpu.step_block(&mut bus, 3);

        // TLBP must hit exact slot index with P=0.
        assert_eq!(cpu.cop0().index(), slot as u32);
        assert_eq!(cpu.cop0().read32(c0::PAGE_MASK), pmask);

        // Translate inside even page (offset 0x123) and odd page (offset page_size + 0x456).
        let even_tr = cpu
            .cop0()
            .translate(vpn2_base + 0x123, AccessType::Load)
            .expect("even page hit");
        assert_eq!(even_tr.paddr, (even_pfn << 12) + 0x123);
        assert!(even_tr.from_tlb);

        let odd_tr = cpu
            .cop0()
            .translate(vpn2_base + u64::from(page_size) + 0x456, AccessType::Store)
            .expect("odd page hit");
        assert_eq!(odd_tr.paddr, (odd_pfn << 12) + 0x456);
    }

    // Fastmem hook must have recorded every TLBWI mutation + ASID change!
    assert!(bus.tlb_changes.len() >= 7);
}

#[test]
fn test_tlb_asid_global_exceptions_and_64bit_segments() {
    let mut bus = TestBus::new(0x20000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // Slot 0: ASID=7, non-global (lo0.G=1, lo1.G=0 -> G = 0!), even page Valid+Clean (D=0), odd Invalid (V=0).
    cpu.cop0_mut().write32(c0::INDEX, 0);
    cpu.cop0_mut().write32(c0::PAGE_MASK, 0);
    cpu.cop0_mut().write64(c0::ENTRY_HI, 0x0000_2000 | 7);
    cpu.cop0_mut()
        .write32(c0::ENTRY_LO0, (0x0005 << 6) | 0x1B); // V=1, D=0, G=1
    cpu.cop0_mut().write32(c0::ENTRY_LO1, (0x0006 << 6) | 0x18); // V=0, D=0, G=0
    cpu.cop0_mut().tlb_write_indexed();

    // Slot 1: Global entry (lo0.G=1 AND lo1.G=1 -> G=1!), Valid+Dirty, mapping 0x0000_4000 -> phys 0x0000_8000.
    cpu.cop0_mut().write32(c0::INDEX, 1);
    cpu.cop0_mut().write64(c0::ENTRY_HI, 0x0000_4000 | 7);
    cpu.cop0_mut()
        .write32(c0::ENTRY_LO0, (0x0008 << 6) | 0x1F); // V=1, D=1, G=1
    cpu.cop0_mut()
        .write32(c0::ENTRY_LO1, (0x0009 << 6) | 0x1F); // V=1, D=1, G=1
    cpu.cop0_mut().tlb_write_indexed();

    // Switch ASID to 7: load from 0x2000 succeeds -> phys 0x5000!
    cpu.cop0_mut().write64(c0::ENTRY_HI, 7);
    bus.write_be32(0x5000, 0xCAFE_BABE);
    cpu.set_gpr(1, 0x0000_2000);
    bus.load_program(0x0400, &[lw(2, 0, 1)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(2), sext32(0xCAFE_BABE));

    // Store to 0x2000 (V=1, D=0) -> TLB Modified exception (ExcCode=1, General vector +0x180)!
    bus.load_program(0x0404, &[sw(2, 0, 1)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0180));
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::TlbModified as u32
    );
    assert_eq!(cpu.cop0().bad_vaddr(), 0x0000_2000);

    // Clear EXL; load from odd page 0x3000 (V=0) -> TLB Invalid (ExcCode=2, General vector +0x180)!
    cpu.cop0_mut().set_status(status::CU0 | status::CU1 | status::FR);
    cpu.set_pc32(0x8000_0408);
    cpu.set_gpr(1, 0x0000_3000);
    bus.load_program(0x0408, &[lw(2, 0, 1)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0180));
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::TlbLoad as u32
    );

    // Switch ASID to 9:
    // - Non-global 0x2000 now misses -> 32-bit TLB Refill vector (+0x000)!
    // - Global 0x4000 STILL hits -> phys 0x8000!
    cpu.cop0_mut().set_status(status::CU0 | status::CU1 | status::FR);
    cpu.cop0_mut().write64(c0::ENTRY_HI, 9);
    let g_hit = cpu
        .cop0()
        .translate(0x0000_4010, AccessType::Load)
        .expect("global hit across ASID");
    assert_eq!(g_hit.paddr, 0x0000_8010);

    cpu.set_pc32(0x8000_0410);
    cpu.set_gpr(1, 0x0000_2000);
    bus.load_program(0x0410, &[lw(2, 0, 1)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0000)); // 32-bit TLB Refill vector!

    // Enable KX=1 (64-bit kernel addressing):
    // - XKPHYS direct mapping 0x9000_0000_0000_5000 -> phys 0x5000!
    // - XUSEG miss -> 64-bit XTLB Refill vector (+0x080)!
    cpu.cop0_mut()
        .set_status(status::CU0 | status::CU1 | status::FR | status::KX);
    let xk = cpu
        .cop0()
        .translate(0x9000_0000_0000_5000, AccessType::Load)
        .expect("XKPHYS hit");
    assert_eq!(xk.paddr, 0x5000);
    assert!(!xk.from_tlb);

    // Invalid XKPHYS with non-zero bits 58..32 raises AdEL.
    let bad_xk = cpu
        .cop0()
        .translate(0x9000_0001_0000_5000, AccessType::Load)
        .unwrap_err();
    assert_eq!(bad_xk.code, ExceptionCode::AddressErrorLoad);

    // XUSEG TLB miss routes to XTLB Refill vector (+0x080).
    let xuseg_miss = cpu
        .cop0()
        .translate(0x0000_0001_0000_2000, AccessType::Load)
        .unwrap_err();
    assert_eq!(xuseg_miss.code, ExceptionCode::TlbLoad);
    assert_eq!(xuseg_miss.vector, ExceptionVectorKind::TlbRefill64);
    cpu.set_pc32(0x8000_0420);
    cpu.set_gpr(1, 0x0000_0001_0000_2000);
    bus.load_program(0x0420, &[lw(2, 0, 1)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0080)); // XTLB Refill vector!
}

#[test]
fn test_count_compare_pclock_div2_timer_irq_and_cache_coherency() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // Enable IE + IM7; set Count=0, Compare=5 (10 PClock cycles until IP7!).
    cpu.cop0_mut()
        .set_status(status::CU0 | status::CU1 | status::FR | status::IE | status::IM7);
    cpu.cop0_mut().write32(c0::COUNT, 0);
    cpu.cop0_mut().write32(c0::COMPARE, 5);

    // Infinite NOP loop at 0x8000_0400.
    let prog = [NOP, NOP, NOP, NOP, NOP, NOP, NOP, NOP, NOP, NOP, NOP, NOP];
    bus.load_program(0x0400, &prog);

    // After 9 cycles: Count == 4 (half=1), IP7 NOT yet pending.
    cpu.step_block(&mut bus, 9);
    assert_eq!(cpu.cop0().count(), 4);
    assert_eq!(cpu.cop0().cause() & cause::IP7, 0);
    assert_eq!(cpu.pc(), sext32(0x8000_0400 + 9 * 4));

    // 10th cycle: Count hits 5 -> IP7 becomes pending!
    cpu.step_block(&mut bus, 1);
    assert_eq!(cpu.cop0().count(), 5);
    assert_ne!(cpu.cop0().cause() & cause::IP7, 0);

    // 11th cycle: interrupt exception is taken -> jumps to 0x8000_0180!
    cpu.step_block(&mut bus, 1);
    assert_eq!(cpu.pc(), sext32(0x8000_0180));
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Interrupt as u32
    );

    // Writing Compare clears IP7.
    cpu.cop0_mut().write32(c0::COMPARE, 50);
    assert_eq!(cpu.cop0().cause() & cause::IP7, 0);

    // Verify `CACHE` I-cache invalidation bumps `icache_epoch` and updates TagLo!
    cpu.reset();
    cpu.set_pc32(0x8000_0500);
    cpu.set_gpr(1, sext32(0x8000_1000));
    cpu.set_gpr(2, 0x0000_1280); // TagLo with valid bit (0x80) + PTag
    let cache_prog = [
        mtc0(2, c0::TAG_LO as u32),
        cache_op(0x08, 0, 1), // I-Cache Index Store Tag -> bumps icache_epoch
        mtc0(0, c0::TAG_LO as u32),
        cache_op(0x04, 0, 1), // I-Cache Index Load Tag -> reloads TagLo
        mfc0(3, c0::TAG_LO as u32),
        cache_op(0x00, 0, 1), // I-Cache Index Invalidate -> bumps icache_epoch
    ];
    bus.load_program(0x0500, &cache_prog);
    cpu.step_block(&mut bus, cache_prog.len() as u32);
    assert_eq!(cpu.gpr(3), 0x0000_1280);
    assert_eq!(cpu.state().icache_epoch, 2);
    assert_eq!(bus.cache_ops.len(), 3);
}

#[test]
fn test_mi_external_irq_bev_vectors_erl_bypass_tlbwr_and_dcache() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();
    cpu.set_pc32(0x8000_0400);

    // 1. ERL=1 bypasses TLB for KUSEG (1:1 physical) and ERET restores ErrorEPC!
    cpu.cop0_mut()
        .set_status(status::CU0 | status::CU1 | status::FR | status::ERL);
    let kuseg_erl = cpu
        .cop0()
        .translate(0x0000_3456, AccessType::Load)
        .expect("ERL=1 KUSEG 1:1 bypass");
    assert_eq!(kuseg_erl.paddr, 0x0000_3456);
    assert!(!kuseg_erl.from_tlb);
    assert!(!kuseg_erl.cached);

    cpu.cop0_mut().set_error_epc(sext32(0x8000_0800));
    bus.load_program(0x0400, &[eret()]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0800));
    assert_eq!(cpu.cop0().status() & status::ERL, 0);

    // 2. BEV=1 + external MI IRQ (IP2 = bit 2) jumps to bootstrap vector 0xBFC0_0380!
    cpu.cop0_mut()
        .set_status(status::CU0 | status::CU1 | status::FR | status::BEV | status::IE | status::IM2);
    bus.ext_irq = 1 << 2; // IP2 (RCP MI interrupt)
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0xBFC0_0380));
    assert_ne!(cpu.cop0().cause() & cause::IP2, 0);
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::Interrupt as u32
    );

    // 3. TLBWR writes slot at Random (>= Wired) and notifies bus.on_tlb_change!
    bus.ext_irq = 0;
    bus.tlb_changes.clear();
    cpu.cop0_mut().set_status(status::CU0 | status::CU1 | status::FR);
    cpu.cop0_mut().write32(c0::WIRED, 20); // resets Random = 31
    cpu.cop0_mut().write32(c0::PAGE_MASK, 0);
    cpu.cop0_mut().write64(c0::ENTRY_HI, 0x0001_0000);
    cpu.cop0_mut().write32(c0::ENTRY_LO0, (0x000A << 6) | 0x1F);
    cpu.cop0_mut().write32(c0::ENTRY_LO1, (0x000B << 6) | 0x1F);
    cpu.set_pc32(0x8000_0500);
    bus.load_program(0x0500, &[tlbwr(), tlbp()]);
    cpu.step_block(&mut bus, 2);
    assert!(cpu.cop0().index() >= 20 && cpu.cop0().index() < 32);
    assert_eq!(bus.tlb_changes.len(), 1);

    // 4. D-Cache Index Store Tag / Load Tag round-trip!
    cpu.set_pc32(0x8000_0600);
    cpu.set_gpr(1, sext32(0x8000_0200));
    cpu.set_gpr(2, 0x0000_24C0); // dirty valid state (0xC0)
    bus.load_program(
        0x0600,
        &[
            mtc0(2, c0::TAG_LO as u32),
            cache_op(0x09, 0, 1), // D-Cache Index Store Tag
            mtc0(0, c0::TAG_LO as u32),
            cache_op(0x05, 0, 1), // D-Cache Index Load Tag
            mfc0(3, c0::TAG_LO as u32),
            cache_op(0x01, 0, 1), // D-Cache Index Writeback Invalidate
        ],
    );
    cpu.step_block(&mut bus, 6);
    assert_eq!(cpu.gpr(3), 0x0000_24C0);
}

#[test]
fn test_cop0_reset_values_epc_error_epc_and_unmapped_tlb_refill() {
    use wasmulator_cpu_mips_vr4300i::cop0::{TlbEntry, TLB_ENTRIES};

    let mut bus = TestBus::new(0x10000);
    let mut cpu = Vr4300Cpu::new();

    // 1. Hardware reset register values: EPC & ErrorEPC = u64::MAX, cold-boot Status = 0x3400_0000, Cause = 0.
    assert_eq!(cpu.cop0().epc(), u64::MAX);
    assert_eq!(cpu.cop0().error_epc(), u64::MAX);
    assert_eq!(cpu.cop0().status(), 0x3400_0000);
    assert_eq!(cpu.cop0().cause(), 0);
    assert_eq!(cpu.cop0().tlb.len(), TLB_ENTRIES);
    for (i, entry) in cpu.cop0().tlb.iter().enumerate() {
        assert_eq!(*entry, TlbEntry::UNMAPPED, "TLB slot {i} must start UNMAPPED");
    }

    // TLBR on slot 0 must read back unmapped KSEG0 EntryHi (R=3, VPN2=0xFF_8000_0000, ASID=0).
    cpu.cop0_mut().write32(c0::INDEX, 0);
    cpu.cop0_mut().tlb_read();
    assert_eq!(cpu.cop0().read64(c0::ENTRY_HI), 0xC000_00FF_8000_0000);
    assert_eq!(cpu.cop0().read32(c0::ENTRY_LO0), 0);
    assert_eq!(cpu.cop0().read32(c0::ENTRY_LO1), 0);
    assert_eq!(cpu.cop0().read32(c0::PAGE_MASK), 0);

    // TLBP for 0x0000_0000 must miss (Index.P bit 31 set).
    cpu.cop0_mut().write64(c0::ENTRY_HI, 0);
    cpu.cop0_mut().tlb_probe();
    assert_ne!(cpu.cop0().index() & 0x8000_0000, 0);

    // 2. Unmapped KUSEG 0x0000_0010 read/write with UX=0, KX=0 -> 32-bit TLB Refill (+0x000), NOT +0x180!
    cpu.set_pc32(0x8000_0400);
    cpu.set_gpr(1, 0x0000_0010);
    bus.load_program(0x0400, &[lw(2, 0, 1), sw(2, 0, 1)]);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0000), "unmapped 0x10 read must jump to TLB Refill +0x000");
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::TlbLoad as u32
    );
    assert_eq!(cpu.cop0().bad_vaddr(), 0x0000_0010);

    cpu.cop0_mut().set_status(0x3400_0000);
    cpu.set_pc32(0x8000_0404);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0000), "unmapped 0x10 write must jump to TLB Refill +0x000");
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::TlbStore as u32
    );
    assert_eq!(cpu.cop0().bad_vaddr(), 0x0000_0010);

    // 3. With 64-bit addressing enabled (KX=1 in Kernel mode), unmapped 0x0000_0010 read/write -> XTLB Refill (+0x080)!
    cpu.cop0_mut().set_status(0x3400_0000 | status::KX);
    cpu.set_pc32(0x8000_0400);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0080), "KX=1 unmapped 0x10 read must jump to XTLB Refill +0x080");
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::TlbLoad as u32
    );

    cpu.cop0_mut().set_status(0x3400_0000 | status::KX);
    cpu.set_pc32(0x8000_0404);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), sext32(0x8000_0080), "KX=1 unmapped 0x10 write must jump to XTLB Refill +0x080");
    assert_eq!(
        (cpu.cop0().cause() & cause::EXC_CODE_MASK) >> 2,
        ExceptionCode::TlbStore as u32
    );

    // 4. Direct translate check in User mode (KSU=2) with UX=1 -> TlbRefill64 (+0x080)!
    cpu.cop0_mut().set_status(status::KSU_MASK & (2 << 3) | status::UX);
    let err_r = cpu.cop0().translate(0x0000_0010, AccessType::Load).unwrap_err();
    assert_eq!(err_r.code, ExceptionCode::TlbLoad);
    assert_eq!(err_r.vector, ExceptionVectorKind::TlbRefill64);
    let err_w = cpu.cop0().translate(0x0000_0010, AccessType::Store).unwrap_err();
    assert_eq!(err_w.code, ExceptionCode::TlbStore);
    assert_eq!(err_w.vector, ExceptionVectorKind::TlbRefill64);
}
