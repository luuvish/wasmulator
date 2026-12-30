// SPDX-License-Identifier: MIT
//! Store Queues (`SQ0`/`SQ1`), ITLB/UTLB MMU, `8 KiB` OC RAM, TMU, DMAC, INTC,
//! CCN/BSC/SCIF, and guest-only `serde` SaveState tests.

use wasmulator_cpu_sh4::{
    ccr_bit, expevt, intevt, mmucr_bit, sr_bit, BusSh4, CpuSh4, InterpreterExecutor,
    SH4_PVR_DREAMCAST,
};

struct PeriphTestBus {
    ram: Vec<u8>,
    sq_bursts: Vec<(u32, [u8; 32])>,
    tlb_epochs: Vec<u64>,
    scif_tx: Vec<u8>,
    ext_irl: u8,
    nmi: bool,
    pdtra_override: Option<u16>,
    ext_dmac_log: Vec<(u8, u32, u32, u32)>,
}

impl PeriphTestBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            sq_bursts: Vec::new(),
            tlb_epochs: Vec::new(),
            scif_tx: Vec::new(),
            ext_irl: 0,
            nmi: false,
            pdtra_override: None,
            ext_dmac_log: Vec::new(),
        }
    }

    fn load_code(&mut self, paddr: u32, ops: &[u16]) {
        for (i, &op) in ops.iter().enumerate() {
            let off = (paddr as usize) + i * 2;
            self.ram[off..off + 2].copy_from_slice(&op.to_le_bytes());
        }
    }

    fn put_u32(&mut self, paddr: u32, val: u32) {
        let o = paddr as usize;
        self.ram[o..o + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn get_u32(&self, paddr: u32) -> u32 {
        let o = paddr as usize;
        u32::from_le_bytes(self.ram[o..o + 4].try_into().unwrap())
    }
}

impl BusSh4 for PeriphTestBus {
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
    fn write_store_queue(&mut self, paddr: u32, data: &[u8; 32]) {
        self.sq_bursts.push((paddr, *data));
    }
    fn external_irl(&self) -> u8 {
        self.ext_irl
    }
    fn nmi_pending(&self) -> bool {
        self.nmi
    }
    fn on_tlb_change(&mut self, tlb_epoch: u64) {
        self.tlb_epochs.push(tlb_epoch);
    }
    fn on_scif_tx(&mut self, byte: u8) {
        self.scif_tx.push(byte);
    }
    fn read_pdtra(&mut self) -> Option<u16> {
        self.pdtra_override
    }
    fn on_dmac_transfer(&mut self, ch: u8, sar: u32, dar: u32, bytes: u32) -> bool {
        self.ext_dmac_log.push((ch, sar, dar, bytes));
        true
    }
}

#[test]
fn test_store_queues_sq0_sq1_burst_flushes() {
    let mut bus = PeriphTestBus::new(0x10000);
    // Program writes QACR0 = 0x10 (TA 0x1000_0000), QACR1 = 0x04 (VRAM 0x0400_0000),
    // fills SQ0 & SQ1 with distinctive 32-bit words, and flushes both via PREF @Rn.
    let ops: [u16; 12] = [
        0x2122, // MOV.L R2, @R1    (QACR0 = 0x10)
        0x2342, // MOV.L R4, @R3    (QACR1 = 0x04)
        0x1560, // MOV.L R6, @(0, R5)   -> SQ0[0..4]
        0x1577, // MOV.L R7, @(28, R5)  -> SQ0[28..32]
        0x0583, // PREF @R5             -> flush SQ0 to 0x1000_0100!
        0x1860, // MOV.L R6, @(0, R8)   -> SQ1[0..4]
        0x1891, // MOV.L R9, @(4, R8)   -> SQ1[4..8]
        0x0883, // PREF @R8             -> flush SQ1 to 0x0400_0220!
        0x0009, 0x0009, 0x0009, 0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_sr(sr_bit::MD);
    cpu.set_pc(0x8000_1000);
    cpu.set_gpr(1, 0xFF00_0038); // QACR0
    cpu.set_gpr(2, 0x10);
    cpu.set_gpr(3, 0xFF00_003C); // QACR1
    cpu.set_gpr(4, 0x04);
    cpu.set_gpr(5, 0xE000_0100); // SQ0 (bit 5 == 0), offset 0x100
    cpu.set_gpr(6, 0xA1B2_C3D4);
    cpu.set_gpr(7, 0x5566_7788);
    cpu.set_gpr(8, 0xE000_0220); // SQ1 (bit 5 == 1), offset 0x220
    cpu.set_gpr(9, 0xDEAD_FACE);

    for _ in 0..8 {
        cpu.step(&mut bus);
    }

    assert_eq!(bus.sq_bursts.len(), 2);
    assert_eq!(bus.sq_bursts[0].0, 0x1000_0100);
    assert_eq!(
        u32::from_le_bytes(bus.sq_bursts[0].1[0..4].try_into().unwrap()),
        0xA1B2_C3D4
    );
    assert_eq!(
        u32::from_le_bytes(bus.sq_bursts[0].1[28..32].try_into().unwrap()),
        0x5566_7788
    );

    assert_eq!(bus.sq_bursts[1].0, 0x0400_0220);
    assert_eq!(
        u32::from_le_bytes(bus.sq_bursts[1].1[0..4].try_into().unwrap()),
        0xA1B2_C3D4
    );
    assert_eq!(
        u32::from_le_bytes(bus.sq_bursts[1].1[4..8].try_into().unwrap()),
        0xDEAD_FACE
    );
}

#[test]
fn test_mmu_itlb_utlb_page_sizes_asid_faults_and_ldtlb() {
    let mut bus = PeriphTestBus::new(0x20000);
    // Place physical data at 0x0001_2340 and physical code at 0x0001_4000
    bus.put_u32(0x12340, 0xCAFE_1234);
    bus.load_code(
        0x14000,
        &[
            0xE042, // MOV #0x42, R0
            0x0009, // NOP
        ],
    );

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_sr(sr_bit::MD);
    cpu.set_vbr(0x8000_4000);

    // Program UTLB entry 0 via LDTLB:
    //   VPN = 0x1000_2000, ASID = 5 -> PPN = 0x0001_2000, 4 KiB (SZ=1 -> bit4=1), V=1 (bit8),
    //   PR=3 (all RW: bits 6:5 = 11), D=0 (initially clean -> write triggers Initial Page Write 0x080!)
    let setup_ops: [u16; 6] = [
        0x2122, // MOV.L R2, @R1  (PTEH)
        0x2342, // MOV.L R4, @R3  (PTEL)
        0x0038, // LDTLB          -> loads UTLB[0], bumps tlb_epoch, calls on_tlb_change!
        0x2562, // MOV.L R6, @R5  (MMUCR = AT=1)
        0x6872, // MOV.L @R7, R8  (read via UTLB!)
        0x2782, // MOV.L R8, @R7  (write to D=0 page -> Initial Page Write 0x080!)
    ];
    bus.load_code(0x1000, &setup_ops);

    cpu.set_pc(0x8000_1000);
    cpu.set_gpr(1, 0xFF00_0000); // PTEH
    cpu.set_gpr(2, 0x1000_2000 | 5); // VPN + ASID=5
    cpu.set_gpr(3, 0xFF00_0004); // PTEL
    cpu.set_gpr(4, 0x0001_2000 | (1 << 8) | (3 << 5) | (1 << 4)); // PPN, V=1, PR=3, SZ=4K, D=0
    cpu.set_gpr(5, 0xFF00_0010); // MMUCR
    cpu.set_gpr(6, mmucr_bit::AT);
    cpu.set_gpr(7, 0x1000_2340); // Virtual address -> PPN 0x12000 + 0x340 = 0x12340

    for _ in 0..5 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.gpr(8), 0xCAFE_1234);
    assert!(bus.tlb_epochs.len() >= 2); // LDTLB + MMUCR.AT

    // Step 6: write to D=0 page -> Initial Page Write (`0x080` at VBR + 0x100)
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_4100);
    assert_eq!(cpu.mmu().expevt, expevt::INITIAL_PAGE_WRITE);
    assert_eq!(cpu.mmu().tea, 0x1000_2340);

    // Map code page at VPN 0x2000_0000 (64 KiB, SZ=2 -> bit7=1, SH=1, V=1, PR=3, D=1) -> PPN 0x0001_0000
    // so PC = 0x2000_4000 fetches from 0x14000 and refills ITLB automatically!
    cpu.set_sr(sr_bit::MD);
    cpu.mmu_mut().pteh = 0x2000_0000 | 99;
    cpu.mmu_mut().ptel = 0x0001_0000 | (1 << 8) | (1 << 7) | (3 << 5) | (1 << 2) | (1 << 1);
    cpu.mmu_mut().mmucr = mmucr_bit::AT | (1 << mmucr_bit::URC_SHIFT);
    cpu.mmu_mut().ldtlb();

    // Switch ASID to 12: SH=1 entry still hits, and ITLB refills on fetch!
    cpu.mmu_mut().write_pteh(12);
    cpu.set_pc(0x2000_4000);
    cpu.step(&mut bus);
    assert_eq!(cpu.gpr(0), 0x42);
    assert!(cpu.mmu().itlb[0].valid);
    assert_eq!(cpu.mmu().itlb[0].vpn, 0x2000_0000);

    // Unmapped address -> DTLB Miss Load (`0x040` -> VBR + 0x400!)
    bus.load_code(0x14002, &[0x6972]); // MOV.L @R7, R9 (R7=0x1000_2340, ASID=12 != 5 -> MISS!)
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_4400);
    assert_eq!(cpu.mmu().expevt, expevt::TLB_MISS_LOAD);
    assert_eq!(cpu.mmu().tea, 0x1000_2340);

    // MMUCR.TI = 1 invalidates all ITLB & UTLB entries
    let prev_epoch = cpu.mmu().tlb_epoch;
    cpu.mmu_mut().write_mmucr(mmucr_bit::TI);
    assert!(cpu.mmu().tlb_epoch > prev_epoch);
    assert!(!cpu.mmu().itlb[0].valid);
    assert!(!cpu.mmu().utlb[0].valid);
}

#[test]
fn test_oc_ram_8kib_mode() {
    let mut bus = PeriphTestBus::new(0x10000);
    let ops: [u16; 8] = [
        0x2122, // MOV.L R2, @R1 (CCR = ORA=1 | OCE=1)
        0x2342, // MOV.L R4, @R3 (write 0x1234_5678 to OC RAM 0x7C00_0100)
        0x6652, // MOV.L @R5, R6 (read mirrored OC RAM 0x7C00_2100 == +8 KiB!)
        0x2740, // MOV.B R4, @R7 (write 0x78 to 0x7C00_1FFF)
        0x6870, // MOV.B @R7, R8 (read back 0x78)
        0x0009, 0x0009, 0x0009,
    ];
    bus.load_code(0x1000, &ops);

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_sr(sr_bit::MD);
    cpu.set_pc(0x8000_1000);
    cpu.set_gpr(1, 0xFF00_001C); // CCR
    cpu.set_gpr(2, ccr_bit::ORA | ccr_bit::OCE);
    cpu.set_gpr(3, 0x7C00_0100);
    cpu.set_gpr(4, 0x1234_5678);
    cpu.set_gpr(5, 0x7C00_2100); // 8 KiB mirror!
    cpu.set_gpr(7, 0x7C00_1FFF);

    for _ in 0..5 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(6), 0x1234_5678);
    assert_eq!(cpu.gpr(8), 0x78);
    assert_eq!(cpu.mmu().oc_ram[0x1FFF], 0x78);
}

#[test]
fn test_tmu_dmac_intc_scif_ccn_and_sleep_wakeup() {
    let mut bus = PeriphTestBus::new(0x10000);
    bus.pdtra_override = Some(0x0123);

    // Prepare source buffer for DMAC Ch0 auto-request 4-byte copy (16 bytes: 0x3000 -> 0x3100)
    for i in 0..4u32 {
        bus.put_u32(0x3000 + i * 4, 0xAABB_0000 + i);
    }

    // Program:
    //  1. Read PVR (0xFF00_0030) -> R10
    //  2. Write "DC" to SCIF TX (0xFFE8_000C)
    //  3. Configure INTC IPRA = 0x5000 (TMU0 prio = 5), TMU0 TCOR = 1, TCNT = 1, TCR = UNIE (0x20), TSTR = 1
    //  4. Execute SLEEP -> wakes when TMU0 underflows and vectors to VBR + 0x600!
    let ops: [u16; 10] = [
        0x6A12, // MOV.L @R1, R10   (read PVR)
        0x2230, // MOV.B R3, @R2    (SCFTDR2 = 'D')
        0x2240, // MOV.B R4, @R2    (SCFTDR2 = 'C')
        0x001B, // SLEEP
        0x0009, 0x0009, 0x0009, 0x0009, 0x0009, 0x0009,
    ];
    bus.load_code(0x1000, &ops);
    // Interrupt handler at VBR + 0x600 = 0x8000_5600
    bus.load_code(0x5600, &[0xE077, 0x0009]);

    let mut cpu = CpuSh4::new();
    cpu.set_sr(sr_bit::MD | (3 << sr_bit::IMASK_SHIFT)); // IMASK = 3, BL = 0
    cpu.set_vbr(0x8000_5000);
    cpu.set_pc(0x8000_1000);
    cpu.set_gpr(1, 0xFF00_0030);
    cpu.set_gpr(2, 0xFFE8_000C);
    cpu.set_gpr(3, b'D' as u32);
    cpu.set_gpr(4, b'C' as u32);

    // Configure TMU0 directly via registers: TCNT=2, TCOR=2, TPSC=0 (16 cycles/tick), UNIE=1, prio=5
    cpu.periph_mut().intc.ipra = 0x5000;
    cpu.periph_mut().tmu.channels[0].tcor = 2;
    cpu.periph_mut().tmu.channels[0].tcnt = 2;
    cpu.periph_mut().tmu.channels[0].tcr = 0x0020; // UNIE, TPSC=0
    cpu.periph_mut().tmu.tstr = 1;

    // Run 60 cycles -> executes PVR read, SCIF TX, SLEEP, skips idle cycles until TMU0 underflow (48 cyc),
    // enters VBR + 0x600 with INTEVT = 0x400, executes MOV #0x77, R0!
    cpu.step_block(&mut bus, 60);

    assert_eq!(cpu.gpr(10), SH4_PVR_DREAMCAST);
    assert_eq!(bus.scif_tx, b"DC");
    assert_eq!(cpu.mmu().intevt, intevt::TMU0_TUNI);
    assert_eq!(cpu.gpr(0), 0x77);
    assert!(!cpu.sleeping());

    // Now test DMAC Ch0 auto-request memory-to-memory transfer via on-chip writes
    let dmac_ops: [u16; 6] = [
        0x2122, // SAR0 = 0x8000_3000
        0x2342, // DAR0 = 0x8000_3100
        0x2562, // DMATCR0 = 4 (4 x 4 bytes = 16 bytes)
        0x2782, // CHCR0 = DE(1) | IE(4) | TS=3(4B: 0x30) | RS=4(auto: 0x400) | SM=1(0x1000) | DM=1(0x4000)
        0x29A2, // DMAOR = DME(1)
        0x0009,
    ];
    bus.load_code(0x1100, &dmac_ops);
    cpu.set_sr(sr_bit::MD | sr_bit::BL);
    cpu.set_pc(0x8000_1100);
    cpu.set_gpr(1, 0xFFA0_0000);
    cpu.set_gpr(2, 0x8000_3000);
    cpu.set_gpr(3, 0xFFA0_0004);
    cpu.set_gpr(4, 0x8000_3100);
    cpu.set_gpr(5, 0xFFA0_0008);
    cpu.set_gpr(6, 4);
    cpu.set_gpr(7, 0xFFA0_000C);
    cpu.set_gpr(8, 0x0000_5435); // DM=1, SM=1, RS=4(auto), TS=3(4B), IE=1, DE=1
    cpu.set_gpr(9, 0xFFA0_0040);
    cpu.set_gpr(10, 1); // DME=1

    for _ in 0..5 {
        cpu.step(&mut bus);
    }
    for i in 0..4u32 {
        assert_eq!(bus.get_u32(0x3100 + i * 4), 0xAABB_0000 + i);
    }
    assert_eq!(cpu.periph().dmac.channels[0].dmatcr, 0);
    assert!(cpu.periph().dmac.channels[0].irq_pending());

    // INTC priority arbitration: external IRL 11 (`0x280`) beats TMU0 (prio 5) and DMAC (prio 7)!
    cpu.periph_mut().intc.iprc = 0x0700; // DMAC prio 7
    bus.ext_irl = 11;
    let best = cpu.periph().intc.highest_pending_irq(
        &cpu.periph().tmu,
        &cpu.periph().dmac,
        &cpu.periph().scif,
        bus.ext_irl,
        false,
    );
    assert_eq!(best, Some((11, intevt::irl(11))));
    assert_eq!(intevt::irl(11), 0x280);
    assert_eq!(intevt::irl(15), 0x200);
    assert_eq!(intevt::irl(6), 0x320);

    // BSC PDTRA override, SCIF RX FIFO, external-DREQ DMAC hook, and CCR.ICI icache_epoch
    cpu.periph_mut().scif.push_rx(0x41);
    cpu.periph_mut().scif.push_rx(0x42);
    let extra_ops: [u16; 8] = [
        0x6111, // MOV.W @R1, R1 (read PDTRA 0xFF80_0030 -> 0x0123)
        0x6320, // MOV.B @R2, R3 (pop SCFRDR2 -> 0x41)
        0x6420, // MOV.B @R2, R4 (pop SCFRDR2 -> 0x42)
        0x2562, // MOV.L R6, @R5 (CCR = ICI -> bumps icache_epoch)
        0x2782, // MOV.L R8, @R7 (DMAC CHCR2 external DREQ -> calls on_dmac_transfer!)
        0x0009, 0x0009, 0x0009,
    ];
    bus.load_code(0x1300, &extra_ops);
    let prev_ic = cpu.state().icache_epoch;
    cpu.set_sr(sr_bit::MD | sr_bit::BL);
    cpu.set_pc(0x8000_1300);
    cpu.set_gpr(1, 0xFF80_0030);
    cpu.set_gpr(2, 0xFFE8_0014);
    cpu.set_gpr(5, 0xFF00_001C);
    cpu.set_gpr(6, ccr_bit::ICI);
    cpu.periph_mut().dmac.channels[2].sar = 0x0C00_1000;
    cpu.periph_mut().dmac.channels[2].dar = 0x1000_0000;
    cpu.periph_mut().dmac.channels[2].dmatcr = 16; // 16 x 32B = 512 bytes
    cpu.set_gpr(7, 0xFFA0_002C); // CHCR2
    cpu.set_gpr(8, 0x0000_1241); // SM=1, RS=2 (ext DREQ), TS=4 (32B), DE=1
    for _ in 0..5 {
        cpu.step(&mut bus);
    }
    assert_eq!(cpu.gpr(1), 0x0123);
    assert_eq!(cpu.gpr(3), 0x41);
    assert_eq!(cpu.gpr(4), 0x42);
    assert_eq!(cpu.state().icache_epoch, prev_ic + 1);
    assert_eq!(bus.ext_dmac_log, vec![(2, 0x0C00_1000, 0x1000_0000, 512)]);
    assert_eq!(cpu.periph().dmac.channels[2].dmatcr, 0);
}

#[test]
fn test_mmu_direct_arrays_1k_1m_pages_and_sqmd_user_guard() {
    let mut bus = PeriphTestBus::new(0x120000);
    bus.put_u32(0x100124, 0x9988_7766);
    bus.put_u32(0x000420, 0x1122_3344);

    let mut cpu = CpuSh4::with_executor(InterpreterExecutor);
    cpu.set_sr(sr_bit::MD);
    cpu.set_vbr(0x8000_4000);

    // Write UTLB entry 3 via memory-mapped UTLB arrays (0xF600_0300 / 0xF700_0300):
    //   1 MiB page (SZ=3: bit7=1 | bit4=1), VPN=0x3000_0000 -> PPN=0x0010_0000, V=1, D=1, PR=3, SH=1
    // Write UTLB entry 4: 1 KiB page (SZ=0), VPN=0x4000_0400 -> PPN=0x0000_0400, V=1, D=1, PR=3, SH=1
    let ops: [u16; 12] = [
        0x2122, // UTLB[3] addr array
        0x2342, // UTLB[3] data array 1
        0x2562, // UTLB[4] addr array
        0x2782, // UTLB[4] data array 1
        0x29A2, // MMUCR = AT=1 | SQMD=1
        0x6BB2, // MOV.L @R11, R11 (1 MiB read: 0x3000_0124 -> 0x0010_0124)
        0x6CC2, // MOV.L @R12, R12 (1 KiB read: 0x4000_0420 -> 0x0000_0420)
        // Associative UTLB invalidation on VPN 0x4000_0400 (0xF600_0080 with V=0)
        0x2DE2,
        0x0009, 0x0009, 0x0009, 0x0009,
    ];
    bus.load_code(0x1000, &ops);
    cpu.set_pc(0x8000_1000);
    cpu.set_gpr(1, 0xF600_0300);
    cpu.set_gpr(2, 0x3000_0000 | (1 << 9) | (1 << 8));
    cpu.set_gpr(3, 0xF700_0300);
    cpu.set_gpr(4, 0x0010_0000 | (1 << 8) | (1 << 7) | (3 << 5) | (1 << 4) | (1 << 2) | (1 << 1));
    cpu.set_gpr(5, 0xF600_0400);
    cpu.set_gpr(6, 0x4000_0400 | (1 << 9) | (1 << 8));
    cpu.set_gpr(7, 0xF700_0400);
    cpu.set_gpr(8, 0x0000_0400 | (1 << 8) | (3 << 5) | (1 << 2) | (1 << 1));
    cpu.set_gpr(9, 0xFF00_0010);
    cpu.set_gpr(10, mmucr_bit::AT | mmucr_bit::SQMD);
    cpu.set_gpr(11, 0x3000_0124);
    cpu.set_gpr(12, 0x4000_0420);
    cpu.set_gpr(13, 0xF600_0080); // Associative write bit A=0x80
    cpu.set_gpr(14, 0x4000_0400); // V=0 invalidates matching UTLB[4]!

    for _ in 0..8 {
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.gpr(11), 0x9988_7766);
    assert_eq!(cpu.gpr(12), 0x1122_3344);
    assert!(!cpu.mmu().utlb[4].valid);
    assert!(cpu.mmu().utlb[3].valid);

    // User mode SQ write with SQMD=1 raises Address Error Store (`0x100`)!
    bus.load_code(0x100200, &[0x2102]); // MOV.L R0, @R1 (at virtual 0x3000_0200 -> 1 MiB mapped user code!)
    cpu.set_sr(0); // MD=0 (User mode), BL=0
    cpu.set_pc(0x3000_0200);
    cpu.set_gpr(0, 0x1234);
    cpu.set_gpr(1, 0xE000_0000);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x8000_4100);
    assert_eq!(cpu.mmu().expevt, expevt::ADDR_ERROR_STORE);
}

#[cfg(feature = "serde")]
#[test]
fn test_guest_only_serde_savestate_roundtrip() {
    let mut cpu = CpuSh4::new();
    cpu.set_gpr(0, 0x1111_2222);
    cpu.set_gpr_bank(3, 0x3333_4444);
    cpu.fpu_mut().set_fr_f32(5, 12.5);
    cpu.fpu_mut().set_xf_f32(9, -4.25);
    cpu.mmu_mut().oc_ram[4095] = 0xAB;
    cpu.mmu_mut().sq[1][12] = 0xCD;
    cpu.mmu_mut().pteh = 0x1234_5007;
    cpu.mmu_mut().ptel = 0x0010_0175;
    cpu.mmu_mut().ldtlb();

    let json = serde_json::to_string(&cpu).expect("serialize CpuSh4");
    let restored: CpuSh4 = serde_json::from_str(&json).expect("deserialize CpuSh4");
    assert_eq!(cpu, restored);
    assert_eq!(restored.mmu().oc_ram[4095], 0xAB);
    assert_eq!(restored.mmu().sq[1][12], 0xCD);
    assert!(restored.mmu().utlb[0].valid);
}
