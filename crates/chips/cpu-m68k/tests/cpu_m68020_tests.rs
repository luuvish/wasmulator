// SPDX-License-Identifier: MIT
//! Motorola MC68020 / MC68EC020 (Amiga 1200 AGA) architecture profile unit tests:
//! - Full 32-bit 68020 ISA (`BF*`, 32-bit `MUL*/DIV*`, `EXTB.L`, `PACK`/`UNPK`, `CAS`/`CAS2`,
//!   `CHK2`/`CMP2`, `CALLM`/`RTM`, scaled index & memory-indirect EA, unaligned data accesses)
//! - `VBR` + 256B I-cache `CACR` (D-cache bits masked out so Kickstart 3.x detects MC68020)
//! - Clean Line-F (`Vector #11`) trapping for both PMMU (`0xF0xx`) and FPU (`0xF2xx`) opcodes
//! - `CpuM68k020Core` (`Mc68000` / `Mc68020`) runtime switching, `disassemble_at_68020`, and
//!   SaveState round-trips.

use wasmulator_cpu_m68k::{
    cacr, disassemble, disassemble_at_68020, sr, vectors, BusM68k, CpuM68k, CpuM68k020Core,
    M68kArch, Mc68020, OpKind,
};

struct Bus32 {
    mem: Vec<u8>,
    cache_inval_log: Vec<u32>,
    mmu_inval_count: u32,
}

impl Bus32 {
    fn new(size: usize) -> Self {
        Self {
            mem: vec![0u8; size],
            cache_inval_log: Vec::new(),
            mmu_inval_count: 0,
        }
    }

    fn write_u16(&mut self, addr: u32, val: u16) {
        let a = addr as usize;
        let b = val.to_be_bytes();
        self.mem[a] = b[0];
        self.mem[a + 1] = b[1];
    }

    fn write_u32(&mut self, addr: u32, val: u32) {
        let a = addr as usize;
        let b = val.to_be_bytes();
        self.mem[a..a + 4].copy_from_slice(&b);
    }

    fn read_u16(&self, addr: u32) -> u16 {
        let a = addr as usize;
        u16::from_be_bytes([self.mem[a], self.mem[a + 1]])
    }

    fn read_u32(&self, addr: u32) -> u32 {
        let a = addr as usize;
        u32::from_be_bytes([
            self.mem[a],
            self.mem[a + 1],
            self.mem[a + 2],
            self.mem[a + 3],
        ])
    }

    fn load_words(&mut self, base: u32, words: &[u16]) {
        for (i, &w) in words.iter().enumerate() {
            self.write_u16(base + (i as u32) * 2, w);
        }
    }
}

impl BusM68k for Bus32 {
    fn read8(&mut self, addr: u32) -> u8 {
        self.mem.get(addr as usize).copied().unwrap_or(0xFF)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let hi = self.read8(addr);
        let lo = self.read8(addr.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    fn write8(&mut self, addr: u32, val: u8) {
        if let Some(slot) = self.mem.get_mut(addr as usize) {
            *slot = val;
        }
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.write8(addr, hi);
        self.write8(addr.wrapping_add(1), lo);
    }

    fn peek8(&self, addr: u32) -> u8 {
        self.mem.get(addr as usize).copied().unwrap_or(0xFF)
    }

    fn on_mmu_invalidate(&mut self) {
        self.mmu_inval_count += 1;
    }

    fn on_cache_invalidate(&mut self, cacr_written: u32) {
        self.cache_inval_log.push(cacr_written);
    }
}

fn setup_020(pc: u32, words: &[u16]) -> (CpuM68k<Mc68020>, Bus32) {
    let mut bus = Bus32::new(64 * 1024);
    bus.write_u32(0x0000, 0x0000_F000); // Initial SSP
    bus.write_u32(0x0004, pc); // Initial PC
    bus.load_words(pc, words);
    let mut cpu = CpuM68k::new_68020();
    cpu.reset(&mut bus);
    (cpu, bus)
}

#[test]
fn mc68020_arch_constants_vbr_cacr_and_line_f_traps() {
    const {
        assert!(Mc68020::ADDR_MASK == 0xFFFF_FFFF);
        assert!(Mc68020::SR_MASK == sr::MASK_68020);
        assert!(Mc68020::MOVE_FROM_SR_PRIVILEGED);
        assert!(!Mc68020::STRICT_DATA_ALIGNMENT);
        assert!(Mc68020::IS_68030);
        assert!(!Mc68020::HAS_PMMU);
        assert!(!Mc68020::HAS_FPU);
        assert!(!Mc68020::HAS_DCACHE);
        assert!(Mc68020::HAS_CALLM_RTM);
        assert!(Mc68020::CACR_STORED_MASK == (cacr::EI | cacr::FI));
    }
    assert_eq!(Mc68020::NAME, "MC68020");

    // Program:
    // 1. MOVEC D0, VBR  (sets VBR = $4000)
    // 2. MOVEC D1, CACR (writes ED|DBE|WA|CI|EI -> MC68020 masks out D-cache bits, leaving EI only!)
    // 3. MOVEC CACR, D2 (reads back CACR == EI only, matching Kickstart 3.x 68020 detection!)
    // 4. PMOVE TC, (A0) (0xF010 0x4000 -> no PMMU -> Vector #11 Line-F via VBR+$2C!)
    // 5. FMOVE.L D0, FP0 (0xF200 0x4000 -> no FPU -> Vector #11 Line-F via VBR+$2C!)
    let (mut cpu, mut bus) = setup_020(
        0x1000,
        &[
            0x4E7B, 0x0801, // MOVEC D0, VBR
            0x4E7B, 0x1002, // MOVEC D1, CACR
            0x4E7A, 0x2002, // MOVEC CACR, D2
            0xF010, 0x4000, // PMMU Line-F opcode
            0xF200, 0x4000, // FPU Line-F opcode
        ],
    );
    assert!(!cpu.fpu_enabled);
    assert_eq!(bus.mmu_inval_count, 0);

    // Install Line-F handler at VBR ($4000) + Vector 11 * 4 ($2C) = $402C -> $5000.
    // Handler increments D7 and skips the 2-word Line-F sequence (+4 on stacked PC), then RTE.
    bus.write_u32(0x4000 + u32::from(vectors::LINE_F) * 4, 0x5000);
    bus.load_words(
        0x5000,
        &[
            0x5287, // ADDQ.L #1, D7
            0x58AF, 0x0002, // ADDQ.L #4, 2(A7) (advance stacked PC past 4-byte test pair)
            0x4E73, // RTE
        ],
    );

    // Disassembler treats 0xF0xx and 0xF2xx as LINEF on MC68020.
    let d_pmmu = disassemble_at_68020(&bus, 0x100C);
    assert_eq!(d_pmmu.kind, OpKind::LineF);
    assert_eq!(d_pmmu.len, 2);
    assert_eq!(d_pmmu.format_text(), "LINEF $F010");
    let d_fpu = disassemble_at_68020(&bus, 0x1010);
    assert_eq!(d_fpu.kind, OpKind::LineF);
    assert_eq!(d_fpu.len, 2);
    assert_eq!(d_fpu.format_text(), "LINEF $F200");

    cpu.d[0] = 0x0000_4000;
    cpu.d[1] = cacr::WA | cacr::DBE | cacr::ED | cacr::CD | cacr::CI | cacr::EI;
    cpu.a[0] = 0x2000;

    cpu.step(&mut bus); // MOVEC D0, VBR
    assert_eq!(cpu.vbr, 0x4000);

    cpu.step(&mut bus); // MOVEC D1, CACR
    assert_eq!(cpu.cacr, cacr::EI);
    assert_eq!(cpu.icache_flushes, 1);
    assert_eq!(cpu.dcache_flushes, 0);
    assert_eq!(cpu.cache_epoch(), 1);
    assert_eq!(*bus.cache_inval_log.last().unwrap(), cpu.d[1]);

    cpu.step(&mut bus); // MOVEC CACR, D2
    assert_eq!(cpu.d[2], cacr::EI);

    // Execute 0xF010 (PMMU opcode) -> must trap to Vector #11 via VBR ($402C -> $5000).
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x5000);
    assert_eq!(bus.read_u32(cpu.a[7] + 2), 0x100C); // saved PC = inst_pc
    assert_eq!(bus.read_u16(cpu.a[7] + 6), u16::from(vectors::LINE_F) << 2); // Format $0, vec 11
    cpu.step(&mut bus); // ADDQ.L #1, D7
    cpu.step(&mut bus); // ADDQ.L #4, 2(A7)
    cpu.step(&mut bus); // RTE -> returns to 0x1010 (FPU opcode)
    assert_eq!(cpu.pc, 0x1010);
    assert_eq!(cpu.d[7], 1);

    // Execute 0xF200 (FPU opcode) -> must ALSO trap to Vector #11 via VBR ($402C -> $5000).
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x5000);
    assert_eq!(bus.read_u32(cpu.a[7] + 2), 0x1010);
    cpu.step(&mut bus); // ADDQ.L #1, D7
    assert_eq!(cpu.d[7], 2);
}

#[test]
fn mc68020_32bit_isa_bitfields_mul_div_extb_pack_cas_chk2_and_ea() {
    // Exercise core MC68020 instructions on CpuM68k<Mc68020>:
    // EXTB.L, MULU.L, DIVU.L, BFEXTU, PACK, UNPK, CAS, CHK2, and scaled-index + unaligned access.
    let (mut cpu, mut bus) = setup_020(
        0x1000,
        &[
            0x49C0, // EXTB.L D0 (0xFE -> 0xFFFF_FFFE)
            0x4C01, 0x2000, // MULU.L D1, D2 (D2 = D2 * D1)
            0x4C43, 0x4005, // DIVU.L D3, D5:D4 (quot -> D4, rem -> D5)
            0xE9C4, 0x6108, // BFEXTU D4{4:8}, D6
            0x8140, 0x0000, // PACK D0, D0, #$0000 (0x0307 -> 0x37)
            0x8180, 0x3030, // UNPK D0, D0, #$3030 (0x37 -> 0x3337)
            0x0CD0, 0x0087, // CAS.W D7, D2, (A0) (compare D7, update D2 if equal)
            0x02D1, 0x6800, // CHK2.W (A1), D6 (bounds in (A1); no trap when in range)
            0x3E30, 0x1400, // MOVE.W (0,A0,D1.W*4), D7 (scaled index *4 on unaligned addr)
        ],
    );

    cpu.d[0] = 0x0000_00FE;
    cpu.d[1] = 100_000;
    cpu.d[2] = 250;
    cpu.d[3] = 7;
    cpu.d[4] = 0x1234_5678;
    cpu.d[5] = 0;

    // 1. EXTB.L D0
    cpu.step(&mut bus);
    assert_eq!(cpu.d[0], 0xFFFF_FFFE);

    // 2. MULU.L D1, D2 -> 250 * 100_000 = 25_000_000
    cpu.step(&mut bus);
    assert_eq!(cpu.d[2], 25_000_000);

    // 3. DIVU.L D3, D5:D4
    cpu.step(&mut bus);
    assert_eq!(cpu.d[4], 0x1234_5678 / 7);
    assert_eq!(cpu.d[5], 0x1234_5678 % 7);

    // 4. BFEXTU D4{4:8}, D6
    let expected_bf = (cpu.d[4] >> (32 - 4 - 8)) & 0xFF;
    cpu.step(&mut bus);
    assert_eq!(cpu.d[6], expected_bf);

    // 5. PACK / UNPK
    cpu.d[0] = 0x0000_0307;
    cpu.step(&mut bus); // PACK
    assert_eq!(cpu.d[0] & 0xFF, 0x37);
    cpu.step(&mut bus); // UNPK
    assert_eq!(cpu.d[0] & 0xFFFF, 0x3337);

    // 6. CAS.W D7, D2, (A0) -> match & swap
    cpu.a[0] = 0x3001; // Odd address: allowed on MC68020!
    bus.write_u16(0x3001, 0x1111);
    cpu.d[7] = 0x1111;
    cpu.d[2] = 0x2222;
    cpu.step(&mut bus);
    assert_eq!(bus.read_u16(0x3001), 0x2222);

    // 7. CHK2.W (A1), D6 -> in bounds (0..=0xFF)
    cpu.a[1] = 0x3100;
    bus.write_u16(0x3100, 0x0000);
    bus.write_u16(0x3102, 0x00FF);
    let next_pc = cpu.pc + 4;
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, next_pc);

    // 8. Scaled index *4 on odd base: A0 = 0x3001, D1 = 2 -> addr = 0x3009
    cpu.d[1] = 2;
    bus.write_u16(0x3009, 0xABCD);
    cpu.step(&mut bus);
    assert_eq!(cpu.d[7] & 0xFFFF, 0xABCD);
}

#[test]
fn mc68020_callm_and_rtm_type00_round_trip_and_format_error() {
    // Set up Type $00 Module Descriptor at $2000:
    // +$00: OPT=0, TYPE=0, ACCESS=0 -> 0x0000_0000
    // +$04: Entry Word Pointer -> $3000 (word $A000 = load A2 with module data ptr; code at $3002)
    // +$08: Module Data Area Pointer -> $0000_8800
    let (mut cpu, mut bus) = setup_020(
        0x1000,
        &[
            0x06F8, 0x0008, 0x2000, // CALLM #8, ($2000).W
            0x4E71, // NOP (return target at $1006)
        ],
    );
    bus.write_u32(0x2000, 0x0000_0000);
    bus.write_u32(0x2004, 0x0000_3000);
    bus.write_u32(0x2008, 0x0000_8800);

    // Module entry word at $3000: bit15=1 (An), bits14..12=2 (A2) -> 0xA000.
    // Module code at $3002: MOVEQ #$42, D0; RTM A2 (0x06CA)
    bus.load_words(
        0x3000,
        &[
            0xA000, // Module Entry Word (A2)
            0x7042, // MOVEQ #$42, D0
            0x06CA, // RTM A2
        ],
    );

    // Install Format Error handler (Vector 14) at $0038 -> $6000.
    bus.write_u32(u32::from(vectors::FORMAT_ERROR) * 4, 0x6000);
    bus.write_u16(0x6000, 0x4E71);

    // Push 8 bytes of stack arguments before CALLM #8.
    cpu.a[7] = 0x0000_EF00;
    cpu.a[2] = 0xDEAD_BEEF;
    cpu.set_ccr(sr::C | sr::Z);
    let sp_before_callm = cpu.a[7];

    assert_eq!(
        disassemble(&cpu, &bus).format_text(),
        "CALLM #$08,($2000).W"
    );

    // Execute CALLM #8, ($2000).W
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x3002);
    assert_eq!(cpu.a[2], 0x0000_8800);
    assert_eq!(cpu.a[7], sp_before_callm - 20);
    assert_eq!(bus.read_u32(cpu.a[7] + 8), 0x1006); // saved PC (MC68020 UM Fig. 9-4)
    assert_eq!(bus.read_u32(cpu.a[7] + 12), 0x2000); // module descriptor ptr
    assert_eq!(bus.read_u32(cpu.a[7] + 16), 0xDEAD_BEEF); // saved A2

    // Execute MOVEQ #$42, D0
    cpu.step(&mut bus);
    assert_eq!(cpu.d[0], 0x42);

    // Execute RTM A2 -> restores A2, CCR, PC=$1006, and pops 20-byte frame + 8 argument bytes!
    assert_eq!(disassemble(&cpu, &bus).format_text(), "RTM A2");
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x1006);
    assert_eq!(cpu.a[2], 0xDEAD_BEEF);
    assert_eq!(cpu.a[7], sp_before_callm + 8);
    assert_eq!(cpu.sr & sr::CCR_MASK, sr::C | sr::Z);

    // Invalid descriptor TYPE != 0 raises Format Error (Vector 14).
    bus.write_u32(0x2000, 0x0100_0000); // TYPE = $01 (unsupported without external access HW)
    cpu.set_pc_and_prefetch(&mut bus, 0x1000).unwrap();
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x6000);
}

#[test]
fn cpu_m68k020_core_switches_a500_68000_and_a1200_68020_and_roundtrips_savestate() {
    let mut bus = Bus32::new(64 * 1024);
    bus.write_u32(0x0000, 0x0000_E000);
    bus.write_u32(0x0004, 0x0000_1000);
    bus.load_words(
        0x1000,
        &[
            0x7001, // MOVEQ #1, D0
            0x49C0, // EXTB.L D0 (illegal on 68000, valid on 68020)
        ],
    );
    // Illegal instruction vector (Vector 4) -> $4000
    bus.write_u32(u32::from(vectors::ILLEGAL_INSTRUCTION) * 4, 0x4000);
    bus.write_u16(0x4000, 0x4E71);

    // 1. Amiga 500 (MC68000): EXTB.L traps to Illegal Instruction vector $4000.
    let mut a500 = CpuM68k020Core::new_68000();
    assert!(!a500.is_68020());
    a500.reset(&mut bus);
    a500.step(&mut bus); // MOVEQ #1, D0
    assert_eq!(a500.d()[0], 1);
    a500.step(&mut bus); // EXTB.L -> Illegal on 68000
    assert_eq!(a500.pc(), 0x4000);

    // 2. Amiga 1200 (MC68020): EXTB.L succeeds and SaveState round-trips with CACR masked & fpu_enabled=false.
    let mut a1200 = CpuM68k020Core::new_68020();
    assert!(a1200.is_68020());
    a1200.reset(&mut bus);
    a1200.step(&mut bus); // MOVEQ #1, D0
    if let CpuM68k020Core::Mc68020(c) = &mut a1200 {
        c.d[0] = 0x80;
        c.vbr = 0x0000_2000;
        c.write_cacr(&mut bus, cacr::EI | cacr::ED);
    }
    a1200.step(&mut bus); // EXTB.L D0 -> 0xFFFF_FF80
    assert_eq!(a1200.d()[0], 0xFFFF_FF80);
    assert_eq!(a1200.vbr(), 0x0000_2000);
    assert_eq!(a1200.cacr(), cacr::EI);

    let mut snap = a1200.save_state();
    // Corrupt snap with 68030 D-cache + FPU bits to verify MC68020 load_state clamps them cleanly.
    if let Some(ext) = snap.m68030.as_mut() {
        ext.cacr |= cacr::ED | cacr::WA;
        ext.fpu_enabled = true;
    }
    let mut restored = CpuM68k020Core::new_68020();
    restored.load_state(&snap);
    assert_eq!(restored.d()[0], 0xFFFF_FF80);
    assert_eq!(restored.vbr(), 0x0000_2000);
    assert_eq!(restored.cacr(), cacr::EI);
    if let CpuM68k020Core::Mc68020(c) = &restored {
        assert!(!c.fpu_enabled);
    }
}

// ============================================================================
// Phase 20 QA Regression Tests (CH-02..04, CH-07..11, CH-19)
// ============================================================================

/// 32-bit bus with configurable IRQ level and `/BERR` fault address injection.
struct FaultableBus32 {
    mem: Vec<u8>,
    irq: u8,
    berr_addrs: Vec<u32>,
    berr_pending: bool,
}

impl FaultableBus32 {
    fn new(size: usize) -> Self {
        Self {
            mem: vec![0u8; size],
            irq: 0,
            berr_addrs: Vec::new(),
            berr_pending: false,
        }
    }

    fn write_u8(&mut self, addr: u32, val: u8) {
        if let Some(s) = self.mem.get_mut(addr as usize) {
            *s = val;
        }
    }

    fn write_u16(&mut self, addr: u32, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.write_u8(addr, hi);
        self.write_u8(addr.wrapping_add(1), lo);
    }

    fn write_u32(&mut self, addr: u32, val: u32) {
        self.write_u16(addr, (val >> 16) as u16);
        self.write_u16(addr.wrapping_add(2), val as u16);
    }

    fn read_u16(&self, addr: u32) -> u16 {
        let a = addr as usize;
        u16::from_be_bytes([self.mem[a], self.mem[a + 1]])
    }

    fn read_u32(&self, addr: u32) -> u32 {
        let a = addr as usize;
        u32::from_be_bytes([
            self.mem[a],
            self.mem[a + 1],
            self.mem[a + 2],
            self.mem[a + 3],
        ])
    }

    fn load_words(&mut self, base: u32, words: &[u16]) {
        for (i, &w) in words.iter().enumerate() {
            self.write_u16(base + (i as u32) * 2, w);
        }
    }
}

impl BusM68k for FaultableBus32 {
    fn read8(&mut self, addr: u32) -> u8 {
        if self.berr_addrs.contains(&addr) {
            self.berr_pending = true;
            return 0xFF;
        }
        self.mem.get(addr as usize).copied().unwrap_or(0xFF)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        if self.berr_addrs.contains(&addr) {
            self.berr_pending = true;
            return 0xFFFF;
        }
        let hi = self.mem.get(addr as usize).copied().unwrap_or(0xFF);
        let lo = self
            .mem
            .get(addr.wrapping_add(1) as usize)
            .copied()
            .unwrap_or(0xFF);
        u16::from_be_bytes([hi, lo])
    }

    fn write8(&mut self, addr: u32, val: u8) {
        if self.berr_addrs.contains(&addr) {
            self.berr_pending = true;
            return;
        }
        if let Some(s) = self.mem.get_mut(addr as usize) {
            *s = val;
        }
    }

    fn write16(&mut self, addr: u32, val: u16) {
        if self.berr_addrs.contains(&addr) {
            self.berr_pending = true;
            return;
        }
        let [hi, lo] = val.to_be_bytes();
        if let Some(s) = self.mem.get_mut(addr as usize) {
            *s = hi;
        }
        if let Some(s) = self.mem.get_mut(addr.wrapping_add(1) as usize) {
            *s = lo;
        }
    }

    fn read_fc8(&mut self, _fc: u8, addr: u32) -> u8 {
        self.read8(addr)
    }

    fn write_fc8(&mut self, _fc: u8, addr: u32, val: u8) {
        self.write8(addr, val);
    }

    fn peek8(&self, addr: u32) -> u8 {
        self.mem.get(addr as usize).copied().unwrap_or(0xFF)
    }

    fn irq_level(&self) -> u8 {
        self.irq
    }

    fn take_bus_error(&mut self) -> bool {
        let v = self.berr_pending;
        self.berr_pending = false;
        v
    }
}

#[test]
fn ch02_ipl7_nmi_level_sensitive_when_ipm_below_7_and_wakes_stop() {
    let mut bus = FaultableBus32::new(64 * 1024);
    bus.write_u32(0x0000, 0x0000_E000);
    bus.write_u32(0x0004, 0x0000_1000);
    // Level 7 autovector (Vector 31 = $7C) -> $2000
    bus.write_u32(u32::from(vectors::AUTOVECTOR_BASE + 7) * 4, 0x0000_2000);
    // Main: MOVE #$2000, SR (0x46FC, 0x2000); STOP #$2000 (0x4E72, 0x2000); NOP
    bus.load_words(0x1000, &[0x46FC, 0x2000, 0x4E72, 0x2000, 0x4E71]);
    // NMI handler: ADDQ.L #1, D0 (0x5280); RTE (0x4E73)
    bus.load_words(0x2000, &[0x5280, 0x4E73]);

    let mut cpu = CpuM68k::<Mc68020>::new_68020();
    cpu.reset(&mut bus); // IPM = 7

    // 1. Assert IPL 7 while IPM=7: rising edge triggers NMI!
    bus.irq = 7;
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x2000);
    assert_eq!(cpu.ipm(), 7);

    // 2. While IPL 7 stays held high and IPM=7, handler executes without re-entering.
    cpu.step(&mut bus); // ADDQ.L #1, D0
    assert_eq!(cpu.d[0], 1);
    cpu.step(&mut bus); // RTE restores SR=$2700 (IPM=7)
    assert_eq!(cpu.pc, 0x1000);

    // 3. MOVE #$2000, SR lowers IPM to 0 while IPL 7 is STILL held high -> level-sensitive re-trigger!
    cpu.step(&mut bus); // MOVE #$2000, SR
    assert_eq!(cpu.ipm(), 0);
    cpu.step(&mut bus); // Must fire Level 7 NMI immediately (level-sensitive because IPM < 7)!
    assert_eq!(cpu.pc, 0x2000);
    cpu.step(&mut bus); // ADDQ.L #1, D0 -> D0 = 2
    assert_eq!(cpu.d[0], 2);

    // 4. Lower IRQ briefly so RTE returns to STOP #$2000, then re-enter STOP with IPL 7 already held!
    bus.irq = 0;
    cpu.step(&mut bus); // RTE -> returns to STOP #$2000 at $1004
    assert_eq!(cpu.pc, 0x1004);
    cpu.set_sr(sr::S | sr::IPM_MASK); // IPM = 7
    bus.irq = 7;
    cpu.step(&mut bus); // Rising edge -> NMI (D0=3)
    cpu.step(&mut bus); // ADDQ.L #1, D0 -> 3
    cpu.step(&mut bus); // RTE -> back at STOP #$2000 with IPM=7, IPL 7 still held high!
    cpu.step(&mut bus); // STOP #$2000 lowers IPM to 0 while IPL 7 is held high!
    assert!(cpu.stopped);
    assert_eq!(cpu.ipm(), 0);
    // Next step must wake immediately from STOP via level-sensitive IPL 7 instead of deadlocking!
    cpu.step(&mut bus);
    assert!(!cpu.stopped);
    assert_eq!(cpu.pc, 0x2000);
}

#[test]
fn ch03_pack_and_unpk_with_a7_single_word_step_no_hole() {
    // PACK -(A7), -(A0), #$0000: op = 0x814F (rx=0 [A0], mode=1, ry=7 [A7])
    // UNPK -(A0), -(A7), #$3030: op = 0x8F88 (rx=7 [A7], mode=1, ry=0 [A0])
    let (mut cpu, mut bus) = setup_020(
        0x1000,
        &[
            0x814F, 0x0000, // PACK -(A7), -(A0), #$0000
            0x8F88, 0x3030, // UNPK -(A0), -(A7), #$3030
            0x4E71,
        ],
    );

    // Push contiguous word 0x0509 at A7-2..A7-1 (0x3FFE = 0x05, 0x3FFF = 0x09), A7 = 0x4000.
    cpu.a[7] = 0x4000;
    cpu.a[0] = 0x5001;
    bus.write_u16(0x3FFE, 0x0509);
    bus.write_u16(0x3FFC, 0xDEAD); // Must NOT be touched!

    // PACK -(A7), -(A0), #$0000: A7 decrements by 2 (NOT 4!), packs 0x0509 -> 0x59 at 0x5000.
    cpu.step(&mut bus);
    assert_eq!(cpu.a[7], 0x3FFE, "PACK -(A7) must decrement A7 by 2, not 4");
    assert_eq!(cpu.a[0], 0x5000);
    assert_eq!(bus.read8(0x5000), 0x59);

    // UNPK -(A0), -(A7), #$3030: reads byte at A0-1 (0x4FFF = 0x42), decrements A7 by 2 (NOT 4!),
    // writes contiguous 16-bit word 0x3432 at 0x3FFC..0x3FFD!
    bus.write8(0x4FFF, 0x42);
    cpu.step(&mut bus);
    assert_eq!(cpu.a[0], 0x4FFF);
    assert_eq!(cpu.a[7], 0x3FFC, "UNPK -(A7) must decrement A7 by 2, not 4");
    assert_eq!(bus.read_u16(0x3FFC), 0x3432);
}

#[test]
fn ch04_odd_exception_vector_raises_address_error_instead_of_halt() {
    // 1. TRAP #0 vector points to odd address 0x3001; Vector 3 (Address Error) points to valid 0x5000.
    let (mut cpu, mut bus) = setup_020(0x1000, &[0x4E40, 0x4E71]); // TRAP #0; NOP
    bus.write_u32(u32::from(vectors::TRAP_BASE) * 4, 0x0000_3001); // Odd TRAP #0 handler!
    bus.write_u32(u32::from(vectors::ADDRESS_ERROR) * 4, 0x0000_5000);
    bus.load_words(0x5000, &[0x4E71]);

    cpu.step(&mut bus);
    assert!(
        !cpu.halted,
        "MC68020 odd normal exception vector must NOT permanently halt CPU"
    );
    assert_eq!(
        cpu.pc, 0x5000,
        "odd TRAP #0 handler must dispatch Vector 3 Address Error"
    );
    assert_eq!(
        bus.read_u16(cpu.a[7] + 6),
        0xA000 | (u16::from(vectors::ADDRESS_ERROR) << 2)
    );
    assert_eq!(bus.read_u32(cpu.a[7] + 16), 0x0000_3001);

    // 2. True double fault: Vector 3 Address Error itself points to an odd address -> MUST halt!
    let (mut cpu2, mut bus2) = setup_020(0x1000, &[0x4E40]);
    bus2.write_u32(u32::from(vectors::TRAP_BASE) * 4, 0x0000_3001);
    bus2.write_u32(u32::from(vectors::ADDRESS_ERROR) * 4, 0x0000_5001);
    cpu2.step(&mut bus2);
    assert!(
        cpu2.halted,
        "fault during Address Error processing must trigger double-fault halt"
    );
}

#[test]
fn ch07_ch08_ch09_mul_same_reg_movem_self_store_and_rte_formats() {
    // 1. CH-07: 64-bit MULU.L / MULS.L with Dh == Dl must retain low 32 bits (`lo`)!
    // MULU.L D1, D0:D0 -> 0x4C01, 0x0400 (Dl=0, signed=0, is_64=1, Dh=0)
    // MULS.L D2, D3:D3 -> 0x4C02, 0x3C03 (Dl=3, signed=1, is_64=1, Dh=3)
    let (mut cpu, mut bus) = setup_020(
        0x1000,
        &[
            0x4C01, 0x0400, // MULU.L D1, D0:D0
            0x4C02, 0x3C03, // MULS.L D2, D3:D3
            // CH-08: MOVEM.L A0/D0, -(A0) -> op = 0x48E0, mask = 0x0080 (A0) | 0x8000 (D0) = 0x8080
            0x48E0, 0x8080,
            // CH-08: MOVEM.W A1, -(A1) -> op = 0x48A1, mask = 0x0040 (A1)
            0x48A1, 0x0040, 0x4E71,
        ],
    );
    cpu.d[0] = 0x8000_0003;
    cpu.d[1] = 0x0000_0005;
    cpu.step(&mut bus);
    let expected_u = (0x8000_0003u64 * 5u64) as u32;
    assert_eq!(
        cpu.d[0], expected_u,
        "64-bit MULU.L Dh==Dl must store low 32 bits"
    );

    cpu.d[3] = (-3i32) as u32;
    cpu.d[2] = 0x4000_0001;
    cpu.step(&mut bus);
    let expected_s = (-3i64 * 0x4000_0001i64) as u32;
    assert_eq!(
        cpu.d[3], expected_s,
        "64-bit MULS.L Dh==Dl must store low 32 bits"
    );

    // 2. CH-08: MC68020 MOVEM.L / MOVEM.W self-store writes An - size (NOT initial An!).
    cpu.a[0] = 0x4008;
    cpu.d[0] = 0x1122_3344;
    cpu.step(&mut bus); // MOVEM.L A0/D0, -(A0): A0 stored at 0x4004, D0 at 0x4000
    assert_eq!(cpu.a[0], 0x4000);
    assert_eq!(
        bus.read_u32(0x4004),
        0x4004,
        "MC68020 MOVEM.L self-store = A0 - 4"
    );
    assert_eq!(bus.read_u32(0x4000), 0x1122_3344);

    cpu.a[1] = 0x4020;
    cpu.step(&mut bus); // MOVEM.W A1, -(A1): A1 stored at 0x401E as A1 - 2 = 0x401E
    assert_eq!(cpu.a[1], 0x401E);
    assert_eq!(
        bus.read_u16(0x401E),
        0x401E,
        "MC68020 MOVEM.W self-store = A1 - 2"
    );

    // 3. CH-09: MC68020/030 RTE must reject formats $4 and $6 (Vector 14 Format Error)
    // and cleanly unroll >1 chained Format $1 throwaway frames!
    for invalid_fmt in [0x4000u16, 0x6000u16] {
        let (mut c, mut b) = setup_020(0x1000, &[0x4E73]); // RTE
        b.write_u32(u32::from(vectors::FORMAT_ERROR) * 4, 0x6000);
        b.load_words(0x6000, &[0x4E71]);
        let sp = 0xD000;
        c.a[7] = sp;
        b.write_u16(sp, sr::S);
        b.write_u32(sp + 2, 0x2000);
        b.write_u16(sp + 6, invalid_fmt);
        c.step(&mut b);
        assert_eq!(
            c.pc, 0x6000,
            "RTE format {invalid_fmt:#06X} must raise Format Error on 68020/030"
        );
    }

    // Chained 3x Format $1 throwaway frames ending in Format $0 frame:
    let (mut c, mut b) = setup_020(0x1000, &[0x4E73]); // RTE
    b.load_words(0x2000, &[0x4E71]);
    let sp = 0xC000;
    c.a[7] = sp;
    for i in 0..3u32 {
        let frame = sp + i * 8;
        b.write_u16(frame, sr::S);
        b.write_u32(frame + 2, 0x1234);
        b.write_u16(frame + 6, 0x1000); // Format $1 throwaway
    }
    let final_frame = sp + 24;
    b.write_u16(final_frame, sr::S | sr::Z);
    b.write_u32(final_frame + 2, 0x2000);
    b.write_u16(final_frame + 6, 0x0000); // Format $0
    c.step(&mut b);
    assert_eq!(
        c.pc, 0x2000,
        "RTE must unroll arbitrary chained Format $1 frames"
    );
    assert_eq!(c.a[7], final_frame + 8);
    assert_ne!(c.sr & sr::Z, 0);
}

#[test]
fn ch10_and_ch19_bus_error_on_prog_and_moves_stage_b_fc_and_move_sr_refill() {
    use wasmulator_cpu_m68k::{fc, Mc68030};

    // 1. CH-10: bus.take_bus_error() in refill_prefetch, read_prog16, and MOVES read/write.
    let mut bus = FaultableBus32::new(64 * 1024);
    bus.write_u32(0x0000, 0x0000_E000);
    bus.write_u32(0x0004, 0x0000_1000);
    bus.write_u32(u32::from(vectors::BUS_ERROR) * 4, 0x0000_5000);
    bus.load_words(0x5000, &[0x4E71]);
    // Program at $1000: JMP ($3000).W (0x4EF8, 0x3000) -> $3000 triggers /BERR in refill_prefetch!
    bus.load_words(0x1000, &[0x4EF8, 0x3000, 0x4E71]);
    bus.berr_addrs.push(0x3000);

    let mut cpu = CpuM68k::<Mc68020>::new_68020();
    cpu.reset(&mut bus);
    cpu.step(&mut bus);
    assert_eq!(
        cpu.pc, 0x5000,
        "refill_prefetch /BERR must dispatch Vector 2"
    );
    assert_eq!(bus.read_u32(cpu.a[7] + 16), 0x3000);

    // read_prog16 /BERR during sequential advance_prefetch (pc+2 fetch hits $1104).
    bus.berr_addrs.clear();
    bus.load_words(0x1100, &[0x4E71, 0x4E71, 0x4E71]);
    cpu.set_pc_and_prefetch(&mut bus, 0x1100).unwrap();
    bus.berr_addrs.push(0x1104); // advance_prefetch reads pc+2 = 0x1104
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x5000, "read_prog16 /BERR must dispatch Vector 2");
    assert_eq!(bus.read_u32(cpu.a[7] + 16), 0x1104);

    // MOVES read & write /BERR.
    bus.berr_addrs.clear();
    // MOVES.B (A0), D0 -> 0x0E10, 0x0000; MOVES.B D0, (A1) -> 0x0E11, 0x0800
    bus.load_words(0x1200, &[0x0E10, 0x0000, 0x0E11, 0x0800, 0x4E71]);
    cpu.set_pc_and_prefetch(&mut bus, 0x1200).unwrap();
    cpu.a[0] = 0x3100;
    cpu.a[1] = 0x3200;
    bus.berr_addrs.push(0x3100);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x5000, "MOVES read /BERR must dispatch Vector 2");
    assert_eq!(bus.read_u32(cpu.a[7] + 16), 0x3100);

    bus.berr_addrs.clear();
    bus.berr_addrs.push(0x3200);
    cpu.set_pc_and_prefetch(&mut bus, 0x1204).unwrap();
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x5000, "MOVES write /BERR must dispatch Vector 2");
    assert_eq!(bus.read_u32(cpu.a[7] + 16), 0x3200);

    // 2. CH-19(a): PC-relative memory-indirect pointer fetch ([bd,PC,Xn],od) uses Program Space FC!
    // MOVE.L ([$0010, PC]), D0 -> mode=7, reg=3 (0x203B), full ext BS=0,IS=1,BD=W(2),IIS=1(null OD)=0x0161, bd=0x0010
    // Opcode at $1300, base = $1302, pointer at $1312 -> triggers /BERR -> SSW FC must be SUPERVISOR_PROGRAM (6)!
    bus.berr_addrs.clear();
    bus.load_words(0x1300, &[0x203B, 0x0161, 0x0010, 0x4E71, 0xBEEF]);
    cpu.set_pc_and_prefetch(&mut bus, 0x1300).unwrap();
    bus.berr_addrs.push(0x1312);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x5000);
    let ssw = bus.read_u16(cpu.a[7] + 10);
    assert_eq!(
        ssw & 7,
        fc::SUPERVISOR_PROGRAM,
        "PC-relative memory-indirect pointer fetch must use Program Space FC (6), got SSW={ssw:#06X}"
    );

    // 3. CH-19(b): Format $A stack frame +14 stores Stage B (word at pc+4), NOT self.ird!
    // Program at $1400: MOVE.B (A0), D0 (0x1010); word +2 = 0xCAFE (Stage C); word +4 = 0xBEEF (Stage B).
    bus.berr_addrs.clear();
    bus.load_words(0x1400, &[0x1010, 0xCAFE, 0xBEEF]);
    cpu.set_pc_and_prefetch(&mut bus, 0x1400).unwrap();
    cpu.a[0] = 0x3300;
    bus.berr_addrs.push(0x3300);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc, 0x5000);
    assert_eq!(
        bus.read_u16(cpu.a[7] + 12),
        0xCAFE,
        "Format $A +12 = Stage C (pc+2)"
    );
    assert_eq!(
        bus.read_u16(cpu.a[7] + 14),
        0xBEEF,
        "Format $A +14 = Stage B (pc+4), not ird"
    );

    // 4. CH-19(c): load_state clamps prev_irq_level to ..=7 so rising-edge Level 7 NMI still fires!
    let mut snap = cpu.save_state();
    snap.prev_irq_level = 99;
    snap.nmi_pending = false;
    snap.sr = sr::S | sr::IPM_MASK;
    snap.pc = 0x1500;
    bus.berr_addrs.clear();
    bus.write_u32(u32::from(vectors::AUTOVECTOR_BASE + 7) * 4, 0x0000_5100);
    bus.load_words(0x5100, &[0x4E71]);
    bus.load_words(0x1500, &[0x4E71, 0x4E71]);
    cpu.load_state(&snap);
    assert_eq!(
        cpu.save_state().prev_irq_level,
        7,
        "load_state must clamp prev_irq_level to ..=7"
    );
    cpu.set_pc_and_prefetch(&mut bus, 0x1500).unwrap();
    bus.irq = 0;
    cpu.step(&mut bus); // prev_irq_level becomes 0
    bus.irq = 7;
    cpu.step(&mut bus); // Rising edge 0->7 triggers NMI!
    assert_eq!(cpu.pc, 0x5100);

    // 5. CH-19(d): MC68030 MOVE to SR transitioning Supervisor -> User refills prefetch via User CRP!
    let mut mmu_bus = FaultableBus32::new(128 * 1024);
    mmu_bus.write_u32(0x0000, 0x0000_E000);
    mmu_bus.write_u32(0x0004, 0x0000_1000);
    // Supervisor code at phys 0x1000: MOVE #$0000, SR (0x46FC, 0x0000); MOVEQ #$11, D0 (0x7011)
    mmu_bus.load_words(0x1000, &[0x46FC, 0x0000, 0x7011, 0x4E71]);
    // User page mapped at logical 0x1000 -> phys 0x8000: at offset +4 (logical 0x1004): MOVEQ #$77, D0!
    mmu_bus.load_words(0x8004, &[0x7077, 0x4E71]);
    // Simple 1-level 4 KiB page tables (PS=12, TIA=4, IS=16 -> 16+4+12=32):
    // TC = 0x82C0_4000? Wait: IS=16 is invalid (max 15); use 2-level PS=12, IS=0, TIA=10, TIB=10 (10+10+12=32):
    // TC = E(1) | SRE(1) | PS(12) | IS(0) | TIA(10=0xA) | TIB(10=0xA) = 0x82C0_AA00
    // SRP (Supervisor) at 0x10000 -> L2 at 0x11000 -> identity map pages 0..16
    mmu_bus.write_u32(0x10000, 0x0001_1002); // short table desc DT=2
    for p in 0..16u32 {
        mmu_bus.write_u32(0x11000 + p * 4, (p * 0x1000) | 1); // DT=1 page desc
    }
    // CRP (User) at 0x12000 -> L2 at 0x13000 -> page 1 (0x1000) maps to phys 0x8000!
    mmu_bus.write_u32(0x12000, 0x0001_3002);
    for p in 0..16u32 {
        let phys = if p == 1 { 0x8000 } else { p * 0x1000 };
        mmu_bus.write_u32(0x13000 + p * 4, phys | 1);
    }

    let mut cpu030 = CpuM68k::<Mc68030>::new_68030();
    cpu030.reset(&mut mmu_bus);
    cpu030.set_usp(0x0000_7000);
    cpu030.mmu.srp = (0x7FFF_0002u64 << 32) | 0x0001_0000;
    cpu030.mmu.crp = (0x7FFF_0002u64 << 32) | 0x0001_2000;
    cpu030.mmu.tc = 0x82C0_AA00;
    cpu030.mmu.flush_all();
    cpu030.set_pc_and_prefetch(&mut mmu_bus, 0x1000).unwrap();

    // Execute MOVE #$0000, SR -> drops to User mode; MUST refill prefetch from User page (0x8004 = 0x7077)!
    cpu030.step(&mut mmu_bus);
    assert!(!cpu030.in_supervisor());
    assert_eq!(cpu030.pc, 0x1004);
    assert_eq!(
        cpu030.ird, 0x7077,
        "MC68030 MOVE to SR (S->U) must refill prefetch under User Program Space (CRP), not reuse Supervisor irc (0x7011)"
    );
    cpu030.step(&mut mmu_bus);
    assert_eq!(cpu030.d[0], 0x77);
}
