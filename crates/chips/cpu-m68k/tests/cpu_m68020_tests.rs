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
    assert_eq!(bus.read_u32(cpu.a[7] + 8), 0x2000); // descriptor ptr
    assert_eq!(bus.read_u32(cpu.a[7] + 12), 0x1006); // saved PC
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
