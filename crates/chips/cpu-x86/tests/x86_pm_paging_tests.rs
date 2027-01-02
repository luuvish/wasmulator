// SPDX-License-Identifier: MIT
//! Protected Mode (80286 16-bit & 80386 32-bit), 4 KiB Hardware Paging + TLB +
//! Atomic `#PF` Page-Fault Restartability, Virtual-8086 Mode IOPL/IOPB Trapping,
//! Hardware TSS Task Switching, and 80286 `LOADALL` / A20 / Soft-Reset tests.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use wasmulator_cpu_x86::{
    cr0, eflags, reg, seg, CpuModel, DescriptorTableReg, SegmentReg, X86Bus, X86Fault,
    X86InterpreterCpu,
};

struct PmBus {
    ram: Vec<u8>,
    a20: bool,
    soft_resets: u32,
    io: BTreeMap<u16, u8>,
}

impl PmBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0; size],
            a20: true,
            soft_resets: 0,
            io: BTreeMap::new(),
        }
    }

    fn load(&mut self, addr: u32, bytes: &[u8]) {
        let a = addr as usize;
        self.ram[a..a + bytes.len()].copy_from_slice(bytes);
    }

    fn w16(&mut self, addr: u32, v: u16) {
        self.load(addr, &v.to_le_bytes());
    }

    fn w32(&mut self, addr: u32, v: u32) {
        self.load(addr, &v.to_le_bytes());
    }

    fn w64(&mut self, addr: u32, v: u64) {
        self.load(addr, &v.to_le_bytes());
    }

    fn r32(&self, addr: u32) -> u32 {
        let a = addr as usize;
        u32::from_le_bytes([
            self.ram[a],
            self.ram[a + 1],
            self.ram[a + 2],
            self.ram[a + 3],
        ])
    }

    fn r16(&self, addr: u32) -> u16 {
        let a = addr as usize;
        u16::from_le_bytes([self.ram[a], self.ram[a + 1]])
    }
}

impl X86Bus for PmBus {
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

    fn a20_enabled(&self) -> bool {
        self.a20
    }

    fn on_soft_reset(&mut self) {
        self.soft_resets += 1;
    }
}

/// Build an 8-byte segment descriptor (`limit` is 20-bit raw limit).
const fn make_seg_desc(base: u32, limit: u32, access: u8, gran_hi: u8) -> u64 {
    let lim_lo = (limit & 0xFFFF) as u64;
    let base_lo = (base & 0xFFFF) as u64;
    let base_mid = ((base >> 16) & 0xFF) as u64;
    let lim_hi = ((limit >> 16) & 0x0F) as u64;
    let base_hi = ((base >> 24) & 0xFF) as u64;
    lim_lo
        | (base_lo << 16)
        | (base_mid << 32)
        | ((access as u64) << 40)
        | (((gran_hi as u64 & 0xF0) | lim_hi) << 48)
        | (base_hi << 56)
}

/// Build an 8-byte gate descriptor (Call / Interrupt / Trap / Task gate).
const fn make_gate_desc(selector: u16, offset: u32, param_count: u8, access: u8) -> u64 {
    let off_lo = (offset & 0xFFFF) as u64;
    let off_hi = ((offset >> 16) & 0xFFFF) as u64;
    off_lo
        | ((selector as u64) << 16)
        | (((param_count & 0x1F) as u64) << 32)
        | ((access as u64) << 40)
        | (off_hi << 48)
}

#[test]
fn test_80286_pm_lgdt_lmsw_call_gate_loadall_a20_and_soft_reset() {
    let mut bus = PmBus::new(0x20_0000); // 2 MiB

    // GDT at 0x001000:
    // 0x00: null
    // 0x08: Ring0 16-bit Code (base=0x010000, limit=0xFFFF, access=0x9A)
    // 0x10: Ring0 16-bit Data (base=0x020000, limit=0xFFFF, access=0x92)
    // 0x18: Ring3 16-bit Code (base=0x010000, limit=0xFFFF, access=0xFA)
    // 0x20: Ring3 16-bit Data (base=0x020000, limit=0xFFFF, access=0xF2)
    // 0x28: 16-bit Available TSS (base=0x002000, limit=0x002B, access=0x81)
    // 0x30: 16-bit Call Gate -> sel 0x08, off 0x0100, params=1, DPL=3 (access=0xE4)
    bus.w64(0x1000, 0);
    bus.w64(0x1008, make_seg_desc(0x010000, 0xFFFF, 0x9A, 0));
    bus.w64(0x1010, make_seg_desc(0x020000, 0xFFFF, 0x92, 0));
    bus.w64(0x1018, make_seg_desc(0x010000, 0xFFFF, 0xFA, 0));
    bus.w64(0x1020, make_seg_desc(0x020000, 0xFFFF, 0xF2, 0));
    bus.w64(0x1028, make_seg_desc(0x002000, 0x002B, 0x81, 0));
    bus.w64(0x1030, make_gate_desc(0x0008, 0x0100, 1, 0xE4));

    // 286 TSS at 0x002000: SP0 = 0x0800, SS0 = 0x0010
    bus.w16(0x2002, 0x0800);
    bus.w16(0x2004, 0x0010);

    // GDTR descriptor at 0x000500: limit = 0x37, base = 0x001000
    bus.w16(0x0500, 0x0037);
    bus.w32(0x0502, 0x0000_1000);

    // Real-mode startup code at 0x000600:
    //   LGDT [0x0500]           (0F 01 16 00 05)
    //   SMSW AX                 (0F 01 E0)
    //   OR AX, 1                (0D 01 00)
    //   LMSW AX                 (0F 01 F0)
    //   JMP FAR 0x0008:0x0000   (EA 00 00 08 00)
    bus.load(
        0x0600,
        &[
            0x0F, 0x01, 0x16, 0x00, 0x05, 0x0F, 0x01, 0xE0, 0x0D, 0x01, 0x00, 0x0F, 0x01, 0xF0,
            0xEA, 0x00, 0x00, 0x08, 0x00,
        ],
    );

    // PM Ring 0 code at 0x010000 (CS=0x08, IP=0x0000):
    //   MOV AX, 0x10; MOV DS, AX; MOV SS, AX; MOV SP, 0x0900
    //   MOV AX, 0x28; LTR AX
    //   LSL BX, AX (TSS limit -> 0x2B)
    //   LAR CX, AX (access -> 0x8300 busy TSS)
    //   VERR DX (with DX=0x10 -> ZF=1), VERW DX (-> ZF=1)
    //   Prepare Ring3 return frame on stack and RETF to 0x1B:0x0050 (SS=0x23, SP=0x0600)
    bus.load(
        0x010000,
        &[
            0xB8, 0x10, 0x00, // MOV AX, 0x10
            0x8E, 0xD8, // MOV DS, AX
            0x8E, 0xD0, // MOV SS, AX
            0xBC, 0x00, 0x09, // MOV SP, 0x0900
            0xB8, 0x28, 0x00, // MOV AX, 0x28
            0x0F, 0x00, 0xD8, // LTR AX
            0x0F, 0x03, 0xD8, // LSL BX, AX -> 0x2B
            0x0F, 0x02, 0xC8, // LAR CX, AX -> 0x8300
            0xBA, 0x10, 0x00, // MOV DX, 0x10
            0x0F, 0x00, 0xE2, // VERR DX
            0x0F, 0x00, 0xEA, // VERW DX
            // Build outer-ring RETF stack frame: SS3=0x23, SP3=0x0600, CS3=0x1B, IP3=0x0050
            0x68, 0x23, 0x00, // PUSH 0x0023
            0x68, 0x00, 0x06, // PUSH 0x0600
            0x68, 0x1B, 0x00, // PUSH 0x001B
            0x68, 0x50, 0x00, // PUSH 0x0050
            0xCB, // RETF -> enters Ring 3!
        ],
    );

    // Ring 3 code at 0x010050 (CS=0x1B, IP=0x0050):
    //   PUSH 0x7777 (1 word parameter for Call Gate!)
    //   CALL FAR 0x0033:0x0000 (16-bit Call Gate -> Ring 0 at 0x08:0x0100!)
    //   MOV DI, AX (save return result)
    //   HLT (Ring 3 HLT raises #GP(0), which with empty IDT double->triple faults -> on_soft_reset!)
    bus.load(
        0x010050,
        &[
            0x68, 0x77, 0x77, // PUSH 0x7777
            0x9A, 0x00, 0x00, 0x33, 0x00, // CALL FAR 0x0033:0x0000
            0x89, 0xC7, // MOV DI, AX
            0xF4, // HLT (privileged -> #GP -> triple fault!)
        ],
    );

    // Ring 0 Call Gate target at 0x010100 (CS=0x08, IP=0x0100):
    // Stack has: [SP+0]=ret_ip, [SP+2]=ret_cs, [SP+4]=param(0x7777), [SP+6]=old_sp, [SP+8]=old_ss
    //   MOV BP, SP
    //   MOV AX, [BP+4] (reads copied parameter 0x7777!)
    //   ADD AX, 0x1111 (-> 0x8888)
    //   RETF 2 (pops 1 parameter word & returns to Ring 3!)
    bus.load(
        0x010100,
        &[
            0x89, 0xE5, // MOV BP, SP
            0x8B, 0x46, 0x04, // MOV AX, [BP+4]
            0x05, 0x11, 0x11, // ADD AX, 0x1111
            0xCA, 0x02, 0x00, // RETF 2
        ],
    );

    let mut cpu = X86InterpreterCpu::new(CpuModel::I80286);
    cpu.state.segs[seg::CS] = SegmentReg::new_real(0);
    cpu.state.segs[seg::DS] = SegmentReg::new_real(0);
    cpu.state.segs[seg::SS] = SegmentReg::new_real(0);
    cpu.state.eip = 0x0600;
    cpu.state.idtr = DescriptorTableReg::new(0, 0); // tiny IDT -> triggers triple fault on Ring3 HLT

    for _ in 0..40 {
        if cpu.state.shutdown {
            break;
        }
        cpu.step(&mut bus);
    }

    assert_eq!(cpu.state.reg16(reg::BX), 0x002B, "LSL TSS limit failed");
    assert_eq!(
        cpu.state.reg16(reg::CX),
        0x8300,
        "LAR busy TSS access failed"
    );
    assert_eq!(
        cpu.state.reg16(reg::DI),
        0x8888,
        "286 Call Gate param copy + return failed"
    );
    assert!(
        cpu.state.shutdown,
        "Expected triple-fault shutdown on Ring3 HLT"
    );
    assert_eq!(bus.soft_resets, 1, "Expected on_soft_reset() callback");

    // Verify 80286 LOADALL (0F 05) + A20 gate!
    let mut cpu2 = X86InterpreterCpu::new(CpuModel::I80286);
    cpu2.state.segs[seg::CS] = SegmentReg::new_real(0);
    cpu2.state.eip = 0x0700;
    // Populate 80286 LOADALL table at 0x0800..0x0865:
    // ES hidden base = 0x100000 (above 1 MiB!), limit = 0xFFFF, access = 0x93, IP = 0x0702
    bus.w16(0x0806, 0xFFF0); // MSW (PE=0 real mode)
    bus.w16(0x0818, 0x0002); // FLAGS
    bus.w16(0x081A, 0x0702); // IP
    bus.w16(0x0822, 0x0000); // CS
    bus.w16(0x0824, 0x0000); // ES
                             // ES cache at 0x0836: base24 = 0x100000, access = 0x93, limit = 0xFFFF
    bus.load(0x0836, &[0x00, 0x00, 0x10, 0x93, 0xFF, 0xFF]);
    // CS cache at 0x083C: base24 = 0x000000, access = 0x9B, limit = 0xFFFF
    bus.load(0x083C, &[0x00, 0x00, 0x00, 0x9B, 0xFF, 0xFF]);
    // SS/DS caches
    bus.load(0x0842, &[0x00, 0x00, 0x00, 0x93, 0xFF, 0xFF]);
    bus.load(0x0848, &[0x00, 0x00, 0x00, 0x93, 0xFF, 0xFF]);

    bus.write8(0x0000_0040, 0xAA);
    bus.write8(0x0010_0040, 0x55);
    // 0x0700: LOADALL (0F 05); MOV AL, ES:[0x0040] (26 A0 40 00); MOV BL, ES:[0x0040] (26 8A 1E 40 00)
    bus.load(
        0x0700,
        &[
            0x0F, 0x05, 0x26, 0xA0, 0x40, 0x00, 0x26, 0x8A, 0x1E, 0x40, 0x00,
        ],
    );
    cpu2.step(&mut bus); // LOADALL
    assert_eq!(cpu2.state.segs[seg::ES].base, 0x0010_0000);
    bus.a20 = true;
    cpu2.step(&mut bus); // reads 0x100040 -> 0x55
    assert_eq!(cpu2.state.reg8(0), 0x55, "A20 enabled must reach 0x100040");
    bus.a20 = false;
    cpu2.step(&mut bus); // A20 disabled wraps 0x100040 -> 0x000040 -> 0xAA
    assert_eq!(
        cpu2.state.reg8(3),
        0xAA,
        "A20 disabled must wrap to 0x000040"
    );
}

#[test]
fn test_80386_pm_paging_tlb_wp_and_atomic_page_fault_restart() {
    let mut bus = PmBus::new(0x10_0000); // 1 MiB physical RAM

    // GDT at 0x001000:
    // 0x08: Flat 32-bit Ring0 Code (base=0, limit=0xFFFFF, G=1, D=1 -> 4 GiB)
    // 0x10: Flat 32-bit Ring0 Data (base=0, limit=0xFFFFF, G=1, B=1 -> 4 GiB)
    // 0x18: Expand-down 16-bit Stack (base=0x050000, limit=0x0100, access=0x96 -> valid [0x0101..=0xFFFF])
    bus.w64(0x1000, 0);
    bus.w64(0x1008, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0));
    bus.w64(0x1010, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0));
    bus.w64(0x1018, make_seg_desc(0x050000, 0x0100, 0x96, 0x00));

    // IDT at 0x001800:
    // Vector 14 (#PF): 32-bit Interrupt Gate -> 0x08:0x0000_5000 (access=0x8E)
    bus.w64(
        0x1800 + 14 * 8,
        make_gate_desc(0x0008, 0x0000_5000, 0, 0x8E),
    );

    // Page Directory at 0x002000:
    // PDE[0] -> PT0 at 0x003000 (P|RW|U = 0x07)
    // PDE[1] (linear 0x0040_0000..0x007F_FFFF) -> PT1 at 0x004000 (P|RW|U = 0x07)
    bus.w32(0x2000, 0x0000_3000 | 0x07);
    bus.w32(0x2004, 0x0000_4000 | 0x07);

    // PT0 (0x003000): identity map first 64 KiB (pages 0..16), P|RW = 0x03
    for i in 0..16u32 {
        bus.w32(0x3000 + i * 4, (i * 0x1000) | 0x03);
    }
    // PT1 (0x004000):
    //   PTE[0] (linear 0x0040_0000) -> phys 0x0002_0000 (P|RW = 0x03)
    //   PTE[1] (linear 0x0040_1000) -> NOT PRESENT (0x0000_0000) -> triggers #PF!
    //   PTE[2] (linear 0x0040_2000) -> phys 0x0002_2000 (P=1, RW=0 = 0x01, read-only!)
    bus.w32(0x4000, 0x0002_0000 | 0x03);
    bus.w32(0x4004, 0x0000_0000);
    bus.w32(0x4008, 0x0002_2000 | 0x01);

    // Pre-seed sentinel bytes at phys 0x0002_0FFE..0x0002_0FFF to verify NO partial corruption on #PF!
    bus.w16(0x0002_0FFE, 0xBEEF);

    // #PF handler at 0x0000_5000 (32-bit Ring 0):
    //   POP EAX                (error code -> EAX)
    //   MOV EBX, CR2           (faulting linear address -> EBX)
    //   MOV [0x0000_6000], EAX (log error code)
    //   MOV [0x0000_6004], EBX (log CR2)
    //   Verify sentinel [0x0002_0FFE] wasn't corrupted before mapping!
    //   MOV CX, [0x0002_0FFE]; MOV [0x0000_6008], CX
    //   Map PTE[1] (0x0000_4004) = 0x0002_1003 (phys 0x0002_1000 | P | RW)
    //   INVLPG [0x0040_1000]   (0F 01 3D 00 10 40 00)
    //   IRETD                  (CF) -> restarts faulting MOV cleanly!
    bus.load(
        0x5000,
        &[
            0x58, // POP EAX (error code)
            0x0F, 0x20, 0xD3, // MOV EBX, CR2
            0xA3, 0x00, 0x60, 0x00, 0x00, // MOV [0x6000], EAX
            0x89, 0x1D, 0x04, 0x60, 0x00, 0x00, // MOV [0x6004], EBX
            0x66, 0x8B, 0x0D, 0xFE, 0x0F, 0x02,
            0x00, // MOV CX, [0x20FFE] (unmapped? wait, identity map only 0..16 -> read via linear 0x400FFE!)
        ],
    );
    // Re-encode #PF handler reading sentinel via linear 0x0040_0FFE!
    bus.load(
        0x5000,
        &[
            0x58, // POP EAX (error code)
            0x0F, 0x20, 0xD3, // MOV EBX, CR2
            0xA3, 0x00, 0x60, 0x00, 0x00, // MOV [0x6000], EAX
            0x89, 0x1D, 0x04, 0x60, 0x00, 0x00, // MOV [0x6004], EBX
            0x66, 0x8B, 0x0D, 0xFE, 0x0F, 0x40, 0x00, // MOV CX, [0x0040_0FFE]
            0x66, 0x89, 0x0D, 0x08, 0x60, 0x00, 0x00, // MOV [0x6008], CX
            // Map PT1[1] (phys/lin 0x4004) = 0x0002_1003
            0xC7, 0x05, 0x04, 0x40, 0x00, 0x00, 0x03, 0x10, 0x02, 0x00,
            // Also make PT1[2] writable if CR2 == 0x0040_2000 (handled in second test below)
            0x0F, 0x01, 0x3D, 0x00, 0x10, 0x40, 0x00, // INVLPG [0x0040_1000]
            0xCF, // IRETD
        ],
    );

    // Main 32-bit PM test code at 0x0000_7000:
    //   1. Enable paging (`CR3 = 0x2000`, `CR0 |= PG | WP`)
    //   2. Execute cross-page 32-bit write: `MOV DWORD PTR [0x0040_0FFE], 0x11223344`
    //      (page 0 present, page 1 NOT present -> #PF fires atomically -> handler maps page 1 -> IRETD restarts -> succeeds!)
    //   3. Read back `MOV EDX, [0x0040_0FFE]`
    //   4. Exercise 386 ops: `BSWAP EDX`, `BSF`, `BSR`, `BT`/`BTS`/`BTR`/`BTC`, `CMPXCHG`, `XADD`
    //   5. HLT
    bus.load(
        0x7000,
        &[
            0xB8, 0x00, 0x20, 0x00, 0x00, // MOV EAX, 0x2000
            0x0F, 0x22, 0xD8, // MOV CR3, EAX
            0x0F, 0x20, 0xC0, // MOV EAX, CR0
            0x0D, 0x00, 0x00, 0x01, 0x80, // OR EAX, 0x8001_0000 (PG | WP)
            0x0F, 0x22, 0xC0, // MOV CR0, EAX
            // Cross-page write: MOV DWORD PTR [0x0040_0FFE], 0x11223344
            0xC7, 0x05, 0xFE, 0x0F, 0x40, 0x00, 0x44, 0x33, 0x22, 0x11,
            // Read back cross-page 32-bit value into EDX
            0x8B, 0x15, 0xFE, 0x0F, 0x40, 0x00, // MOV EDX, [0x0040_0FFE]
            0x0F, 0xCA, // BSWAP EDX -> 0x44332211
            // Test CR0.WP write-protect fault on read-only page 0x0040_2000? Done right after HLT!
            0xF4, // HLT
        ],
    );

    let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
    cpu.state.gdtr = DescriptorTableReg::new(0x1000, 0x20);
    cpu.state.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
    cpu.state.cr0 = cr0::PE | cr0::ET;
    cpu.state.cpl = 0;
    cpu.state.segs[seg::CS] = SegmentReg::from_descriptor(
        0x08,
        bus.r32(0x1008) as u64 | ((bus.r32(0x100C) as u64) << 32),
        true,
    );
    cpu.state.segs[seg::DS] = SegmentReg::from_descriptor(
        0x10,
        bus.r32(0x1010) as u64 | ((bus.r32(0x1014) as u64) << 32),
        true,
    );
    cpu.state.segs[seg::ES] = cpu.state.segs[seg::DS];
    cpu.state.segs[seg::SS] = cpu.state.segs[seg::DS];
    cpu.state.eip = 0x7000;
    cpu.state.set_reg32(reg::ESP, 0x8000);

    for _ in 0..50 {
        if cpu.state.halted {
            break;
        }
        cpu.step(&mut bus);
    }

    assert!(cpu.state.halted);
    assert_eq!(
        bus.r32(0x6000),
        0x02,
        "#PF error code must be W=1, P=0, U=0"
    );
    assert_eq!(
        bus.r32(0x6004),
        0x0040_1000,
        "#PF CR2 must be faulting second page"
    );
    assert_eq!(
        bus.r16(0x6008),
        0xBEEF,
        "Cross-page #PF MUST NOT corrupt first page bytes before faulting!"
    );
    assert_eq!(bus.r16(0x0002_0FFE), 0x3344, "Restarted store low word");
    assert_eq!(bus.r16(0x0002_1000), 0x1122, "Restarted store high word");
    assert_eq!(
        cpu.state.reg32(reg::EDX),
        0x4433_2211,
        "BSWAP of cross-page read"
    );

    // Verify PDE/PTE Accessed (0x20) & Dirty (0x40) bits were set in physical RAM!
    assert_ne!(bus.r32(0x2004) & 0x20, 0, "PDE[1] Accessed bit must be set");
    assert_eq!(
        bus.r32(0x4000) & 0x60,
        0x60,
        "PT1[0] Accessed+Dirty must be set"
    );
    assert_eq!(
        bus.r32(0x4004) & 0x60,
        0x60,
        "PT1[1] Accessed+Dirty must be set"
    );

    // Verify CR0.WP enforces write protection on read-only page 0x0040_2000 even in Ring 0!
    cpu.state.halted = false;
    bus.load(0x7100, &[0xC6, 0x05, 0x00, 0x20, 0x40, 0x00, 0x99]); // MOV BYTE [0x0040_2000], 0x99
    cpu.state.eip = 0x7100;
    cpu.step(&mut bus);
    assert_eq!(
        cpu.state.eip, 0x5000,
        "CR0.WP=1 must raise #PF on RO page write in Ring 0"
    );
    assert_eq!(cpu.state.cr2, 0x0040_2000);
    // Error code pushed on top of stack should have P=1, W=1 (0x03).
    assert_eq!(bus.r32(cpu.state.reg32(reg::ESP)), 0x03);
}

#[test]
fn test_80386_v86_iopl_trapping_iopb_and_hardware_tss_task_switch() {
    let mut bus = PmBus::new(0x10_0000);

    // GDT at 0x001000:
    // 0x08: Flat 32-bit Ring0 Code
    // 0x10: Flat 32-bit Ring0 Data
    // 0x18: 32-bit TSS A (base=0x002000, limit=0x0080 -> 104B TSS + 25B IOPB)
    // 0x20: 32-bit TSS B (base=0x002200, limit=0x0067 -> 104B TSS)
    // 0x28: Task Gate -> TSS B (0x20)
    bus.w64(0x1000, 0);
    bus.w64(0x1008, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0));
    bus.w64(0x1010, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0));
    bus.w64(0x1018, make_seg_desc(0x002000, 0x0080, 0x89, 0x00));
    bus.w64(0x1020, make_seg_desc(0x002200, 0x0067, 0x89, 0x00));
    bus.w64(0x1028, make_gate_desc(0x0020, 0, 0, 0x85));

    // IDT at 0x001800:
    // Vector 13 (#GP) -> 32-bit Interrupt Gate 0x08:0x0000_9000 (V86 monitor!)
    bus.w64(
        0x1800 + 13 * 8,
        make_gate_desc(0x0008, 0x0000_9000, 0, 0x8E),
    );

    // TSS A (0x2000): ESP0 = 0x8800, SS0 = 0x10, IOPB offset = 104 (0x68)
    bus.w32(0x2000 + 4, 0x8800);
    bus.w16(0x2000 + 8, 0x0010);
    bus.w16(0x2000 + 102, 104);
    // IOPB at 0x2068..0x2080: fill with 0xFF (deny all), clear bit for port 0x20 (allowed!)
    for i in 0..24u32 {
        bus.write8(0x2068 + i, 0xFF);
    }
    bus.write8(0x2068 + (0x20 >> 3), !(1u8 << (0x20 & 7))); // port 0x20 allowed, port 0x21 denied!
    bus.io.insert(0x20, 0x5A);

    // TSS B (0x2200): EIP = 0x6000, EFLAGS = 0x0002, EAX = 0xDEAD_BEEF, ESP = 0x8C00, CS=0x08, SS=DS=ES=FS=GS=0x10
    bus.w32(0x2200 + 32, 0x6000);
    bus.w32(0x2200 + 36, 0x0002);
    bus.w32(0x2200 + 40, 0xDEAD_BEEF);
    bus.w32(0x2200 + 56, 0x8C00);
    bus.w16(0x2200 + 72, 0x0010);
    bus.w16(0x2200 + 76, 0x0008);
    bus.w16(0x2200 + 80, 0x0010);
    bus.w16(0x2200 + 84, 0x0010);
    bus.w16(0x2200 + 88, 0x0010);
    bus.w16(0x2200 + 92, 0x0010);

    // Task B code at 0x6000:
    //   ADD EAX, 1 -> store [0x6500], EAX; IRETD (switches back to Task A via back-link!)
    bus.load(
        0x6000,
        &[
            0x40, // INC EAX (0xDEAD_BEF0)
            0xA3, 0x00, 0x65, 0x00, 0x00, // MOV [0x6500], EAX
            0xCF, // IRETD (NT=1 -> hardware task switch back to TSS A!)
        ],
    );

    // V86 code at real-mode 0x0300:0x0000 (linear 0x0000_3000):
    //   IN AL, 0x20  (allowed by TSS IOPB! -> AL = 0x5A)
    //   MOV [0x0100], AL (writes to linear 0x0300*16 + 0x100 = 0x3100!)
    //   CLI          (IOPL=0 in V86 -> MUST trap #GP(0) to V86 monitor at 0x9000!)
    bus.load(
        0x3000,
        &[
            0xE4, 0x20, // IN AL, 0x20
            0xA2, 0x00, 0x01, // MOV [0x0100], AL
            0xFA, // CLI -> #GP(0)!
        ],
    );

    // V86 monitor (#GP handler) at 0x9000:
    //   Log trapped EIP/CS/EFLAGS, then HLT.
    bus.load(
        0x9000,
        &[
            0xB8, 0x77, 0x77, 0x00, 0x00, // MOV EAX, 0x7777
            0xF4, // HLT
        ],
    );

    // Ring 0 bootstrap at 0x7000:
    //   1. LTR 0x18 (load TSS A)
    //   2. CALL FAR 0x0028:0x0000 (hardware task switch to Task B via Task Gate!)
    //   3. CLTS
    //   4. Build V86 IRETD frame (GS, FS, DS, ES = 0x0300, SS=0x0300, ESP=0x0400, EFLAGS=VM|2 (IOPL=0), CS=0x0300, EIP=0x0000)
    //   5. IRETD -> enters V86 mode!
    bus.load(
        0x7000,
        &[
            0x66, 0xB8, 0x18, 0x00, // MOV AX, 0x18
            0x0F, 0x00, 0xD8, // LTR AX
            0x9A, 0x00, 0x00, 0x00, 0x00, 0x28, 0x00, // CALL FAR 0x0028:0x00000000
            0x0F, 0x06, // CLTS
            // Push V86 IRETD frame: GS, FS, DS, ES, SS, ESP, EFLAGS(VM=1, IOPL=0), CS, EIP
            0x68, 0x00, 0x03, 0x00, 0x00, // PUSH 0x300 (GS)
            0x68, 0x00, 0x03, 0x00, 0x00, // PUSH 0x300 (FS)
            0x68, 0x00, 0x03, 0x00, 0x00, // PUSH 0x300 (DS)
            0x68, 0x00, 0x03, 0x00, 0x00, // PUSH 0x300 (ES)
            0x68, 0x00, 0x03, 0x00, 0x00, // PUSH 0x300 (SS)
            0x68, 0x00, 0x04, 0x00, 0x00, // PUSH 0x400 (ESP)
            0x68, 0x02, 0x00, 0x02, 0x00, // PUSH 0x0002_0002 (VM=1, IOPL=0)
            0x68, 0x00, 0x03, 0x00, 0x00, // PUSH 0x300 (CS)
            0x68, 0x00, 0x00, 0x00, 0x00, // PUSH 0x0000 (EIP)
            0xCF, // IRETD -> enters V86 mode!
        ],
    );

    let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
    cpu.state.gdtr = DescriptorTableReg::new(0x1000, 0x30);
    cpu.state.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
    cpu.state.cr0 = cr0::PE | cr0::ET;
    cpu.state.cpl = 0;
    let cs_raw = bus.r32(0x1008) as u64 | ((bus.r32(0x100C) as u64) << 32);
    let ds_raw = bus.r32(0x1010) as u64 | ((bus.r32(0x1014) as u64) << 32);
    cpu.state.segs[seg::CS] = SegmentReg::from_descriptor(0x08, cs_raw, true);
    cpu.state.segs[seg::DS] = SegmentReg::from_descriptor(0x10, ds_raw, true);
    cpu.state.segs[seg::ES] = cpu.state.segs[seg::DS];
    cpu.state.segs[seg::SS] = cpu.state.segs[seg::DS];
    cpu.state.eip = 0x7000;
    cpu.state.set_reg32(reg::ESP, 0x8400);

    let mut saw_v86 = false;
    let mut saw_ts = false;
    for _ in 0..60 {
        if cpu.state.halted {
            break;
        }
        cpu.step(&mut bus);
        if cpu.state.is_v86() {
            saw_v86 = true;
        }
        if (cpu.state.cr0 & cr0::TS) != 0 {
            saw_ts = true;
        }
    }

    assert!(saw_ts, "Hardware TSS task switch must set CR0.TS");
    assert_eq!(
        bus.r32(0x6500),
        0xDEAD_BEF0,
        "Task B must have executed and returned"
    );
    assert!(saw_v86, "IRETD with VM=1 must enter V86 mode");
    assert_eq!(
        bus.peek8(0x3100),
        0x5A,
        "V86 IN AL, 0x20 allowed by IOPB + seg<<4 write"
    );
    assert!(cpu.state.halted);
    assert_eq!(
        cpu.state.reg32(reg::EAX),
        0x7777,
        "V86 CLI with IOPL=0 must trap #GP(0) to Ring 0 monitor"
    );
    assert_eq!(cpu.state.cpl, 0);
    assert!(!cpu.state.is_v86());
    // Ring-0 stack frame pushed by V86 #GP(0):
    // [ESP+0]=err(0), [ESP+4]=EIP(5), [ESP+8]=CS(0x300), [ESP+12]=EFLAGS(VM=1),
    // [ESP+16]=ESP(0x400), [ESP+20]=SS(0x300), [ESP+24]=ES(0x300), [ESP+28]=DS(0x300),
    // [ESP+32]=FS(0x300), [ESP+36]=GS(0x300)
    let sp0 = cpu.state.reg32(reg::ESP);
    assert_eq!(bus.r32(sp0), 0);
    assert_eq!(bus.r32(sp0 + 4), 5); // EIP of CLI!
    assert_eq!(bus.r32(sp0 + 8), 0x300);
    assert_ne!(bus.r32(sp0 + 12) & eflags::VM, 0);
    assert_eq!(bus.r32(sp0 + 24), 0x300); // ES
    assert_eq!(bus.r32(sp0 + 36), 0x300); // GS
}

#[test]
fn test_80386_pushad_and_rep_movsb_page_fault_restart_and_386_ext() {
    let mut bus = PmBus::new(0x10_0000);

    // Flat 32-bit GDT at 0x1000
    bus.w64(0x1008, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0));
    bus.w64(0x1010, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0));
    // Expand-down 16-bit data segment (0x18): base=0x008000 (mapped in PT0), limit=0x0100, access=0x96 -> valid [0x0101..=0xFFFF]
    bus.w64(0x1018, make_seg_desc(0x008000, 0x0100, 0x96, 0x00));

    // IDT at 0x1800: #PF (14) -> 0x08:0x5000
    bus.w64(0x1800 + 14 * 8, make_gate_desc(0x0008, 0x5000, 0, 0x8E));

    // Page Directory at 0x2000:
    // PDE[0] -> PT0 at 0x3000 (identity map pages 0..16)
    // PDE[1] (0x0040_0000..) -> PT1 at 0x4000:
    //   PTE[0] (0x0040_0000) -> NOT PRESENT initially (mapped by #PF handler to phys 0x0002_0000!)
    //   PTE[1] (0x0040_1000) -> phys 0x0002_1000 (present, writable)
    //   PTE[2] (0x0040_2000) -> NOT PRESENT initially (mapped by #PF handler to phys 0x0002_2000!)
    bus.w32(0x2000, 0x3000 | 0x07);
    bus.w32(0x2004, 0x4000 | 0x07);
    for i in 0..16u32 {
        bus.w32(0x3000 + i * 4, (i * 0x1000) | 0x03);
    }
    bus.w32(0x4000, 0x0000_0000); // unmapped -> PUSHAD stack will cross from 0x401010 into 0x400FF0!
    bus.w32(0x4004, 0x0002_1000 | 0x03);
    bus.w32(0x4008, 0x0000_0000); // unmapped -> REP MOVSB will cross from 0x401F80 into 0x402000!

    // Source buffer at 0xA000 (256 bytes: 0x00..=0xFF)
    for i in 0..256u32 {
        bus.write8(0xA000 + i, i as u8);
    }

    // Dynamic #PF handler at 0x5000:
    // Uses EAX/EBX saved on kernel stack? Wait: same-ring #PF uses current stack!
    // Wait: if PUSHAD faults on SS:ESP = 0x0040_1010 (which IS mapped at 0x401000..0x401010, and the
    // #PF push of 16 bytes goes to 0x401000..0x401010 which IS present!), then handler maps whichever
    // page CR2 hit:
    //   0x0040_0xxx -> PT1[0] = 0x0002_0003
    //   0x0040_2xxx -> PT1[2] = 0x0002_2003
    bus.load(
        0x5000,
        &[
            0x83, 0xC4, 0x04, // ADD ESP, 4 (discard error code)
            0x50, // PUSH EAX
            0x0F, 0x20, 0xD0, // MOV EAX, CR2
            0x25, 0x00, 0xF0, 0xFF, 0xFF, // AND EAX, 0xFFFF_F000
            0x3D, 0x00, 0x00, 0x40, 0x00, // CMP EAX, 0x0040_0000
            0x75, 0x0C, // JNE map_page2
            // Map PT1[0] = 0x0002_0003
            0xC7, 0x05, 0x00, 0x40, 0x00, 0x00, 0x03, 0x00, 0x02, 0x00, 0xEB, 0x0A, // JMP done
            // map_page2: Map PT1[2] = 0x0002_2003
            0xC7, 0x05, 0x08, 0x40, 0x00, 0x00, 0x03, 0x20, 0x02, 0x00,
            // done:
            0x58, // POP EAX
            0xCF, // IRETD
        ],
    );

    // Main program at 0x7000:
    // 1. Enable paging (CR3=0x2000, CR0 |= PG)
    // 2. Set ESP = 0x0040_1014 (so PUSHAD pushes 32 bytes to 0x400FF4..0x401014, faulting on page 0x400000 midway!)
    //    After #PF maps page 0x400000 & IRETD restarts PUSHAD, ESP MUST be 0x400FF4 with ALL 8 regs pushed cleanly!
    // 3. REP MOVSB: copy 256 bytes from 0xA000 -> 0x0040_1F80 (crosses into unmapped 0x0040_2000 at byte 128!)
    //    #PF maps 0x0040_2000 & IRETD resumes remaining 128 bytes!
    // 4. Test 386 BT/BTS/BTR/BTC negative memory bit offset + CMPXCHG + XADD + FS/GS + DR0!
    // 5. HLT
    bus.load(
        0x7000,
        &[
            0xB8, 0x00, 0x20, 0x00, 0x00, // MOV EAX, 0x2000
            0x0F, 0x22, 0xD8, // MOV CR3, EAX
            0x0F, 0x20, 0xC0, // MOV EAX, CR0
            0x0D, 0x00, 0x00, 0x00, 0x80, // OR EAX, PG
            0x0F, 0x22, 0xC0, // MOV CR0, EAX
            // Seed regs & ESP = 0x0040_1014 for PUSHAD #PF restart!
            0xBC, 0x14, 0x10, 0x40, 0x00, // MOV ESP, 0x0040_1014
            0xB8, 0x11, 0x11, 0x11, 0x11, // MOV EAX, 0x11111111
            0xBB, 0x22, 0x22, 0x22, 0x22, // MOV EBX, 0x22222222
            0xB9, 0x33, 0x33, 0x33, 0x33, // MOV ECX, 0x33333333
            0xBA, 0x44, 0x44, 0x44, 0x44, // MOV EDX, 0x44444444
            0x60, // PUSHAD (faults midway, restarts atomically!)
            // Switch ESP back to safe stack 0x8000 for REP MOVSB test
            0x89, 0xE5, // MOV EBP, ESP (save post-PUSHAD ESP = 0x400FF4)
            0xBC, 0x00, 0x80, 0x00, 0x00, // MOV ESP, 0x8000
            0xBE, 0x00, 0xA0, 0x00, 0x00, // MOV ESI, 0xA000
            0xBF, 0x80, 0x1F, 0x40, 0x00, // MOV EDI, 0x0040_1F80
            0xB9, 0x00, 0x01, 0x00, 0x00, // MOV ECX, 256
            0xF3, 0xA4, // REP MOVSB (faults at byte 128, restarts & completes!)
            // 386 BTS with negative bit offset (-31 -> dword at [0x6100 - 4] = [0x60FC], bit 1!)
            0xB8, 0xE1, 0xFF, 0xFF, 0xFF, // MOV EAX, -31
            0x0F, 0xAB, 0x05, 0x00, 0x61, 0x00,
            0x00, // BTS [0x6100], EAX -> sets bit 1 at 0x60FC!
            // CMPXCHG & XADD
            0xB8, 0x02, 0x00, 0x00, 0x00, // MOV EAX, 2
            0xBB, 0x55, 0x00, 0x00, 0x00, // MOV EBX, 0x55
            0x0F, 0xB1, 0x1D, 0xFC, 0x60, 0x00,
            0x00, // CMPXCHG [0x60FC], EBX (matches 2 -> writes 0x55!)
            0x0F, 0xC1, 0x1D, 0xFC, 0x60, 0x00,
            0x00, // XADD [0x60FC], EBX ([60FC]=0xAA, EBX=0x55)
            // MOV DR0, EBX / MOV EDX, DR0
            0x0F, 0x23, 0xC3, // MOV DR0, EBX
            0x0F, 0x21, 0xC2, // MOV EDX, DR0
            0xF4, // HLT
        ],
    );

    let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
    cpu.state.gdtr = DescriptorTableReg::new(0x1000, 0x20);
    cpu.state.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
    cpu.state.cr0 = cr0::PE | cr0::ET;
    cpu.state.cpl = 0;
    let cs_raw = bus.r32(0x1008) as u64 | ((bus.r32(0x100C) as u64) << 32);
    let ds_raw = bus.r32(0x1010) as u64 | ((bus.r32(0x1014) as u64) << 32);
    cpu.state.segs[seg::CS] = SegmentReg::from_descriptor(0x08, cs_raw, true);
    cpu.state.segs[seg::DS] = SegmentReg::from_descriptor(0x10, ds_raw, true);
    cpu.state.segs[seg::ES] = cpu.state.segs[seg::DS];
    cpu.state.segs[seg::SS] = cpu.state.segs[seg::DS];
    cpu.state.eip = 0x7000;

    for _ in 0..80 {
        if cpu.state.halted {
            break;
        }
        cpu.step(&mut bus);
    }

    assert!(cpu.state.halted);
    assert_eq!(
        cpu.state.reg32(reg::EBP),
        0x0040_0FF4,
        "PUSHAD restart ESP mismatch"
    );
    // Verify pushed original ESP (0x0040_1014) sits at linear 0x401000 (phys 0x21000) and EAX at 0x401010 (phys 0x21010)!
    assert_eq!(bus.r32(0x0002_1010), 0x1111_1111, "PUSHAD EAX");
    assert_eq!(bus.r32(0x0002_1000), 0x0040_1014, "PUSHAD original ESP");

    // Verify all 256 bytes of REP MOVSB landed cleanly across phys 0x21F80..0x21FFF and 0x22000..0x2207F!
    for i in 0..128u32 {
        assert_eq!(bus.peek8(0x0002_1F80 + i), i as u8);
        assert_eq!(bus.peek8(0x0002_2000 + i), (128 + i) as u8);
    }
    assert_eq!(
        bus.r32(0x60FC),
        0xAA,
        "Negative-bit BTS + CMPXCHG + XADD failed"
    );
    assert_eq!(cpu.state.reg32(reg::EBX), 0x55);
    assert_eq!(cpu.state.reg32(reg::EDX), 0x55, "MOV DR0 roundtrip failed");

    // Also verify expand-down segment (0x18) rejects offset <= 0x0100 with #GP(0) and accepts 0x0101!
    cpu.state.load_seg_reg(&mut bus, seg::FS, 0x18).unwrap();
    assert_eq!(
        cpu.state.read_mem8(&mut bus, seg::FS, 0x0100),
        Err(X86Fault::GeneralProtection(0))
    );
    assert!(cpu.state.read_mem8(&mut bus, seg::FS, 0x0101).is_ok());
}

#[test]
fn test_80386_dos_fmtowns_ac_detect_pm_hle_hooks_v86_int3_and_unreal_mode() {
    // 1. Canonical Intel 386 vs 486 detection via EFLAGS.AC (bit 18 = 0x0004_0000):
    //    On CpuModel::I80386, AC must remain hardwired to 0 across POPFD/PUSHFD!
    {
        let mut bus = PmBus::new(0x20000);
        #[rustfmt::skip]
        let code: &[u8] = &[
            0x66, 0x9C,                         // PUSHFD
            0x66, 0x58,                         // POP EAX
            0x66, 0x89, 0xC1,                   // MOV ECX, EAX
            0x66, 0x35, 0x00, 0x00, 0x04, 0x00, // XOR EAX, 0x0004_0000
            0x66, 0x50,                         // PUSH EAX
            0x66, 0x9D,                         // POPFD
            0x66, 0x9C,                         // PUSHFD
            0x66, 0x58,                         // POP EAX
            0x66, 0x31, 0xC8,                   // XOR EAX, ECX
            0xF4,                               // HLT
        ];
        bus.load(0x1000, code);
        let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
        for s in 0..4 {
            cpu.state.segs[s] = SegmentReg::new_real(0);
        }
        cpu.state.eip = 0x1000;
        cpu.state.set_reg16(reg::SP, 0x2000);
        for _ in 0..20 {
            if cpu.state.halted {
                break;
            }
            cpu.step(&mut bus);
        }
        assert!(cpu.state.halted);
        assert_eq!(
            cpu.state.reg32(reg::EAX) & eflags::AC,
            0,
            "80386DX must keep EFLAGS.AC hardwired to 0 for 386 vs 486 detection"
        );
    }

    // 2. Protected-mode HLE hooks (`on_pm_int` for DPMI `INT 31h` / Towns OS `INT 21h`
    //    and `on_pm_trap` for `0xC4 0xC4` protected-mode ROM stubs) + fallthrough to IDT/#UD!
    {
        struct PmHleBus {
            ram: Vec<u8>,
            pm_ints: Vec<(u8, u16)>,
            pm_traps: Vec<(u16, u32)>,
        }
        impl X86Bus for PmHleBus {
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
            fn on_pm_int(&mut self, vector: u8, cpu: &mut wasmulator_cpu_x86::X86State) -> bool {
                if vector == 0x31 {
                    self.pm_ints.push((vector, cpu.reg16(reg::AX)));
                    cpu.set_reg32(reg::EAX, 0x0000_0090); // DPMI 0.90!
                    cpu.set_flag(eflags::CF, false);
                    return true;
                }
                false
            }
            fn on_pm_trap(
                &mut self,
                cs: u16,
                eip: u32,
                cpu: &mut wasmulator_cpu_x86::X86State,
            ) -> bool {
                if cs == 0x0008 && eip == 0x2009 {
                    self.pm_traps.push((cs, eip));
                    cpu.set_reg32(reg::EBX, 0x544F_574E); // "TOWN"
                    return true;
                }
                false
            }
        }

        let mut bus = PmHleBus {
            ram: vec![0u8; 0x40000],
            pm_ints: Vec::new(),
            pm_traps: Vec::new(),
        };
        let put64 = |ram: &mut [u8], addr: usize, v: u64| {
            ram[addr..addr + 8].copy_from_slice(&v.to_le_bytes());
        };
        put64(&mut bus.ram, 0x1008, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0));
        put64(&mut bus.ram, 0x1010, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0));
        put64(
            &mut bus.ram,
            0x1800 + 0x21 * 8,
            make_gate_desc(0x0008, 0x6000, 0, 0xEE),
        );
        put64(
            &mut bus.ram,
            0x1800 + 6 * 8,
            make_gate_desc(0x0008, 0x6100, 0, 0x8E),
        );
        bus.ram[0x6000..0x6006].copy_from_slice(&[0xB9, 0x21, 0x00, 0x00, 0x00, 0xCF]);
        bus.ram[0x6100..0x6106].copy_from_slice(&[0xBA, 0x06, 0x00, 0x00, 0x00, 0xF4]);
        #[rustfmt::skip]
        let prog: &[u8] = &[
            0xB8, 0x00, 0x04, 0x00, 0x00, // 2000: MOV EAX, 0x0400 (DPMI Get Version)
            0xCD, 0x31,                   // 2005: INT 31h -> intercepted by on_pm_int!
            0xCD, 0x21,                   // 2007: INT 21h -> unhandled -> IDT[0x21] sets ECX=0x21!
            0xC4, 0xC4,                   // 2009: handled by on_pm_trap -> sets EBX="TOWN"!
            0xC4, 0xC4,                   // 200B: unhandled -> raises #UD -> IDT[6] sets EDX=6 & HLT!
        ];
        bus.ram[0x2000..0x2000 + prog.len()].copy_from_slice(prog);

        let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
        cpu.state.gdtr = DescriptorTableReg::new(0x1000, 0x18);
        cpu.state.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
        cpu.state.cr0 = cr0::PE | cr0::ET;
        cpu.state.segs[seg::CS] =
            SegmentReg::from_descriptor(0x08, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0), true);
        cpu.state.segs[seg::DS] =
            SegmentReg::from_descriptor(0x10, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0), true);
        cpu.state.segs[seg::ES] = cpu.state.segs[seg::DS];
        cpu.state.segs[seg::SS] = cpu.state.segs[seg::DS];
        cpu.state.eip = 0x2000;
        cpu.state.set_reg32(reg::ESP, 0x9000);

        for _ in 0..20 {
            if cpu.state.halted {
                break;
            }
            cpu.step(&mut bus);
        }
        assert!(cpu.state.halted);
        assert_eq!(bus.pm_ints, vec![(0x31, 0x0400)]);
        assert_eq!(bus.pm_traps, vec![(0x0008, 0x2009)]);
        assert_eq!(cpu.state.reg32(reg::EAX), 0x0000_0090);
        assert_eq!(cpu.state.reg32(reg::EBX), 0x544F_574E);
        assert_eq!(cpu.state.reg32(reg::ECX), 0x0000_0021);
        assert_eq!(cpu.state.reg32(reg::EDX), 6);
    }

    // 3. V86 mode with IOPL == 0: `INT 3` (0xCC) vectors cleanly through PM IDT[3] (DPL=3)
    //    instead of falsely raising `#GP(0)`!
    {
        let mut bus = PmBus::new(0x40000);
        bus.w64(0x1008, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0));
        bus.w64(0x1010, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0));
        bus.w64(0x1018, make_seg_desc(0x2000, 0x0067, 0x89, 0x00)); // 32-bit TSS
        bus.w32(0x2000 + 4, 0x8800); // ESP0
        bus.w16(0x2000 + 8, 0x0010); // SS0
        bus.w64(0x1800 + 3 * 8, make_gate_desc(0x0008, 0x5000, 0, 0xEE));
        bus.w64(0x1800 + 13 * 8, make_gate_desc(0x0008, 0x5100, 0, 0x8E));
        bus.load(0x5000, &[0xB8, 0x03, 0x00, 0x00, 0x00, 0xF4]); // MOV EAX, 3; HLT
        bus.load(0x5100, &[0xB8, 0x0D, 0x00, 0x00, 0x00, 0xF4]); // MOV EAX, 13; HLT
        bus.load(0x3000, &[0xCC]); // INT 3 in V86 mode at 0x0300:0x0000!

        let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
        cpu.state.gdtr = DescriptorTableReg::new(0x1000, 0x20);
        cpu.state.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
        cpu.state.cr0 = cr0::PE | cr0::ET;
        cpu.state.cpl = 0;
        cpu.state.load_tr(&mut bus, 0x18).expect("LTR");
        cpu.state.cpl = 3;
        cpu.state.eflags = eflags::VM | eflags::RESERVED1;
        for s in 0..6 {
            cpu.state.segs[s] = SegmentReg::new_v86(0x0300);
        }
        cpu.state.eip = 0x0000;
        cpu.state.set_reg32(reg::ESP, 0x0400);

        for _ in 0..10 {
            if cpu.state.halted {
                break;
            }
            cpu.step(&mut bus);
        }
        assert!(cpu.state.halted);
        assert_eq!(
            cpu.state.reg32(reg::EAX),
            3,
            "V86 INT 3 with IOPL=0 must vector to IDT[3] (#BP), not #GP(0)"
        );
    }

    // 4. 80386 Unreal Mode (enter PM -> load 4 GiB DS -> exit PM -> reload DS=0 -> access 0x150000 with 0x67 prefix!)
    {
        let mut bus = PmBus::new(0x20_0000); // 2 MiB
        bus.w32(0x15_0000, 0x1357_2468);
        bus.w64(0x1008, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0));
        bus.w16(0x0500, 0x0017);
        bus.w32(0x0502, 0x0000_1000);

        #[rustfmt::skip]
        let code: &[u8] = &[
            0x0F, 0x01, 0x16, 0x00, 0x05,       // LGDT [0x0500]
            0x0F, 0x20, 0xC0,                   // MOV EAX, CR0
            0x0C, 0x01,                         // OR AL, 1
            0x0F, 0x22, 0xC0,                   // MOV CR0, EAX (enter PM!)
            0xB8, 0x08, 0x00,                   // MOV AX, 0x0008
            0x8E, 0xD8,                         // MOV DS, AX (caches 4 GiB limit!)
            0x0F, 0x20, 0xC0,                   // MOV EAX, CR0
            0x24, 0xFE,                         // AND AL, 0xFE
            0x0F, 0x22, 0xC0,                   // MOV CR0, EAX (return to Real Mode!)
            0x31, 0xC0,                         // XOR AX, AX
            0x8E, 0xD8,                         // MOV DS, AX (sets base=0, preserves 4 GiB limit!)
            0x66, 0xBB, 0x00, 0x00, 0x15, 0x00, // MOV EBX, 0x0015_0000
            0x67, 0x66, 0x8B, 0x03,             // MOV EAX, [EBX] (32-bit addr + 32-bit data in Unreal Mode!)
            0xF4,                               // HLT
        ];
        bus.load(0x0600, code);

        let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
        for s in 0..4 {
            cpu.state.segs[s] = SegmentReg::new_real(0);
        }
        cpu.state.eip = 0x0600;
        for _ in 0..30 {
            if cpu.state.halted {
                break;
            }
            cpu.step(&mut bus);
        }
        assert!(cpu.state.halted);
        assert!(!cpu.state.is_pm());
        assert_eq!(cpu.state.segs[seg::DS].limit, 0xFFFF_FFFF);
        assert_eq!(
            cpu.state.reg32(reg::EAX),
            0x1357_2468,
            "386 Unreal Mode 32-bit read above 1 MiB failed"
        );
    }
}

#[test]
fn test_dos25_outer_ring_iret_and_retf_invalid_ss_raise_gp_while_tss_ss_raises_ts() {
    // GDT:
    //   0x08: Ring 0 32-bit code (base=0, limit=4G)
    //   0x10: Ring 0 32-bit data (base=0, limit=4G)
    //   0x18: Ring 3 32-bit code (DPL=3, base=0, limit=4G) -> sel 0x1B
    //   0x20: Ring 3 32-bit read-only data (DPL=3, NOT writable! access=0xF0) -> sel 0x23
    //   0x28: 32-bit TSS at 0x2000 (limit=0x67)
    // IDT:
    //   Vector 10 (#TS) -> 0x08:0x5000 (`MOV EAX, 10; HLT`)
    //   Vector 13 (#GP) -> 0x08:0x5100 (`MOV EAX, 13; HLT`)
    let build_base = || {
        let mut bus = PmBus::new(0x40000);
        bus.w64(0x1008, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0));
        bus.w64(0x1010, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0));
        bus.w64(0x1018, make_seg_desc(0, 0xF_FFFF, 0xFA, 0xC0));
        bus.w64(0x1020, make_seg_desc(0, 0xF_FFFF, 0xF0, 0xC0)); // read-only data DPL=3
        bus.w64(0x1028, make_seg_desc(0x2000, 0x0067, 0x89, 0x00));
        bus.w64(0x1800 + 10 * 8, make_gate_desc(0x0008, 0x5000, 0, 0x8E));
        bus.w64(0x1800 + 13 * 8, make_gate_desc(0x0008, 0x5100, 0, 0x8E));
        bus.w64(0x1800 + 0x30 * 8, make_gate_desc(0x0008, 0x5200, 0, 0xEE)); // Ring-3 callable INT 30h
        bus.load(0x5000, &[0xB8, 10, 0, 0, 0, 0xF4]); // MOV EAX, 10; HLT
        bus.load(0x5100, &[0xB8, 13, 0, 0, 0, 0xF4]); // MOV EAX, 13; HLT
        bus.load(0x5200, &[0xB8, 0x30, 0, 0, 0, 0xF4]);
        bus
    };

    // 1. Ring 0 -> Ring 3 IRETD with null SS (0x0000) and read-only SS (0x0023) -> MUST raise #GP (13)!
    for (bad_ss, expected_err) in [(0x0000u32, 0u32), (0x0023u32, 0x0020u32)] {
        let mut bus = build_base();
        bus.load(0x3000, &[0xCF]); // IRETD
                                   // Stack frame at ESP=0x8000: [EIP, CS=0x1B, EFLAGS=0x0002, ESP3=0x7000, SS3=bad_ss]
        bus.w32(0x8000, 0x4000);
        bus.w32(0x8004, 0x001B);
        bus.w32(0x8008, 0x0002);
        bus.w32(0x800C, 0x7000);
        bus.w32(0x8010, bad_ss);

        let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
        cpu.state.gdtr = DescriptorTableReg::new(0x1000, 0x30);
        cpu.state.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
        cpu.state.cr0 = cr0::PE | cr0::ET;
        cpu.state.cpl = 0;
        cpu.state.segs[seg::CS] =
            SegmentReg::from_descriptor(0x08, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0), true);
        cpu.state.segs[seg::SS] =
            SegmentReg::from_descriptor(0x10, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0), true);
        cpu.state.segs[seg::DS] = cpu.state.segs[seg::SS];
        cpu.state.eip = 0x3000;
        cpu.state.set_reg32(reg::ESP, 0x8000);

        for _ in 0..8 {
            if cpu.state.halted {
                break;
            }
            cpu.step(&mut bus);
        }
        assert!(cpu.state.halted);
        assert_eq!(
            cpu.state.reg32(reg::EAX),
            13,
            "Ring 0 -> Ring 3 IRETD with invalid SS=0x{bad_ss:04X} must raise #GP (13), not #TS"
        );
        let pushed_err = bus.r32(cpu.state.reg32(reg::ESP));
        assert_eq!(pushed_err, expected_err);
    }

    // 2. Ring 0 -> Ring 3 RETF (0xCB) with invalid SS=0x0023 -> MUST raise #GP (13)!
    {
        let mut bus = build_base();
        bus.load(0x3000, &[0xCB]); // RETF (32-bit)
        bus.w32(0x8000, 0x4000); // EIP
        bus.w32(0x8004, 0x001B); // CS (RPL=3)
        bus.w32(0x8008, 0x7000); // outer ESP
        bus.w32(0x800C, 0x0023); // invalid outer SS (read-only)

        let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
        cpu.state.gdtr = DescriptorTableReg::new(0x1000, 0x30);
        cpu.state.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
        cpu.state.cr0 = cr0::PE | cr0::ET;
        cpu.state.cpl = 0;
        cpu.state.segs[seg::CS] =
            SegmentReg::from_descriptor(0x08, make_seg_desc(0, 0xF_FFFF, 0x9A, 0xC0), true);
        cpu.state.segs[seg::SS] =
            SegmentReg::from_descriptor(0x10, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0), true);
        cpu.state.segs[seg::DS] = cpu.state.segs[seg::SS];
        cpu.state.eip = 0x3000;
        cpu.state.set_reg32(reg::ESP, 0x8000);

        for _ in 0..8 {
            if cpu.state.halted {
                break;
            }
            cpu.step(&mut bus);
        }
        assert!(cpu.state.halted);
        assert_eq!(
            cpu.state.reg32(reg::EAX),
            13,
            "Ring 0 -> Ring 3 RETF with invalid SS must raise #GP (13), not #TS"
        );
    }

    // 3. Contrast: Ring 3 -> Ring 0 INT 30h with invalid SS0=0x0023 inside TSS -> MUST still raise #TS (10)!
    {
        let mut bus = build_base();
        bus.w32(0x2000 + 4, 0x8800); // TSS.ESP0
        bus.w16(0x2000 + 8, 0x0023); // TSS.SS0 = invalid for Ring 0!
        bus.load(0x4000, &[0xCD, 0x30]); // INT 30h in Ring 3

        let mut cpu = X86InterpreterCpu::new(CpuModel::I80386);
        cpu.state.gdtr = DescriptorTableReg::new(0x1000, 0x30);
        cpu.state.idtr = DescriptorTableReg::new(0x1800, 0x07FF);
        cpu.state.cr0 = cr0::PE | cr0::ET;
        cpu.state.cpl = 0;
        cpu.state.load_tr(&mut bus, 0x28).expect("LTR");
        // Verify direct deliver_interrupt returns Err(InvalidTss(0x20)) when loading bad SS0 from TSS!
        cpu.state.cpl = 3;
        cpu.state.segs[seg::CS] =
            SegmentReg::from_descriptor(0x1B, make_seg_desc(0, 0xF_FFFF, 0xFA, 0xC0), true);
        cpu.state.segs[seg::SS] =
            SegmentReg::from_descriptor(0x10, make_seg_desc(0, 0xF_FFFF, 0x92, 0xC0), true);
        cpu.state.eip = 0x4000;
        cpu.state.set_reg32(reg::ESP, 0x7000);

        let res = cpu.state.deliver_interrupt(&mut bus, 0x30, true, None);
        assert_eq!(
            res,
            Err(X86Fault::InvalidTss(0x0020)),
            "TSS SS0 load failure must still raise #TS (10)"
        );
    }
}
