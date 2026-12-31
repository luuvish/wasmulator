// SPDX-License-Identifier: MIT
//! Clean-Room Sega Saturn HLE BIOS:
//! - Synthesizes a valid `512 KiB` big-endian SH-2 BIOS ROM (`0x0000_0000..=0x0007_FFFF`)
//!   with clean-room reset vectors, default `RTE; NOP` exception handler, SCU interrupt
//!   `JSR -> RTE` trampolines (`0x40..=0x5F`), Slave SH-2 FTI/task dispatch loop, and
//!   `SYS_*` / `BUP_*` HLE syscall stubs (trapping through `0x000F_E000`).
//! - Implements `SYS_SETSCUINT`, `SYS_GETSCUINT`, `SYS_SETSHINT`, `SYS_GETSHINT`,
//!   `SYS_SETSCUIM`, `SYS_CHGSCUIM`, `SYS_CHGSYSCK`, `SYS_CHGUIPR`,
//!   `SYS_TASSEMAPHORE`, `SYS_CLRSEMAPHORE`, data shadows (`0x0600_0324`, `0x0600_0348`),
//!   and `BUP_*` (`BUP_Init`, `BUP_SelPart`, `BUP_Format`, `BUP_Stat`, `BUP_Write`,
//!   `BUP_Read`, `BUP_Delete`, `BUP_Dir`, `BUP_Verify`, `BUP_GetDate`, `BUP_SetDate`).
//! - Seamlessly overridden when an optional local BYO `saturn-bios` (`512 KiB`) is mounted.

use serde::{Deserialize, Serialize};
use wasmulator_cpu_sh2::Sh2Cpu;

use crate::bus::SaturnBus;
use crate::loader::SATURN_BOOT_ENTRY_PC;
use crate::profile::{SaturnClockSpeed, SATURN_BIOS_BYTES};

/// Clean-room HLE BIOS syscall MMIO trigger window (inside BIOS mirror tail; active only in HLE mode).
pub const HLE_SYSCALL_MMIO_BASE: u32 = 0x000F_E000;
pub const HLE_SYSCALL_MMIO_END: u32 = 0x000F_E0FF;
/// Read-only HLE MMIO window exposing the 32 registered SCU `RTS`-terminated user handlers
/// (`0x40..=0x5F`) to the BIOS ROM SCU interrupt trampolines (cache-through at `0x200F_E100`).
pub const HLE_SCU_HANDLER_TABLE_BASE: u32 = 0x000F_E100;
pub const HLE_SCU_HANDLER_TABLE_END: u32 = 0x000F_E17F;

/// Clean-room Master SH-2 initial stack pointer (`0x0600_2000`).
pub const SATURN_MASTER_INITIAL_SP: u32 = 0x0600_2000;
/// Clean-room Slave SH-2 initial stack pointer (`0x0600_1000`).
pub const SATURN_SLAVE_INITIAL_SP: u32 = 0x0600_1000;
/// Master SH-2 default Vector Base Register (`0x0600_0000`).
pub const SATURN_MASTER_VBR: u32 = 0x0600_0000;
/// Slave SH-2 default Vector Base Register (`0x0600_0400`).
pub const SATURN_SLAVE_VBR: u32 = 0x0600_0400;
/// Official Sega Saturn WRAM-H Slave SH-2 entry mailbox (`0x0600_0250`).
pub const SATURN_SLAVE_ENTRY_MAILBOX: u32 = 0x0600_0250;

/// BIOS ROM addresses for clean-room stubs and SCU interrupt trampolines.
pub const HLE_DEFAULT_RTE_PC: u32 = 0x0000_0400;
pub const HLE_SLAVE_IDLE_PC: u32 = 0x0000_0500;
pub const HLE_STUB_TABLE_BASE: u32 = 0x0000_1000;
pub const HLE_STUB_STRIDE: u32 = 0x20;
/// Per-vector (`0x40..=0x5F`) SCU `JSR -> RTE` trampoline entry stubs (`32 × 16 B`).
pub const HLE_SCU_TRAMPOLINE_BASE: u32 = 0x0000_2000;
pub const HLE_SCU_TRAMPOLINE_STRIDE: u32 = 0x10;
/// Shared SCU interrupt trampoline body saving `R0..R7/PR/MACH/MACL`, calling user handler, and `RTE`.
pub const HLE_SCU_COMMON_TRAMPOLINE: u32 = 0x0000_2200;

/// Clean-room HLE syscall identifiers (written to `HLE_SYSCALL_MMIO_BASE` by BIOS ROM stubs).
pub mod hle_syscall {
    pub const SYS_SETSCUINT: u32 = 0;
    pub const SYS_GETSCUINT: u32 = 1;
    pub const SYS_SETSHINT: u32 = 2;
    pub const SYS_GETSHINT: u32 = 3;
    pub const SYS_SETSCUIM: u32 = 4;
    pub const SYS_CHGSCUIM: u32 = 5;
    pub const SYS_GETSCUIM: u32 = 6;
    pub const SYS_CHGSYSCK: u32 = 7;
    pub const SYS_GETSYSCK: u32 = 8;
    pub const SYS_TASSEMAPHORE: u32 = 9;
    pub const SYS_CLRSEMAPHORE: u32 = 10;
    pub const SYS_CHGUIPR: u32 = 11;
    pub const BUP_INIT: u32 = 12;
    pub const BUP_SEL_PART: u32 = 13;
    pub const BUP_FORMAT: u32 = 14;
    pub const BUP_STAT: u32 = 15;
    pub const BUP_WRITE: u32 = 16;
    pub const BUP_READ: u32 = 17;
    pub const BUP_DELETE: u32 = 18;
    pub const BUP_DIR: u32 = 19;
    pub const BUP_VERIFY: u32 = 20;
    pub const BUP_GET_DATE: u32 = 21;
    pub const BUP_SET_DATE: u32 = 22;
    pub const COUNT: u32 = 23;
}

/// Computes the BIOS ROM entry address of clean-room HLE stub `id`.
#[inline]
pub const fn stub_addr(id: u32) -> u32 {
    HLE_STUB_TABLE_BASE + id * HLE_STUB_STRIDE
}

/// Computes the BIOS ROM SCU `JSR -> RTE` trampoline entry address for SCU vector `0x40..=0x5F`.
#[inline]
pub const fn scu_trampoline_addr(vec: u32) -> u32 {
    HLE_SCU_TRAMPOLINE_BASE + (vec.wrapping_sub(0x40) & 0x1F) * HLE_SCU_TRAMPOLINE_STRIDE
}

/// Clean-room HLE BIOS runtime state serialized with SaveStates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleBiosState {
    pub semaphores: [u8; 32],
    pub active_bup_partition: u16,
    pub syscalls_handled: u64,
    /// User `RTS`-terminated C handlers registered via `SYS_SETSCUINT(0x40..=0x5F, fn)`.
    #[serde(default)]
    pub scu_int_handlers: [u32; 32],
    /// User interrupt priority masks registered via `SYS_CHGUIPR(table_ptr)`.
    #[serde(default)]
    pub scu_uipr: [u32; 32],
}

impl Default for HleBiosState {
    fn default() -> Self {
        Self {
            semaphores: [0; 32],
            active_bup_partition: 0,
            syscalls_handled: 0,
            scu_int_handlers: [0; 32],
            scu_uipr: [0x0000_FFFF; 32],
        }
    }
}

impl HleBiosState {
    pub fn reset(&mut self) {
        self.semaphores = [0; 32];
        self.active_bup_partition = 0;
        self.syscalls_handled = 0;
        self.scu_int_handlers = [0; 32];
        self.scu_uipr = [0x0000_FFFF; 32];
    }
}

/// Synthesizes a 100% clean-room `512 KiB` Sega Saturn HLE BIOS ROM image (zero proprietary bytes).
pub fn build_clean_room_hle_bios_rom() -> Vec<u8> {
    let mut rom = vec![0u8; SATURN_BIOS_BYTES];

    let put_u16 = |buf: &mut [u8], addr: u32, val: u16| {
        let a = addr as usize;
        let b = val.to_be_bytes();
        buf[a] = b[0];
        buf[a + 1] = b[1];
    };
    let put_u32 = |buf: &mut [u8], addr: u32, val: u32| {
        let a = addr as usize;
        let b = val.to_be_bytes();
        buf[a..a + 4].copy_from_slice(&b);
    };

    // Architectural SH-2 Reset Vectors (0..=3)
    put_u32(&mut rom, 0x00, SATURN_BOOT_ENTRY_PC);
    put_u32(&mut rom, 0x04, SATURN_MASTER_INITIAL_SP);
    put_u32(&mut rom, 0x08, SATURN_BOOT_ENTRY_PC);
    put_u32(&mut rom, 0x0C, SATURN_MASTER_INITIAL_SP);

    // Default clean-room exception handler at 0x0000_0400: `RTE; NOP`
    put_u16(&mut rom, HLE_DEFAULT_RTE_PC, 0x002B); // RTE
    put_u16(&mut rom, HLE_DEFAULT_RTE_PC + 2, 0x0009); // NOP

    // Clean-room Slave SH-2 idle/mailbox loop at 0x0000_0500:
    //   MOV.L @(pc+12), R1  ; R1 = 0x2600_0250 (official cache-through Slave entry mailbox)
    // loop:
    //   MOV.L @R1, R0       ; R0 = *(u32*)0x2600_0250
    //   TST R0, R0
    //   BT loop_sleep
    //   JMP @R0
    //   NOP
    // loop_sleep:
    //   NOP
    //   BRA loop
    //   NOP
    let mut pc = HLE_SLAVE_IDLE_PC;
    put_u16(&mut rom, pc, 0xD104); // MOV.L @(0x10 + (pc+4)&!3), R1 -> 0x0514
    pc += 2;
    put_u16(&mut rom, pc, 0x6012); // loop (0x0502): MOV.L @R1, R0
    pc += 2;
    put_u16(&mut rom, pc, 0x2008); // TST R0, R0
    pc += 2;
    put_u16(&mut rom, pc, 0x8901); // BT +2 (0x050C)
    pc += 2;
    put_u16(&mut rom, pc, 0x402B); // JMP @R0
    pc += 2;
    put_u16(&mut rom, pc, 0x0009); // NOP (delay slot)
    pc += 2;
    put_u16(&mut rom, pc, 0x0009); // 0x050C: NOP
    pc += 2;
    put_u16(&mut rom, pc, 0xAFF8); // 0x050E: BRA -16 (0x050E+4-16 = 0x0502)
    pc += 2;
    put_u16(&mut rom, pc, 0x0009); // 0x0510: NOP
    pc += 2;
    put_u16(&mut rom, pc, 0x0009); // 0x0512: padding
    put_u32(&mut rom, 0x0514, 0x2000_0000 | SATURN_SLAVE_ENTRY_MAILBOX); // Cache-through mailbox

    // Clean-room HLE syscall stubs (`0x0000_1000 + id * 0x20`):
    //   MOV.L @(disp, PC), R0  ; HLE_SYSCALL_MMIO_BASE
    //   MOV.L @(disp, PC), R1  ; syscall id
    //   MOV.L R1, @R0          ; triggers SaturnBus::pending_hle_syscall
    //   RTS
    //   NOP
    //   .align 4
    //   .long HLE_SYSCALL_MMIO_BASE
    //   .long id
    for id in 0..hle_syscall::COUNT {
        let base = stub_addr(id);
        // base+0: MOV.L @(pc+12), R0 -> addr = (base+4 & !3) + 8 = base+12
        put_u16(&mut rom, base, 0xD002);
        // base+2: MOV.L @(pc+14), R1 -> addr = (base+6 & !3) + 12 = base+16
        put_u16(&mut rom, base + 2, 0xD103);
        // base+4: MOV.L R1, @R0
        put_u16(&mut rom, base + 4, 0x2012);
        // base+6: RTS
        put_u16(&mut rom, base + 6, 0x000B);
        // base+8: NOP (delay slot)
        put_u16(&mut rom, base + 8, 0x0009);
        // base+10: padding
        put_u16(&mut rom, base + 10, 0x0009);
        // base+12: literal MMIO address
        put_u32(&mut rom, base + 12, HLE_SYSCALL_MMIO_BASE);
        // base+16: literal syscall ID
        put_u32(&mut rom, base + 16, id);
    }

    // Clean-room SCU Interrupt `JSR -> RTE` trampolines (`0x0000_2000 + idx * 0x10`, `idx = 0..32`)
    // for `SYS_SETSCUINT(0x40..=0x5F, fn)`. Saves all SH-2 caller-saved registers
    // (`R0..R7`, `PR`, `MACH`, `MACL`), invokes `RTS`-terminated user C handler `fn`,
    // restores all registers, and exits cleanly via `RTE; NOP`.
    for idx in 0..32u32 {
        let base = HLE_SCU_TRAMPOLINE_BASE + idx * HLE_SCU_TRAMPOLINE_STRIDE;
        let bra_pc = base + 6;
        let disp = ((HLE_SCU_COMMON_TRAMPOLINE as i32 - (bra_pc as i32 + 4)) / 2) as u16 & 0x0FFF;
        put_u16(&mut rom, base, 0x2F06); // MOV.L R0, @-R15
        put_u16(&mut rom, base + 2, 0x2F16); // MOV.L R1, @-R15
        put_u16(&mut rom, base + 4, 0xE000 | (idx as u16)); // MOV #idx, R0
        put_u16(&mut rom, base + 6, 0xA000 | disp); // BRA HLE_SCU_COMMON_TRAMPOLINE
        put_u16(&mut rom, base + 8, 0x0009); // NOP (delay slot)
    }

    // Shared SCU trampoline body at `HLE_SCU_COMMON_TRAMPOLINE` (`0x0000_2200`):
    let common_words: [u16; 30] = [
        0x2F26, // +00: MOV.L R2, @-R15
        0x2F36, // +02: MOV.L R3, @-R15
        0x2F46, // +04: MOV.L R4, @-R15
        0x2F56, // +06: MOV.L R5, @-R15
        0x2F66, // +08: MOV.L R6, @-R15
        0x2F76, // +0A: MOV.L R7, @-R15
        0x4F22, // +0C: STS.L PR, @-R15
        0x4F02, // +0E: STS.L MACH, @-R15
        0x4F12, // +10: STS.L MACL, @-R15
        0x4008, // +12: SHLL2 R0 (idx * 4)
        0xD109, // +14: MOV.L @(0x223C), R1  (0x200F_E100 cache-through handler table)
        0x310C, // +16: ADD R0, R1
        0x6112, // +18: MOV.L @R1, R1        (user handler fn ptr)
        0x2118, // +1A: TST R1, R1
        0x8901, // +1C: BT +2 (+22: skip_call)
        0x410B, // +1E: JSR @R1
        0x0009, // +20: NOP (delay slot)
        0x4F16, // +22: LDS.L @R15+, MACL
        0x4F06, // +24: LDS.L @R15+, MACH
        0x4F26, // +26: LDS.L @R15+, PR
        0x67F6, // +28: MOV.L @R15+, R7
        0x66F6, // +2A: MOV.L @R15+, R6
        0x65F6, // +2C: MOV.L @R15+, R5
        0x64F6, // +2E: MOV.L @R15+, R4
        0x63F6, // +30: MOV.L @R15+, R3
        0x62F6, // +32: MOV.L @R15+, R2
        0x61F6, // +34: MOV.L @R15+, R1
        0x60F6, // +36: MOV.L @R15+, R0
        0x002B, // +38: RTE
        0x0009, // +3A: NOP (delay slot)
    ];
    for (i, &w) in common_words.iter().enumerate() {
        put_u16(&mut rom, HLE_SCU_COMMON_TRAMPOLINE + (i as u32) * 2, w);
    }
    put_u32(
        &mut rom,
        HLE_SCU_COMMON_TRAMPOLINE + 0x3C,
        0x2000_0000 | HLE_SCU_HANDLER_TABLE_BASE,
    );

    rom
}

/// Installs the Sega Saturn Clean-Room HLE BIOS boot environment into WRAM-H (`0x0600_0000`)
/// and configures Master & Slave SH-2 architectural registers.
pub fn install_hle_bios_boot_env(
    master: &mut Sh2Cpu,
    slave: &mut Sh2Cpu,
    bus: &mut SaturnBus,
    entry_pc: u32,
) {
    let put_u32 = |ram: &mut [u8], off: usize, val: u32| {
        if off + 4 <= ram.len() {
            ram[off..off + 4].copy_from_slice(&val.to_be_bytes());
        }
    };

    // Populate Master VBR (0x0600_0000..0x0600_023F) & Slave VBR (0x0600_0400..0x0600_05FF)
    // with clean-room default `RTE; NOP` vectors.
    for vec_idx in 0..144usize {
        put_u32(&mut bus.wram_h, vec_idx * 4, HLE_DEFAULT_RTE_PC);
    }
    for vec_idx in 0..128usize {
        put_u32(&mut bus.wram_h, 0x0400 + vec_idx * 4, HLE_DEFAULT_RTE_PC);
    }

    // Clear official Slave SH-2 entry mailbox at 0x0600_0250.
    put_u32(&mut bus.wram_h, 0x0250, 0);
    // Install `SYS_CHGUIPR` vector at 0x0600_0280.
    put_u32(&mut bus.wram_h, 0x0280, stub_addr(hle_syscall::SYS_CHGUIPR));

    // Install official public Sega Saturn `SYS_*` / `BUP_*` HLE vectors & data shadows (`0x0600_0300..`).
    put_u32(
        &mut bus.wram_h,
        0x0300,
        stub_addr(hle_syscall::SYS_SETSCUINT),
    );
    put_u32(
        &mut bus.wram_h,
        0x0304,
        stub_addr(hle_syscall::SYS_GETSCUINT),
    );
    put_u32(
        &mut bus.wram_h,
        0x0310,
        stub_addr(hle_syscall::SYS_SETSHINT),
    );
    put_u32(
        &mut bus.wram_h,
        0x0314,
        stub_addr(hle_syscall::SYS_GETSHINT),
    );
    put_u32(
        &mut bus.wram_h,
        0x0320,
        stub_addr(hle_syscall::SYS_CHGSYSCK),
    );
    // `0x0600_0324` (`SYS_GETSYSCK`) is a `u32` data shadow (`0` = 26 MHz, `1` = 28 MHz)!
    put_u32(
        &mut bus.wram_h,
        0x0324,
        u32::from(bus.smpc.clock_speed == SaturnClockSpeed::Clk352),
    );
    put_u32(
        &mut bus.wram_h,
        0x0330,
        stub_addr(hle_syscall::SYS_TASSEMAPHORE),
    );
    put_u32(
        &mut bus.wram_h,
        0x0334,
        stub_addr(hle_syscall::SYS_CLRSEMAPHORE),
    );
    put_u32(
        &mut bus.wram_h,
        0x0340,
        stub_addr(hle_syscall::SYS_SETSCUIM),
    );
    put_u32(
        &mut bus.wram_h,
        0x0344,
        stub_addr(hle_syscall::SYS_CHGSCUIM),
    );
    // `0x0600_0348` (`SYS_GETSCUIM`) is a `u32` data shadow of the current SCU `IMS` register!
    put_u32(&mut bus.wram_h, 0x0348, bus.scu.ims);
    // `0x0600_0354` (`BUP_LIB_ADDRESS`) populated by `BUP_Init`; `0x0600_0358` is `BUP_Init`!
    put_u32(&mut bus.wram_h, 0x0354, 0);
    put_u32(&mut bus.wram_h, 0x0358, stub_addr(hle_syscall::BUP_INIT));

    // Configure Master SH-2 ready to execute guest entry_pc.
    master.reset();
    master.set_slave(false);
    master.set_pc(entry_pc);
    master.set_gpr(15, SATURN_MASTER_INITIAL_SP);
    master.set_vbr(SATURN_MASTER_VBR);
    master.set_sr(0x0000_00F0); // Interrupts masked until guest lowers SR.IMASK

    // Configure Slave SH-2 parked in reset until SMPC `SSHON` releases it.
    slave.reset();
    slave.set_slave(true);
    slave.set_pc(HLE_SLAVE_IDLE_PC);
    slave.set_gpr(15, SATURN_SLAVE_INITIAL_SP);
    slave.set_vbr(SATURN_SLAVE_VBR);
    slave.set_sr(0x0000_00F0);
}

/// Dispatches a Clean-Room HLE BIOS `SYS_*` or `BUP_*` syscall invoked by Master SH-2.
///
/// Every guest memory write performed here purges the affected Master SH-2 4 KiB data-cache
/// line so cached reads (`CCR.CE == 1`) never observe stale values.
pub fn handle_hle_syscall(id: u32, cpu: &mut Sh2Cpu, bus: &mut SaturnBus) {
    bus.hle_bios.syscalls_handled = bus.hle_bios.syscalls_handled.wrapping_add(1);
    let r4 = cpu.gpr(4);
    let r5 = cpu.gpr(5);
    let r6 = cpu.gpr(6);
    let r7 = cpu.gpr(7);

    match id {
        hle_syscall::SYS_SETSCUINT => {
            let vec = r4 & 0xFF;
            let addr = cpu.vbr().wrapping_add(vec << 2);
            if (0x40..=0x5F).contains(&vec) {
                let idx = (vec - 0x40) as usize;
                bus.hle_bios.scu_int_handlers[idx] = r5;
                let vbr_entry = if r5 == 0 {
                    HLE_DEFAULT_RTE_PC
                } else {
                    scu_trampoline_addr(vec)
                };
                hle_write_u32(cpu, bus, addr, vbr_entry);
            } else {
                let handler = if r5 == 0 { HLE_DEFAULT_RTE_PC } else { r5 };
                hle_write_u32(cpu, bus, addr, handler);
            }
        }
        hle_syscall::SYS_GETSCUINT => {
            let vec = r4 & 0xFF;
            let val = if (0x40..=0x5F).contains(&vec) {
                bus.hle_bios.scu_int_handlers[(vec - 0x40) as usize]
            } else {
                let addr = cpu.vbr().wrapping_add(vec << 2);
                hle_read_u32(cpu, bus, addr)
            };
            cpu.set_gpr(0, val);
        }
        hle_syscall::SYS_SETSHINT => {
            let vec = r4 & 0xFF;
            let handler = if r5 == 0 { HLE_DEFAULT_RTE_PC } else { r5 };
            let addr = cpu.vbr().wrapping_add(vec << 2);
            hle_write_u32(cpu, bus, addr, handler);
        }
        hle_syscall::SYS_GETSHINT => {
            let vec = r4 & 0xFF;
            let addr = cpu.vbr().wrapping_add(vec << 2);
            let val = hle_read_u32(cpu, bus, addr);
            cpu.set_gpr(0, val);
        }
        hle_syscall::SYS_SETSCUIM => {
            bus.scu.ims = r4 & 0xFFFF_BFFF;
            hle_write_u32(cpu, bus, 0x0600_0348, bus.scu.ims);
        }
        hle_syscall::SYS_CHGSCUIM => {
            bus.scu.ims = ((bus.scu.ims & r4) | r5) & 0xFFFF_BFFF;
            hle_write_u32(cpu, bus, 0x0600_0348, bus.scu.ims);
        }
        hle_syscall::SYS_GETSCUIM => {
            cpu.set_gpr(0, bus.scu.ims);
        }
        hle_syscall::SYS_CHGSYSCK => {
            let spd = if r4 == 0 {
                SaturnClockSpeed::Clk320
            } else {
                SaturnClockSpeed::Clk352
            };
            bus.smpc.clock_speed = spd;
            hle_write_u32(
                cpu,
                bus,
                0x0600_0324,
                u32::from(spd == SaturnClockSpeed::Clk352),
            );
        }
        hle_syscall::SYS_GETSYSCK => {
            cpu.set_gpr(0, u32::from(bus.smpc.clock_speed == SaturnClockSpeed::Clk352));
        }
        hle_syscall::SYS_CHGUIPR => {
            if r4 != 0 {
                for i in 0..32u32 {
                    bus.hle_bios.scu_uipr[i as usize] = hle_read_u32(cpu, bus, r4.wrapping_add(i * 4));
                }
            }
            cpu.set_gpr(0, 0);
        }
        hle_syscall::SYS_TASSEMAPHORE => {
            let idx = (r4 as usize) & 31;
            if bus.hle_bios.semaphores[idx] == 0 {
                bus.hle_bios.semaphores[idx] = 0x80;
                cpu.set_gpr(0, 0);
            } else {
                cpu.set_gpr(0, 1);
            }
        }
        hle_syscall::SYS_CLRSEMAPHORE => {
            let idx = (r4 as usize) & 31;
            bus.hle_bios.semaphores[idx] = 0;
        }
        hle_syscall::BUP_INIT => {
            // r4 = lib_addr, r5 = work_addr, r6 = BupConfig[3] output pointer
            // Store `lib_addr` into official `BUP_LIB_ADDRESS` (`0x0600_0354`)!
            hle_write_u32(cpu, bus, 0x0600_0354, r4);
            // Official `SEGA_BUP.H` jump table offsets relative to `lib_addr`:
            //   +0  BUP_Init (sentinel), +4 BUP_SelPart, +8 BUP_Format, +12 BUP_Stat,
            //   +16 BUP_Write, +20 BUP_Read, +24 BUP_Delete, +28 BUP_Dir,
            //   +32 BUP_Verify, +36 BUP_GetDate, +40 BUP_SetDate
            let entries = [
                hle_syscall::BUP_INIT,
                hle_syscall::BUP_SEL_PART,
                hle_syscall::BUP_FORMAT,
                hle_syscall::BUP_STAT,
                hle_syscall::BUP_WRITE,
                hle_syscall::BUP_READ,
                hle_syscall::BUP_DELETE,
                hle_syscall::BUP_DIR,
                hle_syscall::BUP_VERIFY,
                hle_syscall::BUP_GET_DATE,
                hle_syscall::BUP_SET_DATE,
            ];
            for (i, &sid) in entries.iter().enumerate() {
                hle_write_u32(cpu, bus, r4.wrapping_add((i as u32) * 4), stub_addr(sid));
            }
            if r6 != 0 {
                // Device 0: Internal Backup RAM (unit_id = 1, partition = 1)
                hle_write_u16(cpu, bus, r6, 1);
                hle_write_u16(cpu, bus, r6.wrapping_add(2), 1);
                // Device 1: Cart Backup RAM if mounted
                let has_cart_bup = bus.backup_cart.bup_stat(1).is_some();
                hle_write_u16(cpu, bus, r6.wrapping_add(4), if has_cart_bup { 2 } else { 0 });
                hle_write_u16(cpu, bus, r6.wrapping_add(6), u16::from(has_cart_bup));
                // Device 2: Serial / External FDD (not present)
                hle_write_u16(cpu, bus, r6.wrapping_add(8), 0);
                hle_write_u16(cpu, bus, r6.wrapping_add(10), 0);
            }
            cpu.set_gpr(0, 0);
        }
        hle_syscall::BUP_SEL_PART => {
            bus.hle_bios.active_bup_partition = r5 as u16;
            cpu.set_gpr(0, 0);
        }
        hle_syscall::BUP_FORMAT => {
            let ok = bus.backup_cart.bup_format(r4);
            cpu.set_gpr(0, if ok { 0 } else { u32::MAX });
        }
        hle_syscall::BUP_STAT => {
            // r4 = dev, r5 = data_size, r6 = BupStat* output struct
            if let Some((total_blocks, free_blocks, block_size)) = bus.backup_cart.bup_stat(r4) {
                let total_bytes = total_blocks.saturating_mul(block_size);
                let free_bytes = free_blocks.saturating_mul(block_size);
                let datanum = if r5 == 0 {
                    free_blocks
                } else {
                    let per_head = block_size.saturating_sub(36).max(1);
                    let per_cont = block_size.saturating_sub(4).max(1);
                    let needed = if r5 <= per_head {
                        1
                    } else {
                        1 + (r5 - per_head).div_ceil(per_cont)
                    };
                    free_blocks / needed.max(1)
                };
                if r6 != 0 {
                    hle_write_u32(cpu, bus, r6, total_bytes);
                    hle_write_u32(cpu, bus, r6.wrapping_add(4), total_blocks);
                    hle_write_u32(cpu, bus, r6.wrapping_add(8), block_size);
                    hle_write_u32(cpu, bus, r6.wrapping_add(12), free_bytes);
                    hle_write_u32(cpu, bus, r6.wrapping_add(16), free_blocks);
                    hle_write_u32(cpu, bus, r6.wrapping_add(20), datanum);
                }
                cpu.set_gpr(0, 0);
            } else {
                cpu.set_gpr(0, u32::MAX);
            }
        }
        hle_syscall::BUP_DELETE => {
            let name = read_c_string(cpu, bus, r5, 11);
            let ok = bus.backup_cart.bup_delete_file(r4, &name);
            cpu.set_gpr(0, if ok { 0 } else { (-4i32) as u32 });
        }
        hle_syscall::BUP_WRITE => {
            // r4 = dev, r5 = BupDir* (filename[12], comment[11], lang, date, datasize), r6 = data_ptr, r7 = sw
            let name = read_c_string(cpu, bus, r5, 11);
            let comment = read_c_string(cpu, bus, r5.wrapping_add(12), 10);
            let lang = hle_read_u8(cpu, bus, r5.wrapping_add(23));
            let date = hle_read_u32(cpu, bus, r5.wrapping_add(24));
            let size = hle_read_u32(cpu, bus, r5.wrapping_add(28)).min(65_536) as usize;
            let _overwrite_protect = r7;
            let mut payload = vec![0u8; size];
            for (i, b) in payload.iter_mut().enumerate() {
                *b = hle_read_u8(cpu, bus, r6.wrapping_add(i as u32));
            }
            match bus
                .backup_cart
                .bup_write_file(r4, &name, &comment, lang, date, &payload)
            {
                Ok(_) => cpu.set_gpr(0, 0),
                Err(code) => cpu.set_gpr(0, code as u32),
            }
        }
        hle_syscall::BUP_READ => {
            // r4 = dev, r5 = filename_ptr, r6 = dst_ptr
            let name = read_c_string(cpu, bus, r5, 11);
            if let Some(payload) = bus.backup_cart.bup_read_file(r4, &name) {
                if r6 != 0 {
                    for (i, &b) in payload.iter().enumerate() {
                        hle_write_u8(cpu, bus, r6.wrapping_add(i as u32), b);
                    }
                }
                cpu.set_gpr(0, 0);
            } else {
                cpu.set_gpr(0, (-4i32) as u32);
            }
        }
        hle_syscall::BUP_DIR => {
            // r4 = dev, r5 = filename prefix ptr (NULL or "" = all), r6 = tbsize (u16), r7 = BupDir* out
            let prefix = if r5 == 0 {
                Vec::new()
            } else {
                read_c_string(cpu, bus, r5, 11)
            };
            let cap = (r6 & 0xFFFF) as usize;
            let Some(entries) = bus.backup_cart.bup_list_dir(r4, &prefix) else {
                cpu.set_gpr(0, 0);
                return;
            };
            let total = entries.len();
            let write_count = total.min(cap);
            if r7 != 0 {
                for (idx, entry) in entries.iter().take(write_count).enumerate() {
                    // Official 36-byte big-endian `BupDir` layout:
                    //   +0..12  filename[12]
                    //   +12..23 comment[11]
                    //   +23     language (u8)
                    //   +24..28 date (u32 BE)
                    //   +28..32 datasize (u32 BE)
                    //   +32..34 blocksize (u16 BE)
                    //   +34..36 padding (u16 = 0)
                    let base = r7.wrapping_add((idx as u32) * 36);
                    for (j, &b) in entry.filename.iter().enumerate() {
                        hle_write_u8(cpu, bus, base.wrapping_add(j as u32), b);
                    }
                    for (j, &b) in entry.comment.iter().enumerate() {
                        hle_write_u8(cpu, bus, base.wrapping_add(12 + j as u32), b);
                    }
                    hle_write_u8(cpu, bus, base.wrapping_add(23), entry.language);
                    hle_write_u32(cpu, bus, base.wrapping_add(24), entry.date);
                    hle_write_u32(cpu, bus, base.wrapping_add(28), entry.data_size);
                    hle_write_u16(cpu, bus, base.wrapping_add(32), entry.block_count);
                    hle_write_u16(cpu, bus, base.wrapping_add(34), 0);
                }
            }
            if total > cap {
                cpu.set_gpr(0, (-(total as i32)) as u32);
            } else {
                cpu.set_gpr(0, total as u32);
            }
        }
        hle_syscall::BUP_VERIFY => {
            let name = read_c_string(cpu, bus, r5, 11);
            if let Some(payload) = bus.backup_cart.bup_read_file(r4, &name) {
                if r6 != 0 {
                    let mismatch = payload
                        .iter()
                        .enumerate()
                        .any(|(i, &b)| hle_read_u8(cpu, bus, r6.wrapping_add(i as u32)) != b);
                    cpu.set_gpr(0, if mismatch { (-5i32) as u32 } else { 0 });
                } else {
                    cpu.set_gpr(0, 0);
                }
            } else {
                cpu.set_gpr(0, (-4i32) as u32);
            }
        }
        hle_syscall::BUP_GET_DATE => {
            // r4 = packed date (minutes since 1980-01-01 00:00), r5 = BupDate* (6 bytes)
            if r5 != 0 {
                let (year, month, day, hour, minute, week) = decode_bup_date(r4);
                hle_write_u8(cpu, bus, r5, year);
                hle_write_u8(cpu, bus, r5.wrapping_add(1), month);
                hle_write_u8(cpu, bus, r5.wrapping_add(2), day);
                hle_write_u8(cpu, bus, r5.wrapping_add(3), hour);
                hle_write_u8(cpu, bus, r5.wrapping_add(4), minute);
                hle_write_u8(cpu, bus, r5.wrapping_add(5), week);
            }
            cpu.set_gpr(0, 0);
        }
        hle_syscall::BUP_SET_DATE => {
            // r4 = BupDate* (6 bytes) -> returns packed u32 minutes since 1980-01-01 00:00
            let packed = if r4 != 0 {
                let year = hle_read_u8(cpu, bus, r4);
                let month = hle_read_u8(cpu, bus, r4.wrapping_add(1));
                let day = hle_read_u8(cpu, bus, r4.wrapping_add(2));
                let hour = hle_read_u8(cpu, bus, r4.wrapping_add(3));
                let minute = hle_read_u8(cpu, bus, r4.wrapping_add(4));
                encode_bup_date(year, month, day, hour, minute)
            } else {
                0
            };
            cpu.set_gpr(0, packed);
        }
        _ => {
            cpu.set_gpr(0, 0);
        }
    }
}

#[inline]
fn is_scratchpad_addr(addr: u32) -> bool {
    (0xC000_0000..=0xDFFF_FFFF).contains(&addr)
}

#[inline]
fn hle_read_u8(cpu: &Sh2Cpu, bus: &mut SaturnBus, addr: u32) -> u8 {
    if is_scratchpad_addr(addr) {
        cpu.cache().data_array_read8(addr)
    } else {
        bus.read_u8_phys(addr & 0x1FFF_FFFF)
    }
}

#[inline]
fn hle_read_u32(cpu: &Sh2Cpu, bus: &mut SaturnBus, addr: u32) -> u32 {
    if is_scratchpad_addr(addr) {
        cpu.cache().data_array_read32(addr)
    } else {
        bus.read_u32_phys(addr & 0x1FFF_FFFC)
    }
}

#[inline]
fn hle_write_u8(cpu: &mut Sh2Cpu, bus: &mut SaturnBus, addr: u32, val: u8) {
    if is_scratchpad_addr(addr) {
        cpu.cache_mut().data_array_write8(addr, val);
    } else {
        let paddr = addr & 0x1FFF_FFFF;
        bus.write_u8_phys(paddr, val);
        cpu.cache_mut().associative_purge(paddr);
    }
}

#[inline]
fn hle_write_u16(cpu: &mut Sh2Cpu, bus: &mut SaturnBus, addr: u32, val: u16) {
    if is_scratchpad_addr(addr) {
        cpu.cache_mut().data_array_write16(addr, val);
    } else {
        let paddr = addr & 0x1FFF_FFFE;
        bus.write_u16_phys(paddr, val);
        cpu.cache_mut().associative_purge(paddr);
    }
}

#[inline]
fn hle_write_u32(cpu: &mut Sh2Cpu, bus: &mut SaturnBus, addr: u32, val: u32) {
    if is_scratchpad_addr(addr) {
        cpu.cache_mut().data_array_write32(addr, val);
    } else {
        let paddr = addr & 0x1FFF_FFFC;
        bus.write_u32_phys(paddr, val);
        cpu.cache_mut().associative_purge(paddr);
    }
}

fn read_c_string(cpu: &Sh2Cpu, bus: &mut SaturnBus, addr: u32, max_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_len);
    for i in 0..max_len {
        let b = hle_read_u8(cpu, bus, addr.wrapping_add(i as u32));
        if b == 0 {
            break;
        }
        out.push(b);
    }
    out
}

const fn is_leap_year(y: u32) -> bool {
    (y.is_multiple_of(4) && !y.is_multiple_of(100)) || y.is_multiple_of(400)
}

const fn days_in_bup_month(y: u32, m: u8) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 30,
    }
}

fn decode_bup_date(packed: u32) -> (u8, u8, u8, u8, u8, u8) {
    let minute = (packed % 60) as u8;
    let total_hours = packed / 60;
    let hour = (total_hours % 24) as u8;
    let mut days = total_hours / 24;
    // 1980-01-01 was a Tuesday (2 = Tuesday where 0 = Sunday).
    let week = ((days + 2) % 7) as u8;
    let mut year = 1980u32;
    loop {
        let ydays = if is_leap_year(year) { 366 } else { 365 };
        if days < ydays || year >= 2235 {
            break;
        }
        days -= ydays;
        year += 1;
    }
    let mut month = 1u8;
    while month <= 12 {
        let mdays = days_in_bup_month(year, month);
        if days < mdays {
            break;
        }
        days -= mdays;
        month += 1;
    }
    ((year - 1980) as u8, month.min(12), (days + 1) as u8, hour, minute, week)
}

fn encode_bup_date(year_off: u8, month: u8, day: u8, hour: u8, minute: u8) -> u32 {
    let target_year = 1980u32 + u32::from(year_off);
    let mut days = 0u32;
    for y in 1980..target_year {
        days += if is_leap_year(y) { 366 } else { 365 };
    }
    let m_clamped = month.clamp(1, 12);
    for m in 1..m_clamped {
        days += days_in_bup_month(target_year, m);
    }
    days += u32::from(day.saturating_sub(1));
    days.saturating_mul(24 * 60)
        .saturating_add(u32::from(hour.min(23)) * 60)
        .saturating_add(u32::from(minute.min(59)))
}
