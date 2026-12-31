// SPDX-License-Identifier: MIT
//! Zero-proprietary-bytes Clean-Room Sega Saturn HLE BIOS:
//! - Synthesizes a valid `512 KiB` big-endian SH-2 BIOS ROM (`0x0000_0000..=0x0007_FFFF`)
//!   with clean-room reset vectors, default `RTE; NOP` exception handler, Slave SH-2 FTI/task
//!   dispatch loop, and `SYS_*` / `BUP_*` HLE syscall stubs (trapping through `0x000F_E000`).
//! - Implements `SYS_SETSCUINT`, `SYS_GETSCUINT`, `SYS_SETSHINT`, `SYS_GETSHINT`,
//!   `SYS_SETSCUIM`, `SYS_CHGSCUIM`, `SYS_GETSCUIM`, `SYS_CHGSYSCK`, `SYS_GETSYSCK`,
//!   `SYS_TASSEMAPHORE`, `SYS_CLRSEMAPHORE`, and `BUP_*` (`BUP_Init`, `BUP_Format`,
//!   `BUP_Stat`, `BUP_Write`, `BUP_Read`, `BUP_Delete`).
//! - Seamlessly overridden when an optional local BYO `saturn-bios` (`512 KiB`) is mounted.

use serde::{Deserialize, Serialize};
use wasmulator_cpu_sh2::Sh2Cpu;

use crate::bus::SaturnBus;
use crate::loader::SATURN_BOOT_ENTRY_PC;
use crate::profile::{SaturnClockSpeed, SATURN_BIOS_BYTES};

/// Clean-room HLE BIOS syscall MMIO trigger window (inside BIOS mirror tail; active only in HLE mode).
pub const HLE_SYSCALL_MMIO_BASE: u32 = 0x000F_E000;
pub const HLE_SYSCALL_MMIO_END: u32 = 0x000F_E0FF;

/// Clean-room Master SH-2 initial stack pointer (`0x0600_2000`).
pub const SATURN_MASTER_INITIAL_SP: u32 = 0x0600_2000;
/// Clean-room Slave SH-2 initial stack pointer (`0x0600_1000`).
pub const SATURN_SLAVE_INITIAL_SP: u32 = 0x0600_1000;
/// Master SH-2 default Vector Base Register (`0x0600_0000`).
pub const SATURN_MASTER_VBR: u32 = 0x0600_0000;
/// Slave SH-2 default Vector Base Register (`0x0600_0400`).
pub const SATURN_SLAVE_VBR: u32 = 0x0600_0400;
/// Well-known WRAM-H mailbox slot where Master can write a Slave entry PC (`0x0600_0240`).
pub const SATURN_SLAVE_ENTRY_MAILBOX: u32 = 0x0600_0240;

/// BIOS ROM addresses for clean-room stubs.
pub const HLE_DEFAULT_RTE_PC: u32 = 0x0000_0400;
pub const HLE_SLAVE_IDLE_PC: u32 = 0x0000_0500;
pub const HLE_STUB_TABLE_BASE: u32 = 0x0000_1000;
pub const HLE_STUB_STRIDE: u32 = 0x20;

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
    pub const BUP_INIT: u32 = 11;
    pub const BUP_SEL_PART: u32 = 12;
    pub const BUP_FORMAT: u32 = 13;
    pub const BUP_STAT: u32 = 14;
    pub const BUP_WRITE: u32 = 15;
    pub const BUP_READ: u32 = 16;
    pub const BUP_DELETE: u32 = 17;
    pub const BUP_VERIFY: u32 = 18;
    pub const BUP_GET_DATE: u32 = 19;
    pub const BUP_SET_DATE: u32 = 20;
    pub const COUNT: u32 = 21;
}

/// Computes the BIOS ROM entry address of clean-room HLE stub `id`.
#[inline]
pub const fn stub_addr(id: u32) -> u32 {
    HLE_STUB_TABLE_BASE + id * HLE_STUB_STRIDE
}

/// Clean-room HLE BIOS runtime state serialized with SaveStates.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleBiosState {
    pub semaphores: [u8; 32],
    pub active_bup_partition: u16,
    pub syscalls_handled: u64,
}

impl HleBiosState {
    pub fn reset(&mut self) {
        self.semaphores = [0; 32];
        self.active_bup_partition = 0;
        self.syscalls_handled = 0;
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
    //   MOV.L @(pc+12), R1  ; R1 = 0x2600_0240 (cache-through mailbox)
    // loop:
    //   MOV.L @R1, R0       ; R0 = *(u32*)0x2600_0240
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
    put_u32(&mut rom, 0x0514, 0x2600_0240); // Literal: cache-through mailbox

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

    // Clear Slave entry mailbox at 0x0600_0240.
    put_u32(&mut bus.wram_h, 0x0240, 0);
    // SCU IMS shadow at 0x0600_0250 & clock shadow at 0x0600_0254.
    put_u32(&mut bus.wram_h, 0x0250, bus.scu.ims);
    put_u32(
        &mut bus.wram_h,
        0x0254,
        u32::from(bus.smpc.clock_speed == SaturnClockSpeed::Clk352),
    );

    // Install official public Sega Saturn `SYS_*` / `BUP_*` HLE function pointers (`0x0600_0300..`).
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
    put_u32(
        &mut bus.wram_h,
        0x0324,
        stub_addr(hle_syscall::SYS_GETSYSCK),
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
    put_u32(
        &mut bus.wram_h,
        0x0348,
        stub_addr(hle_syscall::SYS_GETSCUIM),
    );
    put_u32(&mut bus.wram_h, 0x0354, stub_addr(hle_syscall::BUP_INIT));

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
pub fn handle_hle_syscall(id: u32, cpu: &mut Sh2Cpu, bus: &mut SaturnBus) {
    bus.hle_bios.syscalls_handled = bus.hle_bios.syscalls_handled.wrapping_add(1);
    let r4 = cpu.gpr(4);
    let r5 = cpu.gpr(5);
    let r6 = cpu.gpr(6);

    match id {
        hle_syscall::SYS_SETSCUINT | hle_syscall::SYS_SETSHINT => {
            let vec = r4 & 0xFF;
            let handler = if r5 == 0 { HLE_DEFAULT_RTE_PC } else { r5 };
            let addr = cpu.vbr().wrapping_add(vec << 2);
            bus.write_u32_phys(addr & 0x1FFF_FFFF, handler);
        }
        hle_syscall::SYS_GETSCUINT | hle_syscall::SYS_GETSHINT => {
            let vec = r4 & 0xFF;
            let addr = cpu.vbr().wrapping_add(vec << 2);
            let val = bus.read_u32_phys(addr & 0x1FFF_FFFF);
            cpu.set_gpr(0, val);
        }
        hle_syscall::SYS_SETSCUIM => {
            bus.scu.ims = r4 & 0xFFFF_BFFF;
            bus.write_u32_phys(0x0600_0250, bus.scu.ims);
        }
        hle_syscall::SYS_CHGSCUIM => {
            bus.scu.ims = ((bus.scu.ims & r4) | r5) & 0xFFFF_BFFF;
            bus.write_u32_phys(0x0600_0250, bus.scu.ims);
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
            bus.write_u32_phys(0x0600_0254, u32::from(spd == SaturnClockSpeed::Clk352));
        }
        hle_syscall::SYS_GETSYSCK => {
            cpu.set_gpr(0, u32::from(bus.smpc.clock_speed == SaturnClockSpeed::Clk352));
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
            let lib = r4 & 0x1FFF_FFFF;
            let entries = [
                hle_syscall::BUP_SEL_PART,
                hle_syscall::BUP_FORMAT,
                hle_syscall::BUP_STAT,
                hle_syscall::BUP_WRITE,
                hle_syscall::BUP_READ,
                hle_syscall::BUP_DELETE,
                hle_syscall::BUP_VERIFY,
                hle_syscall::BUP_GET_DATE,
                hle_syscall::BUP_SET_DATE,
            ];
            for (i, &sid) in entries.iter().enumerate() {
                bus.write_u32_phys(lib.wrapping_add((i as u32) * 4), stub_addr(sid));
            }
            if r6 != 0 {
                let cfg_ptr = r6 & 0x1FFF_FFFF;
                // Device 0: Internal Backup RAM (unit_id = 1, partition = 1)
                bus.write_u16_phys(cfg_ptr, 1);
                bus.write_u16_phys(cfg_ptr + 2, 1);
                // Device 1: Cart Backup RAM if mounted
                let has_cart_bup = bus.backup_cart.bup_stat(1).is_some();
                bus.write_u16_phys(cfg_ptr + 4, if has_cart_bup { 2 } else { 0 });
                bus.write_u16_phys(cfg_ptr + 6, u16::from(has_cart_bup));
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
                let ptr = r6 & 0x1FFF_FFFF;
                bus.write_u32_phys(ptr, total_bytes);
                bus.write_u32_phys(ptr + 4, total_blocks);
                bus.write_u32_phys(ptr + 8, block_size);
                bus.write_u32_phys(ptr + 12, free_bytes);
                bus.write_u32_phys(ptr + 16, free_blocks);
                bus.write_u32_phys(ptr + 20, free_blocks);
                cpu.set_gpr(0, 0);
            } else {
                cpu.set_gpr(0, u32::MAX);
            }
        }
        hle_syscall::BUP_DELETE => {
            let name = read_c_string(bus, r5 & 0x1FFF_FFFF, 11);
            let ok = bus.backup_cart.bup_delete_file(r4, &name);
            cpu.set_gpr(0, if ok { 0 } else { u32::MAX });
        }
        hle_syscall::BUP_WRITE => {
            // r4 = dev, r5 = BupDir* (filename[12], comment[11], lang, date, datasize), r6 = data_ptr
            let dir = r5 & 0x1FFF_FFFF;
            let name = read_c_string(bus, dir, 11);
            let comment = read_c_string(bus, dir + 12, 10);
            let lang = bus.read_u8_phys(dir + 23);
            let date = bus.read_u32_phys(dir + 24);
            let size = bus.read_u32_phys(dir + 28).min(65_536) as usize;
            let mut payload = vec![0u8; size];
            let src = r6 & 0x1FFF_FFFF;
            for (i, b) in payload.iter_mut().enumerate() {
                *b = bus.read_u8_phys(src.wrapping_add(i as u32));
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
            let name = read_c_string(bus, r5 & 0x1FFF_FFFF, 11);
            if let Some(payload) = bus.backup_cart.bup_read_file(r4, &name) {
                let dst = r6 & 0x1FFF_FFFF;
                for (i, &b) in payload.iter().enumerate() {
                    bus.write_u8_phys(dst.wrapping_add(i as u32), b);
                }
                cpu.set_gpr(0, 0);
            } else {
                cpu.set_gpr(0, u32::MAX);
            }
        }
        hle_syscall::BUP_VERIFY => {
            let name = read_c_string(bus, r5 & 0x1FFF_FFFF, 11);
            let ok = bus.backup_cart.bup_read_file(r4, &name).is_some();
            cpu.set_gpr(0, if ok { 0 } else { u32::MAX });
        }
        _ => {
            cpu.set_gpr(0, 0);
        }
    }
}

fn read_c_string(bus: &mut SaturnBus, addr: u32, max_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(max_len);
    for i in 0..max_len {
        let b = bus.read_u8_phys(addr.wrapping_add(i as u32));
        if b == 0 {
            break;
        }
        out.push(b);
    }
    out
}
