// SPDX-License-Identifier: MIT
//! Clean-room PlayStation 1 (PSX) HLE Kernel / BIOS (`A0`/`B0`/`C0` syscall vectors,
//! `SYSCALL` critical-section services, `PS-X EXE` direct boot, ISO9660 `SYSTEM.CNF` disc boot,
//! `cdrom:`/`bu00:`/`bu10:` filesystem, Event/Pad/GPU/Timer/Heap/Stdio kernel services, and
//! clean-room built-in synthetic smoke `PS-X EXE`).
//!
//! Zero proprietary BIOS bytes, zero keys, zero commercial titles. Seamlessly bypassed whenever
//! an optional user-supplied `512 KiB` BYO BIOS (`psx-bios`) is mounted.

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    read_boot_executable, CdImage, Iso9660Fs, PsxExeHeader, SystemCnf, PSX_EXE_HEADER_SIZE,
    PSX_EXE_MAGIC,
};
use wasmulator_cpu_mips_r3000a::{cop0, reg, R3000aState};

use crate::bus::PsxBus;
use crate::profile::{PSX_MAIN_RAM_BYTES, PSX_MEMORY_CARD_BYTES};

/// Default stack pointer top when a `PS-X EXE` leaves `sp_base == 0`.
pub const DEFAULT_SP: u32 = 0x801F_FFF0;
/// Default HLE return sentinel address placed into `$ra` on `PS-X EXE` boot.
pub const HLE_EXIT_SENTINEL: u32 = 0x8000_00F0;
/// Virtual HLE BIOS return trampoline for `0x0000_0300` exception callbacks.
pub const VECTOR_EXC_RET: u32 = 0x0000_00E0;
/// Clean-room HLE BIOS Process Control Block (`PCB`) address stored at `0x0000_0108`.
pub const HLE_PCB_ADDR: u32 = 0x8000_1000;
/// Clean-room HLE BIOS active Thread Control Block (`TCB`) address stored at `*HLE_PCB_ADDR`.
pub const HLE_TCB_ADDR: u32 = 0x8000_1010;
/// Clean-room HLE BIOS exception handler kernel stack top (`0x8000_CF00`).
const HLE_EXC_STACK_TOP: u32 = 0x8000_CF00;

/// Virtual stub entry point for `A0` BIOS table (`0x0000_00A0`).
pub const VECTOR_A0: u32 = 0x0000_00A0;
/// Virtual stub entry point for `B0` BIOS table (`0x0000_00B0`).
pub const VECTOR_B0: u32 = 0x0000_00B0;
/// Virtual stub entry point for `C0` BIOS table (`0x0000_00C0`).
pub const VECTOR_C0: u32 = 0x0000_00C0;
/// Standard R3000A general exception vector (`0x8000_0080`).
pub const VECTOR_EXC: u32 = 0x0000_0080;

/// PS1 BIOS Event Descriptor (`OpenEvent`/`EnableEvent`/`DeliverEvent`/`TestEvent`/`WaitEvent`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiosEvent {
    pub active: bool,
    pub class: u32,
    pub spec: u32,
    pub mode: u32,
    pub handler: u32,
    pub enabled: bool,
    pub delivered: bool,
}

/// Open HLE file descriptor (`cdrom:` or `bu00:`/`bu10:` Memory Card).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiosFileHandle {
    pub active: bool,
    pub device: u8, // 0 = cdrom, 1 = mc0, 2 = mc1, 3 = tty
    pub path: String,
    pub data: Vec<u8>,
    pub pos: usize,
    pub writable: bool,
}

/// Guest-only serializable state of the Clean-Room HLE PSX Kernel/BIOS.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsxHleBios {
    /// True if guest overwrote the RAM general exception vector (`0x8000_0080`), disabling
    /// the HLE default exception/IRQ handler so guest code executes natively.
    pub custom_exception_handler: bool,
    /// `B0:19 HookEntryInt` jump buffer pointer in guest RAM (`0` = none).
    pub entry_int_jmpbuf: u32,
    /// Saved interrupted thread context while executing a `HookEntryInt` handler until `B0:17 ReturnFromException`.
    pub saved_exc_valid: bool,
    pub saved_exc_gpr: [u32; 32],
    pub saved_exc_hi: u32,
    pub saved_exc_lo: u32,
    pub saved_exc_sr: u32,
    pub saved_exc_epc: u32,
    /// `B0:5B ChangeClearPAD` and `C0:0A ChangeClearRCnt` auto-ack flags.
    pub clear_pad_flag: u32,
    pub clear_rcnt_flags: [u32; 4],
    /// `B0:12 InitPAD` guest RAM destination buffers `(buf1_addr, len1, buf2_addr, len2)`.
    pub pad_buf1_addr: u32,
    pub pad_buf1_len: u32,
    pub pad_buf2_addr: u32,
    pub pad_buf2_len: u32,
    pub pad_enabled: bool,
    /// `A0:39 InitHeap` linear bump allocator state in guest RAM.
    pub heap_base: u32,
    pub heap_cursor: u32,
    pub heap_end: u32,
    /// Deterministic `rand()` PRNG state (`A0:2F` / `A0:30`).
    pub rng_state: u32,
    /// Kernel event table (`0..32`).
    pub events: Vec<BiosEvent>,
    /// Open file descriptors (`fd 0/1 = stdin/stdout`, `2..16 = cdrom:/bu00:/bu10:`).
    pub files: Vec<BiosFileHandle>,
    /// Captured HLE `putchar`/`puts`/`printf` diagnostic output (bounded ring).
    pub stdout_log: String,
    /// Pending cache flush request from `A0:44 FlushCache`.
    pub flush_icache_requested: bool,
    /// Active HLE BIOS kernel frame tick counter.
    pub vblank_count: u32,
}

impl Default for PsxHleBios {
    fn default() -> Self {
        Self::new()
    }
}

impl PsxHleBios {
    pub fn new() -> Self {
        Self {
            custom_exception_handler: false,
            entry_int_jmpbuf: 0,
            saved_exc_valid: false,
            saved_exc_gpr: [0; 32],
            saved_exc_hi: 0,
            saved_exc_lo: 0,
            saved_exc_sr: 0,
            saved_exc_epc: 0,
            clear_pad_flag: 0,
            clear_rcnt_flags: [0; 4],
            pad_buf1_addr: 0,
            pad_buf1_len: 0,
            pad_buf2_addr: 0,
            pad_buf2_len: 0,
            pad_enabled: false,
            heap_base: 0x8010_0000,
            heap_cursor: 0x8010_0000,
            heap_end: 0x801E_0000,
            rng_state: 1,
            events: vec![BiosEvent::default(); 32],
            files: Vec::new(),
            stdout_log: String::new(),
            flush_icache_requested: false,
            vblank_count: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    fn append_stdout(&mut self, ch: char) {
        if self.stdout_log.len() >= 65_536 {
            let drain_to = self.stdout_log.len() - 32_768;
            let split = self
                .stdout_log
                .char_indices()
                .find(|&(i, _)| i >= drain_to)
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.stdout_log.drain(..split);
        }
        self.stdout_log.push(ch);
    }

    /// Delivers a BIOS event class (`0xF200_0000` VBlank, `0xF400_0001` Memory Card, etc.).
    pub fn deliver_event(&mut self, class: u32, spec: u32) {
        for ev in &mut self.events {
            if ev.active && ev.enabled && ev.class == class && (ev.spec == spec || ev.spec == 0) {
                ev.delivered = true;
            }
        }
    }
}

/// Builds a compact clean-room virtual BIOS stub mapped at `0x1FC0_0000` when no BYO BIOS is mounted.
pub fn build_virtual_bios_rom() -> Vec<u8> {
    let mut rom = vec![0u8; 4096];
    // Reset vector at 0xBFC0_0000: NOP loop (HLE boots PS-X EXE directly into Main RAM).
    let write_w = |buf: &mut [u8], off: usize, w: u32| {
        buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
    };
    write_w(&mut rom, 0x000, 0x1000_FFFF); // b 0xBFC0_0000
    write_w(&mut rom, 0x004, 0x0000_0000); // nop
                                           // Boot exception vector at 0xBFC0_0180: mfc0 k0, epc; jr k0; rfe
    write_w(&mut rom, 0x180, 0x401A_7000); // mfc0 $k0, $14 (EPC)
    write_w(&mut rom, 0x184, 0x0000_0000); // nop
    write_w(&mut rom, 0x188, 0x0340_0008); // jr $k0
    write_w(&mut rom, 0x18C, 0x4200_0010); // rfe (in delay slot)
    rom
}

/// Installs standard PS1 RAM kernel jump stubs (`0x0000_0080`, `0xA0`, `0xB0`, `0xC0`, `0xF0`)
/// into Main RAM for Clean-Room HLE BIOS mode.
pub fn install_hle_ram_vectors(ram: &mut [u8]) {
    let write_w = |buf: &mut [u8], off: usize, w: u32| {
        if off + 4 <= buf.len() {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
    };
    // 0x8000_0080: General Exception stub (intercepted by HLE unless overwritten by guest)
    write_w(ram, 0x80, 0x401A_7000); // mfc0 $k0, $14 (EPC)
    write_w(ram, 0x84, 0x0000_0000); // nop
    write_w(ram, 0x88, 0x0340_0008); // jr $k0
    write_w(ram, 0x8C, 0x4200_0010); // rfe

    // 0x0000_00A0 / 0xB0 / 0xC0: BIOS vector trampolines (intercepted by HLE PC hook)
    for &vec_addr in &[VECTOR_A0 as usize, VECTOR_B0 as usize, VECTOR_C0 as usize] {
        write_w(ram, vec_addr, 0x03E0_0008); // jr $ra
        write_w(ram, vec_addr + 4, 0x0000_0000); // nop
    }

    // 0x0000_00E0: Exception callback return trampoline (intercepted by HLE PC hook)
    write_w(ram, VECTOR_EXC_RET as usize, 0x03E0_0008); // jr $ra
    write_w(ram, (VECTOR_EXC_RET as usize) + 4, 0x0000_0000); // nop

    // 0x8000_00F0: Clean-room exit sentinel idle loop (`b .; nop`)
    write_w(ram, HLE_EXIT_SENTINEL as usize & 0x1F_FFFF, 0x1000_FFFF);
    write_w(
        ram,
        (HLE_EXIT_SENTINEL as usize & 0x1F_FFFF) + 4,
        0x0000_0000,
    );

    // PS1 Kernel PCB/TCB pointers (`0x0108 -> PCB -> TCB`) and default unhandled exception vector (`0x0300`).
    write_w(ram, 0x0108, HLE_PCB_ADDR);
    write_w(ram, 0x0300, 0);
    write_w(ram, (HLE_PCB_ADDR & 0x1F_FFFF) as usize, HLE_TCB_ADDR);
    let tcb_off = (HLE_TCB_ADDR & 0x1F_FFFF) as usize;
    if tcb_off + 0xC0 <= ram.len() {
        ram[tcb_off..tcb_off + 0xC0].fill(0);
        write_w(ram, tcb_off, 0x0000_4000); // TCB status = running
    }
}

/// Loads a `PS-X EXE` byte slice into Main RAM and configures `R3000aState` ready to execute.
pub fn load_psx_exe(
    exe_bytes: &[u8],
    bus: &mut PsxBus,
    cpu: &mut R3000aState,
) -> Result<PsxExeHeader, String> {
    let hdr = PsxExeHeader::parse(exe_bytes).map_err(|e| e.to_string())?;
    let payload = exe_bytes
        .get(PSX_EXE_HEADER_SIZE..)
        .ok_or_else(|| String::from("PS-X EXE truncated before 2048-byte payload"))?;
    let dst_off = (hdr.load_addr & 0x001F_FFFF) as usize;
    let copy_len = (hdr.file_size as usize)
        .min(payload.len())
        .min(PSX_MAIN_RAM_BYTES.saturating_sub(dst_off));

    bus.write_ram_block(dst_off, &payload[..copy_len]);

    // Zero BSS region if declared.
    if hdr.bss_size > 0 {
        let bss_off = (hdr.bss_addr & 0x001F_FFFF) as usize;
        let bss_len = (hdr.bss_size as usize).min(PSX_MAIN_RAM_BYTES.saturating_sub(bss_off));
        bus.zero_ram_block(bss_off, bss_len);
    }

    // Install HLE kernel vectors in low RAM (`0x0000..0x0100`) if not overwritten by payload.
    if dst_off >= 0x0100 {
        install_hle_ram_vectors(&mut bus.ram);
        bus.hle.custom_exception_handler = false;
    }

    // Initialize CPU architectural registers per PS1 BIOS `Exec()` specification.
    let pgxp_on = cpu.gte.pgxp_enabled;
    cpu.reset();
    cpu.gte.set_pgxp_enabled(pgxp_on);
    cpu.set_pc(hdr.initial_pc);
    cpu.write_gpr(reg::GP as u8, hdr.initial_gp);
    let sp = if hdr.sp_base != 0 {
        hdr.sp_base.wrapping_add(hdr.sp_offset)
    } else {
        DEFAULT_SP
    };
    cpu.write_gpr(reg::SP as u8, sp);
    cpu.write_gpr(reg::FP as u8, sp);
    cpu.write_gpr(reg::RA as u8, HLE_EXIT_SENTINEL);
    // Enable COP2 (GTE), hardware IRQ mask IM2, and IEc; clear BEV so exceptions use 0x8000_0080.
    cpu.cop0.sr = cop0::sr::CU2 | cop0::sr::IM2 | cop0::sr::IEC;
    // Enable all 7 DMA channels in DPCR (standard PS1 BIOS post-boot hardware state).
    bus.dma.dpcr = 0x0FEF_DFCF;

    // Initialize default heap above loaded text/bss.
    let top_ram = dst_off.saturating_add(copy_len).max(0x0010_0000);
    let aligned = ((top_ram + 15) & !15) as u32;
    bus.hle.heap_base = 0x8000_0000 | aligned;
    bus.hle.heap_cursor = bus.hle.heap_base;
    bus.hle.heap_end = 0x801E_0000;

    Ok(hdr)
}

/// Detects whether a PS1 disc/executable indicates PAL (`50 Hz`) region from `SYSTEM.CNF` /
/// executable filename / ISO9660 PVD / `PS-X EXE` ASCII marker.
pub fn detect_pal_region_from_disc(
    cnf: Option<&SystemCnf>,
    exe_bytes: Option<&[u8]>,
    pvd_volume_id: Option<&str>,
) -> bool {
    if let Some(c) = cnf {
        let up = c.boot.to_ascii_uppercase();
        if up.contains("SCES") || up.contains("SLES") || up.contains("SLED") || up.contains("SCED")
        {
            return true;
        }
        if up.contains("SCUS")
            || up.contains("SLUS")
            || up.contains("SLPS")
            || up.contains("SCPS")
            || up.contains("SLPM")
        {
            return false;
        }
    }
    if let Some(bytes) = exe_bytes {
        // Standard PS-X EXE marker ASCII area lives at bytes 0x4C..0x800
        let marker_slice = &bytes[0x4C.min(bytes.len())..bytes.len().min(0x200)];
        if marker_slice
            .windows(6)
            .any(|w| w.eq_ignore_ascii_case(b"Europe"))
        {
            return true;
        }
    }
    if let Some(vol) = pvd_volume_id {
        let up = vol.to_ascii_uppercase();
        if up.contains("PAL") || up.contains("EURO") || up.contains("SCES") || up.contains("SLES") {
            return true;
        }
    }
    false
}

/// Boots an ISO9660 disc via `SYSTEM.CNF` -> `PS-X EXE`, returning `(header, detected_pal)`.
pub fn boot_iso9660_disc(
    bus: &mut PsxBus,
    cpu: &mut R3000aState,
) -> Result<(PsxExeHeader, bool), String> {
    let (cnf, exe_bytes, vol_id) = {
        let disc = bus
            .cdrom
            .tray
            .active_disc_mut()
            .map_err(|e| e.to_string())?;
        let pvd = Iso9660Fs::read_pvd(disc).ok();
        let vol = pvd.map(|p| p.volume_id);
        let (cnf, _hdr, bytes) = read_boot_executable(disc).map_err(|e| e.to_string())?;
        (cnf, bytes, vol)
    };
    let is_pal = detect_pal_region_from_disc(Some(&cnf), Some(&exe_bytes), vol_id.as_deref());
    let hdr = load_psx_exe(&exe_bytes, bus, cpu)?;
    Ok((hdr, is_pal))
}

/// Handles HLE `SYSCALL` (`$a0 = 0..=3`) when BYO BIOS is not mounted.
pub fn handle_hle_syscall(bus: &mut PsxBus, state: &mut R3000aState) -> bool {
    if bus.hle.custom_exception_handler {
        return false;
    }
    let func = state.read_gpr(reg::A0 as u8);
    match func {
        0 => {
            // NoFunction
            state.write_gpr(reg::V0 as u8, 0);
        }
        1 => {
            // EnterCriticalSection: returns 1 if interrupts were enabled, then clears IEc & IM2
            let was_enabled = (state.cop0.sr & (cop0::sr::IEC | cop0::sr::IM2))
                == (cop0::sr::IEC | cop0::sr::IM2);
            state.cop0.sr &= !(cop0::sr::IEC | cop0::sr::IM2);
            state.write_gpr(reg::V0 as u8, u32::from(was_enabled));
        }
        2 => {
            // ExitCriticalSection: enables IEc & IM2
            state.cop0.sr |= cop0::sr::IEC | cop0::sr::IM2;
            state.write_gpr(reg::V0 as u8, 0);
        }
        3 => {
            // ChangeThreadSubFunction
            state.write_gpr(reg::V0 as u8, 0);
        }
        _ => {
            state.write_gpr(reg::V0 as u8, 0);
        }
    }
    true
}

/// Saves interrupted thread context into the active PS1 BIOS `TCB` (`*(u32*)(*(u32*)0x108)`)
/// and mirrors it in `PsxHleBios`.
fn save_exception_context_to_tcb(bus: &mut PsxBus, state: &mut R3000aState) {
    state.flush_load_delay();
    bus.hle.saved_exc_valid = true;
    bus.hle.saved_exc_gpr = state.gpr;
    bus.hle.saved_exc_hi = state.hi;
    bus.hle.saved_exc_lo = state.lo;
    bus.hle.saved_exc_sr = state.cop0.sr;
    bus.hle.saved_exc_epc = state.cop0.epc;

    let pcb = bus.peek_ram_u32(0x0108);
    let tcb = if pcb != 0 {
        bus.peek_ram_u32(pcb)
    } else {
        HLE_TCB_ADDR
    };
    let tcb_off = (tcb & 0x001F_FFFC) as usize;
    if tcb != 0 && tcb_off + 0x9C <= PSX_MAIN_RAM_BYTES {
        let mut frame = [0u8; 0x94]; // offsets +0x08..+0x9C (32 GPRs + EPC, HI, LO, SR, CAUSE)
        for i in 0..32usize {
            let v = if i == 0 { 0 } else { state.gpr[i] };
            frame[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame[0x80..0x84].copy_from_slice(&state.cop0.epc.to_le_bytes()); // TCB + 0x88
        frame[0x84..0x88].copy_from_slice(&state.hi.to_le_bytes()); // TCB + 0x8C
        frame[0x88..0x8C].copy_from_slice(&state.lo.to_le_bytes()); // TCB + 0x90
        frame[0x8C..0x90].copy_from_slice(&state.cop0.sr.to_le_bytes()); // TCB + 0x94
        frame[0x90..0x94].copy_from_slice(&state.cop0.cause.to_le_bytes()); // TCB + 0x98
        bus.write_ram_block(tcb_off + 0x08, &frame);
    }
}

/// Restores interrupted thread context from the active PS1 BIOS `TCB` (picking up any EPC/register
/// edits made by a `0x0300` exception callback), executes `RFE`, and resumes at `EPC`.
pub fn handle_hle_return_from_exception(bus: &mut PsxBus, state: &mut R3000aState) {
    if bus.hle.saved_exc_valid {
        bus.hle.saved_exc_valid = false;
        let pcb = bus.peek_ram_u32(0x0108);
        let tcb = if pcb != 0 { bus.peek_ram_u32(pcb) } else { 0 };
        if tcb != 0 && ((tcb & 0x001F_FFFC) as usize) + 0x9C <= PSX_MAIN_RAM_BYTES {
            for i in 1..32usize {
                state.gpr[i] = bus.peek_ram_u32(tcb.wrapping_add(0x08 + (i as u32) * 4));
            }
            state.gpr[0] = 0;
            state.cop0.epc = bus.peek_ram_u32(tcb.wrapping_add(0x88));
            state.hi = bus.peek_ram_u32(tcb.wrapping_add(0x8C));
            state.lo = bus.peek_ram_u32(tcb.wrapping_add(0x90));
            state.cop0.sr = bus.peek_ram_u32(tcb.wrapping_add(0x94));
        } else {
            state.gpr = bus.hle.saved_exc_gpr;
            state.gpr[0] = 0;
            state.hi = bus.hle.saved_exc_hi;
            state.lo = bus.hle.saved_exc_lo;
            state.cop0.sr = bus.hle.saved_exc_sr;
            state.cop0.epc = bus.hle.saved_exc_epc;
        }
    }
    state.cop0.rfe();
    state.flush_load_delay();
    let epc = state.cop0.epc;
    state.set_pc(epc);
}

/// Handles HLE default exception/IRQ vector at `0x8000_0080` (when guest didn't override it).
pub fn handle_hle_exception_vector(bus: &mut PsxBus, state: &mut R3000aState) -> bool {
    if bus.hle.custom_exception_handler {
        return false;
    }
    let exc_code = (state.cop0.cause >> 2) & 0x1F;
    if exc_code == 0 {
        // If guest registered an IRQ hook via `B0:19 HookEntryInt(jmpbuf)`, save full thread
        // context to TCB and vector directly into the guest IRQ dispatcher (returns via `B0:17`).
        if bus.hle.entry_int_jmpbuf != 0 && !bus.hle.saved_exc_valid {
            save_exception_context_to_tcb(bus, state);

            let jb = bus.hle.entry_int_jmpbuf;
            let target_pc = bus.peek_ram_u32(jb);
            let sp = bus.peek_ram_u32(jb.wrapping_add(0x04));
            let fp = bus.peek_ram_u32(jb.wrapping_add(0x08));
            for i in 0..8usize {
                let s_val = bus.peek_ram_u32(jb.wrapping_add(0x0C + (i as u32) * 4));
                state.write_gpr((reg::S0 + i) as u8, s_val);
            }
            let gp = bus.peek_ram_u32(jb.wrapping_add(0x2C));
            state.write_gpr(reg::RA as u8, target_pc);
            state.write_gpr(reg::SP as u8, sp);
            state.write_gpr(reg::FP as u8, fp);
            state.write_gpr(reg::GP as u8, gp);
            state.write_gpr(reg::V0 as u8, 1);
            state.set_pc(target_pc);
            return true;
        }

        // Hardware IRQ default HLE handler: deliver BIOS events and acknowledge pending bits.
        let pending = bus.i_stat & bus.i_mask;
        if (pending & 1) != 0 {
            bus.hle.vblank_count = bus.hle.vblank_count.wrapping_add(1);
            bus.hle.deliver_event(0xF200_0000, 0x0002);
            if bus.hle.pad_enabled {
                sync_pad_buffers_to_ram(bus);
            }
        }
        if (pending & (1 << 2)) != 0 {
            bus.hle.deliver_event(0xF000_0003, 0x0010);
        }
        if (pending & (1 << 3)) != 0 {
            bus.hle.deliver_event(0xF000_0009, 0x0002);
        }
        if (pending & (1 << 7)) != 0 {
            bus.hle.deliver_event(0xF400_0001, 0x0004);
        }
        bus.i_stat &= !pending;
    } else {
        // Synchronous exception: dispatch PS1 BIOS `0x0000_0300` custom handler if registered.
        let cb = bus.peek_ram_u32(0x0300);
        if cb != 0 && !bus.hle.saved_exc_valid {
            save_exception_context_to_tcb(bus, state);
            state.write_gpr(reg::SP as u8, HLE_EXC_STACK_TOP);
            state.write_gpr(reg::RA as u8, 0x8000_0000 | VECTOR_EXC_RET);
            state.set_pc(cb);
            return true;
        }
    }
    // Restore previous SR mode bits (RFE) and resume at EPC (or EPC + 4 for synchronous traps).
    let resume_pc = if exc_code == 0 {
        state.cop0.epc
    } else {
        state.cop0.epc.wrapping_add(4)
    };
    state.cop0.rfe();
    state.flush_load_delay();
    state.set_pc(resume_pc);
    true
}

/// Writes active SIO0 controller state directly into `B0:12 InitPAD` guest RAM buffers.
pub fn sync_pad_buffers_to_ram(bus: &mut PsxBus) {
    let write_pad_buf = |bus: &mut PsxBus, addr: u32, len: u32, port: usize| {
        if addr == 0 || len < 4 {
            return;
        }
        let btns = bus.sio.digital_buttons_u16(port);
        let axes = bus.sio.analog_axes_u8(port);
        let id = if bus.sio.pads[port].analog_enabled && len >= 8 {
            0x73u8
        } else {
            0x41u8
        };
        let mut pkt = [0u8; 8];
        pkt[0] = 0x00; // OK status
        pkt[1] = id;
        pkt[2] = (btns & 0xFF) as u8;
        pkt[3] = (btns >> 8) as u8;
        pkt[4] = axes[0];
        pkt[5] = axes[1];
        pkt[6] = axes[2];
        pkt[7] = axes[3];
        let n = (len as usize).min(pkt.len());
        let off = (addr & 0x001F_FFFF) as usize;
        bus.write_ram_block(off, &pkt[..n]);
    };
    let a1 = bus.hle.pad_buf1_addr;
    let l1 = bus.hle.pad_buf1_len;
    let a2 = bus.hle.pad_buf2_addr;
    let l2 = bus.hle.pad_buf2_len;
    write_pad_buf(bus, a1, l1, 0);
    write_pad_buf(bus, a2, l2, 1);
}

/// Dispatches `0x0000_00A0` BIOS table calls (`$t1` = function ID).
pub fn handle_a0(bus: &mut PsxBus, state: &mut R3000aState) -> bool {
    let func = state.read_gpr(reg::T1 as u8) & 0xFF;
    let a0 = state.read_gpr(reg::A0 as u8);
    let a1 = state.read_gpr(reg::A1 as u8);
    let a2 = state.read_gpr(reg::A2 as u8);
    let mut yield_now = false;

    match func {
        // FileOpen / FileSeek / FileRead / FileWrite / FileClose
        0x00 => {
            let fd = hle_file_open(bus, a0, a1);
            state.write_gpr(reg::V0 as u8, fd as u32);
        }
        0x01 => {
            let pos = hle_file_seek(bus, a0 as i32, a1 as i32, a2);
            state.write_gpr(reg::V0 as u8, pos as u32);
        }
        0x02 => {
            let n = hle_file_read(bus, a0 as i32, a1, a2);
            state.write_gpr(reg::V0 as u8, n as u32);
        }
        0x03 => {
            let n = hle_file_write(bus, a0 as i32, a1, a2);
            state.write_gpr(reg::V0 as u8, n as u32);
        }
        0x04 => {
            let r = hle_file_close(bus, a0 as i32);
            state.write_gpr(reg::V0 as u8, r as u32);
        }
        0x05..=0x07 => {
            state.write_gpr(reg::V0 as u8, 0);
        }
        // `A0:13 setjmp(buf)` / `A0:14 longjmp(buf, ret)`
        0x13 => {
            let jb = (a0 & 0x001F_FFFC) as usize;
            let mut words = [0u32; 12];
            words[0] = state.read_gpr(reg::RA as u8);
            words[1] = state.read_gpr(reg::SP as u8);
            words[2] = state.read_gpr(reg::FP as u8);
            for i in 0..8usize {
                words[3 + i] = state.read_gpr((reg::S0 + i) as u8);
            }
            words[11] = state.read_gpr(reg::GP as u8);
            let mut bytes = [0u8; 48];
            for (i, w) in words.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            bus.write_ram_block(jb, &bytes);
            state.write_gpr(reg::V0 as u8, 0);
        }
        0x14 => {
            let target_pc = bus.peek_ram_u32(a0);
            state.write_gpr(reg::RA as u8, target_pc);
            state.write_gpr(reg::SP as u8, bus.peek_ram_u32(a0.wrapping_add(0x04)));
            state.write_gpr(reg::FP as u8, bus.peek_ram_u32(a0.wrapping_add(0x08)));
            for i in 0..8usize {
                let s_val = bus.peek_ram_u32(a0.wrapping_add(0x0C + (i as u32) * 4));
                state.write_gpr((reg::S0 + i) as u8, s_val);
            }
            state.write_gpr(reg::GP as u8, bus.peek_ram_u32(a0.wrapping_add(0x2C)));
            state.write_gpr(reg::V0 as u8, if a1 == 0 { 1 } else { a1 });
            state.flush_load_delay();
            state.set_pc(target_pc);
            return false;
        }
        // String & memory routines (0x15..=0x2E)
        0x15 => {
            // strcat
            let s1 = read_c_string(bus, a0);
            let s2 = read_c_string(bus, a1);
            let mut combined = s1;
            combined.extend_from_slice(&s2);
            combined.push(0);
            bus.write_ram_block((a0 & 0x001F_FFFF) as usize, &combined);
            state.write_gpr(reg::V0 as u8, a0);
        }
        0x17 => {
            // strcmp
            let s1 = read_c_string(bus, a0);
            let s2 = read_c_string(bus, a1);
            let cmp = match s1.cmp(&s2) {
                core::cmp::Ordering::Less => -1i32,
                core::cmp::Ordering::Equal => 0,
                core::cmp::Ordering::Greater => 1,
            };
            state.write_gpr(reg::V0 as u8, cmp as u32);
        }
        0x18 => {
            // strncmp
            let s1 = read_c_string_max(bus, a0, a2 as usize);
            let s2 = read_c_string_max(bus, a1, a2 as usize);
            let cmp = match s1.cmp(&s2) {
                core::cmp::Ordering::Less => -1i32,
                core::cmp::Ordering::Equal => 0,
                core::cmp::Ordering::Greater => 1,
            };
            state.write_gpr(reg::V0 as u8, cmp as u32);
        }
        0x19 => {
            // strcpy
            let mut s = read_c_string(bus, a1);
            s.push(0);
            bus.write_ram_block((a0 & 0x001F_FFFF) as usize, &s);
            state.write_gpr(reg::V0 as u8, a0);
        }
        0x1A => {
            // strncpy
            let s = read_c_string_max(bus, a1, a2 as usize);
            let mut dst = vec![0u8; (a2 as usize).min(PSX_MAIN_RAM_BYTES)];
            let copy = s.len().min(dst.len());
            dst[..copy].copy_from_slice(&s[..copy]);
            bus.write_ram_block((a0 & 0x001F_FFFF) as usize, &dst);
            state.write_gpr(reg::V0 as u8, a0);
        }
        0x1B => {
            // strlen
            let len = read_c_string(bus, a0).len() as u32;
            state.write_gpr(reg::V0 as u8, len);
        }
        0x27 => {
            // bcopy(src, dst, len)
            hle_memmove(bus, a1, a0, a2);
        }
        0x28 => {
            // bzero(dst, len)
            let len = (a1 as usize).min(PSX_MAIN_RAM_BYTES);
            bus.zero_ram_block((a0 & 0x001F_FFFF) as usize, len);
        }
        0x2A => {
            // memcpy(dst, src, len)
            hle_memmove(bus, a0, a1, a2);
            state.write_gpr(reg::V0 as u8, a0);
        }
        0x2B => {
            // memset(dst, val, len)
            let len = (a2 as usize).min(PSX_MAIN_RAM_BYTES);
            let fill = vec![(a1 & 0xFF) as u8; len];
            bus.write_ram_block((a0 & 0x001F_FFFF) as usize, &fill);
            state.write_gpr(reg::V0 as u8, a0);
        }
        0x2C => {
            // memmove(dst, src, len)
            hle_memmove(bus, a0, a1, a2);
            state.write_gpr(reg::V0 as u8, a0);
        }
        0x2D => {
            // memcmp
            let n = (a2 as usize).min(PSX_MAIN_RAM_BYTES);
            let mut diff = 0i32;
            for i in 0..n {
                let b1 = bus.ram[((a0.wrapping_add(i as u32)) & 0x001F_FFFF) as usize];
                let b2 = bus.ram[((a1.wrapping_add(i as u32)) & 0x001F_FFFF) as usize];
                if b1 != b2 {
                    diff = i32::from(b1) - i32::from(b2);
                    break;
                }
            }
            state.write_gpr(reg::V0 as u8, diff as u32);
        }
        0x2F => {
            // rand() -> 0..=0x7FFF
            bus.hle.rng_state = bus
                .hle
                .rng_state
                .wrapping_mul(1_103_515_245)
                .wrapping_add(12345);
            state.write_gpr(reg::V0 as u8, (bus.hle.rng_state >> 16) & 0x7FFF);
        }
        0x30 => {
            // srand(seed)
            bus.hle.rng_state = a0;
        }
        // Heap allocator (`malloc`, `free`, `InitHeap`)
        0x33 => {
            let size = (a0.wrapping_add(15)) & !15;
            if bus.hle.heap_cursor.saturating_add(size) <= bus.hle.heap_end {
                let ptr = bus.hle.heap_cursor;
                bus.hle.heap_cursor = bus.hle.heap_cursor.wrapping_add(size);
                state.write_gpr(reg::V0 as u8, ptr);
            } else {
                state.write_gpr(reg::V0 as u8, 0);
            }
        }
        0x34 => {
            // free() - deterministic bump allocator no-op
        }
        0x39 => {
            // InitHeap(base, size)
            bus.hle.heap_base = a0;
            bus.hle.heap_cursor = a0;
            bus.hle.heap_end = a0.wrapping_add(a1);
        }
        // Stdio (`putchar`, `puts`, `printf`)
        0x3C => {
            let ch = (a0 & 0xFF) as u8 as char;
            bus.hle.append_stdout(ch);
        }
        0x3E => {
            let bytes = read_c_string(bus, a0);
            for b in bytes {
                bus.hle.append_stdout(b as char);
            }
            bus.hle.append_stdout('\n');
        }
        0x3F => {
            let formatted = format_hle_printf(bus, state, a0);
            let len = formatted.len() as u32;
            for ch in formatted.chars() {
                bus.hle.append_stdout(ch);
            }
            state.write_gpr(reg::V0 as u8, len);
        }
        // `A0:40 LoadExec(filename, stackbase, stackoffset)`
        0x40 => {
            let path = String::from_utf8_lossy(&read_c_string(bus, a0)).into_owned();
            if let Ok(bytes) = read_cd_file_bytes(bus, &path) {
                if load_psx_exe(&bytes, bus, state).is_ok() {
                    if a1 != 0 {
                        let sp = a1.wrapping_add(a2);
                        state.write_gpr(reg::SP as u8, sp);
                        state.write_gpr(reg::FP as u8, sp);
                    }
                    bus.hle.flush_icache_requested = true;
                    return true; // Do NOT overwrite new PC with $ra!
                }
            }
            state.write_gpr(reg::V0 as u8, 0);
        }
        // `A0:44 FlushCache`
        0x44 => {
            bus.hle.flush_icache_requested = true;
            yield_now = true;
        }
        // GPU BIOS helpers (`A0:46..=4E`)
        0x46 => {
            // GPU_dw(x, y, w, h, src)
            let a3 = state.read_gpr(reg::A3 as u8);
            let sp = state.read_gpr(reg::SP as u8);
            let src_addr = bus.peek_ram_u32(sp.wrapping_add(16));
            bus.gpu.write_gp0(0xA000_0000);
            bus.gpu.write_gp0((a0 & 0xFFFF) | ((a1 & 0xFFFF) << 16));
            bus.gpu.write_gp0((a2 & 0xFFFF) | ((a3 & 0xFFFF) << 16));
            let words = a2.saturating_mul(a3).div_ceil(2).min(VRAM_MAX_WORDS);
            for i in 0..words {
                let w = bus.peek_ram_u32(src_addr.wrapping_add(i * 4));
                bus.gpu.write_gp0(w);
            }
            state.write_gpr(reg::V0 as u8, 0);
        }
        0x48 => {
            // SendGP1Command(cmd)
            bus.gpu.write_gp1(a0);
        }
        0x49 => {
            // GPU_cw(cmd)
            let irq = bus.gpu.write_gp0(a0);
            bus.i_stat |= irq;
        }
        0x4A => {
            // GPU_cwp(src, num_words)
            let count = a1.min(4096);
            for i in 0..count {
                let w = bus.peek_ram_u32(a0.wrapping_add(i * 4));
                let irq = bus.gpu.write_gp0(w);
                bus.i_stat |= irq;
            }
        }
        0x4B => {
            // send_gpu_linked_list(addr)
            bus.execute_gpu_linked_list(a0);
        }
        0x4C => {
            // gpu_abort_dma
            bus.dma.channels[2].finish();
        }
        0x4D => {
            // GetGPUStatus
            state.write_gpr(reg::V0 as u8, bus.gpu.read_gpustat());
        }
        0x4E => {
            // gpu_sync -> 0 (ready)
            state.write_gpr(reg::V0 as u8, 0);
        }
        // CD-ROM BIOS helpers (`A0:54 CdInit`, `A0:A4 CdGetLbn`, `A0:A5 CdReadSector`)
        0x54 => {
            bus.cdrom.reset();
            state.write_gpr(reg::V0 as u8, 1);
        }
        0xA4 => {
            let path = String::from_utf8_lossy(&read_c_string(bus, a0)).into_owned();
            let lbn = bus
                .cdrom
                .tray
                .active_disc_mut()
                .ok()
                .and_then(|d| Iso9660Fs::find_entry(d, &path).ok())
                .map(|e| e.lba as i32)
                .unwrap_or(-1);
            state.write_gpr(reg::V0 as u8, lbn as u32);
        }
        0xA5 => {
            // CdReadSector(count, sector_lba, dst_addr)
            let count = a0.min(256) as usize;
            let mut dst = (a2 & 0x001F_FFFF) as usize;
            let mut read_ok = 0u32;
            let mut sec = [0u8; 2048];
            for lba in (a1..).take(count) {
                let ok = bus.cdrom.tray.read_sector_data(lba, &mut sec).is_ok();
                if !ok {
                    break;
                }
                bus.write_ram_block(dst, &sec);
                dst = (dst + 2048) & (PSX_MAIN_RAM_BYTES - 1);
                read_ok += 1;
            }
            state.write_gpr(reg::V0 as u8, read_ok);
        }
        // GetSystemInfo
        0xB4 => {
            let info = match a0 {
                0 => 0x1995_0516,
                1 => 2, // 2 MiB RAM
                _ => 0,
            };
            state.write_gpr(reg::V0 as u8, info);
        }
        _ => {
            state.write_gpr(reg::V0 as u8, 0);
        }
    }

    state.flush_load_delay();
    let ra = state.read_gpr(reg::RA as u8);
    state.set_pc(ra);
    yield_now
}

const VRAM_MAX_WORDS: u32 = 512 * 1024;

/// Dispatches `0x0000_00B0` BIOS table calls (`$t1` = function ID).
pub fn handle_b0(bus: &mut PsxBus, state: &mut R3000aState) -> bool {
    let func = state.read_gpr(reg::T1 as u8) & 0xFF;
    let a0 = state.read_gpr(reg::A0 as u8);
    let a1 = state.read_gpr(reg::A1 as u8);
    let a2 = state.read_gpr(reg::A2 as u8);
    let a3 = state.read_gpr(reg::A3 as u8);

    match func {
        // `B0:00 alloc_kernel_memory(size)`
        0x00 => {
            let size = (a0.wrapping_add(15)) & !15;
            let ptr = bus.hle.heap_cursor;
            if ptr.saturating_add(size) <= bus.hle.heap_end {
                bus.hle.heap_cursor = ptr.wrapping_add(size);
                state.write_gpr(reg::V0 as u8, ptr);
            } else {
                state.write_gpr(reg::V0 as u8, 0);
            }
        }
        // `B0:02..06` Root timer helpers
        0x02 => {
            // SetRCnt(spec, target, mode)
            let idx = (a0 & 3) as usize;
            if idx < 3 {
                bus.timers.timers[idx].target = (a1 & 0xFFFF) as u16;
                bus.timers.timers[idx].write_mode(idx, (a2 & 0xFFFF) as u16);
                state.write_gpr(reg::V0 as u8, 1);
            } else {
                state.write_gpr(reg::V0 as u8, 0);
            }
        }
        0x03 => {
            // GetRCnt(spec)
            let idx = (a0 & 3) as usize;
            let val = if idx < 3 {
                u32::from(bus.timers.timers[idx].counter)
            } else {
                0
            };
            state.write_gpr(reg::V0 as u8, val);
        }
        0x04 => {
            // StartRCnt(spec)
            let idx = (a0 & 3) as usize;
            if idx < 3 {
                bus.i_mask |= 1 << (4 + idx);
                state.write_gpr(reg::V0 as u8, 1);
            } else {
                state.write_gpr(reg::V0 as u8, 0);
            }
        }
        0x05 => {
            // StopRCnt(spec)
            let idx = (a0 & 3) as usize;
            if idx < 3 {
                bus.i_mask &= !(1 << (4 + idx));
                state.write_gpr(reg::V0 as u8, 1);
            } else {
                state.write_gpr(reg::V0 as u8, 0);
            }
        }
        0x06 => {
            // ResetRCnt(spec)
            let idx = (a0 & 3) as usize;
            if idx < 3 {
                bus.timers.timers[idx].counter = 0;
                state.write_gpr(reg::V0 as u8, 1);
            } else {
                state.write_gpr(reg::V0 as u8, 0);
            }
        }
        // Event Services (`B0:07..=0x0D`, `0x20`)
        0x07 => {
            // DeliverEvent(class, spec)
            bus.hle.deliver_event(a0, a1);
        }
        0x08 => {
            // OpenEvent(class, spec, mode, func) -> handle `0xF100_0000 | idx`
            let mut handle = 0xFFFF_FFFFu32;
            for (i, ev) in bus.hle.events.iter_mut().enumerate() {
                if !ev.active {
                    *ev = BiosEvent {
                        active: true,
                        class: a0,
                        spec: a1,
                        mode: a2,
                        handler: a3,
                        enabled: false,
                        delivered: false,
                    };
                    handle = 0xF100_0000 | (i as u32);
                    break;
                }
            }
            state.write_gpr(reg::V0 as u8, handle);
        }
        0x09 => {
            // CloseEvent(handle)
            let idx = (a0 & 0x1F) as usize;
            if let Some(ev) = bus.hle.events.get_mut(idx) {
                ev.active = false;
                ev.enabled = false;
                ev.delivered = false;
            }
            state.write_gpr(reg::V0 as u8, 1);
        }
        0x0A => {
            // WaitEvent(handle)
            let idx = (a0 & 0x1F) as usize;
            if let Some(ev) = bus.hle.events.get_mut(idx) {
                ev.delivered = false;
            }
            state.write_gpr(reg::V0 as u8, 1);
        }
        0x0B => {
            // TestEvent(handle)
            let idx = (a0 & 0x1F) as usize;
            let hit = if let Some(ev) = bus.hle.events.get_mut(idx) {
                if ev.active && ev.delivered {
                    ev.delivered = false;
                    1
                } else {
                    0
                }
            } else {
                0
            };
            state.write_gpr(reg::V0 as u8, hit);
        }
        0x0C => {
            // EnableEvent(handle)
            let idx = (a0 & 0x1F) as usize;
            if let Some(ev) = bus.hle.events.get_mut(idx) {
                if ev.active {
                    ev.enabled = true;
                }
            }
            state.write_gpr(reg::V0 as u8, 1);
        }
        0x0D => {
            // DisableEvent(handle)
            let idx = (a0 & 0x1F) as usize;
            if let Some(ev) = bus.hle.events.get_mut(idx) {
                ev.enabled = false;
            }
            state.write_gpr(reg::V0 as u8, 1);
        }
        0x20 => {
            // UnDeliverEvent(class, spec)
            for ev in &mut bus.hle.events {
                if ev.active && ev.class == a0 && (ev.spec == a1 || ev.spec == 0) {
                    ev.delivered = false;
                }
            }
        }
        // Pad BIOS Services (`B0:12..=16`, `B0:5B`)
        0x12 => {
            // InitPAD(buf1, len1, buf2, len2)
            bus.hle.pad_buf1_addr = a0;
            bus.hle.pad_buf1_len = a1;
            bus.hle.pad_buf2_addr = a2;
            bus.hle.pad_buf2_len = a3;
            bus.hle.pad_enabled = false;
            state.write_gpr(reg::V0 as u8, 1);
        }
        0x13 => {
            // StartPAD()
            bus.hle.pad_enabled = true;
            sync_pad_buffers_to_ram(bus);
            state.write_gpr(reg::V0 as u8, 1);
        }
        0x14 => {
            // StopPAD()
            bus.hle.pad_enabled = false;
            state.write_gpr(reg::V0 as u8, 1);
        }
        0x15 => {
            // PAD_init2
            bus.hle.pad_enabled = true;
            state.write_gpr(reg::V0 as u8, 1);
        }
        0x16 => {
            // PAD_dr() -> returns active-high 32-bit button snapshot for Pad 0 | (Pad 1 << 16)
            let p0 = u32::from(!bus.sio.digital_buttons_u16(0));
            let p1 = u32::from(!bus.sio.digital_buttons_u16(1));
            state.write_gpr(reg::V0 as u8, p0 | (p1 << 16));
        }
        0x17 => {
            // ReturnFromException
            handle_hle_return_from_exception(bus, state);
            return false;
        }
        0x18 => {
            // SetDefaultExitFromException / ResetEntryInt
            bus.hle.entry_int_jmpbuf = 0;
        }
        0x19 => {
            // HookEntryInt(jmpbuf)
            bus.hle.entry_int_jmpbuf = a0;
        }
        // File I/O (`B0:32..=36`)
        0x32 => {
            let fd = hle_file_open(bus, a0, a1);
            state.write_gpr(reg::V0 as u8, fd as u32);
        }
        0x33 => {
            let pos = hle_file_seek(bus, a0 as i32, a1 as i32, a2);
            state.write_gpr(reg::V0 as u8, pos as u32);
        }
        0x34 => {
            let n = hle_file_read(bus, a0 as i32, a1, a2);
            state.write_gpr(reg::V0 as u8, n as u32);
        }
        0x35 => {
            let n = hle_file_write(bus, a0 as i32, a1, a2);
            state.write_gpr(reg::V0 as u8, n as u32);
        }
        0x36 => {
            let r = hle_file_close(bus, a0 as i32);
            state.write_gpr(reg::V0 as u8, r as u32);
        }
        // Stdio (`B0:3D putchar`, `B0:3F puts`)
        0x3D => {
            bus.hle.append_stdout((a0 & 0xFF) as u8 as char);
        }
        0x3F => {
            for b in read_c_string(bus, a0) {
                bus.hle.append_stdout(b as char);
            }
            bus.hle.append_stdout('\n');
        }
        // Memory Card BIOS services (`InitCARD2`, `StartCARD2`, `StopCARD2`)
        0x4A..=0x4C => {
            state.write_gpr(reg::V0 as u8, 1);
        }
        // `B0:5B ChangeClearPAD(int)` -> returns old flag
        0x5B => {
            let old = bus.hle.clear_pad_flag;
            bus.hle.clear_pad_flag = a0;
            state.write_gpr(reg::V0 as u8, old);
        }
        0xAB..=0xAD => {
            bus.hle.deliver_event(0xF400_0001, 0x0004);
            state.write_gpr(reg::V0 as u8, 1);
        }
        _ => {
            state.write_gpr(reg::V0 as u8, 0);
        }
    }

    state.flush_load_delay();
    let ra = state.read_gpr(reg::RA as u8);
    state.set_pc(ra);
    false
}

/// Dispatches `0x0000_00C0` BIOS table calls (`$t1` = function ID).
pub fn handle_c0(bus: &mut PsxBus, state: &mut R3000aState) -> bool {
    let func = state.read_gpr(reg::T1 as u8) & 0xFF;
    let a0 = state.read_gpr(reg::A0 as u8);
    let a1 = state.read_gpr(reg::A1 as u8);
    match func {
        // `C0:0A ChangeClearRCnt(t, flag)` -> returns old flag
        0x0A => {
            let idx = (a0 & 3) as usize;
            let old = bus.hle.clear_rcnt_flags[idx];
            bus.hle.clear_rcnt_flags[idx] = a1;
            state.write_gpr(reg::V0 as u8, old);
        }
        0x00 | 0x01 | 0x02 | 0x03 | 0x07 | 0x08 | 0x0C => {
            state.write_gpr(reg::V0 as u8, 1);
        }
        _ => {
            state.write_gpr(reg::V0 as u8, 0);
        }
    }
    state.flush_load_delay();
    let ra = state.read_gpr(reg::RA as u8);
    state.set_pc(ra);
    false
}

/// Formats a MIPS O32 `A0:3F printf(fmt, ...)` call from guest RAM and CPU registers/stack.
fn format_hle_printf(bus: &PsxBus, state: &R3000aState, fmt_addr: u32) -> String {
    let fmt_bytes = read_c_string(bus, fmt_addr);
    let sp = state.read_gpr(reg::SP as u8);
    let mut arg_idx = 1usize; // arg 0 is fmt_addr ($a0)
    let next_arg = |idx: &mut usize| -> u32 {
        let val = match *idx {
            1 => state.read_gpr(reg::A1 as u8),
            2 => state.read_gpr(reg::A2 as u8),
            3 => state.read_gpr(reg::A3 as u8),
            n => bus.peek_ram_u32(sp.wrapping_add((n as u32) * 4)),
        };
        *idx += 1;
        val
    };

    let mut out = String::new();
    let mut i = 0usize;
    while i < fmt_bytes.len() {
        let b = fmt_bytes[i];
        i += 1;
        if b != b'%' {
            out.push(b as char);
            continue;
        }
        if i < fmt_bytes.len() && fmt_bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        // Parse flags: '-', '+', ' ', '#', '0'
        let mut left_align = false;
        let mut force_sign = false;
        let mut space_sign = false;
        let mut alt_form = false;
        let mut zero_pad = false;
        while i < fmt_bytes.len() {
            match fmt_bytes[i] {
                b'-' => left_align = true,
                b'+' => force_sign = true,
                b' ' => space_sign = true,
                b'#' => alt_form = true,
                b'0' => zero_pad = true,
                _ => break,
            }
            i += 1;
        }

        // Parse width
        let mut width: usize = 0;
        if i < fmt_bytes.len() && fmt_bytes[i] == b'*' {
            i += 1;
            let w = next_arg(&mut arg_idx) as i32;
            if w < 0 {
                left_align = true;
                width = w.unsigned_abs() as usize;
            } else {
                width = w as usize;
            }
        } else {
            while i < fmt_bytes.len() && fmt_bytes[i].is_ascii_digit() {
                width = width
                    .saturating_mul(10)
                    .saturating_add(usize::from(fmt_bytes[i] - b'0'));
                i += 1;
            }
        }

        // Parse optional precision
        let mut precision: Option<usize> = None;
        if i < fmt_bytes.len() && fmt_bytes[i] == b'.' {
            i += 1;
            if i < fmt_bytes.len() && fmt_bytes[i] == b'*' {
                i += 1;
                let p = next_arg(&mut arg_idx) as i32;
                precision = if p >= 0 { Some(p as usize) } else { None };
            } else {
                let mut p = 0usize;
                while i < fmt_bytes.len() && fmt_bytes[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add(usize::from(fmt_bytes[i] - b'0'));
                    i += 1;
                }
                precision = Some(p);
            }
        }

        // Skip length modifiers ('h', 'l', 'z')
        while i < fmt_bytes.len() && matches!(fmt_bytes[i], b'h' | b'l' | b'z') {
            i += 1;
        }

        if i >= fmt_bytes.len() {
            break;
        }
        let spec = fmt_bytes[i];
        i += 1;

        let mut prefix = String::new();
        let mut body = String::new();
        let mut is_numeric = true;

        match spec {
            b'd' | b'i' => {
                let v = next_arg(&mut arg_idx) as i32;
                if v < 0 {
                    prefix.push('-');
                    body = format!("{}", v.unsigned_abs());
                } else {
                    if force_sign {
                        prefix.push('+');
                    } else if space_sign {
                        prefix.push(' ');
                    }
                    body = format!("{v}");
                }
            }
            b'u' => {
                let v = next_arg(&mut arg_idx);
                body = format!("{v}");
            }
            b'x' => {
                let v = next_arg(&mut arg_idx);
                if alt_form && v != 0 {
                    prefix.push_str("0x");
                }
                body = format!("{v:x}");
            }
            b'X' => {
                let v = next_arg(&mut arg_idx);
                if alt_form && v != 0 {
                    prefix.push_str("0X");
                }
                body = format!("{v:X}");
            }
            b'p' => {
                let v = next_arg(&mut arg_idx);
                prefix.push_str("0x");
                body = format!("{v:08x}");
            }
            b'o' => {
                let v = next_arg(&mut arg_idx);
                if alt_form && v != 0 {
                    prefix.push('0');
                }
                body = format!("{v:o}");
            }
            b'c' => {
                is_numeric = false;
                let v = (next_arg(&mut arg_idx) & 0xFF) as u8;
                body.push(v as char);
            }
            b's' => {
                is_numeric = false;
                let ptr = next_arg(&mut arg_idx);
                let s_bytes = if ptr == 0 {
                    b"(null)".to_vec()
                } else {
                    read_c_string(bus, ptr)
                };
                let slice = match precision {
                    Some(p) => &s_bytes[..s_bytes.len().min(p)],
                    None => &s_bytes[..],
                };
                for &ch in slice {
                    body.push(ch as char);
                }
            }
            other => {
                is_numeric = false;
                body.push('%');
                body.push(other as char);
            }
        }

        if is_numeric {
            if let Some(p) = precision {
                while body.len() < p {
                    body.insert(0, '0');
                }
            }
        }

        let total_len = prefix.len() + body.len();
        let pad = width.saturating_sub(total_len);
        if left_align {
            out.push_str(&prefix);
            out.push_str(&body);
            for _ in 0..pad {
                out.push(' ');
            }
        } else if zero_pad && is_numeric && precision.is_none() {
            out.push_str(&prefix);
            for _ in 0..pad {
                out.push('0');
            }
            out.push_str(&body);
        } else {
            for _ in 0..pad {
                out.push(' ');
            }
            out.push_str(&prefix);
            out.push_str(&body);
        }
    }
    out
}

fn read_c_string(bus: &PsxBus, addr: u32) -> Vec<u8> {
    read_c_string_max(bus, addr, 1024)
}

fn read_c_string_max(bus: &PsxBus, addr: u32, max_len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cur = addr;
    for _ in 0..max_len {
        let b = bus.ram[(cur & 0x001F_FFFF) as usize];
        if b == 0 {
            break;
        }
        out.push(b);
        cur = cur.wrapping_add(1);
    }
    out
}

fn hle_memmove(bus: &mut PsxBus, dst: u32, src: u32, len: u32) {
    let n = (len as usize).min(PSX_MAIN_RAM_BYTES);
    let mut tmp = vec![0u8; n];
    for (i, slot) in tmp.iter_mut().enumerate() {
        *slot = bus.ram[(src.wrapping_add(i as u32) & 0x001F_FFFF) as usize];
    }
    bus.write_ram_block((dst & 0x001F_FFFF) as usize, &tmp);
}

fn read_cd_file_bytes(bus: &mut PsxBus, path: &str) -> Result<Vec<u8>, String> {
    let disc: &mut dyn CdImage = bus
        .cdrom
        .tray
        .active_disc_mut()
        .map_err(|e| e.to_string())?;
    let entry = Iso9660Fs::find_entry(disc, path).map_err(|e| e.to_string())?;
    Iso9660Fs::read_record_bytes(disc, &entry).map_err(|e| e.to_string())
}

fn hle_file_open(bus: &mut PsxBus, path_addr: u32, flags: u32) -> i32 {
    let path = String::from_utf8_lossy(&read_c_string(bus, path_addr)).into_owned();
    let lower = path.to_ascii_lowercase();
    let (device, data, writable) = if lower.starts_with("bu00:") {
        (1u8, bus.sio.memcards[0].data.clone(), (flags & 2) != 0)
    } else if lower.starts_with("bu10:") {
        (2u8, bus.sio.memcards[1].data.clone(), (flags & 2) != 0)
    } else if lower.starts_with("tty") {
        (3u8, Vec::new(), true)
    } else {
        match read_cd_file_bytes(bus, &path) {
            Ok(bytes) => (0u8, bytes, false),
            Err(_) => return -1,
        }
    };

    for (i, slot) in bus.hle.files.iter_mut().enumerate() {
        if !slot.active {
            *slot = BiosFileHandle {
                active: true,
                device,
                path,
                data,
                pos: 0,
                writable,
            };
            return (i + 2) as i32;
        }
    }
    if bus.hle.files.len() >= 14 {
        return -1;
    }
    let idx = bus.hle.files.len();
    bus.hle.files.push(BiosFileHandle {
        active: true,
        device,
        path,
        data,
        pos: 0,
        writable,
    });
    (idx + 2) as i32
}

fn hle_file_seek(bus: &mut PsxBus, fd: i32, offset: i32, whence: u32) -> i32 {
    if fd < 2 {
        return -1;
    }
    let Some(f) = bus.hle.files.get_mut((fd - 2) as usize) else {
        return -1;
    };
    if !f.active {
        return -1;
    }
    let base = match whence {
        0 => 0i64,
        1 => f.pos as i64,
        2 => f.data.len() as i64,
        _ => return -1,
    };
    let next = (base + i64::from(offset)).clamp(0, f.data.len() as i64) as usize;
    f.pos = next;
    next as i32
}

fn hle_file_read(bus: &mut PsxBus, fd: i32, dst_addr: u32, len: u32) -> i32 {
    if fd < 2 {
        return -1;
    }
    let slice = {
        let Some(f) = bus.hle.files.get_mut((fd - 2) as usize) else {
            return -1;
        };
        if !f.active {
            return -1;
        }
        let avail = f.data.len().saturating_sub(f.pos);
        let n = (len as usize).min(avail);
        let out = f.data[f.pos..f.pos + n].to_vec();
        f.pos += n;
        out
    };
    bus.write_ram_block((dst_addr & 0x001F_FFFF) as usize, &slice);
    slice.len() as i32
}

fn hle_file_write(bus: &mut PsxBus, fd: i32, src_addr: u32, len: u32) -> i32 {
    let n = (len as usize).min(PSX_MEMORY_CARD_BYTES);
    let mut buf = vec![0u8; n];
    for (i, slot) in buf.iter_mut().enumerate() {
        *slot = bus.ram[(src_addr.wrapping_add(i as u32) & 0x001F_FFFF) as usize];
    }
    if fd == 1 {
        for &b in &buf {
            bus.hle.append_stdout(b as char);
        }
        return n as i32;
    }
    if fd < 2 {
        return -1;
    }
    let Some(f) = bus.hle.files.get_mut((fd - 2) as usize) else {
        return -1;
    };
    if !f.active {
        return -1;
    }
    if f.device == 3 {
        for &b in &buf {
            bus.hle.append_stdout(b as char);
        }
        return n as i32;
    }
    if !f.writable {
        return -1;
    }
    let end = (f.pos + n).min(PSX_MEMORY_CARD_BYTES);
    if f.data.len() < end {
        f.data.resize(end, 0);
    }
    let written = end.saturating_sub(f.pos);
    f.data[f.pos..f.pos + written].copy_from_slice(&buf[..written]);
    f.pos += written;
    if f.device == 1 || f.device == 2 {
        let slot = usize::from(f.device - 1);
        let copy_len = f.data.len().min(PSX_MEMORY_CARD_BYTES);
        bus.sio.memcards[slot].data[..copy_len].copy_from_slice(&f.data[..copy_len]);
        bus.sio.memcards[slot].dirty = true;
        bus.sio.memcards[slot].untouched_flag = false;
    }
    written as i32
}

fn hle_file_close(bus: &mut PsxBus, fd: i32) -> i32 {
    if fd < 2 {
        return -1;
    }
    if let Some(f) = bus.hle.files.get_mut((fd - 2) as usize) {
        if f.active {
            f.active = false;
            return fd;
        }
    }
    -1
}

/// Builds a clean-room synthetic smoke `PS-X EXE` (`4 KiB`) that executes real MIPS I R3000A
/// instructions to initialize the GPU, clear the framebuffer, render a Gouraud RGB triangle
/// (`GP0(0x30)`), and increment a frame counter at `0x8002_0000` on every VBlank.
pub fn build_synthetic_smoke_psx_exe() -> Vec<u8> {
    let mut code: Vec<u32> = Vec::new();

    let emit_li = |buf: &mut Vec<u32>, rt: u32, val: u32| {
        let hi = (val >> 16) & 0xFFFF;
        let lo = val & 0xFFFF;
        buf.push(0x3C00_0000 | (rt << 16) | hi); // lui rt, hi
        if lo != 0 {
            buf.push(0x3400_0000 | (rt << 21) | (rt << 16) | lo); // ori rt, rt, lo
        }
    };
    let emit_sw = |buf: &mut Vec<u32>, base: u32, rt: u32, off: i16| {
        buf.push(0xAC00_0000 | (base << 21) | (rt << 16) | ((off as u16) as u32));
    };

    // $s0 = 0x1F80_0000 (Hardware I/O base)
    emit_li(&mut code, 16, 0x1F80_0000);
    // $s1 = 0x8002_0000 (Frame counter in Main RAM)
    emit_li(&mut code, 17, 0x8002_0000);
    // $s2 = 0 (frame counter)
    code.push(0x2412_0000); // addiu $s2, $zero, 0

    // One-time GPU setup via GP1 (0x1814) & GP0 (0x1810):
    emit_li(&mut code, 8, 0x0000_0000); // GP1(00): Reset GPU
    emit_sw(&mut code, 16, 8, 0x1814);
    emit_li(&mut code, 8, 0x0800_0001); // GP1(08): 320x240 NTSC 15-bit
    emit_sw(&mut code, 16, 8, 0x1814);
    emit_li(&mut code, 8, 0x0300_0000); // GP1(03): Display Enable
    emit_sw(&mut code, 16, 8, 0x1814);
    emit_li(&mut code, 8, 0xE300_0000); // GP0(E3): Draw Area Top-Left (0, 0)
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0xE403_BD3F); // GP0(E4): Draw Area Bottom-Right (319, 239)
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0xE500_0000); // GP0(E5): Draw Offset (0, 0)
    emit_sw(&mut code, 16, 8, 0x1810);

    // Frame loop start
    let loop_idx = code.len();
    // Increment frame counter & store at 0x8002_0000
    code.push(0x2652_0001); // addiu $s2, $s2, 1
    emit_sw(&mut code, 17, 18, 0);

    // GP0(0x02): Clear 320x240 to deep slate blue (R=0x10, G=0x18, B=0x30)
    emit_li(&mut code, 8, 0x0230_1810);
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0x0000_0000);
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0x00F0_0140); // w=320, h=240
    emit_sw(&mut code, 16, 8, 0x1810);

    // GP0(0x30): Gouraud-shaded RGB Triangle ((160,40) red, (60,200) green, (260,200) blue)
    emit_li(&mut code, 8, 0x3000_00FF); // Red vertex 0
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0x0028_00A0); // (160, 40)
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0x0000_FF00); // Green vertex 1
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0x00C8_003C); // (60, 200)
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0x00FF_0000); // Blue vertex 2
    emit_sw(&mut code, 16, 8, 0x1810);
    emit_li(&mut code, 8, 0x00C8_0104); // (260, 200)
    emit_sw(&mut code, 16, 8, 0x1810);

    // Wait for VBlank via I_STAT (0x1F80_1070) bit 0
    let wait_idx = code.len();
    code.push(0x8E09_1070); // lw $t1, 0x1070($s0)
    code.push(0x0000_0000); // nop (load delay)
    code.push(0x3129_0001); // andi $t1, $t1, 1
    let wait_rel = (wait_idx as i32 - (code.len() as i32 + 1)) as i16;
    code.push(0x1120_0000 | ((wait_rel as u16) as u32)); // beq $t1, $zero, wait_idx
    code.push(0x0000_0000); // nop

    // Clear I_STAT bit 0 (`sw ~1, 0x1070($s0)`)
    emit_li(&mut code, 8, 0xFFFF_FFFE);
    emit_sw(&mut code, 16, 8, 0x1070);

    // Branch back to frame loop
    let loop_rel = (loop_idx as i32 - (code.len() as i32 + 1)) as i16;
    code.push(0x1000_0000 | ((loop_rel as u16) as u32)); // b loop_idx
    code.push(0x0000_0000); // nop

    let payload_size = ((code.len() * 4) + 2047) & !2047;
    let mut exe = vec![0u8; PSX_EXE_HEADER_SIZE + payload_size];
    exe[0..8].copy_from_slice(PSX_EXE_MAGIC);
    exe[0x10..0x14].copy_from_slice(&0x8001_0000u32.to_le_bytes()); // pc0
    exe[0x14..0x18].copy_from_slice(&0x0000_0000u32.to_le_bytes()); // gp0
    exe[0x18..0x1C].copy_from_slice(&0x8001_0000u32.to_le_bytes()); // t_addr
    exe[0x1C..0x20].copy_from_slice(&(payload_size as u32).to_le_bytes()); // t_size
    exe[0x30..0x34].copy_from_slice(&DEFAULT_SP.to_le_bytes()); // sp_base

    for (i, &w) in code.iter().enumerate() {
        let off = PSX_EXE_HEADER_SIZE + i * 4;
        exe[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    exe
}
