// SPDX-License-Identifier: MIT
//! Clean-Room High-Level Emulation (HLE) of the documented ColecoVision OS7 BIOS (`$0000..=$1FFF`).
//!
//! Zero proprietary ColecoVision BIOS bytes exist anywhere in this module. Instead, this module:
//! - Generates a clean-room 8 KiB BIOS image (`$0000..=$1FFF`) containing:
//!   - Cold-boot entry (`$0000`), `RST 08h..38h` -> `$800C..$801E` & `NMI $0066` -> `$8021` vectors
//!   - `$0069` NTSC (`60`) / PAL (`50`) nominal frame rate byte
//!   - `$006A..$006B` font base pointer (`$14A3`, indexing `$15A3` for ASCII `' '` `0x20`)
//!   - Embedded 100% original permissive MIT 8×8 font ([`crate::font::CLEAN_ROOM_FONT_8X8`]) at
//!     `$15A3..=$18A2`
//!   - Complete documented 54-entry OS7 jump table (`$1F61..=$1FFF`) branching to clean-room trap
//!     stubs (`$1C00..=$1CDF`).
//! - Executes documented OS7 routines deterministically when HLE OS7 is active (and is 100% bypassed
//!   whenever a local BYO `"coleco-bios"` ROM or SGM `$7F` 8 KiB RAM overlay is active).

use serde::{Deserialize, Serialize};
use wasmulator_cpu_z80::{BusZ80, CpuZ80, InterruptMode};

use crate::font::{write_font_table, CLEAN_ROOM_FONT_8X8, FONT_FIRST_ASCII};
use crate::profile::{ColecoRegion, COLECO_BIOS_BYTES};

/// Standard ColecoVision OS7 BIOS RAM addresses (`$73B9..=$73FF`).
pub mod os7_ram {
    /// Initial stack pointer set by OS7 cold boot (`$73B9`).
    pub const INITIAL_SP: u16 = 0x73B9;
    /// Shadow byte for VDP `R0`.
    pub const VDP_MODE_0: u16 = 0x73C3;
    /// Shadow byte for VDP `R1`.
    pub const VDP_MODE_1: u16 = 0x73C4;
    /// Last VDP status byte read by `READ_REGISTER`.
    pub const VDP_STATUS: u16 = 0x73C5;
    /// 16-bit RNG LFSR state (`RAND_GEN`).
    pub const RAND_SEED: u16 = 0x73C8;
    /// Spinner 1 signed counter (`UPDATE_SPINNER`).
    pub const PULSE_CNT_1: u16 = 0x73EB;
    /// Spinner 2 signed counter (`UPDATE_SPINNER`).
    pub const PULSE_CNT_2: u16 = 0x73EC;
    /// Polled Player 1 Joystick + Left Fire byte (`POLLER` / `CONTROLLER_SCAN`).
    pub const JOY_1: u16 = 0x73EE;
    /// Polled Player 2 Joystick + Left Fire byte.
    pub const JOY_2: u16 = 0x73EF;
    /// Polled Player 1 Keypad + Right Fire byte.
    pub const KEY_1: u16 = 0x73F0;
    /// Polled Player 2 Keypad + Right Fire byte.
    pub const KEY_2: u16 = 0x73F1;
    /// OS7 VRAM table base pointers (`INIT_TABLE` IDs 0..=4, 2 bytes LE each).
    pub const VRAM_TABLES_BASE: u16 = 0x73F2;
}

/// Documented ColecoVision OS7 jump-table vector addresses (`$1F61..=$1FFD`).
pub mod os7_vec {
    pub const PLAY_SONGS: u16 = 0x1F61;
    pub const ACTIVATEP: u16 = 0x1F64;
    pub const PUTOBJP: u16 = 0x1F67;
    pub const REFLECT_VERTICAL: u16 = 0x1F6A;
    pub const REFLECT_HORIZONTAL: u16 = 0x1F6D;
    pub const ROTATE_90: u16 = 0x1F70;
    pub const ENLARGE: u16 = 0x1F73;
    pub const CONTROLLER_SCAN: u16 = 0x1F76;
    pub const DECODER: u16 = 0x1F79;
    pub const GAME_OPT: u16 = 0x1F7C;
    pub const LOAD_ASCII: u16 = 0x1F7F;
    pub const FILL_VRAM: u16 = 0x1F82;
    pub const MODE_1: u16 = 0x1F85;
    pub const UPDATE_SPINNER: u16 = 0x1F88;
    pub const INIT_TABLEP: u16 = 0x1F8B;
    pub const GET_VRAMP: u16 = 0x1F8E;
    pub const PUT_VRAMP: u16 = 0x1F91;
    pub const INIT_SPR_ORDERP: u16 = 0x1F94;
    pub const WR_SPR_NM_TBLP: u16 = 0x1F97;
    pub const INIT_TIMERP: u16 = 0x1F9A;
    pub const FREE_SIGNALP: u16 = 0x1F9D;
    pub const REQUEST_SIGNALP: u16 = 0x1FA0;
    pub const TEST_SIGNALP: u16 = 0x1FA3;
    pub const WRITE_REGISTERP: u16 = 0x1FA6;
    pub const WRITE_VRAMP: u16 = 0x1FA9;
    pub const READ_VRAMP: u16 = 0x1FAC;
    pub const INIT_WRITERP: u16 = 0x1FAF;
    pub const SOUND_INITP: u16 = 0x1FB2;
    pub const PLAY_ITP: u16 = 0x1FB5;
    pub const INIT_TABLE: u16 = 0x1FB8;
    pub const GET_VRAM: u16 = 0x1FBB;
    pub const PUT_VRAM: u16 = 0x1FBE;
    pub const INIT_SPR_ORDER: u16 = 0x1FC1;
    pub const WR_SPR_NM_TBL: u16 = 0x1FC4;
    pub const INIT_TIMER: u16 = 0x1FC7;
    pub const FREE_SIGNAL: u16 = 0x1FCA;
    pub const REQUEST_SIGNAL: u16 = 0x1FCD;
    pub const TEST_SIGNAL: u16 = 0x1FD0;
    pub const TIME_MGR: u16 = 0x1FD3;
    pub const TURN_OFF_SOUND: u16 = 0x1FD6;
    pub const WRITE_REGISTER: u16 = 0x1FD9;
    pub const READ_REGISTER: u16 = 0x1FDC;
    pub const WRITE_VRAM: u16 = 0x1FDF;
    pub const READ_VRAM: u16 = 0x1FE2;
    pub const INIT_WRITER: u16 = 0x1FE5;
    pub const WRITER: u16 = 0x1FE8;
    pub const POLLER: u16 = 0x1FEB;
    pub const SOUND_INIT: u16 = 0x1FEE;
    pub const PLAY_IT: u16 = 0x1FF1;
    pub const SOUND_MAN: u16 = 0x1FF4;
    pub const ACTIVATE: u16 = 0x1FF7;
    pub const PUTOBJ: u16 = 0x1FFA;
    pub const RAND_GEN: u16 = 0x1FFD;
}

/// Start address of the clean-room HLE trap stub table inside the 8 KiB HLE BIOS ROM.
pub const HLE_TRAP_BASE: u16 = 0x1C00;
/// Address of the cold-boot HLE trap (`BOOT_INIT`).
pub const HLE_TRAP_BOOT: u16 = HLE_TRAP_BASE;
/// First OS7 vector stub address (`$1C04`, spacing `4` bytes per entry for all 54 vectors).
pub const HLE_TRAP_VEC_BASE: u16 = HLE_TRAP_BASE + 4;
/// Number of documented 3-byte vectors in `$1F61..=$1FFF` (`(0x1FFD - 0x1F61) / 3 + 1 = 53`).
pub const OS7_VECTOR_COUNT: usize = 53;
/// Exclusive upper bound of the HLE trap region (`$1C00..$1CE0`).
pub const HLE_TRAP_END: u16 = HLE_TRAP_VEC_BASE + (OS7_VECTOR_COUNT as u16) * 4;
/// Embedded clean-room font address in HLE OS7 ROM (`$15A3`, ASCII `0x20..=0x7F`).
pub const OS7_FONT_ADDR: u16 = 0x15A3;
/// Idle loop address in HLE OS7 ROM when no valid cartridge is mounted.
pub const HLE_NO_CART_IDLE_PC: u16 = 0x1B00;

/// Single OS7 software timer slot managed by `INIT_TIMER` / `REQUEST_SIGNAL` / `TIME_MGR`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Os7TimerSlot {
    pub active: bool,
    pub repeating: bool,
    pub expired: bool,
    pub period: u16,
    pub remaining: u16,
}

/// Single OS7 sound channel playback slot managed by `SOUND_INIT` / `PLAY_IT` / `SOUND_MAN` / `PLAY_SONGS`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Os7SoundChannel {
    pub active: bool,
    pub data_ptr: u16,
    pub duration: u16,
    pub freq: u16,
    pub atten: u8,
    pub pending_write: bool,
}

/// Serializable clean-room HLE OS7 BIOS runtime state (included in SaveState `"HLE_OS7"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HleOs7State {
    pub timers: [Os7TimerSlot; 16],
    pub sound_table_addr: u16,
    pub sound_max_channels: u8,
    pub sound_channels: [Os7SoundChannel; 4],
    pub writer_cursor: u16,
    pub writer_vram_base: u16,
    pub rng_state: u16,
    pub vram_tables: [u16; 5],
}

impl Default for HleOs7State {
    fn default() -> Self {
        Self {
            timers: [Os7TimerSlot::default(); 16],
            sound_table_addr: 0,
            sound_max_channels: 4,
            sound_channels: [Os7SoundChannel::default(); 4],
            writer_cursor: 0,
            writer_vram_base: 0x1800,
            rng_state: 0xACE1,
            // Standard OS7 MODE_1 VRAM layout: [SpritePat, SpriteAttr, PatternGen, NameTable, ColorTable]
            vram_tables: [0x3800, 0x1B00, 0x0000, 0x1800, 0x2000],
        }
    }
}

impl HleOs7State {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Builds a 100% clean-room 8 KiB ColecoVision HLE OS7 BIOS ROM image (`$0000..=$1FFF`).
/// Contains zero proprietary BIOS bytes; all vectors, font glyphs, and boot stubs are original.
pub fn build_hle_os7_rom(region: ColecoRegion) -> [u8; COLECO_BIOS_BYTES] {
    let mut rom = [0xFFu8; COLECO_BIOS_BYTES];

    // $0000..=$0007 (8 bytes, strictly before RST 08h at $0008):
    // DI; LD SP, $73B9; JP HLE_TRAP_BOOT ($1C00); NOP
    let boot: [u8; 8] = [
        0xF3, // DI
        0x31,
        (os7_ram::INITIAL_SP & 0xFF) as u8,
        (os7_ram::INITIAL_SP >> 8) as u8, // LD SP, $73B9
        0xC3,
        (HLE_TRAP_BOOT & 0xFF) as u8,
        (HLE_TRAP_BOOT >> 8) as u8, // JP $1C00
        0x00,                       // NOP (padding before $0008 RST 08h)
    ];
    rom[0x0000..0x0008].copy_from_slice(&boot);

    // Documented RST / INT / NMI forwarding vectors into cartridge header (`$800C..=$8023`).
    let forwards: [(usize, u16); 8] = [
        (0x0008, 0x800C),
        (0x0010, 0x800F),
        (0x0018, 0x8012),
        (0x0020, 0x8015),
        (0x0028, 0x8018),
        (0x0030, 0x801B),
        (0x0038, 0x801E), // Mode 1 INT (Roller / Spinner IRQ)
        (0x0066, 0x8021), // NMI (TMS9918A VBlank)
    ];
    for (addr, target) in forwards {
        rom[addr] = 0xC3; // JP target
        rom[addr + 1] = (target & 0xFF) as u8;
        rom[addr + 2] = (target >> 8) as u8;
    }

    // $0069: NTSC (60) / PAL (50) frame-rate byte inspected by homebrew & games.
    rom[0x0069] = region.os7_fps_byte();
    // $006A..$006B: Font table base minus `0x20 * 8 = 0x0100` (`$14A3` -> `' '` at `$15A3`).
    let font_base_minus_space = OS7_FONT_ADDR.wrapping_sub(u16::from(FONT_FIRST_ASCII) * 8);
    rom[0x006A] = (font_base_minus_space & 0xFF) as u8;
    rom[0x006B] = (font_base_minus_space >> 8) as u8;

    // $15A3..=$18A2: 100% original clean-room permissive 8×8 bitmap font (`0x20..=0x7F`).
    write_font_table(&mut rom[usize::from(OS7_FONT_ADDR)..]);

    // $1B00: Clean idle loop used when no cartridge is mounted (`EI; HALT; JR -3`).
    let idle = usize::from(HLE_NO_CART_IDLE_PC);
    rom[idle] = 0xFB; // EI
    rom[idle + 1] = 0x76; // HALT
    rom[idle + 2] = 0x18; // JR -3
    rom[idle + 3] = 0xFD;

    // $1C00: BOOT_INIT trap stub (`NOP; JP HLE_NO_CART_IDLE_PC` fallback).
    let b_off = usize::from(HLE_TRAP_BOOT);
    rom[b_off] = 0x00;
    rom[b_off + 1] = 0xC3;
    rom[b_off + 2] = (HLE_NO_CART_IDLE_PC & 0xFF) as u8;
    rom[b_off + 3] = (HLE_NO_CART_IDLE_PC >> 8) as u8;

    // Populate all 53 documented OS7 jump-table vectors (`$1F61..=$1FFD`, stride 3) and trap stubs.
    for i in 0..OS7_VECTOR_COUNT {
        let vec_addr = usize::from(os7_vec::PLAY_SONGS) + i * 3;
        let stub_addr = HLE_TRAP_VEC_BASE + (i as u16) * 4;
        rom[vec_addr] = 0xC3; // JP stub_addr
        rom[vec_addr + 1] = (stub_addr & 0xFF) as u8;
        rom[vec_addr + 2] = (stub_addr >> 8) as u8;

        let s_off = usize::from(stub_addr);
        rom[s_off] = 0xC9; // RET (clean disassembly when inspected)
        rom[s_off + 1] = 0x00;
        rom[s_off + 2] = 0x00;
        rom[s_off + 3] = 0x00;
    }

    rom
}

/// Decodes a ColecoVision hardware keypad 4-bit diode nibble (`0x00..=0x0F`) into OS7 key code:
/// `0..=9` for digits, `10` for `*`, `11` for `#`, `12` for Super Action Purple,
/// `13` for Super Action Blue, and `0x0F` for no key pressed.
#[inline]
pub const fn decode_keypad_nibble(nibble: u8) -> u8 {
    match nibble & 0x0F {
        0x0A => 0,
        0x0D => 1,
        0x07 => 2,
        0x0C => 3,
        0x02 => 4,
        0x03 => 5,
        0x0E => 6,
        0x05 => 7,
        0x01 => 8,
        0x0B => 9,
        0x09 => 10, // '*'
        0x06 => 11, // '#'
        0x04 => 12, // Super Action Purple
        0x08 => 13, // Super Action Blue
        _ => 0x0F,
    }
}

/// Pop a 16-bit return address from the Z80 stack into `cpu.pc`.
#[inline]
fn pop_ret<B: BusZ80>(cpu: &mut CpuZ80, bus: &mut B) {
    let lo = bus.read_mem(cpu.sp);
    cpu.sp = cpu.sp.wrapping_add(1);
    let hi = bus.read_mem(cpu.sp);
    cpu.sp = cpu.sp.wrapping_add(1);
    cpu.pc = u16::from_le_bytes([lo, hi]);
}

/// Reads a 16-bit LE word from Z80 memory space.
#[inline]
fn read_u16<B: BusZ80>(bus: &mut B, addr: u16) -> u16 {
    let lo = bus.read_mem(addr);
    let hi = bus.read_mem(addr.wrapping_add(1));
    u16::from_le_bytes([lo, hi])
}

/// Writes a 16-bit LE word into Z80 memory space.
#[inline]
fn write_u16<B: BusZ80>(bus: &mut B, addr: u16, val: u16) {
    let [lo, hi] = val.to_le_bytes();
    bus.write_mem(addr, lo);
    bus.write_mem(addr.wrapping_add(1), hi);
}

/// Trait providing HLE OS7 routines direct zero-overhead access to ColecoVision peripherals.
pub trait HleOs7Host: BusZ80 {
    fn hle_state_mut(&mut self) -> &mut HleOs7State;
    fn vdp_write_reg(&mut self, reg: u8, val: u8);
    fn vdp_read_status(&mut self) -> u8;
    fn vdp_write_vram(&mut self, addr: u16, val: u8);
    fn vdp_read_vram(&self, addr: u16) -> u8;
    fn audio_write_sn76489(&mut self, val: u8);
    fn audio_silence_sn76489(&mut self);
    fn take_spinner_deltas(&mut self) -> (i8, i8);
    fn region(&self) -> ColecoRegion;
}

/// Executes a clean-room HLE OS7 BIOS trap if `cpu.pc` is within `HLE_TRAP_BASE..HLE_TRAP_END`.
/// Returns `Some(cycles)` when trapped and handled, or `None` for normal Z80 execution.
pub fn maybe_execute_hle_trap<H: HleOs7Host>(cpu: &mut CpuZ80, host: &mut H) -> Option<u8> {
    let pc = cpu.pc;
    if !(HLE_TRAP_BASE..HLE_TRAP_END).contains(&pc) {
        return None;
    }

    if pc == HLE_TRAP_BOOT {
        execute_boot_init(cpu, host);
        return Some(24);
    }

    let offset = pc - HLE_TRAP_VEC_BASE;
    if (offset & 3) != 0 {
        return None;
    }
    let idx = (offset >> 2) as usize;
    if idx >= OS7_VECTOR_COUNT {
        return None;
    }
    let vec_addr = os7_vec::PLAY_SONGS + (idx as u16) * 3;
    execute_os7_vector(vec_addr, cpu, host);
    pop_ret(cpu, host);
    Some(24)
}

fn execute_boot_init<H: HleOs7Host>(cpu: &mut CpuZ80, host: &mut H) {
    // 1. Clear Base 1 KiB Work RAM (`$7000..=$73FF`) and reset HLE OS7 state.
    for a in 0x7000u16..=0x73FF {
        host.write_mem(a, 0);
    }
    host.hle_state_mut().reset();
    host.audio_silence_sn76489();

    // 2. Seed RNG deterministically in OS7 RAM `$73C8..$73C9`.
    write_u16(host, os7_ram::RAND_SEED, 0xACE1);

    // 3. Configure initial VDP Graphics I defaults (screen initially blanked until game enables).
    init_mode_1(host, false);

    // 4. Inspect cartridge header at `$8000..$8001`.
    let sig0 = host.read_mem(0x8000);
    let sig1 = host.read_mem(0x8001);
    let start_pc = read_u16(host, 0x800A);

    cpu.sp = os7_ram::INITIAL_SP;
    cpu.im = InterruptMode::Mode1;
    cpu.iff1 = false;
    cpu.iff2 = false;

    match (sig0, sig1) {
        (0xAA, 0x55) => {
            // Standard ColecoVision cartridge: upload clean-room font into VRAM `$0100..$03FF`
            // just like OS7's title screen does, then hand off cleanly to `START_GAME`.
            upload_clean_room_font(host);
            cpu.pc = start_pc;
        }
        (0x55, 0xAA) => {
            // Fast / skip-title cartridge: immediate handoff to `START_GAME`.
            cpu.pc = start_pc;
        }
        _ => {
            // No valid cartridge mounted: display a neutral clean-room ready screen in Graphics I.
            init_mode_1(host, true);
            upload_clean_room_font(host);
            // White foreground on dark blue backdrop.
            for g in 0..32u16 {
                host.vdp_write_vram(0x2000 + g, 0xF4);
            }
            host.vdp_write_reg(7, 0x04);
            write_vram_banner(host, 0x1800, 9, 6, b"COLECOVISION HLE OS7");
            write_vram_banner(host, 0x1800, 11, 7, b"INSERT .COL CARTRIDGE");
            let tag: &[u8] = if host.region().is_pal() {
                b"PAL 50HZ READY"
            } else {
                b"NTSC 60HZ READY"
            };
            write_vram_banner(host, 0x1800, 14, 9, tag);
            cpu.pc = HLE_NO_CART_IDLE_PC;
        }
    }
}

fn init_mode_1<H: HleOs7Host>(host: &mut H, enable_display: bool) {
    // Clear all 16 KiB VRAM.
    for addr in 0..0x4000u16 {
        host.vdp_write_vram(addr, 0);
    }
    let r1 = if enable_display { 0xC0 } else { 0x80 };
    let regs: [u8; 8] = [
        0x00, // R0: Graphics I
        r1,   // R1: 16K VRAM, display on/off, NMI off initially
        0x06, // R2: Name table @ $1800
        0x80, // R3: Color table @ $2000
        0x00, // R4: Pattern table @ $0000
        0x36, // R5: Sprite attr table @ $1B00
        0x07, // R6: Sprite pattern table @ $3800
        0x00, // R7: Backdrop black
    ];
    for (r, &v) in regs.iter().enumerate() {
        host.vdp_write_reg(r as u8, v);
    }
    host.write_mem(os7_ram::VDP_MODE_0, regs[0]);
    host.write_mem(os7_ram::VDP_MODE_1, regs[1]);
    // Terminate SAT with 0xD0 so zero stray sprites appear.
    host.vdp_write_vram(0x1B00, 0xD0);

    let tables = [0x3800u16, 0x1B00, 0x0000, 0x1800, 0x2000];
    host.hle_state_mut().vram_tables = tables;
    for (i, &t) in tables.iter().enumerate() {
        write_u16(host, os7_ram::VRAM_TABLES_BASE + (i as u16) * 2, t);
    }
}

fn upload_clean_room_font<H: HleOs7Host>(host: &mut H) {
    let pat_base = host.hle_state_mut().vram_tables[2];
    let start = pat_base.wrapping_add(u16::from(FONT_FIRST_ASCII) * 8);
    for (i, glyph) in CLEAN_ROOM_FONT_8X8.iter().enumerate() {
        let base = start.wrapping_add((i as u16) * 8);
        for (row, &byte) in glyph.iter().enumerate() {
            host.vdp_write_vram(base.wrapping_add(row as u16), byte);
        }
    }
}

fn write_vram_banner<H: HleOs7Host>(host: &mut H, name_base: u16, row: u16, col: u16, text: &[u8]) {
    let start = name_base.wrapping_add(row * 32 + col);
    for (i, &ch) in text.iter().enumerate() {
        host.vdp_write_vram(start.wrapping_add(i as u16), ch);
    }
}

fn execute_os7_vector<H: HleOs7Host>(vec_addr: u16, cpu: &mut CpuZ80, host: &mut H) {
    match vec_addr {
        os7_vec::TURN_OFF_SOUND => {
            host.audio_silence_sn76489();
            for ch in &mut host.hle_state_mut().sound_channels {
                ch.active = false;
                ch.pending_write = false;
                ch.atten = 0x0F;
            }
        }
        os7_vec::WRITE_REGISTER | os7_vec::WRITE_REGISTERP => {
            let reg = cpu.b & 0x07;
            let val = cpu.c;
            host.vdp_write_reg(reg, val);
            if reg == 0 {
                host.write_mem(os7_ram::VDP_MODE_0, val);
            } else if reg == 1 {
                host.write_mem(os7_ram::VDP_MODE_1, val);
            }
        }
        os7_vec::READ_REGISTER => {
            let status = host.vdp_read_status();
            host.write_mem(os7_ram::VDP_STATUS, status);
            cpu.a = status;
        }
        os7_vec::FILL_VRAM => {
            // ColecoVision OS7 calling convention: A = fill byte, HL = VRAM start, DE = count.
            let fill = cpu.a;
            let mut addr = cpu.hl();
            let count = cpu.de();
            for _ in 0..count {
                host.vdp_write_vram(addr, fill);
                addr = (addr.wrapping_add(1)) & 0x3FFF;
            }
        }
        os7_vec::WRITE_VRAM | os7_vec::WRITE_VRAMP => {
            // HL = RAM src, DE = VRAM dst, BC = byte count.
            let mut src = cpu.hl();
            let mut dst = cpu.de();
            let count = cpu.bc();
            for _ in 0..count {
                let b = host.read_mem(src);
                host.vdp_write_vram(dst, b);
                src = src.wrapping_add(1);
                dst = (dst.wrapping_add(1)) & 0x3FFF;
            }
        }
        os7_vec::READ_VRAM | os7_vec::READ_VRAMP => {
            // HL = VRAM src, DE = RAM dst, BC = byte count.
            let mut src = cpu.hl();
            let mut dst = cpu.de();
            let count = cpu.bc();
            for _ in 0..count {
                let b = host.vdp_read_vram(src);
                host.write_mem(dst, b);
                src = (src.wrapping_add(1)) & 0x3FFF;
                dst = dst.wrapping_add(1);
            }
        }
        os7_vec::MODE_1 => {
            init_mode_1(host, false);
        }
        os7_vec::LOAD_ASCII => {
            upload_clean_room_font(host);
        }
        os7_vec::INIT_TABLE | os7_vec::INIT_TABLEP => {
            let tid = usize::from(cpu.a);
            let base = cpu.hl();
            if tid < 5 {
                host.hle_state_mut().vram_tables[tid] = base;
                write_u16(host, os7_ram::VRAM_TABLES_BASE + (tid as u16) * 2, base);
            }
        }
        os7_vec::PUT_VRAM | os7_vec::PUT_VRAMP => {
            // A = table_id (0..=4), DE = first item index, HL = RAM src, IY = item count.
            let tid = usize::from(cpu.a).min(4);
            let stride: u16 = match tid {
                0 | 2 => 8, // Sprite pattern / BG pattern (8 bytes/item)
                1 => 4,     // Sprite attr (4 bytes/item)
                _ => 1,     // Name table / Color table (1 byte/item)
            };
            let base = host.hle_state_mut().vram_tables[tid];
            let mut dst = base.wrapping_add(cpu.de().wrapping_mul(stride));
            let mut src = cpu.hl();
            let bytes = cpu.iy.wrapping_mul(stride);
            for _ in 0..bytes {
                let b = host.read_mem(src);
                host.vdp_write_vram(dst, b);
                src = src.wrapping_add(1);
                dst = (dst.wrapping_add(1)) & 0x3FFF;
            }
        }
        os7_vec::GET_VRAM | os7_vec::GET_VRAMP => {
            let tid = usize::from(cpu.a).min(4);
            let stride: u16 = match tid {
                0 | 2 => 8,
                1 => 4,
                _ => 1,
            };
            let base = host.hle_state_mut().vram_tables[tid];
            let mut src = base.wrapping_add(cpu.de().wrapping_mul(stride));
            let mut dst = cpu.hl();
            let bytes = cpu.iy.wrapping_mul(stride);
            for _ in 0..bytes {
                let b = host.vdp_read_vram(src);
                host.write_mem(dst, b);
                src = (src.wrapping_add(1)) & 0x3FFF;
                dst = dst.wrapping_add(1);
            }
        }
        os7_vec::REFLECT_VERTICAL => {
            // Reverse 8-byte pattern rows in VRAM from HL to DE for BC patterns.
            let count = cpu.bc().max(1);
            let mut src = cpu.hl();
            let mut dst = cpu.de();
            for _ in 0..count {
                let mut tmp = [0u8; 8];
                for (i, slot) in tmp.iter_mut().enumerate() {
                    *slot = host.vdp_read_vram(src.wrapping_add(i as u16));
                }
                for (i, &b) in tmp.iter().rev().enumerate() {
                    host.vdp_write_vram(dst.wrapping_add(i as u16), b);
                }
                src = src.wrapping_add(8);
                dst = dst.wrapping_add(8);
            }
        }
        os7_vec::REFLECT_HORIZONTAL => {
            // Bit-reverse each byte in 8-byte pattern(s) from HL to DE for BC patterns.
            let count = cpu.bc().max(1);
            let mut src = cpu.hl();
            let mut dst = cpu.de();
            for _ in 0..(count.saturating_mul(8)) {
                let b = host.vdp_read_vram(src).reverse_bits();
                host.vdp_write_vram(dst, b);
                src = src.wrapping_add(1);
                dst = dst.wrapping_add(1);
            }
        }
        os7_vec::ROTATE_90 => {
            // Rotate 8×8 monochrome pattern 90° clockwise from VRAM HL to VRAM DE.
            let count = cpu.bc().max(1);
            let mut src = cpu.hl();
            let mut dst = cpu.de();
            for _ in 0..count {
                let mut in_rows = [0u8; 8];
                for (r, slot) in in_rows.iter_mut().enumerate() {
                    *slot = host.vdp_read_vram(src.wrapping_add(r as u16));
                }
                let mut out_rows = [0u8; 8];
                for (r, &row_bits) in in_rows.iter().enumerate() {
                    for (c, out_slot) in out_rows.iter_mut().enumerate() {
                        if ((row_bits >> (7 - c)) & 1) != 0 {
                            *out_slot |= 1u8 << r;
                        }
                    }
                }
                for (r, &b) in out_rows.iter().enumerate() {
                    host.vdp_write_vram(dst.wrapping_add(r as u16), b);
                }
                src = src.wrapping_add(8);
                dst = dst.wrapping_add(8);
            }
        }
        os7_vec::ENLARGE => {
            // Enlarge 8×8 pattern at VRAM HL into 4×8=32 bytes (16×16) at VRAM DE.
            let src = cpu.hl();
            let dst = cpu.de();
            for r in 0..8u16 {
                let b = host.vdp_read_vram(src.wrapping_add(r));
                let mut hi = 0u8;
                let mut lo = 0u8;
                for bit in 0..4u8 {
                    if ((b >> (7 - bit)) & 1) != 0 {
                        hi |= 0xC0 >> (bit * 2);
                    }
                    if ((b >> (3 - bit)) & 1) != 0 {
                        lo |= 0xC0 >> (bit * 2);
                    }
                }
                let q_off = if r < 4 { r * 2 } else { (r - 4) * 2 };
                let base_left = if r < 4 { dst } else { dst.wrapping_add(8) };
                let base_right = if r < 4 {
                    dst.wrapping_add(16)
                } else {
                    dst.wrapping_add(24)
                };
                host.vdp_write_vram(base_left.wrapping_add(q_off), hi);
                host.vdp_write_vram(base_left.wrapping_add(q_off + 1), hi);
                host.vdp_write_vram(base_right.wrapping_add(q_off), lo);
                host.vdp_write_vram(base_right.wrapping_add(q_off + 1), lo);
            }
        }
        os7_vec::CONTROLLER_SCAN | os7_vec::POLLER => {
            // Switch to joystick mode ($C0), read P1 ($FC) & P2 ($FF), then keypad mode ($80).
            host.write_io(0xC0, 0x00);
            let j1_raw = host.read_io(0xFC);
            let j2_raw = host.read_io(0xFF);
            host.write_io(0x80, 0x00);
            let k1_raw = host.read_io(0xFC);
            let k2_raw = host.read_io(0xFF);
            host.write_io(0xC0, 0x00);

            // Convert to active-high OS7 RAM format (`JOY_1`, `JOY_2`, `KEY_1`, `KEY_2`).
            let joy1 = (!j1_raw) & 0x4F;
            let joy2 = (!j2_raw) & 0x4F;
            let key1 = (decode_keypad_nibble(k1_raw) & 0x0F) | ((!k1_raw) & 0x40);
            let key2 = (decode_keypad_nibble(k2_raw) & 0x0F) | ((!k2_raw) & 0x40);

            host.write_mem(os7_ram::JOY_1, joy1);
            host.write_mem(os7_ram::JOY_2, joy2);
            host.write_mem(os7_ram::KEY_1, key1);
            host.write_mem(os7_ram::KEY_2, key2);
            cpu.d = joy1;
            cpu.e = key1;
            cpu.h = joy2;
            cpu.l = key2;
        }
        os7_vec::DECODER => {
            // Decode raw keypad port byte in A -> decoded key index in A (`0..=13` or `0x0F`).
            cpu.a = decode_keypad_nibble(cpu.a);
        }
        os7_vec::UPDATE_SPINNER => {
            let (dx, dy) = host.take_spinner_deltas();
            let p1 = host.read_mem(os7_ram::PULSE_CNT_1).wrapping_add(dx as u8);
            let p2 = host.read_mem(os7_ram::PULSE_CNT_2).wrapping_add(dy as u8);
            host.write_mem(os7_ram::PULSE_CNT_1, p1);
            host.write_mem(os7_ram::PULSE_CNT_2, p2);
            cpu.h = p1;
            cpu.l = p2;
        }
        os7_vec::GAME_OPT => {
            // Return default option 1 in A (`1..=8` based on keypad if pressed).
            host.write_io(0x80, 0x00);
            let k1 = decode_keypad_nibble(host.read_io(0xFC));
            host.write_io(0xC0, 0x00);
            cpu.a = if (1..=8).contains(&k1) { k1 } else { 1 };
        }
        os7_vec::INIT_SPR_ORDER | os7_vec::INIT_SPR_ORDERP => {
            let count = cpu.a.min(32);
            let base = cpu.hl();
            for i in 0..count {
                host.write_mem(base.wrapping_add(u16::from(i)), i);
            }
        }
        os7_vec::WR_SPR_NM_TBL | os7_vec::WR_SPR_NM_TBLP => {
            let count = cpu.a.min(32);
            let sat_base = host.hle_state_mut().vram_tables[1];
            let local_sat = read_u16(host, 0x8002);
            let order_tbl = read_u16(host, 0x8004);
            if local_sat >= 0x2000 && order_tbl >= 0x2000 {
                for i in 0..u16::from(count) {
                    let idx = u16::from(host.read_mem(order_tbl.wrapping_add(i)) & 0x1F);
                    for j in 0..4u16 {
                        let b = host.read_mem(local_sat.wrapping_add(idx * 4 + j));
                        host.vdp_write_vram(sat_base.wrapping_add(i * 4 + j), b);
                    }
                }
            }
        }
        os7_vec::INIT_TIMER | os7_vec::INIT_TIMERP => {
            for slot in &mut host.hle_state_mut().timers {
                *slot = Os7TimerSlot::default();
            }
        }
        os7_vec::REQUEST_SIGNAL | os7_vec::REQUEST_SIGNALP => {
            let repeating = cpu.a != 0;
            let period = cpu.hl().max(1);
            let mut allocated = 0xFFu8;
            for (idx, slot) in host.hle_state_mut().timers.iter_mut().enumerate() {
                if !slot.active {
                    *slot = Os7TimerSlot {
                        active: true,
                        repeating,
                        expired: false,
                        period,
                        remaining: period,
                    };
                    allocated = idx as u8;
                    break;
                }
            }
            cpu.a = allocated;
        }
        os7_vec::FREE_SIGNAL | os7_vec::FREE_SIGNALP => {
            let idx = usize::from(cpu.a);
            if idx < 16 {
                host.hle_state_mut().timers[idx] = Os7TimerSlot::default();
            }
        }
        os7_vec::TEST_SIGNAL | os7_vec::TEST_SIGNALP => {
            let idx = usize::from(cpu.a);
            let expired = if idx < 16 {
                let slot = &mut host.hle_state_mut().timers[idx];
                let e = slot.expired;
                if e {
                    slot.expired = false;
                    if !slot.repeating {
                        slot.active = false;
                    }
                }
                e
            } else {
                false
            };
            cpu.a = u8::from(expired);
            cpu.set_flag(wasmulator_cpu_z80::flags::Z, !expired);
        }
        os7_vec::TIME_MGR => {
            for slot in &mut host.hle_state_mut().timers {
                if !slot.active {
                    continue;
                }
                if slot.remaining > 1 {
                    slot.remaining -= 1;
                } else {
                    slot.expired = true;
                    if slot.repeating {
                        slot.remaining = slot.period.max(1);
                    } else {
                        slot.remaining = 0;
                    }
                }
            }
        }
        os7_vec::INIT_WRITER | os7_vec::INIT_WRITERP => {
            let st = host.hle_state_mut();
            st.writer_vram_base = cpu.hl();
            st.writer_cursor = cpu.de();
        }
        os7_vec::WRITER => {
            // Write byte A at current writer cursor in VRAM and advance cursor.
            let (base, cur) = {
                let st = host.hle_state_mut();
                let prev = (st.writer_vram_base, st.writer_cursor);
                st.writer_cursor = st.writer_cursor.wrapping_add(1);
                prev
            };
            host.vdp_write_vram(base.wrapping_add(cur), cpu.a);
        }
        os7_vec::SOUND_INIT | os7_vec::SOUND_INITP => {
            let max_ch = cpu.b.clamp(1, 4);
            let tbl = cpu.hl();
            let st = host.hle_state_mut();
            st.sound_max_channels = max_ch;
            st.sound_table_addr = tbl;
            for ch in &mut st.sound_channels {
                *ch = Os7SoundChannel::default();
            }
            host.audio_silence_sn76489();
        }
        os7_vec::PLAY_IT | os7_vec::PLAY_ITP => {
            // B = 1-based song index in sound table (`sound_table_addr`), each entry is 4 bytes:
            // `[ptr_lo, ptr_hi, ram_lo, ram_hi]`.
            let song_num = cpu.b;
            let tbl = host.hle_state_mut().sound_table_addr;
            if song_num > 0 && tbl >= 0x2000 {
                let entry_addr = tbl.wrapping_add(u16::from(song_num - 1) * 4);
                let data_ptr = read_u16(host, entry_addr);
                if data_ptr != 0 {
                    let hdr = host.read_mem(data_ptr);
                    let ch_idx = usize::from((hdr >> 6) & 0x03);
                    let st = host.hle_state_mut();
                    st.sound_channels[ch_idx] = Os7SoundChannel {
                        active: true,
                        data_ptr,
                        duration: 0,
                        freq: 0,
                        atten: 0x0F,
                        pending_write: false,
                    };
                }
            }
        }
        os7_vec::SOUND_MAN => {
            step_os7_sound_manager(host);
        }
        os7_vec::PLAY_SONGS => {
            flush_os7_sound_channels(host);
        }
        os7_vec::RAND_GEN => {
            // Deterministic 16-bit maximal-length Galois LFSR (polynomial 0xB400).
            let mut s = read_u16(host, os7_ram::RAND_SEED);
            if s == 0 {
                s = host.hle_state_mut().rng_state;
                if s == 0 {
                    s = 0xACE1;
                }
            }
            let lsb = s & 1;
            s >>= 1;
            if lsb != 0 {
                s ^= 0xB400;
            }
            host.hle_state_mut().rng_state = s;
            write_u16(host, os7_ram::RAND_SEED, s);
            cpu.set_hl(s);
            cpu.a = (s & 0xFF) as u8;
        }
        os7_vec::ACTIVATE | os7_vec::ACTIVATEP | os7_vec::PUTOBJ | os7_vec::PUTOBJP => {
            // Lightweight no-op/preserved registers for Pascal object manager compatibility.
        }
        _ => {}
    }
}

/// Steps all active OS7 sound channels by one VBlank frame (parsing compact OS7 sound records).
fn step_os7_sound_manager<H: HleOs7Host>(host: &mut H) {
    for ch_idx in 0..4usize {
        let (active, mut ptr, dur) = {
            let ch = host.hle_state_mut().sound_channels[ch_idx];
            (ch.active, ch.data_ptr, ch.duration)
        };
        if !active {
            continue;
        }
        if dur > 1 {
            host.hle_state_mut().sound_channels[ch_idx].duration = dur - 1;
            continue;
        }

        // Parse next record at `ptr`:
        // Standard OS7 sound note record:
        // - `ctrl = 0x00` or `(ctrl & 0x3F) == 0x10`: end of stream (mute channel)
        // - Tone channels (`ch 1..=3` -> SN76489 ch `0..=2`): `[ctrl, freq_lo, (atten<<4)|freq_hi, dur]`
        // - Noise channel (`ch 0` -> SN76489 ch `3`): `[ctrl, noise_data_atten, dur]`
        let ctrl = host.read_mem(ptr);
        let cmd = ctrl & 0x3F;
        if ctrl == 0 || cmd == 0x10 {
            let ch = &mut host.hle_state_mut().sound_channels[ch_idx];
            ch.active = false;
            ch.atten = 0x0F;
            ch.pending_write = true;
            continue;
        }
        if cmd == 0x18 {
            // Repeat / jump to 16-bit target address.
            ptr = read_u16(host, ptr.wrapping_add(1));
            host.hle_state_mut().sound_channels[ch_idx].data_ptr = ptr;
            host.hle_state_mut().sound_channels[ch_idx].duration = 1;
            continue;
        }

        if ch_idx == 0 {
            // Noise channel
            let b1 = host.read_mem(ptr.wrapping_add(1));
            let b2 = host.read_mem(ptr.wrapping_add(2)).max(1);
            let ch = &mut host.hle_state_mut().sound_channels[ch_idx];
            ch.freq = u16::from(b1 & 0x07);
            ch.atten = (b1 >> 4) & 0x0F;
            ch.duration = u16::from(b2);
            ch.data_ptr = ptr.wrapping_add(3);
            ch.pending_write = true;
        } else {
            // Tone channel
            let b1 = host.read_mem(ptr.wrapping_add(1));
            let b2 = host.read_mem(ptr.wrapping_add(2));
            let b3 = host.read_mem(ptr.wrapping_add(3)).max(1);
            let freq = u16::from(b1) | (u16::from(b2 & 0x03) << 8);
            let atten = (b2 >> 4) & 0x0F;
            let ch = &mut host.hle_state_mut().sound_channels[ch_idx];
            ch.freq = freq;
            ch.atten = atten;
            ch.duration = u16::from(b3);
            ch.data_ptr = ptr.wrapping_add(4);
            ch.pending_write = true;
        }
    }
}

/// Flushes pending OS7 sound channel register updates directly to the TI SN76489AN chip.
fn flush_os7_sound_channels<H: HleOs7Host>(host: &mut H) {
    for ch_idx in 0..4usize {
        let ch = {
            let slot = &mut host.hle_state_mut().sound_channels[ch_idx];
            if !slot.pending_write {
                continue;
            }
            slot.pending_write = false;
            *slot
        };
        if ch_idx == 0 {
            // Noise channel = SN76489 channel 3
            host.audio_write_sn76489(0xE0 | ((ch.freq as u8) & 0x07));
            host.audio_write_sn76489(0xF0 | (ch.atten & 0x0F));
        } else {
            // Tone channels 1,2,3 -> SN76489 channels 0,1,2
            let sn_ch = (ch_idx - 1) as u8;
            let latch = 0x80 | (sn_ch << 5);
            host.audio_write_sn76489(latch | ((ch.freq as u8) & 0x0F));
            host.audio_write_sn76489(((ch.freq >> 4) as u8) & 0x3F);
            host.audio_write_sn76489(latch | 0x10 | (ch.atten & 0x0F));
        }
    }
}
