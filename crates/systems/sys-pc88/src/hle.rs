// SPDX-License-Identifier: MIT
//! Clean-room NEC PC-8801 HLE N88-BASIC / Disk IPL ROM, BIOS call traps, and built-in
//! synthetic smoke `.d88` IPL disk generator (ZERO proprietary NEC ROM bytes).

use wasmulator_cpu_z80::flags;
use wasmulator_fdc_disk::{D88Image, D88MediaType};
use wasmulator_jis_font::pc88_jis_to_rom_addr;

use crate::bus::Pc88Bus;
use crate::profile::Pc88Profile;
use crate::sub_cpu::{ppi_bits, HleSubDiskBios};

/// Size of the clean-room HLE N88-BASIC Main ROM (`32 KiB`).
pub const HLE_MAIN_ROM_SIZE: usize = 32_768;

/// Clean-room HLE Main ROM trap addresses (active ONLY when no BYO `pc88-n88` ROM is mounted).
pub mod hle_traps {
    /// Boot entry trap invoked by HLE reset stub `$0000` (`CALL $0120`).
    pub const BOOT_IPL: u16 = 0x0120;
    /// Per-frame HLE N88-BASIC interactive tick trap (`CALL $0130`).
    pub const BASIC_TICK: u16 = 0x0130;
    /// Console putchar trap (`A` = ASCII char).
    pub const CON_PUTC: u16 = 0x0018;
    /// Standard N88-BASIC Console putchar entry point (`A` = ASCII char).
    pub const N88_PUTC: u16 = 0x3E0D;
    /// Keyboard poll trap (returns ASCII char in `A`, or `0` if none).
    pub const KEY_POLL: u16 = 0x0020;
    /// Disk Read Sector BIOS trap (`B`=sectors, `C`=drive, `D`=track, `E`=sector, `HL`=dst).
    pub const DISK_READ: u16 = 0x0200;
    /// Disk Write Sector BIOS trap (`B`=sectors, `C`=drive, `D`=track, `E`=sector, `HL`=src).
    pub const DISK_WRITE: u16 = 0x0210;
    /// Kanji Glyph Fetch BIOS trap (`DE`=JIS code, `HL`=32-byte dst).
    pub const KANJI_FETCH: u16 = 0x0220;
    /// Cassette USART Read Byte BIOS trap (returns byte in `A`, `CF=1` on EOF).
    pub const TAPE_READ: u16 = 0x0230;
}

/// Main RAM addresses populated by [`build_synthetic_smoke_d88()`] for deterministic verification.
pub mod smoke_addrs {
    /// Hardware ALU color-compare verification result (expected `0xFF`).
    pub const ALU_COMPARE_OK: u16 = 0xB000;
    /// Non-zero Level 1 JIS Kanji glyph checksum fetched via ports `$E8..=$EB`.
    pub const KANJI_L1_CHECKSUM: u16 = 0xB001;
    /// Non-zero Level 2 JIS Kanji glyph checksum fetched via ports `$EC..=$EF`.
    pub const KANJI_L2_CHECKSUM: u16 = 0xB002;
    /// Boot signature written after Stage 2 completes (`0x88`).
    pub const STAGE2_MAGIC: u16 = 0xB003;
    /// Live active-low Keyboard Row 2 (`$02`: `@, A..G`).
    pub const KEY_ROW2: u16 = 0xB004;
    /// Live active-low Keyboard Row 9 (`$09`: `STOP, F1..F5, SPACE, ESC`).
    pub const KEY_ROW9: u16 = 0xB005;
    /// Live OPN SSG Port A (`$0E`, active-low Joypad directions / Bus Mouse nibble).
    pub const JOY_PORT_A: u16 = 0xB006;
    /// Live OPN SSG Port B (`$0F`, active-low Joypad Trigger A/B / Mouse buttons).
    pub const JOY_PORT_B: u16 = 0xB007;
    /// VRTC IM 2 ISR hit counter (vector `0x02`).
    pub const IRQ_VRTC_COUNT: u16 = 0xB010;
    /// 600 Hz Timer IM 2 ISR hit counter (vector `0x04`).
    pub const IRQ_TIMER_COUNT: u16 = 0xB011;
    /// OPN/OPNA FM Timer IM 2 ISR hit counter (vector `0x08`).
    pub const IRQ_OPN_COUNT: u16 = 0xB012;
    /// Main loop iteration counter.
    pub const LOOP_COUNT: u16 = 0xB013;
}

/// Returns the authentic N88-BASIC Main ROM version byte at `$79D7` (`'4'` for mkII SR, `'8'` for MA).
#[inline]
pub const fn hle_rom_version_byte(profile: Pc88Profile) -> u8 {
    match profile {
        Pc88Profile::Mk2Sr => b'4',
        Pc88Profile::Ma => b'8',
    }
}

/// Builds the 32 KiB clean-room HLE Main N88-BASIC / Disk IPL ROM image (100% original Z80 code)
/// including standard documented N88-BASIC Disk & PPI IPC entry points (`$369A`, `$373A`,
/// `$37C9`, `$37CC`, `$37D2`, `$3847`, `$3E0D`, `$79D7`).
pub fn build_hle_main_rom(profile: Pc88Profile) -> Vec<u8> {
    let mut rom = vec![0xC9u8; HLE_MAIN_ROM_SIZE]; // Safe RET fill

    // $0000: Reset vector -> DI; JP $00A0 (places $A0 at $0002 matching N88-BASIC mode checks)
    rom[0x0000..0x0004].copy_from_slice(&[0xF3, 0xC3, 0xA0, 0x00]);

    // $00A0: Reset init -> LD SP, $EFF0; IM 2; LD A, $EF; LD I, A; JP $0100
    let reset_init: [u8; 12] = [
        0x31, 0xF0, 0xEF, // LD SP, $EFF0
        0xED, 0x5E, // IM 2
        0x3E, 0xEF, // LD A, $EF (IM2 table at $EF00)
        0xED, 0x47, // LD I, A
        0xC3, 0x00, 0x01, // JP $0100
    ];
    rom[0x00A0..0x00A0 + reset_init.len()].copy_from_slice(&reset_init);

    // $0038: Safe IM 1 fallback -> EI; RETI
    rom[0x0038..0x003B].copy_from_slice(&[0xFB, 0xED, 0x4D]);
    // $0066: Safe NMI -> RETN
    rom[0x0066..0x0068].copy_from_slice(&[0xED, 0x45]);

    // $0100: Main HLE Boot & Interactive BASIC Loop
    //   CALL $0120 (hle_traps::BOOT_IPL — may jump directly to $C000 if bootable disk mounted)
    // loop ($0103):
    //   EI
    //   HALT
    //   CALL $0130 (hle_traps::BASIC_TICK)
    //   JR $0103 (-7 = 0xF9)
    let main_loop: [u8; 10] = [
        0xCD, 0x20, 0x01, // CALL $0120
        0xFB, // EI
        0x76, // HALT
        0xCD, 0x30, 0x01, // CALL $0130
        0x18, 0xF9, // JR -7 -> $0103
    ];
    rom[0x0100..0x0100 + main_loop.len()].copy_from_slice(&main_loop);

    // $0120..$0130..$0200..$0230..$3E0D: RET stubs intercepted by HLE traps in Pc88Machine
    rom[usize::from(hle_traps::BOOT_IPL)] = 0xC9;
    rom[usize::from(hle_traps::BASIC_TICK)] = 0xC9;
    rom[usize::from(hle_traps::CON_PUTC)] = 0xC9;
    rom[usize::from(hle_traps::N88_PUTC)] = 0xC9;
    rom[usize::from(hle_traps::KEY_POLL)] = 0xC9;
    rom[usize::from(hle_traps::DISK_READ)] = 0xC9;
    rom[usize::from(hle_traps::DISK_WRITE)] = 0xC9;
    rom[usize::from(hle_traps::KANJI_FETCH)] = 0xC9;
    rom[usize::from(hle_traps::TAPE_READ)] = 0xC9;

    // $0150: Default HLE IM 2 ISR -> PUSH AF; LD HL, $EF20; INC (HL); POP AF; EI; RETI
    let isr_vrtc: [u8; 9] = [
        0xF5, // PUSH AF
        0x21, 0x20, 0xEF, // LD HL, $EF20
        0x34, // INC (HL)
        0xF1, // POP AF
        0xFB, // EI
        0xED, 0x4D, // RETI
    ];
    rom[0x0150..0x0150 + isr_vrtc.len()].copy_from_slice(&isr_vrtc);

    // Clean-room Z80 implementations of standard N88-BASIC Disk/PPI ROM routines placed at $0300..
    // with 3-byte JP trampolines at documented entry points ($369A, $373A, $37C9, $37CC, $37D2, $3847).
    let mut ipc = Z80Asm::new(0x0300);

    // PPI Send Command (A = cmd; raises ATN $0F, waits Sub.RFD=1, clears ATN $0E, falls into Send Data)
    let fn_send_cmd = ipc.pc();
    ipc.push_af();
    ipc.out_const(0xFF, 0x0F); // ATN = 1
    let w_cmd_rfd = ipc.pc();
    ipc.in_a_n(0xFE);
    ipc.and_n(ppi_bits::IN_RFD);
    ipc.jp_z(w_cmd_rfd);
    ipc.out_const(0xFF, 0x0E); // ATN = 0
    ipc.pop_af();
    // Fall through directly into fn_send_data!

    // PPI Send Data (A = byte; waits Sub.RFD=1, writes $FD, toggles DAV $09/$08, waits DAC)
    let fn_send_data = ipc.pc();
    ipc.push_af();
    let w_dat_rfd = ipc.pc();
    ipc.in_a_n(0xFE);
    ipc.and_n(ppi_bits::IN_RFD);
    ipc.jp_z(w_dat_rfd);
    ipc.pop_af();
    ipc.out_n_a(0xFD); // Port B = Main -> Sub data
    ipc.push_af();
    ipc.out_const(0xFF, 0x09); // DAV = 1
    let w_dat_dac1 = ipc.pc();
    ipc.in_a_n(0xFE);
    ipc.and_n(ppi_bits::IN_DAC);
    ipc.jp_z(w_dat_dac1);
    ipc.out_const(0xFF, 0x08); // DAV = 0
    let w_dat_dac0 = ipc.pc();
    ipc.in_a_n(0xFE);
    ipc.and_n(ppi_bits::IN_DAC);
    ipc.jp_nz(w_dat_dac0);
    ipc.pop_af();
    ipc.ret();

    // PPI Recv Byte (returns byte in A; raises RFD $0B, waits DAV=1, reads $FC, toggles DAC $0D/$0C)
    let fn_recv_byte = ipc.pc();
    ipc.out_const(0xFF, 0x0B); // RFD = 1
    let w_rcv_dav1 = ipc.pc();
    ipc.in_a_n(0xFE);
    ipc.and_n(ppi_bits::IN_DAV);
    ipc.jp_z(w_rcv_dav1);
    ipc.out_const(0xFF, 0x0A); // RFD = 0
    ipc.in_a_n(0xFC); // Port A = Sub -> Main data
    ipc.push_af();
    ipc.out_const(0xFF, 0x0D); // DAC = 1
    let w_rcv_dav0 = ipc.pc();
    ipc.in_a_n(0xFE);
    ipc.and_n(ppi_bits::IN_DAV);
    ipc.jp_nz(w_rcv_dav0);
    ipc.out_const(0xFF, 0x0C); // DAC = 0
    ipc.pop_af();
    ipc.ret();

    // $373A: Receive B * 256 bytes from Sub-CPU into (DE) (caller already issued 0x03 Send Data)
    let fn_recv_sectors = ipc.pc();
    ipc.emit(0xC5); // PUSH BC
    let rsec_outer = ipc.pc();
    ipc.ld_c(0x00); // 256 bytes per sector
    let rsec_inner = ipc.pc();
    ipc.call(fn_recv_byte);
    ipc.emit(0x12); // LD (DE), A
    ipc.emit(0x13); // INC DE
    ipc.emit(0x0D); // DEC C
    ipc.jp_nz(rsec_inner);
    ipc.djnz_to(rsec_outer);
    ipc.emit(0xC1); // POP BC
    ipc.ret();

    // $369A: Standard N88-BASIC Disk Read:
    //   A = sector count, B = track, C = sector, HL = destination, drive = ($EC85) & 1.
    //   Returns CF = 0 on OK, CF = 1 on error.
    let fn_disk_read = ipc.pc();
    ipc.emit(0xC5); // PUSH BC
    ipc.emit(0xD5); // PUSH DE
    ipc.emit(0xE5); // PUSH HL
    ipc.push_af(); // save A = sector count
    ipc.ld_a(0x02); // Command 0x02 Read Data
    ipc.call(fn_send_cmd);
    ipc.pop_af(); // A = sector count
    ipc.push_af(); // keep sector count on stack for receive loop
    ipc.call(fn_send_data); // param 0: sectors
    ipc.bytes.extend_from_slice(&[0x3A, 0x85, 0xEC]); // LD A, ($EC85) (active drive)
    ipc.and_n(0x01);
    ipc.call(fn_send_data); // param 1: drive
    ipc.emit(0x78); // LD A, B (track)
    ipc.call(fn_send_data); // param 2: track
    ipc.ld_a_c(); // LD A, C (sector)
    ipc.call(fn_send_data); // param 3: sector
    ipc.ld_a(0x06); // Command 0x06 Send Result Status
    ipc.call(fn_send_cmd);
    ipc.call(fn_recv_byte);
    ipc.and_n(0x01);
    let jp_err_pos = ipc.bytes.len();
    ipc.jp_nz(0x0000); // patched below
    ipc.ld_a(0x03); // Command 0x03 Send Data
    ipc.call(fn_send_cmd);
    ipc.pop_af(); // A = sector count
    ipc.emit(0x47); // LD B, A
    ipc.emit(0xEB); // EX DE, HL (DE = destination)
    ipc.call(fn_recv_sectors);
    ipc.emit(0xB7); // OR A (clear CF = OK)
    ipc.emit(0xE1); // POP HL
    ipc.emit(0xD1); // POP DE
    ipc.emit(0xC1); // POP BC
    ipc.ret();
    let dr_err = ipc.pc();
    ipc.bytes[jp_err_pos + 1..jp_err_pos + 3].copy_from_slice(&dr_err.to_le_bytes());
    ipc.pop_af(); // discard saved sector count
    ipc.emit(0x37); // SCF (set CF = error)
    ipc.emit(0xE1); // POP HL
    ipc.emit(0xD1); // POP DE
    ipc.emit(0xC1); // POP BC
    ipc.ret();

    rom[0x0300..0x0300 + ipc.bytes.len()].copy_from_slice(&ipc.bytes);

    // Install JP trampolines at standard documented N88-BASIC Main ROM entry points
    for (entry, target) in [
        (0x369Au16, fn_disk_read),
        (0x373Au16, fn_recv_sectors),
        (0x37C9u16, fn_send_cmd),
        (0x37CCu16, fn_send_cmd),
        (0x37D2u16, fn_send_data),
        (0x3847u16, fn_recv_byte),
    ] {
        let off = usize::from(entry);
        rom[off] = 0xC3;
        rom[off + 1..off + 3].copy_from_slice(&target.to_le_bytes());
    }

    // $79D7: N88-BASIC / SR/MA hardware version byte ('4' on mkII SR, '8' on MA)
    rom[0x79D7] = hle_rom_version_byte(profile);

    rom
}

/// Persistent clean-room HLE N88-BASIC console state (excluded from hardware ports, serialized in SaveState).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HleBasicState {
    pub cursor_col: u8,
    pub cursor_row: u8,
    pub prev_key_matrix: [u8; 12],
    pub booted_from_disk: bool,
    pub basic_screen_ready: bool,
    /// Guards `BOOT_IPL` against runaway re-entry loops if a disk IPL returns/crashes to `$0000`.
    pub boot_ipl_done: bool,
}

impl HleBasicState {
    pub const fn new() -> Self {
        Self {
            cursor_col: 0,
            cursor_row: 0,
            prev_key_matrix: [0; 12],
            booted_from_disk: false,
            basic_screen_ready: false,
            boot_ipl_done: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

/// Performs one full Main -> Sub PPI byte send using the authentic PC-8801 `i8255` protocol
/// (`ctrl=$91`: send via Port B `$FD`, ATN raised via `$0F` -> wait RFD -> cleared `$0E` -> DAV `$09`).
fn hle_ppi_send_byte(bus: &mut Pc88Bus, byte: u8, atn: bool) {
    if atn {
        bus.sub.ppi.main_write(3, 0x0F); // ATN = 1
        bus.sub.service_hle_ppi();
        bus.sub.ppi.main_write(3, 0x0E); // ATN = 0 (latched across ATN=0 -> DAV=1)
        bus.sub.service_hle_ppi();
    } else {
        bus.sub.service_hle_ppi();
    }
    bus.sub.ppi.main_write(1, byte); // Port B ($FD)
    bus.sub.ppi.main_write(3, 0x09); // DAV = 1
    bus.sub.service_hle_ppi();
    bus.sub.ppi.main_write(3, 0x08); // DAV = 0
    bus.sub.service_hle_ppi();
}

/// Performs one full Sub -> Main PPI byte receive using the authentic PC-8801 `i8255` protocol
/// (`ctrl=$91`: receive via Port A `$FC`).
fn hle_ppi_recv_byte(bus: &mut Pc88Bus) -> u8 {
    bus.sub.ppi.main_write(3, 0x0B); // RFD = 1
    bus.sub.service_hle_ppi();
    let b = bus.sub.ppi.main_read(0); // Port A ($FC)
    bus.sub.ppi.main_write(3, 0x0A); // RFD = 0
    bus.sub.ppi.main_write(3, 0x0D); // DAC = 1
    bus.sub.service_hle_ppi();
    bus.sub.ppi.main_write(3, 0x0C); // DAC = 0
    bus.sub.service_hle_ppi();
    b
}

/// Writes an ASCII string directly into PC-8801 TVRAM row `row` (0..25) starting at `col` (0..80).
pub fn hle_write_tvram_text(bus: &mut Pc88Bus, row: usize, col: usize, text: &str, color_grb: u8) {
    if row >= 25 {
        return;
    }
    let row_off = 0x03C8usize + row * 120;
    if row_off + 120 > bus.video.tvram.len() {
        return;
    }
    for (i, ch) in text.bytes().enumerate() {
        let c = col + i;
        if c >= 80 {
            break;
        }
        bus.video.tvram[row_off + c] = ch;
    }
    // Authentic μPD3301 attribute pair: col 0x80 applies color across the entire row (0..80)
    bus.video.tvram[row_off + 80] = 0x80;
    bus.video.tvram[row_off + 81] = ((color_grb & 0x07) << 5) | 0x08;
    bus.mark_tvram_dirty();
}

/// Blits a 16x16 JIS Kanji glyph onto GVRAM at pixel `(x_byte * 8, y200)` by reading
/// directly through the PC-8801 Kanji ROM ports `$E8..=$EF` (honoring BYO `pc88-kanji` override!).
pub fn hle_blit_kanji_to_gvram(
    bus: &mut Pc88Bus,
    jis_code: u16,
    x_byte: usize,
    y200: usize,
    color_grb: u8,
) {
    let Some((level2, base_addr)) = pc88_jis_to_rom_addr(jis_code) else {
        return;
    };
    let (p_lo, p_hi, p_strobe) = if level2 {
        (0xECu8, 0xEDu8, 0xEEu8)
    } else {
        (0xE8u8, 0xE9u8, 0xEAu8)
    };
    let set_b = (color_grb & 0x01) != 0;
    let set_r = (color_grb & 0x02) != 0;
    let set_g = (color_grb & 0x04) != 0;

    for row in 0..16usize {
        let py = y200 + row;
        if py >= 200 || x_byte + 1 >= 80 {
            break;
        }
        let addr = base_addr.wrapping_add(row as u16);
        bus.write_kanji_port(p_lo, (addr & 0xFF) as u8);
        bus.write_kanji_port(p_hi, (addr >> 8) as u8);
        bus.write_kanji_port(p_strobe, 0x00);
        let left = bus.read_kanji_port(p_hi);
        let right = bus.read_kanji_port(p_lo);

        let off = py * 80 + x_byte;
        if set_b {
            bus.video.gvram[off] |= left;
            bus.video.gvram[off + 1] |= right;
        }
        if set_r {
            bus.video.gvram[crate::video::GVRAM_PLANE_SIZE + off] |= left;
            bus.video.gvram[crate::video::GVRAM_PLANE_SIZE + off + 1] |= right;
        }
        if set_g {
            bus.video.gvram[crate::video::GVRAM_PLANE_SIZE * 2 + off] |= left;
            bus.video.gvram[crate::video::GVRAM_PLANE_SIZE * 2 + off + 1] |= right;
        }
    }
    bus.mark_all_gvram_dirty();
}

/// Initializes clean-room HLE N88-BASIC boot: attempts Drive 1 IPL Track 0 Sector 1 boot via
/// Dual-Z80 PPI + `Upd765`, or renders the clean-room HLE N88-BASIC + JIS Kanji status screen.
///
/// Returns `Some(0xC000)` if a bootable `.d88`/`.dsk` IPL sector was loaded and should execute.
pub fn handle_hle_boot(bus: &mut Pc88Bus) -> Option<u16> {
    // Initialize N88-BASIC work area defaults ($EC85 = boot drive 0) and IM 2 vector table at $EF00
    bus.main_ram[0xEC85] = 0x00;
    bus.mark_main_ram_dirty(0xEC85);
    for vec_slot in 0..8usize {
        let addr = 0xEF00 + vec_slot * 2;
        bus.main_ram[addr] = 0x50;
        bus.main_ram[addr + 1] = 0x01;
    }
    bus.mark_main_ram_dirty(0xEF00);

    // Initialize video & interrupt defaults ($32 bit 5 = Analog Palette, bit 7 = Sound IRQ masked)
    bus.video.port_30 = 0x01; // 80-col color text
    bus.video.port_31 = 0x19; // 200-line color graphics ON
    bus.video.port_32 = if bus.config.mode == crate::profile::Pc88BootMode::V2 {
        0xA0 // Analog palette (bit 5) + Sound INT4 masked (bit 7) in V2 mode
    } else {
        0x80 // Digital palette + Sound INT4 masked (bit 7)
    };
    bus.video.analog_palette = (bus.video.port_32 & 0x20) != 0;
    bus.irq.write_sound_mask(bus.video.port_32);
    bus.video.gvram_bank = 3; // Main RAM mapped at $C000..=$FFFF
    bus.video.crtc.display_enabled = true;
    bus.video.dmac.mode = 0x84;
    bus.video.dmac.addr[2] = 0xF3C8;
    bus.irq.write_level(0x00); // All IRQ levels permitted
    bus.irq.write_mask(0x02); // VRTC IRQ enabled
                              // Initialize Main i8255 PPI to authentic PC-8801 Mode 0 ($91)
    bus.sub.ppi.main_write(3, 0x91);

    // Attempt auto-IPL boot from Drive 1 (Track 0, Head 0, Sector 1 -> $C000..=$C0FF)
    if bus.sub.fdc.is_disk_mounted(0) {
        // Use real i8255 PPI handshake when HLE Sub-CPU is active (or direct FDC read fallback
        // if a BYO Sub-CPU ROM was mounted alongside HLE Main ROM).
        let mut ipl_buf = [0u8; 256];
        let loaded_ok = if bus.sub.using_hle_disk_bios() {
            hle_ppi_send_byte(bus, 0x00, true); // Init
            hle_ppi_send_byte(bus, 0x02, true); // Read Data
            hle_ppi_send_byte(bus, 1, false); // 1 sector
            hle_ppi_send_byte(bus, 0, false); // Drive 0
            hle_ppi_send_byte(bus, 0, false); // Track 0
            hle_ppi_send_byte(bus, 1, false); // Sector 1
            hle_ppi_send_byte(bus, 0x06, true); // Send Result Status
            let st = hle_ppi_recv_byte(bus);
            if (st & 0x01) == 0 {
                hle_ppi_send_byte(bus, 0x03, true); // Send Data
                for slot in &mut ipl_buf {
                    *slot = hle_ppi_recv_byte(bus);
                }
                true
            } else {
                false
            }
        } else {
            let (st, n) =
                HleSubDiskBios::fdc_read_sectors(&mut bus.sub.fdc, 0, 0, 1, 1, &mut ipl_buf);
            st == 0 && n >= 256
        };

        let first = ipl_buf[0];
        let is_executable = loaded_ok
            && first != 0x00
            && first != 0xFF
            && first != 0xE5
            && ipl_buf.iter().any(|&b| b != first);
        if is_executable {
            bus.main_ram[0xC000..0xC100].copy_from_slice(&ipl_buf);
            bus.mark_main_ram_dirty(0xC000);
            bus.hle.booted_from_disk = true;
            bus.hle.basic_screen_ready = false;
            return Some(0xC000);
        }
    }

    // No bootable IPL disk -> render clean-room HLE N88-BASIC status & JIS Kanji welcome screen!
    render_hle_basic_banner(bus);
    bus.hle.booted_from_disk = false;
    bus.hle.basic_screen_ready = true;
    None
}

/// Renders the clean-room HLE N88-BASIC status screen (ANK text in TVRAM + JIS Kanji glyphs in GVRAM).
pub fn render_hle_basic_banner(bus: &mut Pc88Bus) {
    bus.video.clear_tvram_spaces();
    bus.video.gvram.fill(0);

    // Subtle deep navy analog background in V2 mode
    if bus.video.analog_palette {
        bus.video.palette_rgb333[0] = [0, 0, 1];
        bus.video.palette_rgb333[5] = [1, 6, 7];
        bus.video.palette_rgb333[6] = [7, 6, 1];
        bus.video.palette_rgb333[7] = [7, 7, 7];
    }

    let profile_name = bus.config.profile.display_name();
    let mode_slug = bus.config.mode.slug().to_ascii_uppercase();
    let clock_str = if bus.config.profile.is_8mhz() {
        "8 MHz (YM2608 OPNA)"
    } else {
        "4 MHz (YM2203 OPN)"
    };
    let d1 = if bus.sub.fdc.is_disk_mounted(0) {
        "MOUNTED"
    } else {
        "EMPTY"
    };
    let d2 = if bus.sub.fdc.is_disk_mounted(1) {
        "MOUNTED"
    } else {
        "EMPTY"
    };
    let tape = if bus.cassette.is_loaded() {
        "LOADED"
    } else {
        "EMPTY"
    };
    let kanji_src = if bus.byo_kanji.is_some() && bus.byo_kanji2.is_some() {
        "BYO ROM (LV1+LV2)"
    } else if bus.byo_kanji.is_some() {
        "BYO ROM"
    } else {
        "EMBEDDED JIS-FONT (MIT)"
    };

    hle_write_tvram_text(
        bus,
        0,
        2,
        "WASMULATOR CLEAN-ROOM HLE N88-BASIC / DISK IPL BIOS",
        5, // Cyan
    );
    hle_write_tvram_text(
        bus,
        1,
        2,
        &format!("PROFILE: {profile_name}  MODE: {mode_slug}  CPU/AUDIO: {clock_str}"),
        7, // White
    );
    hle_write_tvram_text(
        bus,
        2,
        2,
        &format!(
            "MAIN RAM: 64 KiB  EX-RAM: {} KiB  KANJI: {kanji_src}",
            bus.config.exram_banks() * 32
        ),
        6, // Yellow
    );
    hle_write_tvram_text(
        bus,
        3,
        2,
        &format!("DRIVE 1: {d1}   DRIVE 2: {d2}   CASSETTE: {tape}"),
        4, // Green
    );
    hle_write_tvram_text(
        bus,
        5,
        2,
        "MOUNT A BOOTABLE .D88/.DSK IN DRIVE 1 & RESET TO AUTO-BOOT IPL, OR TYPE BELOW:",
        7,
    );
    hle_write_tvram_text(bus, 7, 2, "Ok", 7);

    // Draw crisp JIS X 0208 Level 1 Kanji glyphs ("日本語 漢字 起動準備完了") into GVRAM via $E8..$EB
    let jis_banner: [u16; 9] = [
        0x467C, // 日
        0x4B5C, // 本
        0x386C, // 語
        0x3441, // 漢
        0x3B7A, // 字
        0x352F, // 起
        0x4630, // 動
        0x3D60, // 準
        0x4877, // 備
    ];
    for (idx, &jis) in jis_banner.iter().enumerate() {
        hle_blit_kanji_to_gvram(bus, jis, 4 + idx * 3, 148, 5);
    }

    bus.hle.cursor_col = 2;
    bus.hle.cursor_row = 8;
    bus.video.crtc.cursor_x = bus.hle.cursor_col;
    bus.video.crtc.cursor_y = bus.hle.cursor_row;
    bus.video.crtc.cursor_visible = true;
}

/// Interactive HLE N88-BASIC frame tick: echoes newly pressed keys from the 12x8 keyboard matrix
/// onto TVRAM so out-of-the-box keyboard responsiveness works immediately with zero BYO ROMs.
pub fn handle_hle_basic_tick(bus: &mut Pc88Bus) {
    if !bus.hle.basic_screen_ready {
        return;
    }
    let cur = bus.inputs.keyboard_matrix;
    let prev = bus.hle.prev_key_matrix;
    let shift = (cur[8] & (1 << 6)) != 0;

    for row in 0..12usize {
        let newly_pressed = cur[row] & !prev[row];
        if newly_pressed == 0 {
            continue;
        }
        for col in 0..8usize {
            if (newly_pressed & (1 << col)) != 0 {
                if let Some(ch) = pc88_matrix_to_ascii(row, col, shift) {
                    hle_console_putc(bus, ch);
                }
            }
        }
    }
    bus.hle.prev_key_matrix.copy_from_slice(&cur[..12]);
}

/// Writes a single ASCII character to the HLE TVRAM console cursor.
pub fn hle_console_putc(bus: &mut Pc88Bus, ch: u8) {
    let mut col = usize::from(bus.hle.cursor_col).min(79);
    let mut row = usize::from(bus.hle.cursor_row).min(24);
    match ch {
        b'\r' | b'\n' => {
            col = 2;
            row = if row >= 22 { 8 } else { row + 1 };
        }
        0x08 => {
            if col > 2 {
                col -= 1;
                let off = 0x03C8 + row * 120 + col;
                if off < bus.video.tvram.len() {
                    bus.video.tvram[off] = b' ';
                    bus.mark_tvram_dirty();
                }
            }
        }
        0x20..=0x7E => {
            let off = 0x03C8 + row * 120 + col;
            if off < bus.video.tvram.len() {
                bus.video.tvram[off] = ch;
                bus.mark_tvram_dirty();
            }
            col += 1;
            if col >= 78 {
                col = 2;
                row = if row >= 22 { 8 } else { row + 1 };
            }
        }
        _ => {}
    }
    bus.hle.cursor_col = col as u8;
    bus.hle.cursor_row = row as u8;
    bus.video.crtc.cursor_x = bus.hle.cursor_col;
    bus.video.crtc.cursor_y = bus.hle.cursor_row;
}

/// Converts a PC-8801 `(row, col)` matrix key coordinate into an ASCII character.
pub fn pc88_matrix_to_ascii(row: usize, col: usize, shift: bool) -> Option<u8> {
    let c = match (row, col) {
        (0, 0..=7) => b'0' + (col as u8),
        (1, 0) => b'8',
        (1, 1) => b'9',
        (1, 2) => b'*',
        (1, 3) => b'+',
        (1, 4) => b'=',
        (1, 5) => b',',
        (1, 6) => b'.',
        (1, 7) => b'\r',
        (2, 0) => b'@',
        (2, 1..=7) => (if shift { b'A' } else { b'a' }) + ((col - 1) as u8),
        (3, 0..=7) => (if shift { b'H' } else { b'h' }) + (col as u8),
        (4, 0..=7) => (if shift { b'P' } else { b'p' }) + (col as u8),
        (5, 0..=2) => (if shift { b'X' } else { b'x' }) + (col as u8),
        (5, 3) => b'[',
        (5, 4) => b'\\',
        (5, 5) => b']',
        (5, 6) => b'^',
        (5, 7) => b'-',
        (6, 0..=7) => b'0' + (col as u8),
        (7, 0) => b'8',
        (7, 1) => b'9',
        (7, 2) => b':',
        (7, 3) => b';',
        (7, 4) => b',',
        (7, 5) => b'.',
        (7, 6) => b'/',
        (7, 7) => b'_',
        (8, 3) => 0x08,
        (9, 6) => b' ',
        _ => return None,
    };
    Some(c)
}

/// Dispatches a clean-room HLE Main ROM BIOS trap when `cpu.pc` hits a trap vector and
/// no BYO `pc88-n88` ROM is mounted.
///
/// Returns `true` if handled (CPU state updated cleanly).
pub fn dispatch_hle_trap(cpu: &mut wasmulator_cpu_z80::CpuZ80, bus: &mut Pc88Bus) -> bool {
    match cpu.pc {
        hle_traps::BOOT_IPL => {
            // Prevent runaway BOOT_IPL re-entry loops if guest code jumps/unwinds to $0000.
            if bus.hle.boot_ipl_done {
                z80_ret(cpu, bus);
                return true;
            }
            bus.hle.boot_ipl_done = true;
            if let Some(ipl_pc) = handle_hle_boot(bus) {
                cpu.pc = ipl_pc;
                cpu.sp = 0xEFF0;
                return true;
            }
            // Normal RET from CALL $0120
            z80_ret(cpu, bus);
            true
        }
        hle_traps::BASIC_TICK => {
            handle_hle_basic_tick(bus);
            z80_ret(cpu, bus);
            true
        }
        hle_traps::CON_PUTC | hle_traps::N88_PUTC => {
            hle_console_putc(bus, cpu.a);
            z80_ret(cpu, bus);
            true
        }
        hle_traps::KEY_POLL => {
            let cur = bus.inputs.keyboard_matrix;
            let shift = (cur[8] & (1 << 6)) != 0;
            let mut found = 0u8;
            'outer: for (r, &bits) in cur.iter().take(12).enumerate() {
                if bits == 0 {
                    continue;
                }
                for c in 0..8usize {
                    if (bits & (1 << c)) != 0 {
                        if let Some(ch) = pc88_matrix_to_ascii(r, c, shift) {
                            found = ch;
                            break 'outer;
                        }
                    }
                }
            }
            cpu.a = found;
            z80_ret(cpu, bus);
            true
        }
        hle_traps::DISK_READ => {
            let sectors = cpu.b.max(1);
            let drive = cpu.c & 1;
            let track = cpu.d;
            let sector = cpu.e.max(1);
            let dst = cpu.hl();
            let mut buf = vec![0u8; usize::from(sectors) * 256];
            let (st, n) = HleSubDiskBios::fdc_read_sectors(
                &mut bus.sub.fdc,
                drive,
                track,
                sector,
                sectors,
                &mut buf,
            );
            for (i, &b) in buf.iter().take(n).enumerate() {
                let a = usize::from(dst.wrapping_add(i as u16));
                bus.main_ram[a] = b;
                bus.mark_main_ram_dirty(a);
            }
            cpu.a = st;
            cpu.set_flag(flags::C, st != 0);
            z80_ret(cpu, bus);
            true
        }
        hle_traps::DISK_WRITE => {
            let sectors = cpu.b.max(1);
            let drive = cpu.c & 1;
            let track = cpu.d;
            let sector = cpu.e.max(1);
            let src = cpu.hl();
            let len = usize::from(sectors) * 256;
            let mut buf = vec![0u8; len];
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = bus.main_ram[usize::from(src.wrapping_add(i as u16))];
            }
            let st = HleSubDiskBios::fdc_write_sectors(
                &mut bus.sub.fdc,
                drive,
                track,
                sector,
                sectors,
                &buf,
            );
            cpu.a = st;
            cpu.set_flag(flags::C, st != 0);
            z80_ret(cpu, bus);
            true
        }
        hle_traps::KANJI_FETCH => {
            let jis = cpu.de();
            let dst = cpu.hl();
            if let Some((level2, base_addr)) = pc88_jis_to_rom_addr(jis) {
                let (p_lo, p_hi, p_strobe) = if level2 {
                    (0xECu8, 0xEDu8, 0xEEu8)
                } else {
                    (0xE8u8, 0xE9u8, 0xEAu8)
                };
                for row in 0..16u16 {
                    let a = base_addr.wrapping_add(row);
                    bus.write_kanji_port(p_lo, (a & 0xFF) as u8);
                    bus.write_kanji_port(p_hi, (a >> 8) as u8);
                    bus.write_kanji_port(p_strobe, 0);
                    let left = bus.read_kanji_port(p_hi);
                    let right = bus.read_kanji_port(p_lo);
                    let d0 = usize::from(dst.wrapping_add(row * 2));
                    let d1 = usize::from(dst.wrapping_add(row * 2 + 1));
                    bus.main_ram[d0] = left;
                    bus.main_ram[d1] = right;
                    bus.mark_main_ram_dirty(d0);
                }
                cpu.set_flag(flags::C, false);
            } else {
                cpu.set_flag(flags::C, true);
            }
            z80_ret(cpu, bus);
            true
        }
        hle_traps::TAPE_READ => {
            if let Some(b) = bus.cassette.pop_next_byte() {
                cpu.a = b;
                cpu.set_flag(flags::C, false);
            } else {
                cpu.a = 0;
                cpu.set_flag(flags::C, true);
            }
            z80_ret(cpu, bus);
            true
        }
        _ => false,
    }
}

#[inline]
fn z80_ret(cpu: &mut wasmulator_cpu_z80::CpuZ80, bus: &mut Pc88Bus) {
    let lo = bus.main_ram[usize::from(cpu.sp)];
    cpu.sp = cpu.sp.wrapping_add(1);
    let hi = bus.main_ram[usize::from(cpu.sp)];
    cpu.sp = cpu.sp.wrapping_add(1);
    cpu.pc = u16::from_le_bytes([lo, hi]);
}

// ============================================================================
// Built-in Clean-Room Synthetic Smoke `.d88` IPL Disk Builder
// ============================================================================

/// Tiny clean-room Z80 opcode emitter used solely to assemble the built-in synthetic smoke `.d88`.
struct Z80Asm {
    org: u16,
    bytes: Vec<u8>,
}

impl Z80Asm {
    fn new(org: u16) -> Self {
        Self {
            org,
            bytes: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn pc(&self) -> u16 {
        self.org.wrapping_add(self.bytes.len() as u16)
    }

    #[inline]
    fn emit(&mut self, b: u8) {
        self.bytes.push(b);
    }

    #[inline]
    fn emit_u16(&mut self, w: u16) {
        self.bytes.extend_from_slice(&w.to_le_bytes());
    }

    fn di(&mut self) {
        self.emit(0xF3);
    }
    fn ei(&mut self) {
        self.emit(0xFB);
    }
    fn halt(&mut self) {
        self.emit(0x76);
    }
    fn ret(&mut self) {
        self.emit(0xC9);
    }
    fn reti(&mut self) {
        self.emit(0xED);
        self.emit(0x4D);
    }
    fn im2(&mut self) {
        self.emit(0xED);
        self.emit(0x5E);
    }
    fn ld_i_a(&mut self) {
        self.emit(0xED);
        self.emit(0x47);
    }
    fn ld_a(&mut self, n: u8) {
        self.emit(0x3E);
        self.emit(n);
    }
    fn ld_b(&mut self, n: u8) {
        self.emit(0x06);
        self.emit(n);
    }
    fn ld_c(&mut self, n: u8) {
        self.emit(0x0E);
        self.emit(n);
    }
    fn ld_sp(&mut self, nn: u16) {
        self.emit(0x31);
        self.emit_u16(nn);
    }
    fn ld_hl(&mut self, nn: u16) {
        self.emit(0x21);
        self.emit_u16(nn);
    }
    fn ld_de(&mut self, nn: u16) {
        self.emit(0x11);
        self.emit_u16(nn);
    }
    fn ld_bc(&mut self, nn: u16) {
        self.emit(0x01);
        self.emit_u16(nn);
    }
    fn ld_mem_a(&mut self, nn: u16) {
        self.emit(0x32);
        self.emit_u16(nn);
    }
    fn ld_a_mem(&mut self, nn: u16) {
        self.emit(0x3A);
        self.emit_u16(nn);
    }
    fn ld_hl_ind_a(&mut self) {
        self.emit(0x77);
    }
    fn ld_a_e(&mut self) {
        self.emit(0x7B);
    }
    fn ld_a_d(&mut self) {
        self.emit(0x7A);
    }
    fn ld_a_c(&mut self) {
        self.emit(0x79);
    }
    fn ld_c_a(&mut self) {
        self.emit(0x4F);
    }
    fn inc_hl(&mut self) {
        self.emit(0x23);
    }
    fn inc_de(&mut self) {
        self.emit(0x13);
    }
    fn dec_bc(&mut self) {
        self.emit(0x0B);
    }
    fn inc_hl_ind(&mut self) {
        self.emit(0x34);
    }
    fn push_af(&mut self) {
        self.emit(0xF5);
    }
    fn pop_af(&mut self) {
        self.emit(0xF1);
    }
    fn push_hl(&mut self) {
        self.emit(0xE5);
    }
    fn pop_hl(&mut self) {
        self.emit(0xE1);
    }
    fn out_n_a(&mut self, port: u8) {
        self.emit(0xD3);
        self.emit(port);
    }
    fn in_a_n(&mut self, port: u8) {
        self.emit(0xDB);
        self.emit(port);
    }
    fn and_n(&mut self, n: u8) {
        self.emit(0xE6);
        self.emit(n);
    }
    fn or_c(&mut self) {
        self.emit(0xB1);
    }
    fn or_b(&mut self) {
        self.emit(0xB0);
    }
    fn add_hl_de(&mut self) {
        self.emit(0x19);
    }
    fn jp(&mut self, addr: u16) {
        self.emit(0xC3);
        self.emit_u16(addr);
    }
    fn jp_nz(&mut self, addr: u16) {
        self.emit(0xC2);
        self.emit_u16(addr);
    }
    fn jp_z(&mut self, addr: u16) {
        self.emit(0xCA);
        self.emit_u16(addr);
    }
    fn call(&mut self, addr: u16) {
        self.emit(0xCD);
        self.emit_u16(addr);
    }
    fn djnz_to(&mut self, target: u16) {
        let next_pc = self.pc().wrapping_add(2);
        let rel = (target.wrapping_sub(next_pc) as i16) as i8;
        self.emit(0x10);
        self.emit(rel as u8);
    }
    fn out_const(&mut self, port: u8, val: u8) {
        self.ld_a(val);
        self.out_n_a(port);
    }
    fn opn_reg0(&mut self, reg: u8, val: u8) {
        self.out_const(0x44, reg);
        self.out_const(0x45, val);
    }
}

/// Generates a clean-room synthetic 2D `.d88` IPL disk image exercising:
/// 1. Real Dual-Z80 `i8255` PPI handshake (`$FC..=$FF`) + NEC uPD765A multi-sector read
///    (Track 0 Sector 1 IPL at `$C000` loads Sectors 2..=3 into Main RAM `$9000..=$91FF`).
/// 2. V2 512-color analog RGB333 palette (`$32` bit 7, `$54..=$5B`).
/// 3. Hardware ALU 3-plane SET/RESET/XOR ops, color-compare readback, and 3-plane VRAM copy (`$32/$34/$35`).
/// 4. JIS Kanji Level 1 (`$E8..=$EB`) & Level 2 (`$EC..=$EF`) glyph reads & GVRAM blitting.
/// 5. YM2203 OPN / YM2608 OPNA FM + SSG + Rhythm audio + Timer A IRQ (`$44..=$47`, `$AA`).
/// 6. IM 2 VRTC + 600 Hz Timer + OPN Sound IRQ counters (`$E4`/`$E6`), `12x8` keyboard (`$00..=$0B`),
///    and OPN joypad/bus mouse polling (`$0E`/`$0F`).
pub fn build_synthetic_smoke_d88() -> Vec<u8> {
    let mut d88 = D88Image::new_blank(D88MediaType::TwoD, "PC88-SMOKE-IPL");

    // ---- Sector 1 (Track 0, Head 0, Sector 1): IPL Loader loaded at $C000 ----
    let mut s1 = Z80Asm::new(0xC000);
    s1.di();
    // Place stack below $C000 so PUSH/POP stays in Main RAM even when GVRAM/ALU is banked at $C000..=$FFFF
    s1.ld_sp(0xBFE0);
    // Init Main i8255 PPI ($FF = $91: Port A in $FC, Port B out $FD, C_hi out, C_lo in)
    s1.out_const(0xFF, 0x91);

    // Jump over local PPI send/recv helpers (target patched once helper layout is finalized)
    let jp_target_off = s1.bytes.len() + 1;
    s1.jp(0x0000);

    // Helper @ $C010: ppi_send_cmd (A = command byte, authentic ATN $0F -> RFD -> $0E -> $FD -> DAV $09)
    while s1.pc() < 0xC010 {
        s1.emit(0x00);
    }
    let fn_send_cmd = s1.pc();
    s1.push_af();
    s1.out_const(0xFF, 0x0F); // ATN = 1
    let w_rfd1 = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_RFD);
    s1.jp_z(w_rfd1);
    s1.out_const(0xFF, 0x0E); // ATN = 0
    s1.pop_af();
    // Fall through into fn_send_data

    // Helper: ppi_send_data (A = data byte, ATN=0)
    let fn_send_data = s1.pc();
    s1.push_af();
    let w_rfd2 = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_RFD);
    s1.jp_z(w_rfd2);
    s1.pop_af();
    s1.out_n_a(0xFD); // Port B ($FD)
    s1.out_const(0xFF, 0x09); // DAV = 1
    let w_dac2 = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_DAC);
    s1.jp_z(w_dac2);
    s1.out_const(0xFF, 0x08); // DAV = 0
    let w_dac2_lo = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_DAC);
    s1.jp_nz(w_dac2_lo);
    s1.ret();

    // Helper: ppi_recv_byte -> returns byte in A
    let fn_recv_byte = s1.pc();
    s1.out_const(0xFF, 0x0B); // RFD = 1
    let w_dav = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_DAV);
    s1.jp_z(w_dav);
    s1.out_const(0xFF, 0x0A); // RFD = 0
    s1.in_a_n(0xFC); // Port A ($FC)
    s1.push_af();
    s1.out_const(0xFF, 0x0D); // DAC = 1
    let w_dav_lo = s1.pc();
    s1.in_a_n(0xFE);
    s1.and_n(ppi_bits::IN_DAV);
    s1.jp_nz(w_dav_lo);
    s1.out_const(0xFF, 0x0C); // DAC = 0
    s1.pop_af();
    s1.ret();

    // Main IPL body placed immediately after helpers
    let ipl_body = s1.pc();
    s1.bytes[jp_target_off..jp_target_off + 2].copy_from_slice(&ipl_body.to_le_bytes());

    // Command 0x02 (Read Data): 3 sectors, Drive 0, Track 0, Sector 2 -> Stage 2 at $9000..=$92FF
    s1.ld_a(0x02);
    s1.call(fn_send_cmd);
    s1.ld_a(3); // 3 sectors (768 bytes)
    s1.call(fn_send_data);
    s1.ld_a(0); // Drive 0
    s1.call(fn_send_data);
    s1.ld_a(0); // Track 0
    s1.call(fn_send_data);
    s1.ld_a(2); // Sector 2
    s1.call(fn_send_data);

    // Command 0x03 (Send Data): stream 768 bytes into Main RAM $9000..=$92FF
    s1.ld_a(0x03);
    s1.call(fn_send_cmd);
    s1.ld_hl(0x9000);
    s1.ld_bc(768);
    let recv_loop = s1.pc();
    s1.call(fn_recv_byte);
    s1.ld_hl_ind_a();
    s1.inc_hl();
    s1.dec_bc();
    s1.ld_a_c();
    s1.or_b();
    s1.jp_nz(recv_loop);

    // Jump to Stage 2 in safe Main RAM ($9000)
    s1.jp(0x9000);

    assert!(
        s1.bytes.len() <= 256,
        "IPL sector 1 exceeded 256 bytes: {}",
        s1.bytes.len()
    );
    s1.bytes.resize(256, 0x00);

    // ---- Sectors 2..=3 (Track 0, Head 0, Sectors 2 & 3): Stage 2 Hardware Exercise at $9000 ----
    let mut s2 = Z80Asm::new(0x9000);

    // 1. Configure 640x200 color graphics + V2 512-color analog RGB333 palette (disable text cursor overlay)
    s2.out_const(0x30, 0x01); // 80-col color text
    s2.out_const(0x31, 0x19); // 200-line color graphics ON
    s2.out_const(0x32, 0xA0); // Analog 512-color palette ON (bit 5) + Sound INT4 masked (bit 7)
    s2.out_const(0x53, 0x01); // Text layer masked so pure GVRAM + Kanji graphics shine cleanly

    // Program distinct RGB333 palette entries $54..=$5B:
    // Pal 0: R=0, G=0, B=2 (deep navy)
    s2.out_const(0x54, 0x02);
    s2.out_const(0x54, 0x40);
    // Pal 1: R=1, G=3, B=7 (sky blue)
    s2.out_const(0x55, (1 << 3) | 7);
    s2.out_const(0x55, 0x40 | 3);
    // Pal 2: R=7, G=2, B=2 (crimson)
    s2.out_const(0x56, (7 << 3) | 2);
    s2.out_const(0x56, 0x40 | 2);
    // Pal 5: R=1, G=6, B=7 (cyan)
    s2.out_const(0x59, (1 << 3) | 7);
    s2.out_const(0x59, 0x40 | 6);
    // Pal 6: R=7, G=6, B=1 (amber)
    s2.out_const(0x5A, (7 << 3) | 1);
    s2.out_const(0x5A, 0x40 | 6);
    // Pal 7: R=7, G=7, B=6 (warm white)
    s2.out_const(0x5B, (7 << 3) | 6);
    s2.out_const(0x5B, 0x40 | 7);

    // 2. Hardware ALU 3-plane graphics + color compare + VRAM-to-VRAM 3-plane latch copy
    s2.out_const(0x32, 0xE0); // Analog palette (bit 5) + ALU mode (bit 6) + INT4 masked (bit 7)
                              // Nibble-split ALU1 = 0x05 -> B=SET(01), R=RESET(00), G=SET(01) => Color 5 (Cyan)
    s2.out_const(0x34, 0x05);
    s2.out_const(0x35, 0x80); // GAM=1 (ALU GVRAM mapped), GD=0 CPU write
    s2.ld_hl(0xC000);
    s2.ld_b(80); // Paint top scanline (80 bytes = 640 pixels) in Color 5
    let bar1 = s2.pc();
    s2.ld_a(0xFF);
    s2.ld_hl_ind_a();
    s2.inc_hl();
    s2.djnz_to(bar1);

    // ALU Color-Compare readback at $C000 against Color 5 ($35 = 0x85: GAM=1 + color 5) -> latches 3 planes + returns 0xFF
    s2.out_const(0x35, 0x85);
    s2.ld_a_mem(0xC000);
    s2.ld_mem_a(smoke_addrs::ALU_COMPARE_OK);

    // ALU VRAM-to-VRAM 3-plane latch copy ($35 = 0x90 -> GAM=1, GD=1) across scanline 16 ($C500..)
    s2.out_const(0x35, 0x90);
    s2.ld_hl(0xC500);
    s2.ld_b(80);
    let copy_bar = s2.pc();
    s2.ld_hl_ind_a();
    s2.inc_hl();
    s2.djnz_to(copy_bar);

    // ALU Crimson bar (Color 2: R=SET, B/G=RESET -> nibble-split $34 = 0x02) at scanline 32 ($CA00..)
    s2.out_const(0x35, 0x80);
    s2.out_const(0x34, 0x02);
    s2.ld_hl(0xCA00);
    s2.ld_b(80);
    let bar2 = s2.pc();
    s2.ld_a(0xFF);
    s2.ld_hl_ind_a();
    s2.inc_hl();
    s2.djnz_to(bar2);

    // 3. JIS Kanji ROM Level 1 ($E8..=$EB) & Level 2 ($EC..=$EF) fetch & GVRAM plot (Color 7 White)
    s2.out_const(0x34, 0x07); // Nibble-split B=SET, R=SET, G=SET -> Color 7 White
    let (_, l1_base) = pc88_jis_to_rom_addr(0x467C).expect("JIS L1 日");
    s2.ld_de(l1_base);
    s2.ld_hl(0xCF00); // GVRAM row 48
    s2.ld_c(0x00); // checksum accumulator in C
    s2.ld_b(16);
    let l1_loop = s2.pc();
    s2.ld_a_e();
    s2.out_n_a(0xE8);
    s2.ld_a_d();
    s2.out_n_a(0xE9);
    s2.out_const(0xEA, 0x00);
    s2.in_a_n(0xE9); // Left half
    s2.ld_hl_ind_a();
    s2.or_c();
    s2.ld_c_a();
    s2.inc_hl();
    s2.in_a_n(0xE8); // Right half
    s2.ld_hl_ind_a();
    s2.or_c();
    s2.ld_c_a();
    // Advance DE to next Kanji row and HL by 79 bytes to next 640px row
    s2.inc_de();
    s2.emit(0xD5); // PUSH DE
    s2.ld_de(79);
    s2.add_hl_de();
    s2.emit(0xD1); // POP DE
    s2.djnz_to(l1_loop);
    s2.ld_a_c();
    s2.ld_mem_a(smoke_addrs::KANJI_L1_CHECKSUM);

    // Level 2 JIS Kanji (0x5021 弌) via $EC..=$EF
    let (_, l2_base) = pc88_jis_to_rom_addr(0x5021).expect("JIS L2 弌");
    s2.ld_de(l2_base);
    s2.ld_hl(0xCF04);
    s2.ld_c(0x00);
    s2.ld_b(16);
    let l2_loop = s2.pc();
    s2.ld_a_e();
    s2.out_n_a(0xEC);
    s2.ld_a_d();
    s2.out_n_a(0xED);
    s2.out_const(0xEE, 0x00);
    s2.in_a_n(0xED); // Left half
    s2.ld_hl_ind_a();
    s2.or_c();
    s2.ld_c_a();
    s2.inc_hl();
    s2.in_a_n(0xEC); // Right half
    s2.ld_hl_ind_a();
    s2.or_c();
    s2.ld_c_a();
    s2.inc_de();
    s2.emit(0xD5); // PUSH DE
    s2.ld_de(79);
    s2.add_hl_de();
    s2.emit(0xD1); // POP DE
    s2.djnz_to(l2_loop);
    s2.ld_a_c();
    s2.ld_mem_a(smoke_addrs::KANJI_L2_CHECKSUM);

    // Restore Main RAM mapping at $C000..=$FFFF (GAM=0, Analog palette ON, Sound INT4 enabled!)
    s2.out_const(0x35, 0x00);
    s2.out_const(0x32, 0x20); // Analog palette (bit 5) + Sound INT4 unmasked (bit 7 = 0)
    s2.out_const(0x5F, 0x00);

    // 4. Program YM2203 OPN / YM2608 OPNA FM + SSG + Rhythm + Timer A IRQ
    // SSG Ch A tone
    s2.opn_reg0(0x00, 0x8E);
    s2.opn_reg0(0x01, 0x00);
    s2.opn_reg0(0x07, 0x3E); // Tone A ON, IO ports A/B input
    s2.opn_reg0(0x08, 0x0D); // Volume 13
                             // FM Ch 0 basic 4-op voice (Algorithm 7, carrier TL=0x10, AR=0x1F)
    s2.opn_reg0(0xB0, 0x07);
    s2.opn_reg0(0x30, 0x01);
    s2.opn_reg0(0x40, 0x10);
    s2.opn_reg0(0x50, 0x1F);
    s2.opn_reg0(0x80, 0x0F);
    s2.opn_reg0(0xA4, 0x22);
    s2.opn_reg0(0xA0, 0x80);
    s2.opn_reg0(0x28, 0xF0); // Key On Ch 0 all 4 ops
                             // OPNA Rhythm trigger (safe no-op on YM2203, active on YM2608)
    s2.opn_reg0(0x29, 0x83); // Enable 6ch OPNA + TA/TB IRQ
    s2.opn_reg0(0x11, 0x3F); // Rhythm total level max
    s2.opn_reg0(0x18, 0xDF); // BD L+R max
    s2.opn_reg0(0x10, 0x01); // Key-on BD
                             // Timer A quick overflow + IRQ unmasked via $32 bit 7 == 0
    s2.opn_reg0(0x24, 0xFE);
    s2.opn_reg0(0x25, 0x00);
    s2.opn_reg0(0x27, 0x15); // Reset TA + Enable + Load TA

    // 5. Write Stage 2 magic marker ($B003 = 0x88)
    s2.ld_a(0x88);
    s2.ld_mem_a(smoke_addrs::STAGE2_MAGIC);

    // 6. Setup IM 2 Vector Table at $B100 (I = $B1) -> jump over ISRs to main loop
    s2.im2();
    s2.ld_a(0xB1);
    s2.ld_i_a();

    // Place ISRs right after a JP to main_init
    let jp_init_pos = s2.bytes.len();
    s2.jp(0x0000); // patched below

    // ISR VRTC (vector 0x02)
    let isr_vrtc = s2.pc();
    s2.push_af();
    s2.push_hl();
    s2.ld_hl(smoke_addrs::IRQ_VRTC_COUNT);
    s2.inc_hl_ind();
    s2.pop_hl();
    s2.pop_af();
    s2.ei();
    s2.reti();

    // ISR 600 Hz Timer (vector 0x04)
    let isr_timer = s2.pc();
    s2.push_af();
    s2.push_hl();
    s2.ld_hl(smoke_addrs::IRQ_TIMER_COUNT);
    s2.inc_hl_ind();
    s2.pop_hl();
    s2.pop_af();
    s2.ei();
    s2.reti();

    // ISR OPN/OPNA Sound Timer A (vector 0x08): increment counter & re-arm Timer A flag
    let isr_opn = s2.pc();
    s2.push_af();
    s2.push_hl();
    s2.ld_hl(smoke_addrs::IRQ_OPN_COUNT);
    s2.inc_hl_ind();
    s2.opn_reg0(0x27, 0x35); // Reset TA/TB flags & keep TA running
    s2.pop_hl();
    s2.pop_af();
    s2.ei();
    s2.reti();

    let main_init = s2.pc();
    s2.bytes[jp_init_pos + 1..jp_init_pos + 3].copy_from_slice(&main_init.to_le_bytes());

    // Populate IM 2 table entries at $B102 (VRTC), $B104 (600Hz), $B108 (OPN)
    for (vec, target) in [
        (0xB102u16, isr_vrtc),
        (0xB104u16, isr_timer),
        (0xB108u16, isr_opn),
    ] {
        s2.ld_a((target & 0xFF) as u8);
        s2.ld_mem_a(vec);
        s2.ld_a((target >> 8) as u8);
        s2.ld_mem_a(vec + 1);
    }

    // Enable VRTC (bit 1) + 600 Hz Timer (bit 2) interrupts, all levels enabled
    s2.out_const(0xE4, 0x00);
    s2.out_const(0xE6, 0x06);
    s2.ei();

    // 7. Interactive Poll Loop: reads Keyboard ($02, $09) + OPN Joypad ($0E, $0F), increments loop counter
    let poll_loop = s2.pc();
    s2.in_a_n(0x02);
    s2.ld_mem_a(smoke_addrs::KEY_ROW2);
    s2.in_a_n(0x09);
    s2.ld_mem_a(smoke_addrs::KEY_ROW9);
    s2.out_const(0x44, 0x0E);
    s2.in_a_n(0x45);
    s2.ld_mem_a(smoke_addrs::JOY_PORT_A);
    s2.out_const(0x44, 0x0F);
    s2.in_a_n(0x45);
    s2.ld_mem_a(smoke_addrs::JOY_PORT_B);
    s2.ld_hl(smoke_addrs::LOOP_COUNT);
    s2.inc_hl_ind();
    s2.halt();
    s2.jp(poll_loop);

    assert!(
        s2.bytes.len() <= 768,
        "Stage 2 smoke payload exceeded 768 bytes: {}",
        s2.bytes.len()
    );
    s2.bytes.resize(768, 0x00);

    // Write Sectors 1..=4 onto Track 0 Head 0 of the `.d88` image
    d88.write_sector_data(0, 0, 0, 1, 1, &s1.bytes, false)
        .expect("write IPL sector 1");
    d88.write_sector_data(0, 0, 0, 2, 1, &s2.bytes[0..256], false)
        .expect("write stage 2 sector 2");
    d88.write_sector_data(0, 0, 0, 3, 1, &s2.bytes[256..512], false)
        .expect("write stage 2 sector 3");
    d88.write_sector_data(0, 0, 0, 4, 1, &s2.bytes[512..768], false)
        .expect("write stage 2 sector 4");
    d88.mark_clean();
    d88.to_bytes()
}
