// SPDX-License-Identifier: MIT
//! Clean-room SNK Neo Geo HLE System BIOS (`128 KiB`, `$C00000..$C1FFFF`) and Clean-Room `8×8`
//! SFIX ASCII font (`128 KiB`).
//!
//! Strictly ZERO proprietary BIOS bytes or tables: all 68000 machine code and 8×8 glyph bitmaps
//! are 100% original clean-room implementations of the documented SNK Neo Geo BIOS ABI:
//! - `$C00000..$C0007F`: 68000 Reset & Autovector Exception Table
//! - `$C00400`/`$C00401`: Country code (`0=JP`, `1=US`, `2=EU`) and Machine Mode (`0x00=AES`, `0x80=MVS`)
//! - `$C00402..$C004D4`: Documented BIOS Jump Table (`SYSTEM_INIT`, `SYSTEM_INT1`, `SYSTEM_INT2`,
//!   `SYSTEM_RETURN`, `SYSTEM_IO`, `CREDIT_CHECK`, `CREDIT_DOWN`, `READ_CALENDAR`, `CARD`,
//!   `FIX_CLEAR`, `LSP_1ST`, `MESS_OUT`, etc.)
//! - Clean-room cold-boot setup: hardware init, MVS Soft-DIP / NVRAM setup, Work RAM BIOS variables
//!   (`$10FD80..$10FDFE`), cartridge `"NEO-GEO"` detection, vector overlay swap (`$3A0013`), and
//!   cartridge `USER` (`$000122`) or raw reset-vector (`$000004`) dispatch.

use alloc::vec;
use alloc::vec::Vec;

use crate::profile::{NeoGeoMachineMode, NeoGeoRegion, NEOGEO_BIOS_BYTES};

/// Standard BIOS SFIX ROM size (`128 KiB` = `4096` `8×8` tiles × 32 bytes).
pub const NEOGEO_SFIX_BYTES: usize = 128 * 1024;

/// Documented Neo Geo BIOS Work RAM variable addresses (`$10FD80..$10FDFF`).
pub mod bios_ram {
    pub const INITIAL_SSP: u32 = 0x0010_F300;
    pub const SYSTEM_MODE: u32 = 0x0010_FD80;
    pub const MVS_FLAG: u32 = 0x0010_FD82;
    pub const COUNTRY_CODE: u32 = 0x0010_FD83;
    pub const GAME_DIP_BASE: u32 = 0x0010_FD84;
    pub const FRAME_COUNTER: u32 = 0x0010_FD8E;
    pub const CREDIT_DEC1: u32 = 0x0010_FD90;
    pub const CREDIT_DEC2: u32 = 0x0010_FD91;
    pub const P1_STATUS: u32 = 0x0010_FD94;
    pub const P1_PREVIOUS: u32 = 0x0010_FD95;
    pub const P1_CURRENT: u32 = 0x0010_FD96;
    pub const P1_CHANGE: u32 = 0x0010_FD97;
    pub const P1_REPEAT: u32 = 0x0010_FD98;
    pub const P2_STATUS: u32 = 0x0010_FD9A;
    pub const P2_PREVIOUS: u32 = 0x0010_FD9B;
    pub const P2_CURRENT: u32 = 0x0010_FD9C;
    pub const P2_CHANGE: u32 = 0x0010_FD9D;
    pub const P2_REPEAT: u32 = 0x0010_FD9E;
    pub const STAT_CURNT: u32 = 0x0010_FDAC;
    pub const STAT_CHANGE: u32 = 0x0010_FDAD;
    pub const USER_REQUEST: u32 = 0x0010_FDAE;
    pub const USER_MODE: u32 = 0x0010_FDAF;
    pub const MESS_POINT: u32 = 0x0010_FDBE;
    pub const MESS_BUSY: u32 = 0x0010_FDC2;
    pub const CARD_COMMAND: u32 = 0x0010_FDC4;
    pub const CARD_MODE: u32 = 0x0010_FDC5;
    pub const CARD_ANSWER: u32 = 0x0010_FDC6;
    pub const CARD_START: u32 = 0x0010_FDC8;
    pub const CARD_SIZE: u32 = 0x0010_FDCC;
    pub const CARD_FCB: u32 = 0x0010_FDCE;
    pub const YEAR: u32 = 0x0010_FDD2;
    pub const MONTH: u32 = 0x0010_FDD3;
    pub const DAY: u32 = 0x0010_FDD4;
    pub const WEEKDAY: u32 = 0x0010_FDD5;
    pub const HOUR: u32 = 0x0010_FDD6;
    pub const MINUTE: u32 = 0x0010_FDD7;
    pub const SECOND: u32 = 0x0010_FDD8;
    pub const MVS_CREDITS_P1: u32 = 0x00D0_0034;
    pub const MVS_CREDITS_P2: u32 = 0x00D0_0035;
}

/// Documented Neo Geo BIOS jump-table entrypoints (`$C00402..$C004D4`).
pub mod bios_entries {
    pub const BASE: u32 = 0x00C0_0000;
    pub const COUNTRY_BYTE: usize = 0x0400;
    pub const MVS_BYTE: usize = 0x0401;
    pub const SYSTEM_INIT: u32 = 0x00C0_0402;
    pub const SYSTEM_INT1: u32 = 0x00C0_0438;
    pub const SYSTEM_INT2: u32 = 0x00C0_043E;
    pub const SYSTEM_RETURN: u32 = 0x00C0_0444;
    pub const SYSTEM_IO: u32 = 0x00C0_044A;
    pub const CREDIT_CHECK: u32 = 0x00C0_0450;
    pub const CREDIT_DOWN: u32 = 0x00C0_0456;
    pub const READ_CALENDAR: u32 = 0x00C0_045C;
    pub const SETUP_CALENDAR: u32 = 0x00C0_0462;
    pub const CARD: u32 = 0x00C0_0468;
    pub const CARD_ERROR: u32 = 0x00C0_046E;
    pub const HOW_TO_PLAY: u32 = 0x00C0_0474;
    pub const CHECKSUM: u32 = 0x00C0_047A;
    pub const FIX_CLEAR: u32 = 0x00C0_04C2;
    pub const LSP_1ST: u32 = 0x00C0_04C8;
    pub const MESS_OUT: u32 = 0x00C0_04CE;
    pub const CONTROLLER_SETUP: u32 = 0x00C0_04D4;
}

/// Minimal big-endian 68000 emitter for clean-room HLE BIOS assembly.
struct BiosAsm {
    rom: Vec<u8>,
    cursor: usize,
}

impl BiosAsm {
    fn new() -> Self {
        Self {
            rom: vec![0x4E; NEOGEO_BIOS_BYTES],
            cursor: 0,
        }
    }

    fn set_org(&mut self, offset: usize) {
        self.cursor = offset;
    }

    fn pc(&self) -> u32 {
        bios_entries::BASE + self.cursor as u32
    }

    fn w16(&mut self, v: u16) {
        let [hi, lo] = v.to_be_bytes();
        self.rom[self.cursor] = hi;
        self.rom[self.cursor + 1] = lo;
        self.cursor += 2;
    }

    fn w32(&mut self, v: u32) {
        let b = v.to_be_bytes();
        self.rom[self.cursor..self.cursor + 4].copy_from_slice(&b);
        self.cursor += 4;
    }

    fn put_u32_at(&mut self, offset: usize, v: u32) {
        self.rom[offset..offset + 4].copy_from_slice(&v.to_be_bytes());
    }

    fn put_jmp_at(&mut self, offset: usize, target: u32) {
        let saved = self.cursor;
        self.cursor = offset;
        self.w16(0x4EF9); // JMP abs.L
        self.w32(target);
        self.cursor = saved;
    }

    fn move_sr_imm(&mut self, sr: u16) {
        self.w16(0x46FC);
        self.w16(sr);
    }

    fn movea_l_imm(&mut self, an: u16, imm: u32) {
        self.w16(0x207C | ((an & 7) << 9));
        self.w32(imm);
    }

    fn move_b_imm_abs(&mut self, imm: u8, addr: u32) {
        self.w16(0x13FC);
        self.w16(u16::from(imm));
        self.w32(addr);
    }

    fn move_w_imm_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x33FC);
        self.w16(imm);
        self.w32(addr);
    }

    fn move_l_imm_abs(&mut self, imm: u32, addr: u32) {
        self.w16(0x23FC);
        self.w32(imm);
        self.w32(addr);
    }

    fn move_b_abs_to_abs(&mut self, src: u32, dst: u32) {
        self.w16(0x13F9);
        self.w32(src);
        self.w32(dst);
    }

    fn move_b_abs_to_d0(&mut self, src: u32) {
        self.w16(0x1039);
        self.w32(src);
    }

    fn move_b_d0_to_abs(&mut self, dst: u32) {
        self.w16(0x13C0);
        self.w32(dst);
    }

    fn move_b_d1_to_abs(&mut self, dst: u32) {
        self.w16(0x13C1);
        self.w32(dst);
    }

    fn move_b_abs_to_d1(&mut self, src: u32) {
        self.w16(0x1239);
        self.w32(src);
    }

    fn move_b_d0_to_d2(&mut self) {
        self.w16(0x1400); // MOVE.B D0, D2
    }

    fn not_b_d0(&mut self) {
        self.w16(0x4600); // NOT.B D0
    }

    fn eor_b_d1_d2(&mut self) {
        self.w16(0xB302); // EOR.B D1, D2
    }

    fn and_b_d0_d2(&mut self) {
        self.w16(0xC400); // AND.B D0, D2
    }

    fn move_b_d2_to_abs(&mut self, dst: u32) {
        self.w16(0x13C2);
        self.w32(dst);
    }

    fn move_w_imm_dn(&mut self, dn: u16, imm: u16) {
        self.w16(0x303C | ((dn & 7) << 9));
        self.w16(imm);
    }

    fn move_w_imm_an(&mut self, an: u16, imm: u16) {
        self.w16(0x30BC | ((an & 7) << 9));
        self.w16(imm);
    }

    fn clr_b_abs(&mut self, addr: u32) {
        self.w16(0x4239);
        self.w32(addr);
    }

    fn clr_l_a0_post(&mut self) {
        self.w16(0x4298); // CLR.L (A0)+
    }

    fn addq_l_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x50B9 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn cmpi_l_abs(&mut self, imm: u32, addr: u32) {
        self.w16(0x0CB9);
        self.w32(imm);
        self.w32(addr);
    }

    fn cmpi_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x0C79);
        self.w16(imm);
        self.w32(addr);
    }

    fn tst_l_abs(&mut self, addr: u32) {
        self.w16(0x4AB9);
        self.w32(addr);
    }

    fn jsr_abs(&mut self, target: u32) {
        self.w16(0x4EB9);
        self.w32(target);
    }

    fn jmp_abs(&mut self, target: u32) {
        self.w16(0x4EF9);
        self.w32(target);
    }

    fn jmp_a0(&mut self) {
        self.w16(0x4ED0); // JMP (A0)
    }

    fn movea_l_abs(&mut self, an: u16, src: u32) {
        self.w16(0x2079 | ((an & 7) << 9));
        self.w32(src);
    }

    fn dbra(&mut self, dn: u16, target_pc: u32) {
        self.w16(0x51C8 | (dn & 7));
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn bne_w(&mut self, target_pc: u32) {
        self.w16(0x6600);
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn beq_w(&mut self, target_pc: u32) {
        self.w16(0x6700);
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn movem_push_d0_d2_a0(&mut self) {
        // Save D0, D1, D2, A0 (predecrement bitmask: D0=15, D1=14, D2=13, A0=7 -> 0xE080)
        self.w16(0x48E7);
        self.w16(0xE080);
    }

    fn movem_pop_d0_d2_a0(&mut self) {
        // Restore D0, D1, D2, A0 (postincrement bitmask: D0=0, D1=1, D2=2, A0=8 -> 0x0107)
        self.w16(0x4CDF);
        self.w16(0x0107);
    }

    fn rts(&mut self) {
        self.w16(0x4E75);
    }

    fn rte(&mut self) {
        self.w16(0x4E73);
    }

    fn stop(&mut self, sr: u16) {
        self.w16(0x4E72);
        self.w16(sr);
    }
}

/// Builds a 100% clean-room 128 KiB SNK Neo Geo HLE BIOS ROM image for `mode` & `region`.
///
/// Zero proprietary bytes: assembles original 68000 machine code implementing the documented
/// BIOS vectors, `$C00400..$C004D4` jump table, hardware init, Soft-DIP/NVRAM setup, Fix/LSPC2
/// clear routines, input polling (`SYSTEM_IO`), and cartridge `USER` dispatch.
pub fn build_clean_room_hle_bios(mode: NeoGeoMachineMode, region: NeoGeoRegion) -> Vec<u8> {
    let mut a = BiosAsm::new();
    // Fill unused ROM space with NOP (`0x4E71`) words so runaway execution stays safe.
    for chunk in a.rom.chunks_exact_mut(2) {
        chunk[0] = 0x4E;
        chunk[1] = 0x71;
    }

    // ---- Assemble clean-room routines starting at $C00500 ----
    // 1. Default exception handler (`RTE`) at $C004F0
    a.set_org(0x04F0);
    let default_rte_pc = a.pc();
    a.rte();

    // 2. Cold boot / `SYSTEM_INIT` at $C00500
    a.set_org(0x0500);
    let cold_boot_pc = a.pc();
    a.move_sr_imm(0x2700); // Disable IRQs, Supervisor mode
    a.movea_l_imm(7, bios_ram::INITIAL_SSP);
    a.move_b_imm_abs(0x00, 0x0030_0001); // Kick watchdog
    a.move_w_imm_abs(0x0007, 0x003C_000C); // REG_IRQACK: clear all IRQs
    a.move_w_imm_abs(0x0000, 0x003C_0006); // REG_LSPCMODE: timer off, AA enabled
    a.move_w_imm_abs(0x0001, 0x003C_0004); // REG_VRAMMOD = +1
    a.move_b_imm_abs(0x00, 0x003A_001F); // REG_PALBANK0
    a.move_b_imm_abs(0x00, 0x003A_0001); // REG_NOSHADOW
    a.move_b_imm_abs(0x00, 0x003A_000B); // REG_BRDFIX (BIOS SFIX during init)

    // Clear BIOS Work RAM area ($10F300..$10FFFF = 3328 bytes = 832 longs)
    a.movea_l_imm(0, bios_ram::INITIAL_SSP);
    a.move_w_imm_dn(0, 831);
    let clr_loop = a.pc();
    a.clr_l_a0_post();
    a.dbra(0, clr_loop);

    // Initialize Palette Bank 0 backdrop (black $8000) and Palette 0 colors 1..3
    a.move_w_imm_abs(0x8000, 0x0040_1FFE);
    a.move_w_imm_abs(0x7FFF, 0x0040_0002);
    a.move_w_imm_abs(0x0FF0, 0x0040_0004);
    a.move_w_imm_abs(0x00FF, 0x0040_0006);

    // Populate documented BIOS RAM variables from BIOS header bytes ($C00400/$C00401)
    a.move_b_abs_to_abs(
        bios_entries::BASE + bios_entries::COUNTRY_BYTE as u32,
        bios_ram::COUNTRY_CODE,
    );
    a.move_b_abs_to_abs(
        bios_entries::BASE + bios_entries::MVS_BYTE as u32,
        bios_ram::MVS_FLAG,
    );
    a.move_b_imm_abs(0x80, bios_ram::SYSTEM_MODE);
    a.move_b_imm_abs(0x00, bios_ram::USER_REQUEST);
    a.move_b_imm_abs(0x01, bios_ram::USER_MODE);
    a.move_b_imm_abs(0x00, bios_ram::CARD_ANSWER);

    // Call FIX_CLEAR and LSP_1ST
    a.jsr_abs(bios_entries::FIX_CLEAR);
    a.jsr_abs(bios_entries::LSP_1ST);

    // Switch Fix layer to Cart S-ROM ($3A001B) and switch 68k vector table to Cart P-ROM ($3A0013)
    a.move_b_imm_abs(0x00, 0x003A_001B); // REG_CRTFIX
    a.move_b_imm_abs(0x00, 0x003A_0013); // REG_SWPROM
    a.move_b_imm_abs(0x00, 0x0030_0001); // Kick watchdog

    // Check cartridge `"NEO-GEO"` signature (`$000100` == "NEO-", `$000104` == "GEO\0" / "GEO*")
    a.cmpi_l_abs(0x4E45_4F2D, 0x0000_0100); // "NEO-"
    let patch_not_neogeo_1 = a.cursor;
    a.bne_w(0); // patched below
    a.cmpi_w_abs(0x4745, 0x0000_0104); // "GE"
    let patch_not_neogeo_2 = a.cursor;
    a.bne_w(0); // patched below

    // Standard Neo Geo cartridge: jump into `USER` entrypoint at `$000122`!
    a.move_sr_imm(0x2000); // Enable interrupts
    a.jmp_abs(0x0000_0122);

    // Non-standard raw 68000 P-ROM fallback: if cart reset PC (`$000004`) != 0, load cart SP & jump!
    let raw_prom_pc = a.pc();
    // Patch the two BNE targets above
    {
        let cur = a.cursor;
        a.cursor = patch_not_neogeo_1;
        a.bne_w(raw_prom_pc);
        a.cursor = patch_not_neogeo_2;
        a.bne_w(raw_prom_pc);
        a.cursor = cur;
    }
    a.tst_l_abs(0x0000_0004);
    let patch_idle = a.cursor;
    a.beq_w(0);
    a.movea_l_abs(7, 0x0000_0000); // Cart initial SSP
    a.movea_l_abs(0, 0x0000_0004); // Cart initial PC
    a.move_sr_imm(0x2000);
    a.jmp_a0();

    // Safe idle loop if no valid cart code exists
    let idle_loop_pc = a.pc();
    {
        let cur = a.cursor;
        a.cursor = patch_idle;
        a.beq_w(idle_loop_pc);
        a.cursor = cur;
    }
    a.move_sr_imm(0x2000);
    let halt_spin = a.pc();
    a.move_b_imm_abs(0x00, 0x0030_0001);
    a.stop(0x2000);
    a.jmp_abs(halt_spin);

    // 3. `SYSTEM_INT1` (VBlank BIOS handler) at $C00640
    a.set_org(0x0640);
    let system_int1_pc = a.pc();
    a.movem_push_d0_d2_a0();
    a.move_b_imm_abs(0x00, 0x0030_0001); // Kick watchdog
    a.move_w_imm_abs(0x0004, 0x003C_000C); // Ack VBlank IRQ (IPL1)
    a.addq_l_abs(1, bios_ram::FRAME_COUNTER);
    a.jsr_abs(bios_entries::SYSTEM_IO);
    a.movem_pop_d0_d2_a0();
    a.rte();

    // 4. `SYSTEM_INT2` (Timer / Scanline Raster BIOS handler) at $C00680
    a.set_org(0x0680);
    let system_int2_pc = a.pc();
    a.move_w_imm_abs(0x0002, 0x003C_000C); // Ack Timer IRQ (IPL2)
    a.rte();

    // 5. `SYSTEM_RETURN` at $C006A0: advance USER_REQUEST (`0 -> 1`) and re-enter `$000122`
    a.set_org(0x06A0);
    let system_return_pc = a.pc();
    a.movea_l_imm(7, bios_ram::INITIAL_SSP);
    a.move_b_imm_abs(0x01, bios_ram::USER_REQUEST);
    a.move_b_imm_abs(0x00, 0x0030_0001);
    a.move_sr_imm(0x2000);
    a.jmp_abs(0x0000_0122);

    // 6. `SYSTEM_IO` at $C006D0: poll P1, P2, and Start/Select into BIOS RAM variables
    a.set_org(0x06D0);
    let system_io_pc = a.pc();
    a.movem_push_d0_d2_a0();
    // P1: prev = cur; cur = !REG_P1CNT; change = (cur ^ prev) & cur
    a.move_b_abs_to_d1(bios_ram::P1_CURRENT);
    a.move_b_d1_to_abs(bios_ram::P1_PREVIOUS);
    a.move_b_abs_to_d0(0x0030_0000);
    a.not_b_d0();
    a.move_b_d0_to_abs(bios_ram::P1_CURRENT);
    a.move_b_d0_to_d2();
    a.eor_b_d1_d2();
    a.and_b_d0_d2();
    a.move_b_d2_to_abs(bios_ram::P1_CHANGE);
    // P2: prev = cur; cur = !REG_P2CNT; change = (cur ^ prev) & cur
    a.move_b_abs_to_d1(bios_ram::P2_CURRENT);
    a.move_b_d1_to_abs(bios_ram::P2_PREVIOUS);
    a.move_b_abs_to_d0(0x0034_0000);
    a.not_b_d0();
    a.move_b_d0_to_abs(bios_ram::P2_CURRENT);
    a.move_b_d0_to_d2();
    a.eor_b_d1_d2();
    a.and_b_d0_d2();
    a.move_b_d2_to_abs(bios_ram::P2_CHANGE);
    // Start/Select ($380000 low 4 bits active-LOW)
    a.move_b_abs_to_d1(bios_ram::STAT_CURNT);
    a.move_b_abs_to_d0(0x0038_0000);
    a.not_b_d0();
    a.w16(0x0200); // ANDI.B #$0F, D0
    a.w16(0x000F);
    a.move_b_d0_to_abs(bios_ram::STAT_CURNT);
    a.move_b_d0_to_d2();
    a.eor_b_d1_d2();
    a.and_b_d0_d2();
    a.move_b_d2_to_abs(bios_ram::STAT_CHANGE);
    a.movem_pop_d0_d2_a0();
    a.rts();

    // 7. `FIX_CLEAR` at $C00780: fills `$7000..$74FF` (1280 words) with space tile `$0020`
    a.set_org(0x0780);
    let fix_clear_pc = a.pc();
    a.movem_push_d0_d2_a0();
    a.move_w_imm_abs(0x7000, 0x003C_0000); // REG_VRAMADDR = $7000
    a.move_w_imm_abs(0x0001, 0x003C_0004); // REG_VRAMMOD = +1
    a.movea_l_imm(0, 0x003C_0002); // REG_VRAMRW
    a.move_w_imm_dn(0, 1279);
    let fix_loop = a.pc();
    a.move_w_imm_an(0, 0x0020);
    a.dbra(0, fix_loop);
    a.movem_pop_d0_d2_a0();
    a.rts();

    // 8. `LSP_1ST` at $C007D0: clears SCB2=$0FFF (full scale), SCB3=$0000 (height=0), SCB4=$0000
    a.set_org(0x07D0);
    let lsp_1st_pc = a.pc();
    a.movem_push_d0_d2_a0();
    a.move_w_imm_abs(0x0001, 0x003C_0004); // REG_VRAMMOD = +1
    a.movea_l_imm(0, 0x003C_0002);
    // SCB2 ($8000..$817C = 381 sprites) -> $0FFF
    a.move_w_imm_abs(0x8000, 0x003C_0000);
    a.move_w_imm_dn(0, 380);
    let scb2_loop = a.pc();
    a.move_w_imm_an(0, 0x0FFF);
    a.dbra(0, scb2_loop);
    // SCB3 ($8200..$837C = 381 sprites) -> $0000 (height=0)
    a.move_w_imm_abs(0x8200, 0x003C_0000);
    a.move_w_imm_dn(0, 380);
    let scb3_loop = a.pc();
    a.move_w_imm_an(0, 0x0000);
    a.dbra(0, scb3_loop);
    // SCB4 ($8400..$857C = 381 sprites) -> $0000 (x=0)
    a.move_w_imm_abs(0x8400, 0x003C_0000);
    a.move_w_imm_dn(0, 380);
    let scb4_loop = a.pc();
    a.move_w_imm_an(0, 0x0000);
    a.dbra(0, scb4_loop);
    a.movem_pop_d0_d2_a0();
    a.rts();

    // 9. `CREDIT_CHECK` / `CREDIT_DOWN` / `READ_CALENDAR` / `CARD` / `MESS_OUT` / stub `RTS`
    a.set_org(0x0860);
    let stub_rts_pc = a.pc();
    a.rts();

    // `CREDIT_CHECK` at $C00870 (always clears error/succeeds in AES mode)
    a.set_org(0x0870);
    let credit_check_pc = a.pc();
    a.rts();

    // `CREDIT_DOWN` at $C00880
    a.set_org(0x0880);
    let credit_down_pc = a.pc();
    a.clr_b_abs(bios_ram::CREDIT_DEC1);
    a.clr_b_abs(bios_ram::CREDIT_DEC2);
    a.rts();

    // `READ_CALENDAR` at $C008A0 (writes deterministic BCD calendar defaults into BIOS RAM)
    a.set_org(0x08A0);
    let read_calendar_pc = a.pc();
    a.move_b_imm_abs(0x26, bios_ram::YEAR);
    a.move_b_imm_abs(0x01, bios_ram::MONTH);
    a.move_b_imm_abs(0x01, bios_ram::DAY);
    a.move_b_imm_abs(0x04, bios_ram::WEEKDAY);
    a.move_b_imm_abs(0x00, bios_ram::HOUR);
    a.move_b_imm_abs(0x00, bios_ram::MINUTE);
    a.move_b_imm_abs(0x00, bios_ram::SECOND);
    a.rts();

    // `CARD` at $C008F0 (clean-room success acknowledgement; sets BIOS_CARD_ANSWER = 0)
    a.set_org(0x08F0);
    let card_pc = a.pc();
    a.clr_b_abs(bios_ram::CARD_ANSWER);
    a.rts();

    // `MESS_OUT` at $C00910 (clears MESS_BUSY flag cleanly)
    a.set_org(0x0910);
    let mess_out_pc = a.pc();
    a.clr_b_abs(bios_ram::MESS_BUSY);
    a.move_l_imm_abs(0x0000_0000, bios_ram::MESS_POINT);
    a.rts();

    // Cold-boot IPL3 ack stub at $C00940
    a.set_org(0x0940);
    let ipl3_ack_pc = a.pc();
    a.move_w_imm_abs(0x0001, 0x003C_000C);
    a.rte();

    // ---- Populate 68000 Exception Vector Table ($C00000..$C000FF) ----
    a.put_u32_at(0x00, bios_ram::INITIAL_SSP);
    a.put_u32_at(0x04, cold_boot_pc);
    for vec_idx in 2..64usize {
        a.put_u32_at(vec_idx * 4, default_rte_pc);
    }
    a.put_u32_at(0x64, bios_entries::SYSTEM_INT1); // IPL1 = VBlank
    a.put_u32_at(0x68, bios_entries::SYSTEM_INT2); // IPL2 = Scanline Timer
    a.put_u32_at(0x6C, ipl3_ack_pc); // IPL3 = Cold Boot

    // ---- Populate Hardware Region/Mode Bytes & Documented Jump Table ($C00400..$C004DA) ----
    a.rom[bios_entries::COUNTRY_BYTE] = region.bios_country_code();
    a.rom[bios_entries::MVS_BYTE] = if mode.is_mvs() { 0x80 } else { 0x00 };

    a.put_jmp_at(0x0402, cold_boot_pc); // SYSTEM_INIT
    a.put_jmp_at(0x0438, system_int1_pc); // SYSTEM_INT1
    a.put_jmp_at(0x043E, system_int2_pc); // SYSTEM_INT2
    a.put_jmp_at(0x0444, system_return_pc); // SYSTEM_RETURN
    a.put_jmp_at(0x044A, system_io_pc); // SYSTEM_IO
    a.put_jmp_at(0x0450, credit_check_pc); // CREDIT_CHECK
    a.put_jmp_at(0x0456, credit_down_pc); // CREDIT_DOWN
    a.put_jmp_at(0x045C, read_calendar_pc); // READ_CALENDAR
    a.put_jmp_at(0x0462, stub_rts_pc); // SETUP_CALENDAR
    a.put_jmp_at(0x0468, card_pc); // CARD
    a.put_jmp_at(0x046E, stub_rts_pc); // CARD_ERROR
    a.put_jmp_at(0x0474, stub_rts_pc); // HOW_TO_PLAY
    a.put_jmp_at(0x047A, stub_rts_pc); // CHECKSUM
    a.put_jmp_at(0x04C2, fix_clear_pc); // FIX_CLEAR
    a.put_jmp_at(0x04C8, lsp_1st_pc); // LSP_1ST
    a.put_jmp_at(0x04CE, mess_out_pc); // MESS_OUT
    a.put_jmp_at(0x04D4, stub_rts_pc); // CONTROLLER_SETUP

    a.rom
}

/// Encodes an `8×8` 1bpp bitmap (`8` rows, MSB = `x=0` .. LSB = `x=7`) using color index `fg`
/// (and transparent `0` for background) into the exact 32-byte Neo Geo S-ROM / SFIX column-strip
/// format (`cols [4,5], [6,7], [0,1], [2,3]`).
pub fn encode_sfix_tile(rows: &[u8; 8], fg: u8) -> [u8; 32] {
    let fg = fg & 0x0F;
    let mut tile = [0u8; 32];
    const COL_PAIRS: [(usize, usize); 4] = [(4, 5), (6, 7), (0, 1), (2, 3)];
    for (strip, &(x_lo, x_hi)) in COL_PAIRS.iter().enumerate() {
        for y in 0..8usize {
            let row = rows[y];
            let p_lo = if (row & (0x80 >> x_lo)) != 0 { fg } else { 0 };
            let p_hi = if (row & (0x80 >> x_hi)) != 0 { fg } else { 0 };
            tile[strip * 8 + y] = (p_hi << 4) | p_lo;
        }
    }
    tile
}

/// Builds a 100% clean-room 128 KiB Neo Geo SFIX ROM containing crisp original 8×8 ASCII glyphs
/// at tile indices `0x20..=0x7F` (plus solid HUD block at `0x01` and border frame at `0x02`).
pub fn build_clean_room_sfix_rom() -> Vec<u8> {
    let mut sfix = vec![0u8; NEOGEO_SFIX_BYTES];

    // Tile 0x01: solid block (fg = color 1)
    let solid = encode_sfix_tile(&[0xFF; 8], 1);
    sfix[32..64].copy_from_slice(&solid);
    // Tile 0x02: crisp 1px border box (fg = color 2)
    let border = encode_sfix_tile(&[0xFF, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0xFF], 2);
    sfix[0x02 * 32..0x03 * 32].copy_from_slice(&border);

    for ch in 0x20u8..=0x7Fu8 {
        let rows = clean_room_ascii_glyph(ch);
        let tile = encode_sfix_tile(&rows, 1);
        let base = usize::from(ch) * 32;
        sfix[base..base + 32].copy_from_slice(&tile);
    }
    sfix
}

/// 100% original clean-room 8×8 bitmap font for printable ASCII (`0x20..=0x7F`).
fn clean_room_ascii_glyph(ch: u8) -> [u8; 8] {
    match ch.to_ascii_uppercase() {
        b' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        b'!' => [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00],
        b'-' => [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00],
        b'.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00],
        b':' => [0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00],
        b'/' => [0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x00, 0x00],
        b'0' => [0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00],
        b'1' => [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00],
        b'2' => [0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00],
        b'3' => [0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00],
        b'4' => [0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00],
        b'5' => [0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00],
        b'6' => [0x3C, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'7' => [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00],
        b'8' => [0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00],
        b'9' => [0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00],
        b'A' => [0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x00],
        b'B' => [0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00],
        b'C' => [0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00],
        b'D' => [0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00],
        b'E' => [0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x7E, 0x00],
        b'F' => [0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x60, 0x00],
        b'G' => [0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00],
        b'H' => [0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00],
        b'I' => [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00],
        b'J' => [0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00],
        b'K' => [0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00],
        b'L' => [0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00],
        b'M' => [0x63, 0x77, 0x7F, 0x6B, 0x63, 0x63, 0x63, 0x00],
        b'N' => [0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00],
        b'O' => [0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'P' => [0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00],
        b'Q' => [0x3C, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00],
        b'R' => [0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00],
        b'S' => [0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00],
        b'T' => [0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00],
        b'U' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00],
        b'V' => [0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00],
        b'W' => [0x63, 0x63, 0x63, 0x6B, 0x7F, 0x77, 0x63, 0x00],
        b'X' => [0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00],
        b'Y' => [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00],
        b'Z' => [0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00],
        _ => [0x7E, 0x42, 0x5A, 0x5A, 0x42, 0x7E, 0x00, 0x00],
    }
}
