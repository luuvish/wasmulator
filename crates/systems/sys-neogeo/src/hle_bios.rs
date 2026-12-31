// SPDX-License-Identifier: MIT
//! Clean-room SNK Neo Geo HLE System BIOS (`128 KiB`, `$C00000..$C1FFFF`), Clean-Room `8×8`
//! SFIX ASCII font (`128 KiB`), and Clean-Room Z80 `SM1` sound-handshake stub (`256 B`).
//!
//! Strictly ZERO proprietary BIOS bytes or tables: all 68000/Z80 machine code and 8×8 glyph
//! bitmaps are 100% original clean-room implementations of the documented SNK Neo Geo BIOS ABI:
//! - `$C00000..$C0007F`: 68000 Reset & Autovector Exception Table
//! - `$C00400`/`$C00401`: Country code (`0=JP`, `1=US`, `2=EU`) and Machine Mode (`0x00=AES`, `0x80=MVS`)
//! - `$C00402..$C004D4`: Documented BIOS Jump Table (`SYSTEM_INIT`, `SYSTEM_INT1`, `SYSTEM_INT2`,
//!   `SYSTEM_RETURN`, `SYSTEM_IO`, `CREDIT_CHECK`, `CREDIT_DOWN`, `READ_CALENDAR`, `CARD`,
//!   `FIX_CLEAR`, `LSP_1ST`, `MESS_OUT`, etc.)
//! - Clean-room cold-boot setup: hardware init, region Soft-DIP default copy (`$116/$11A/$11E` ->
//!   `$10FD84..$10FD93`), authentic Work RAM BIOS variables (`$10FD80..$10FE8B`), cartridge
//!   `"NEO-GEO"` detection, vector overlay swap (`$3A0013`), `SYSTEM_RETURN` state machine
//!   (`0 -> 1/2 -> 2`), MVS coin/credit & `PLAYER_START` dispatch, `MESS_OUT` command-stream
//!   interpreter, and live `μPD4990A` RTC reads in `READ_CALENDAR`.

use alloc::vec;
use alloc::vec::Vec;

use crate::profile::{NeoGeoMachineMode, NeoGeoRegion, NEOGEO_BIOS_BYTES};

/// Standard BIOS SFIX ROM size (`128 KiB` = `4096` `8×8` tiles × 32 bytes).
pub const NEOGEO_SFIX_BYTES: usize = 128 * 1024;

/// Clean-room Z80 `SM1` handshake stub ROM size (`256` bytes, mirrored over `$0000..$F7FF` when
/// board `REG_BRDFIX` is active or no cartridge M-ROM is mounted).
pub const NEOGEO_SM1_BYTES: usize = 256;

/// Documented Neo Geo BIOS Work RAM variable addresses (`$10FD80..$10FE9F`).
pub mod bios_ram {
    pub const INITIAL_SSP: u32 = 0x0010_F300;
    pub const SYSTEM_MODE: u32 = 0x0010_FD80;
    pub const MVS_FLAG: u32 = 0x0010_FD82;
    pub const COUNTRY_CODE: u32 = 0x0010_FD83;
    pub const GAME_DIP_BASE: u32 = 0x0010_FD84;
    pub const P1_STATUS: u32 = 0x0010_FD94;
    pub const P1_PREVIOUS: u32 = 0x0010_FD95;
    pub const P1_CURRENT: u32 = 0x0010_FD96;
    pub const P1_CHANGE: u32 = 0x0010_FD97;
    pub const P1_REPEAT: u32 = 0x0010_FD98;
    pub const P1_TIMER: u32 = 0x0010_FD99;
    pub const P2_STATUS: u32 = 0x0010_FD9A;
    pub const P2_PREVIOUS: u32 = 0x0010_FD9B;
    pub const P2_CURRENT: u32 = 0x0010_FD9C;
    pub const P2_CHANGE: u32 = 0x0010_FD9D;
    pub const P2_REPEAT: u32 = 0x0010_FD9E;
    pub const P2_TIMER: u32 = 0x0010_FD9F;
    pub const STAT_CURNT: u32 = 0x0010_FDAC;
    pub const STAT_CHANGE: u32 = 0x0010_FDAD;
    pub const USER_REQUEST: u32 = 0x0010_FDAE;
    pub const USER_MODE: u32 = 0x0010_FDAF;
    pub const CREDIT_DEC1: u32 = 0x0010_FDB0;
    pub const CREDIT_DEC2: u32 = 0x0010_FDB1;
    pub const CREDIT_DEC3: u32 = 0x0010_FDB2;
    pub const CREDIT_DEC4: u32 = 0x0010_FDB3;
    pub const START_FLAG: u32 = 0x0010_FDB4;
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
    pub const MESS_BUFFER: u32 = 0x0010_FE00;
    pub const MESS_BUFFER_END: u32 = 0x0010_FE80;
    pub const FRAME_COUNTER: u32 = 0x0010_FE88;
    pub const COIN_PREV: u32 = 0x0010_FE90;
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

    fn emit_branch_placeholder(&mut self, opcode: u16) -> usize {
        let pos = self.cursor;
        self.w16(opcode);
        self.w16(0);
        pos
    }

    fn patch_branch(&mut self, pos: usize, target_pc: u32) {
        let disp_base = bios_entries::BASE + (pos + 2) as u32;
        let disp = target_pc.wrapping_sub(disp_base) as i16;
        let [hi, lo] = (disp as u16).to_be_bytes();
        self.rom[pos + 2] = hi;
        self.rom[pos + 3] = lo;
    }

    fn bra_placeholder(&mut self) -> usize {
        self.emit_branch_placeholder(0x6000)
    }

    fn bne_placeholder(&mut self) -> usize {
        self.emit_branch_placeholder(0x6600)
    }

    fn beq_placeholder(&mut self) -> usize {
        self.emit_branch_placeholder(0x6700)
    }

    fn bls_placeholder(&mut self) -> usize {
        self.emit_branch_placeholder(0x6300)
    }

    fn bcc_placeholder(&mut self) -> usize {
        self.emit_branch_placeholder(0x6400)
    }

    fn bcs_placeholder(&mut self) -> usize {
        self.emit_branch_placeholder(0x6500)
    }

    fn bhi_placeholder(&mut self) -> usize {
        self.emit_branch_placeholder(0x6200)
    }

    fn bra_w(&mut self, target_pc: u32) {
        self.w16(0x6000);
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn bsr_w(&mut self, target_pc: u32) {
        self.w16(0x6100);
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn bsr_placeholder(&mut self) -> usize {
        self.emit_branch_placeholder(0x6100)
    }

    fn move_sr_imm(&mut self, sr: u16) {
        self.w16(0x46FC);
        self.w16(sr);
    }

    fn andi_ccr(&mut self, imm: u8) {
        self.w16(0x023C);
        self.w16(u16::from(imm));
    }

    fn moveq(&mut self, dn: u16, imm: i8) {
        self.w16(0x7000 | ((dn & 7) << 9) | u16::from(imm as u8));
    }

    fn movea_l_imm(&mut self, an: u16, imm: u32) {
        self.w16(0x207C | ((an & 7) << 9));
        self.w32(imm);
    }

    fn movea_l_abs(&mut self, an: u16, src: u32) {
        self.w16(0x2079 | ((an & 7) << 9));
        self.w32(src);
    }

    fn movea_l_dn(&mut self, dn: u16, an: u16) {
        self.w16(0x2040 | ((an & 7) << 9) | (dn & 7));
    }

    fn movea_l_an(&mut self, src_an: u16, dst_an: u16) {
        self.w16(0x2048 | ((dst_an & 7) << 9) | (src_an & 7));
    }

    fn movea_l_ind(&mut self, src_an: u16, dst_an: u16) {
        self.w16(0x2050 | ((dst_an & 7) << 9) | (src_an & 7));
    }

    fn movea_l_post(&mut self, src_an: u16, dst_an: u16) {
        self.w16(0x2058 | ((dst_an & 7) << 9) | (src_an & 7));
    }

    fn move_l_an_to_dn(&mut self, an: u16, dn: u16) {
        self.w16(0x2008 | ((dn & 7) << 9) | (an & 7));
    }

    fn move_l_abs_to_dn(&mut self, src: u32, dn: u16) {
        self.w16(0x2039 | ((dn & 7) << 9));
        self.w32(src);
    }

    fn move_l_push_an(&mut self, an: u16) {
        self.w16(0x2F08 | (an & 7)); // MOVE.L An, -(A7)
    }

    fn move_l_pop_an(&mut self, an: u16) {
        self.w16(0x205F | ((an & 7) << 9)); // MOVEA.L (A7)+, An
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

    fn move_b_abs_to_dn(&mut self, src: u32, dn: u16) {
        self.w16(0x1039 | ((dn & 7) << 9));
        self.w32(src);
    }

    fn move_b_dn_to_abs(&mut self, dn: u16, dst: u32) {
        self.w16(0x13C0 | (dn & 7));
        self.w32(dst);
    }

    fn move_b_dn_to_dm(&mut self, src: u16, dst: u16) {
        self.w16(0x1000 | ((dst & 7) << 9) | (src & 7));
    }

    fn move_b_post_to_post(&mut self, src_an: u16, dst_an: u16) {
        self.w16(0x10D8 | ((dst_an & 7) << 9) | (src_an & 7));
    }

    fn move_b_post_to_dn(&mut self, src_an: u16, dn: u16) {
        self.w16(0x1018 | ((dn & 7) << 9) | (src_an & 7));
    }

    fn move_b_dn_to_post(&mut self, dn: u16, dst_an: u16) {
        self.w16(0x10C0 | ((dst_an & 7) << 9) | (dn & 7));
    }

    fn move_w_dn_to_dm(&mut self, src: u16, dst: u16) {
        self.w16(0x3000 | ((dst & 7) << 9) | (src & 7));
    }

    fn move_w_post_to_dn(&mut self, src_an: u16, dn: u16) {
        self.w16(0x3018 | ((dn & 7) << 9) | (src_an & 7));
    }

    fn move_w_post_to_abs(&mut self, src_an: u16, dst: u32) {
        self.w16(0x33D8 | (src_an & 7));
        self.w32(dst);
    }

    fn move_w_dn_to_abs(&mut self, dn: u16, dst: u32) {
        self.w16(0x33C0 | (dn & 7));
        self.w32(dst);
    }

    fn move_w_dn_to_ind(&mut self, dn: u16, an: u16) {
        self.w16(0x3080 | ((an & 7) << 9) | (dn & 7));
    }

    fn move_w_imm_dn(&mut self, dn: u16, imm: u16) {
        self.w16(0x303C | ((dn & 7) << 9));
        self.w16(imm);
    }

    fn move_w_imm_an(&mut self, an: u16, imm: u16) {
        self.w16(0x30BC | ((an & 7) << 9));
        self.w16(imm);
    }

    fn not_b_dn(&mut self, dn: u16) {
        self.w16(0x4600 | (dn & 7));
    }

    fn eor_b_dn_dm(&mut self, src: u16, dst: u16) {
        self.w16(0xB100 | ((src & 7) << 9) | (dst & 7));
    }

    fn and_b_dn_dm(&mut self, src: u16, dst: u16) {
        self.w16(0xC000 | ((dst & 7) << 9) | (src & 7));
    }

    fn andi_b_dn(&mut self, imm: u8, dn: u16) {
        self.w16(0x0200 | (dn & 7));
        self.w16(u16::from(imm));
    }

    fn andi_w_dn(&mut self, imm: u16, dn: u16) {
        self.w16(0x0240 | (dn & 7));
        self.w16(imm);
    }

    fn or_w_dn_dm(&mut self, src: u16, dst: u16) {
        self.w16(0x8040 | ((dst & 7) << 9) | (src & 7));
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

    fn addq_w_dn(&mut self, imm: u16, dn: u16) {
        self.w16(0x5040 | ((imm & 7) << 9) | (dn & 7));
    }

    fn subq_w_dn(&mut self, imm: u16, dn: u16) {
        self.w16(0x5140 | ((imm & 7) << 9) | (dn & 7));
    }

    fn subq_b_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5139 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn addq_l_an(&mut self, imm: u16, an: u16) {
        self.w16(0x5088 | ((imm & 7) << 9) | (an & 7));
    }

    fn adda_w_imm(&mut self, imm: u16, an: u16) {
        self.w16(0xD0FC | ((an & 7) << 9));
        self.w16(imm);
    }

    fn adda_l_dn(&mut self, dn: u16, an: u16) {
        self.w16(0xD1C0 | ((an & 7) << 9) | (dn & 7));
    }

    fn lsl_b_imm(&mut self, count: u16, dn: u16) {
        self.w16(0xE108 | ((count & 7) << 9) | (dn & 7));
    }

    fn lsr_b_imm(&mut self, count: u16, dn: u16) {
        self.w16(0xE008 | ((count & 7) << 9) | (dn & 7));
    }

    fn lsl_w_imm(&mut self, count: u16, dn: u16) {
        self.w16(0xE148 | ((count & 7) << 9) | (dn & 7));
    }

    fn roxr_b_1(&mut self, dn: u16) {
        self.w16(0xE210 | (dn & 7));
    }

    fn abcd_dn(&mut self, src_dy: u16, dst_dx: u16) {
        self.w16(0xC100 | ((dst_dx & 7) << 9) | (src_dy & 7));
    }

    fn sbcd_dn(&mut self, src_dy: u16, dst_dx: u16) {
        self.w16(0x8100 | ((dst_dx & 7) << 9) | (src_dy & 7));
    }

    fn cmpi_b_abs(&mut self, imm: u8, addr: u32) {
        self.w16(0x0C39);
        self.w16(u16::from(imm));
        self.w32(addr);
    }

    fn cmpi_b_dn(&mut self, imm: u8, dn: u16) {
        self.w16(0x0C00 | (dn & 7));
        self.w16(u16::from(imm));
    }

    fn cmpi_w_dn(&mut self, imm: u16, dn: u16) {
        self.w16(0x0C40 | (dn & 7));
        self.w16(imm);
    }

    fn cmpi_l_dn(&mut self, imm: u32, dn: u16) {
        self.w16(0x0C80 | (dn & 7));
        self.w32(imm);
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

    fn cmp_b_dn_dm(&mut self, src: u16, dst: u16) {
        // CMP.B src, dst -> computes dst - src
        self.w16(0xB000 | ((dst & 7) << 9) | (src & 7));
    }

    fn cmp_w_dn_dm(&mut self, src: u16, dst: u16) {
        // CMP.W src, dst -> computes dst - src
        self.w16(0xB040 | ((dst & 7) << 9) | (src & 7));
    }

    fn cmpa_l_an(&mut self, src_an: u16, dst_an: u16) {
        // CMPA.L src_an, dst_an -> computes dst_an - src_an
        self.w16(0xB1C8 | ((dst_an & 7) << 9) | (src_an & 7));
    }

    fn cmpa_l_imm(&mut self, imm: u32, dst_an: u16) {
        self.w16(0xB1FC | ((dst_an & 7) << 9));
        self.w32(imm);
    }

    fn tst_b_abs(&mut self, addr: u32) {
        self.w16(0x4A39);
        self.w32(addr);
    }

    fn tst_l_abs(&mut self, addr: u32) {
        self.w16(0x4AB9);
        self.w32(addr);
    }

    fn tst_b_dn(&mut self, dn: u16) {
        self.w16(0x4A00 | (dn & 7));
    }

    fn tst_w_dn(&mut self, dn: u16) {
        self.w16(0x4A40 | (dn & 7));
    }

    fn btst_imm_abs(&mut self, bit: u8, addr: u32) {
        self.w16(0x0839);
        self.w16(u16::from(bit));
        self.w32(addr);
    }

    fn btst_imm_dn(&mut self, bit: u8, dn: u16) {
        self.w16(0x0800 | (dn & 7));
        self.w16(u16::from(bit));
    }

    fn bset_imm_dn(&mut self, bit: u8, dn: u16) {
        self.w16(0x08C0 | (dn & 7));
        self.w16(u16::from(bit));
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

    fn dbra(&mut self, dn: u16, target_pc: u32) {
        self.w16(0x51C8 | (dn & 7));
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn movem_push_all(&mut self) {
        // Save D0-D7/A0-A6 (`0xFFFE`)
        self.w16(0x48E7);
        self.w16(0xFFFE);
    }

    fn movem_pop_all(&mut self) {
        // Restore D0-D7/A0-A6 (`0x7FFF`)
        self.w16(0x4CDF);
        self.w16(0x7FFF);
    }

    fn movem_push_d0_d2_a0(&mut self) {
        // Save D0, D1, D2, A0 (`0xE080`)
        self.w16(0x48E7);
        self.w16(0xE080);
    }

    fn movem_pop_d0_d2_a0(&mut self) {
        // Restore D0, D1, D2, A0 (`0x0107`)
        self.w16(0x4CDF);
        self.w16(0x0107);
    }

    fn movem_push_d0_d1(&mut self) {
        // Save D0, D1 (`0xC000`)
        self.w16(0x48E7);
        self.w16(0xC000);
    }

    fn movem_pop_d0_d1(&mut self) {
        // Restore D0, D1 (`0x0003`)
        self.w16(0x4CDF);
        self.w16(0x0003);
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

/// Helper emitting controller poll + auto-repeat update into `BiosAsm` for P1 or P2.
///
/// Exploits the documented 6-byte BIOS controller block layout:
/// `+0 = STATUS`, `+1 = PREVIOUS`, `+2 = CURRENT`, `+3 = CHANGE`, `+4 = REPEAT`, `+5 = TIMER`.
fn emit_poll_controller(a: &mut BiosAsm, io_addr: u32, status_addr: u32) {
    let prev_addr = status_addr + 1;
    let cur_addr = status_addr + 2;
    let change_addr = status_addr + 3;
    let repeat_addr = status_addr + 4;
    let timer_addr = status_addr + 5;
    // Mark controller present (normal 1-player joystick = 0x01).
    a.move_b_imm_abs(0x01, status_addr);
    // prev = cur; cur = !REG_PxCNT; change = (cur ^ prev) & cur
    a.move_b_abs_to_dn(cur_addr, 1); // D1 = prev
    a.move_b_dn_to_abs(1, prev_addr);
    a.move_b_abs_to_dn(io_addr, 0); // D0 = raw active-LOW
    a.not_b_dn(0); // D0 = cur (active-HIGH)
    a.move_b_dn_to_abs(0, cur_addr);
    a.move_b_dn_to_dm(0, 2); // D2 = cur
    a.eor_b_dn_dm(1, 2); // D2 = cur ^ prev
    a.and_b_dn_dm(0, 2); // D2 = change
    a.move_b_dn_to_abs(2, change_addr);

    // Auto-repeat (`BIOS_PxREPEAT` / `BIOS_PxTIMER`):
    // - If cur != prev: repeat = change, timer = 16
    // - Else if cur == 0: repeat = 0
    // - Else: timer -= 1; if timer == 0 { repeat = cur; timer = 4 } else { repeat = 0 }
    a.cmp_b_dn_dm(1, 0); // cur - prev
    let br_same = a.beq_placeholder();
    // Changed:
    a.move_b_dn_to_abs(2, repeat_addr);
    a.move_b_imm_abs(16, timer_addr);
    let br_done_1 = a.bra_placeholder();

    // Same state:
    let same_pc = a.pc();
    a.patch_branch(br_same, same_pc);
    a.tst_b_dn(0);
    let br_held = a.bne_placeholder();
    // Released (nothing held):
    a.clr_b_abs(repeat_addr);
    let br_done_2 = a.bra_placeholder();

    // Held continuously:
    let held_pc = a.pc();
    a.patch_branch(br_held, held_pc);
    a.subq_b_abs(1, timer_addr);
    let br_fire = a.beq_placeholder();
    a.clr_b_abs(repeat_addr);
    let br_done_3 = a.bra_placeholder();

    let fire_pc = a.pc();
    a.patch_branch(br_fire, fire_pc);
    a.move_b_dn_to_abs(0, repeat_addr);
    a.move_b_imm_abs(4, timer_addr);

    let done_pc = a.pc();
    a.patch_branch(br_done_1, done_pc);
    a.patch_branch(br_done_2, done_pc);
    a.patch_branch(br_done_3, done_pc);
}

/// Emits a 4-bit serial command + strobe sequence to `μPD4990A` (`$380051`).
fn emit_rtc_send_cmd(a: &mut BiosAsm, cmd: u8) {
    for bit in 0..4u8 {
        let d = (cmd >> bit) & 1;
        a.move_b_imm_abs(d, 0x0038_0051);
        a.move_b_imm_abs(d | 0x02, 0x0038_0051); // CLK rising
        a.move_b_imm_abs(d, 0x0038_0051); // CLK falling
    }
    a.move_b_imm_abs(0x04, 0x0038_0051); // STB rising
    a.move_b_imm_abs(0x00, 0x0038_0051); // STB falling
}

/// Builds a 100% clean-room 128 KiB SNK Neo Geo HLE BIOS ROM image for `mode` & `region`.
///
/// Zero proprietary bytes: assembles original 68000 machine code implementing the documented
/// BIOS vectors, `$C00400..$C004D4` jump table, hardware init, Soft-DIP default loading,
/// Fix/LSPC2 clear routines, input polling + auto-repeat (`SYSTEM_IO`), MVS coin/credit +
/// `PLAYER_START` dispatch, `SYSTEM_RETURN` state machine, `MESS_OUT` interpreter, and live
/// `μPD4990A` RTC reads (`READ_CALENDAR`).
pub fn build_clean_room_hle_bios(mode: NeoGeoMachineMode, region: NeoGeoRegion) -> Vec<u8> {
    let mut a = BiosAsm::new();
    // Fill unused ROM space with NOP (`0x4E71`) words so runaway execution stays safe.
    for chunk in a.rom.chunks_exact_mut(2) {
        chunk[0] = 0x4E;
        chunk[1] = 0x71;
    }

    // ---- Assemble clean-room routines sequentially starting at $C004F0 ----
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
    a.move_b_imm_abs(0x00, bios_ram::USER_MODE);
    a.move_b_imm_abs(0x01, bios_ram::P1_STATUS);
    a.move_b_imm_abs(0x01, bios_ram::P2_STATUS);
    a.move_b_imm_abs(0x00, bios_ram::CARD_ANSWER);
    a.move_l_imm_abs(bios_ram::MESS_BUFFER, bios_ram::MESS_POINT);
    a.move_b_imm_abs(0x00, bios_ram::MESS_BUSY);

    // Call FIX_CLEAR and LSP_1ST
    a.jsr_abs(bios_entries::FIX_CLEAR);
    a.jsr_abs(bios_entries::LSP_1ST);

    // Switch Fix layer to Cart S-ROM ($3A001B) and switch 68k vector table to Cart P-ROM ($3A0013)
    a.move_b_imm_abs(0x00, 0x003A_001B); // REG_CRTFIX
    a.move_b_imm_abs(0x00, 0x003A_0013); // REG_SWPROM
    a.move_b_imm_abs(0x00, 0x0030_0001); // Kick watchdog

    // Check cartridge `"NEO-GEO"` signature (`$000100` == "NEO-", `$000104` == "GE")
    a.cmpi_l_abs(0x4E45_4F2D, 0x0000_0100); // "NEO-"
    let patch_not_neogeo_1 = a.bne_placeholder();
    a.cmpi_w_abs(0x4745, 0x0000_0104); // "GE"
    let patch_not_neogeo_2 = a.bne_placeholder();

    // Copy region Soft-DIP defaults from cart header (`$116` JP, `$11A` US, `$11E` EU)
    // into `BIOS_GAME_DIP` (`$10FD84..$10FD93`):
    // - 16-byte game title at +0x00..+0x0F (skipped)
    // - 6 raw special-setting bytes at +0x10..+0x15 -> GAME_DIP[0..6]
    // - 10 option bytes at +0x16..+0x1F -> upper nibble (`>> 4`) -> GAME_DIP[6..16]
    a.moveq(0, 0);
    a.move_b_abs_to_dn(bios_ram::COUNTRY_CODE, 0);
    a.cmpi_b_dn(2, 0);
    let br_country_ok = a.bls_placeholder();
    a.moveq(0, 1); // Fallback to US ($11A) if invalid
    let country_ok_pc = a.pc();
    a.patch_branch(br_country_ok, country_ok_pc);
    a.lsl_w_imm(2, 0); // D0 = country * 4
    a.movea_l_imm(0, 0x0000_0116);
    a.adda_l_dn(0, 0); // A0 = $116 + country * 4
    a.movea_l_ind(0, 0); // A0 = *(u32*)A0 (pointer to Soft-DIP table)
    a.cmpa_l_imm(0x0000_0000, 0);
    let br_skip_dip_1 = a.beq_placeholder();
    a.cmpa_l_imm(0x0030_0000, 0);
    let br_skip_dip_2 = a.bcc_placeholder();
    a.adda_w_imm(16, 0); // Skip 16-byte ASCII title
    a.movea_l_imm(1, bios_ram::GAME_DIP_BASE);
    a.move_w_imm_dn(1, 5); // 6 raw bytes (2 special words + 2 special bytes)
    let dip_raw_loop = a.pc();
    a.move_b_post_to_post(0, 1);
    a.dbra(1, dip_raw_loop);
    a.move_w_imm_dn(1, 9); // 10 option bytes (high nibble = default choice index)
    let dip_opt_loop = a.pc();
    a.move_b_post_to_dn(0, 2);
    a.lsr_b_imm(4, 2);
    a.move_b_dn_to_post(2, 1);
    a.dbra(1, dip_opt_loop);
    let dip_done_pc = a.pc();
    a.patch_branch(br_skip_dip_1, dip_done_pc);
    a.patch_branch(br_skip_dip_2, dip_done_pc);

    // Standard Neo Geo cartridge: jump into `USER` entrypoint at `$000122`!
    a.move_sr_imm(0x2000); // Enable interrupts
    a.jmp_abs(0x0000_0122);

    // Non-standard raw 68000 P-ROM fallback: if cart reset PC (`$000004`) != 0, load cart SP & jump!
    let raw_prom_pc = a.pc();
    a.patch_branch(patch_not_neogeo_1, raw_prom_pc);
    a.patch_branch(patch_not_neogeo_2, raw_prom_pc);
    a.tst_l_abs(0x0000_0004);
    let patch_idle = a.beq_placeholder();
    a.movea_l_abs(7, 0x0000_0000); // Cart initial SSP
    a.movea_l_abs(0, 0x0000_0004); // Cart initial PC
    a.move_sr_imm(0x2000);
    a.jmp_a0();

    // Safe idle loop if no valid cart code exists
    let idle_loop_pc = a.pc();
    a.patch_branch(patch_idle, idle_loop_pc);
    a.move_sr_imm(0x2000);
    let halt_spin = a.pc();
    a.move_b_imm_abs(0x00, 0x0030_0001);
    a.stop(0x2000);
    a.jmp_abs(halt_spin);

    // 3. `SYSTEM_INT1` (VBlank BIOS handler)
    let system_int1_pc = a.pc();
    a.movem_push_all();
    a.move_b_imm_abs(0x00, 0x0030_0001); // Kick watchdog
    a.move_w_imm_abs(0x0004, 0x003C_000C); // Ack VBlank IRQ (IPL1)
    a.addq_l_abs(1, bios_ram::FRAME_COUNTER); // Increment `$10FE88`
    a.jsr_abs(bios_entries::MESS_OUT); // Flush queued messages if !MESS_BUSY
    a.jsr_abs(bios_entries::SYSTEM_IO); // Poll controllers, coins & Start
    a.movem_pop_all();
    a.rte();

    // 4. `SYSTEM_INT2` (Timer / Scanline Raster BIOS handler)
    let system_int2_pc = a.pc();
    a.move_w_imm_abs(0x0002, 0x003C_000C); // Ack Timer IRQ (IPL2)
    a.rte();

    // 5. `SYSTEM_RETURN`: authentic state machine:
    //    `0` -> `1` (USER_MODE=0) if cart `$000114 == 1`, else `2` (USER_MODE=1)
    //    `1` -> `2` (USER_MODE=1)
    //    `>= 2` -> `2` (USER_MODE=1)
    let system_return_pc = a.pc();
    a.movea_l_imm(7, bios_ram::INITIAL_SSP);
    a.move_b_imm_abs(0x00, 0x0030_0001); // Kick watchdog
    a.move_b_abs_to_dn(bios_ram::USER_REQUEST, 0);
    a.tst_b_dn(0);
    let br_not_req0 = a.bne_placeholder();
    // USER_REQUEST == 0: check cart eye-catcher flag at `$000114`
    a.cmpi_b_abs(0x01, 0x0000_0114);
    let br_no_custom_eye = a.bne_placeholder();
    a.move_b_imm_abs(0x01, bios_ram::USER_REQUEST);
    a.move_b_imm_abs(0x00, bios_ram::USER_MODE);
    let br_enter_user = a.bra_placeholder();

    let to_req2_pc = a.pc();
    a.patch_branch(br_not_req0, to_req2_pc);
    a.patch_branch(br_no_custom_eye, to_req2_pc);
    a.move_b_imm_abs(0x02, bios_ram::USER_REQUEST);
    a.move_b_imm_abs(0x01, bios_ram::USER_MODE);

    let enter_user_pc = a.pc();
    a.patch_branch(br_enter_user, enter_user_pc);
    a.move_sr_imm(0x2000);
    a.jmp_abs(0x0000_0122);

    // 6. `SYSTEM_IO`: poll P1/P2 (with auto-repeat), Start/Select, MVS coin edges (`COIN_SOUND`
    //    + BCD credit increment), and `PLAYER_START` (`$000128`) while `USER_MODE == 1`.
    let system_io_pc = a.pc();
    a.movem_push_all();

    emit_poll_controller(&mut a, 0x0030_0000, bios_ram::P1_STATUS);
    emit_poll_controller(&mut a, 0x0034_0000, bios_ram::P2_STATUS);

    // Start/Select ($380000 low 4 bits active-LOW)
    a.move_b_abs_to_dn(bios_ram::STAT_CURNT, 1);
    a.move_b_abs_to_dn(0x0038_0000, 0);
    a.not_b_dn(0);
    a.andi_b_dn(0x0F, 0);
    a.move_b_dn_to_abs(0, bios_ram::STAT_CURNT);
    a.move_b_dn_to_dm(0, 2);
    a.eor_b_dn_dm(1, 2);
    a.and_b_dn_dm(0, 2);
    a.move_b_dn_to_abs(2, bios_ram::STAT_CHANGE);

    // MVS Coin 1 / Coin 2 / Service edge detection ($320001 low 3 bits active-LOW)
    a.btst_imm_abs(7, bios_ram::MVS_FLAG);
    let br_not_mvs_coin = a.beq_placeholder();
    a.move_b_abs_to_dn(bios_ram::COIN_PREV, 1); // D1 = prev coins
    a.move_b_abs_to_dn(0x0032_0001, 0); // REG_STATUS_A
    a.not_b_dn(0);
    a.andi_b_dn(0x07, 0); // bits 0=Coin1, 1=Coin2, 2=Service
    a.move_b_dn_to_abs(0, bios_ram::COIN_PREV);
    a.move_b_dn_to_dm(0, 2);
    a.eor_b_dn_dm(1, 2);
    a.and_b_dn_dm(0, 2); // D2 = rising coin edges
    a.tst_b_dn(2);
    let br_no_coin_edge = a.beq_placeholder();

    // Coin 1 (bit 0) or Service (bit 2) -> BCD increment MVS_CREDITS_P1 ($D00034)
    a.move_b_dn_to_dm(2, 3);
    a.andi_b_dn(0x05, 3);
    let br_skip_c1 = a.beq_placeholder();
    a.move_b_imm_abs(0x00, 0x003A_001D); // REG_SRAMUNLOCK
    a.move_b_abs_to_dn(bios_ram::MVS_CREDITS_P1, 3);
    a.cmpi_b_dn(0x99, 3);
    let br_c1_cap = a.bcc_placeholder();
    a.moveq(4, 1);
    a.andi_ccr(0xEF); // Clear X flag
    a.abcd_dn(4, 3);
    a.move_b_dn_to_abs(3, bios_ram::MVS_CREDITS_P1);
    let c1_cap_pc = a.pc();
    a.patch_branch(br_c1_cap, c1_cap_pc);
    a.move_b_imm_abs(0x00, 0x003A_000D); // REG_SRAMLOCK
    let skip_c1_pc = a.pc();
    a.patch_branch(br_skip_c1, skip_c1_pc);

    // Coin 2 (bit 1) -> BCD increment MVS_CREDITS_P2 ($D00035)
    a.btst_imm_dn(1, 2);
    let br_skip_c2 = a.beq_placeholder();
    a.move_b_imm_abs(0x00, 0x003A_001D); // REG_SRAMUNLOCK
    a.move_b_abs_to_dn(bios_ram::MVS_CREDITS_P2, 3);
    a.cmpi_b_dn(0x99, 3);
    let br_c2_cap = a.bcc_placeholder();
    a.moveq(4, 1);
    a.andi_ccr(0xEF); // Clear X flag
    a.abcd_dn(4, 3);
    a.move_b_dn_to_abs(3, bios_ram::MVS_CREDITS_P2);
    let c2_cap_pc = a.pc();
    a.patch_branch(br_c2_cap, c2_cap_pc);
    a.move_b_imm_abs(0x00, 0x003A_000D); // REG_SRAMLOCK
    let skip_c2_pc = a.pc();
    a.patch_branch(br_skip_c2, skip_c2_pc);

    // Dispatch cartridge COIN_SOUND ($000134) if valid NEO-GEO header present
    a.cmpi_l_abs(0x4E45_4F2D, 0x0000_0100);
    let br_skip_coinsnd = a.bne_placeholder();
    a.jsr_abs(0x0000_0134);
    let coin_done_pc = a.pc();
    a.patch_branch(br_not_mvs_coin, coin_done_pc);
    a.patch_branch(br_no_coin_edge, coin_done_pc);
    a.patch_branch(br_skip_coinsnd, coin_done_pc);

    // Dispatch PLAYER_START ($000128) with BIOS_START_FLAG ($10FDB4) on Start while USER_MODE == 1
    a.cmpi_b_abs(0x01, bios_ram::USER_MODE);
    let br_not_title = a.bne_placeholder();
    a.move_b_abs_to_dn(bios_ram::STAT_CHANGE, 0);
    a.moveq(2, 0); // D2 = BIOS_START_FLAG (bit 0 = P1, bit 1 = P2)
    a.btst_imm_dn(0, 0);
    let br_no_p1s = a.beq_placeholder();
    a.bset_imm_dn(0, 2);
    let p1s_done_pc = a.pc();
    a.patch_branch(br_no_p1s, p1s_done_pc);
    a.btst_imm_dn(2, 0);
    let br_no_p2s = a.beq_placeholder();
    a.bset_imm_dn(1, 2);
    let p2s_done_pc = a.pc();
    a.patch_branch(br_no_p2s, p2s_done_pc);

    a.tst_b_dn(2);
    let br_no_start = a.beq_placeholder();
    a.cmpi_l_abs(0x4E45_4F2D, 0x0000_0100);
    let br_no_hdr_start = a.bne_placeholder();

    // On MVS (non-Free-Play), gate Start on having credits available
    a.btst_imm_abs(7, bios_ram::MVS_FLAG);
    let br_start_aes = a.beq_placeholder();
    a.btst_imm_abs(6, 0x0030_0001); // DIP 7 (bit 6 active-LOW) = Free Play
    let br_start_free = a.beq_placeholder();
    // Check P1 credit if P1 Start pressed
    a.btst_imm_dn(0, 2);
    let br_chk_p2_cred = a.beq_placeholder();
    a.tst_b_abs(bios_ram::MVS_CREDITS_P1);
    let br_p1_has_cred = a.bne_placeholder();
    a.andi_b_dn(0xFE, 2);
    let chk_p2_cred_pc = a.pc();
    a.patch_branch(br_chk_p2_cred, chk_p2_cred_pc);
    a.patch_branch(br_p1_has_cred, chk_p2_cred_pc);
    // Check P2 credit (P2 chute or shared P1 chute) if P2 Start pressed
    a.btst_imm_dn(1, 2);
    let br_after_cred_chk = a.beq_placeholder();
    a.tst_b_abs(bios_ram::MVS_CREDITS_P2);
    let br_p2_has_cred = a.bne_placeholder();
    a.tst_b_abs(bios_ram::MVS_CREDITS_P1);
    let br_p2_shared_cred = a.bne_placeholder();
    a.andi_b_dn(0xFD, 2);

    let call_start_pc = a.pc();
    a.patch_branch(br_start_aes, call_start_pc);
    a.patch_branch(br_start_free, call_start_pc);
    a.patch_branch(br_after_cred_chk, call_start_pc);
    a.patch_branch(br_p2_has_cred, call_start_pc);
    a.patch_branch(br_p2_shared_cred, call_start_pc);
    a.tst_b_dn(2);
    let br_start_blocked = a.beq_placeholder();
    a.move_b_dn_to_abs(2, bios_ram::START_FLAG);
    a.jsr_abs(0x0000_0128); // PLAYER_START

    let io_done_pc = a.pc();
    a.patch_branch(br_not_title, io_done_pc);
    a.patch_branch(br_no_start, io_done_pc);
    a.patch_branch(br_no_hdr_start, io_done_pc);
    a.patch_branch(br_start_blocked, io_done_pc);

    a.movem_pop_all();
    a.rts();

    // 7. `FIX_CLEAR`: fills overscan col 0 (`$7000..$701F`) with `$0020`, visible cols 1..=38
    //    (`$7020..$74DF`, 1216 words) with `$00FF`, and overscan col 39 (`$74E0..$74FF`) with `$0020`.
    let fix_clear_pc = a.pc();
    a.movem_push_d0_d2_a0();
    a.move_w_imm_abs(0x7000, 0x003C_0000); // REG_VRAMADDR = $7000
    a.move_w_imm_abs(0x0001, 0x003C_0004); // REG_VRAMMOD = +1
    a.movea_l_imm(0, 0x003C_0002); // REG_VRAMRW
                                   // Col 0: 32 words of $0020
    a.move_w_imm_dn(0, 31);
    let fix_col0_loop = a.pc();
    a.move_w_imm_an(0, 0x0020);
    a.dbra(0, fix_col0_loop);
    // Visible cols 1..=38: 38 * 32 = 1216 words of $00FF
    a.move_w_imm_dn(0, 1215);
    let fix_vis_loop = a.pc();
    a.move_w_imm_an(0, 0x00FF);
    a.dbra(0, fix_vis_loop);
    // Col 39: 32 words of $0020
    a.move_w_imm_dn(0, 31);
    let fix_col39_loop = a.pc();
    a.move_w_imm_an(0, 0x0020);
    a.dbra(0, fix_col39_loop);
    a.movem_pop_d0_d2_a0();
    a.rts();

    // 8. `LSP_1ST`: clears SCB2=$0FFF (full scale), SCB3=$0000 (height=0), SCB4=$0000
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

    // 9. Stub `RTS`
    let stub_rts_pc = a.pc();
    a.rts();

    // 10. `CREDIT_CHECK` (`$C00450`): verifies `BIOS_CREDIT_DEC1..4` (`$10FDB0..$10FDB3`) against
    //     MVS SRAM `$D00034`/`$D00035`; clears any player's DEC byte that lacks sufficient credits.
    //     Always succeeds in AES mode or when MVS Free Play DIP (bit 6 active-LOW) is set.
    let credit_check_pc = a.pc();
    a.movem_push_d0_d1();
    a.btst_imm_abs(7, bios_ram::MVS_FLAG);
    let br_cc_aes = a.beq_placeholder();
    a.btst_imm_abs(6, 0x0030_0001); // Free Play DIP (active-LOW)
    let br_cc_free = a.beq_placeholder();
    // Check P1
    a.move_b_abs_to_dn(bios_ram::CREDIT_DEC1, 0);
    a.move_b_abs_to_dn(bios_ram::MVS_CREDITS_P1, 1);
    a.cmp_b_dn_dm(1, 0); // DEC1 - CREDITS_P1
    let br_cc_p1_ok = a.bls_placeholder();
    a.clr_b_abs(bios_ram::CREDIT_DEC1);
    let cc_p1_ok_pc = a.pc();
    a.patch_branch(br_cc_p1_ok, cc_p1_ok_pc);
    // Check P2
    a.move_b_abs_to_dn(bios_ram::CREDIT_DEC2, 0);
    a.move_b_abs_to_dn(bios_ram::MVS_CREDITS_P2, 1);
    a.cmp_b_dn_dm(1, 0); // DEC2 - CREDITS_P2
    let br_cc_p2_ok = a.bls_placeholder();
    a.clr_b_abs(bios_ram::CREDIT_DEC2);
    let cc_p2_ok_pc = a.pc();
    a.patch_branch(br_cc_p2_ok, cc_p2_ok_pc);
    // 2-slot MVS has no P3/P4 coin counters
    a.clr_b_abs(bios_ram::CREDIT_DEC3);
    a.clr_b_abs(bios_ram::CREDIT_DEC4);
    let cc_done_pc = a.pc();
    a.patch_branch(br_cc_aes, cc_done_pc);
    a.patch_branch(br_cc_free, cc_done_pc);
    a.movem_pop_d0_d1();
    a.rts();

    // 11. `CREDIT_DOWN` (`$C00456`): BCD-subtracts `BIOS_CREDIT_DEC1..2` from `$D00034`/`$D00035`
    //     in MVS mode (when not Free Play) and clears `BIOS_CREDIT_DEC1..4`.
    let credit_down_pc = a.pc();
    a.movem_push_d0_d1();
    a.btst_imm_abs(7, bios_ram::MVS_FLAG);
    let br_cd_aes = a.beq_placeholder();
    a.btst_imm_abs(6, 0x0030_0001); // Free Play DIP
    let br_cd_free = a.beq_placeholder();
    a.move_b_imm_abs(0x00, 0x003A_001D); // REG_SRAMUNLOCK
                                         // P1 BCD decrement
    a.move_b_abs_to_dn(bios_ram::CREDIT_DEC1, 1);
    let br_cd_p1_zero = a.beq_placeholder();
    a.move_b_abs_to_dn(bios_ram::MVS_CREDITS_P1, 0);
    a.cmp_b_dn_dm(1, 0); // CREDITS_P1 - DEC1
    let br_cd_p1_under = a.bcs_placeholder();
    a.andi_ccr(0xEF); // Clear X flag
    a.sbcd_dn(1, 0);
    a.move_b_dn_to_abs(0, bios_ram::MVS_CREDITS_P1);
    let cd_p1_done_pc = a.pc();
    a.patch_branch(br_cd_p1_zero, cd_p1_done_pc);
    a.patch_branch(br_cd_p1_under, cd_p1_done_pc);
    // P2 BCD decrement
    a.move_b_abs_to_dn(bios_ram::CREDIT_DEC2, 1);
    let br_cd_p2_zero = a.beq_placeholder();
    a.move_b_abs_to_dn(bios_ram::MVS_CREDITS_P2, 0);
    a.cmp_b_dn_dm(1, 0); // CREDITS_P2 - DEC2
    let br_cd_p2_under = a.bcs_placeholder();
    a.andi_ccr(0xEF); // Clear X flag
    a.sbcd_dn(1, 0);
    a.move_b_dn_to_abs(0, bios_ram::MVS_CREDITS_P2);
    let cd_p2_done_pc = a.pc();
    a.patch_branch(br_cd_p2_zero, cd_p2_done_pc);
    a.patch_branch(br_cd_p2_under, cd_p2_done_pc);
    a.move_b_imm_abs(0x00, 0x003A_000D); // REG_SRAMLOCK
    let cd_clear_pc = a.pc();
    a.patch_branch(br_cd_aes, cd_clear_pc);
    a.patch_branch(br_cd_free, cd_clear_pc);
    a.clr_b_abs(bios_ram::CREDIT_DEC1);
    a.clr_b_abs(bios_ram::CREDIT_DEC2);
    a.clr_b_abs(bios_ram::CREDIT_DEC3);
    a.clr_b_abs(bios_ram::CREDIT_DEC4);
    a.movem_pop_d0_d1();
    a.rts();

    // 12. `READ_CALENDAR` (`$C0045C`): reads live `μPD4990A` RTC hardware via `$380051` / `$320001`
    //     bit 7 and populates `BIOS_YEAR..BIOS_SECOND` (`$10FDD2..$10FDD8`).
    let read_calendar_pc = a.pc();
    a.movem_push_d0_d2_a0();
    emit_rtc_send_cmd(&mut a, 3); // Time Read
    emit_rtc_send_cmd(&mut a, 1); // Register Shift
    let br_read_byte_sub = a.bra_placeholder();

    // Helper subroutine `rtc_read_byte`: shifts 8 bits (LSB first) from $320001 bit 7 into D1.B
    let rtc_read_byte_pc = a.pc();
    a.moveq(1, 0);
    a.move_w_imm_dn(2, 7);
    let rtc_bit_loop = a.pc();
    a.move_b_abs_to_dn(0x0032_0001, 0);
    a.lsl_b_imm(1, 0); // Bit 7 -> X/C
    a.roxr_b_1(1); // X -> Bit 7 of D1 (after 8 shifts: LSB-first byte!)
    a.move_b_imm_abs(0x02, 0x0038_0051); // CLK rising -> shift next bit
    a.move_b_imm_abs(0x00, 0x0038_0051); // CLK falling
    a.dbra(2, rtc_bit_loop);
    a.rts();

    let rtc_body_pc = a.pc();
    a.patch_branch(br_read_byte_sub, rtc_body_pc);
    a.bsr_w(rtc_read_byte_pc);
    a.move_b_dn_to_abs(1, bios_ram::SECOND);
    a.bsr_w(rtc_read_byte_pc);
    a.move_b_dn_to_abs(1, bios_ram::MINUTE);
    a.bsr_w(rtc_read_byte_pc);
    a.move_b_dn_to_abs(1, bios_ram::HOUR);
    a.bsr_w(rtc_read_byte_pc);
    a.move_b_dn_to_abs(1, bios_ram::DAY);
    a.bsr_w(rtc_read_byte_pc); // (month << 4) | weekday
    a.move_b_dn_to_dm(1, 0);
    a.andi_b_dn(0x0F, 0);
    a.move_b_dn_to_abs(0, bios_ram::WEEKDAY);
    a.lsr_b_imm(4, 1);
    a.move_b_dn_to_abs(1, bios_ram::MONTH);
    a.bsr_w(rtc_read_byte_pc);
    a.move_b_dn_to_abs(1, bios_ram::YEAR);
    emit_rtc_send_cmd(&mut a, 0); // Return RTC to Register Hold mode
    a.movem_pop_d0_d2_a0();
    a.rts();

    // 13. `CARD` (`$C00468`): clean-room success acknowledgement (`BIOS_CARD_ANSWER = 0`)
    let card_pc = a.pc();
    a.clr_b_abs(bios_ram::CARD_ANSWER);
    a.rts();

    // 14. `MESS_OUT` (`$C004CE`): full command-stream interpreter (`$00..$09` + ASCII output)
    //     supporting both standard `$10FE00..$10FE80` pointer queue and direct `$10FDBE` pointer.
    let mess_out_pc = a.pc();
    a.movem_push_all();
    a.tst_b_abs(bios_ram::MESS_BUSY);
    let br_mess_busy = a.bne_placeholder();
    a.move_l_abs_to_dn(bios_ram::MESS_POINT, 0);
    a.cmpi_l_dn(0x0000_0000, 0);
    let br_mess_reset_only = a.beq_placeholder();
    a.cmpi_l_dn(bios_ram::MESS_BUFFER, 0);
    let br_mess_empty = a.beq_placeholder();

    // Check if `MESS_POINT` lies in `(MESS_BUFFER, MESS_BUFFER_END]` -> pointer queue mode
    a.cmpi_l_dn(bios_ram::MESS_BUFFER, 0);
    let br_mess_direct_1 = a.bls_placeholder();
    a.cmpi_l_dn(bios_ram::MESS_BUFFER_END, 0);
    let br_mess_direct_2 = a.bhi_placeholder();

    // Queue mode: A5 = MESS_BUFFER .. A6 = MESS_POINT
    a.movea_l_imm(5, bios_ram::MESS_BUFFER);
    a.movea_l_dn(0, 6);
    let mess_q_loop = a.pc();
    a.cmpa_l_an(6, 5); // A5 - A6
    let br_mess_q_done = a.bcc_placeholder();
    a.movea_l_post(5, 0); // A0 = (A5)+
    let br_call_exec_1 = a.bsr_placeholder();
    a.bra_w(mess_q_loop);

    // Direct pointer mode: A0 = MESS_POINT
    let mess_direct_pc = a.pc();
    a.patch_branch(br_mess_direct_1, mess_direct_pc);
    a.patch_branch(br_mess_direct_2, mess_direct_pc);
    a.movea_l_dn(0, 0);
    let br_call_exec_2 = a.bsr_placeholder();

    let mess_reset_pc = a.pc();
    a.patch_branch(br_mess_reset_only, mess_reset_pc);
    a.patch_branch(br_mess_q_done, mess_reset_pc);
    a.move_l_imm_abs(bios_ram::MESS_BUFFER, bios_ram::MESS_POINT);

    let mess_exit_pc = a.pc();
    a.patch_branch(br_mess_busy, mess_exit_pc);
    a.patch_branch(br_mess_empty, mess_exit_pc);
    a.movem_pop_all();
    a.rts();

    // Helper: `mess_exec_stream(A0)` — interprets command words `$0000..$0009` + direct ASCII/tiles
    let mess_exec_pc = a.pc();
    a.patch_branch(br_call_exec_1, mess_exec_pc);
    a.patch_branch(br_call_exec_2, mess_exec_pc);
    a.cmpa_l_imm(0x0000_0000, 0);
    let br_null_stream = a.beq_placeholder();
    a.movea_l_imm(4, 0x003C_0002); // A4 = REG_VRAMRW
    a.move_w_imm_abs(0x0020, 0x003C_0004); // Default REG_VRAMMOD = +32 (horizontal row)
    a.moveq(3, 0); // D3 = tile_hi (`bits 15..8`)
    a.moveq(4, 0); // D4 = word_mode (0=byte, 1=word)
    a.move_w_imm_dn(5, 0x00FF); // D5 = end_code (default $00FF)
    a.move_w_imm_dn(6, 0x7000); // D6 = base_vram
    a.moveq(7, 0); // D7 = sub-list call depth (0..4)
    a.movea_l_imm(2, 0x0000_0000); // A2 = data_ptr

    let cmd_loop_pc = a.pc();
    a.move_w_post_to_dn(0, 0); // D0 = (A0)+
    a.cmpi_w_dn(0x0000, 0);
    let br_c0 = a.beq_placeholder();
    a.cmpi_w_dn(0x0001, 0);
    let br_c1 = a.beq_placeholder();
    a.cmpi_w_dn(0x0002, 0);
    let br_c2 = a.beq_placeholder();
    a.cmpi_w_dn(0x0003, 0);
    let br_c3 = a.beq_placeholder();
    a.cmpi_w_dn(0x0004, 0);
    let br_c4 = a.beq_placeholder();
    a.cmpi_w_dn(0x0005, 0);
    let br_c5 = a.beq_placeholder();
    a.cmpi_w_dn(0x0006, 0);
    let br_c6 = a.beq_placeholder();
    a.cmpi_w_dn(0x0007, 0);
    let br_c7 = a.beq_placeholder();
    a.cmpi_w_dn(0x0008, 0);
    let br_c8 = a.beq_placeholder();
    a.cmpi_w_dn(0x0009, 0);
    let br_c9 = a.beq_placeholder();
    // Direct ASCII / tile word (`>= $0020`)
    a.cmpi_w_dn(0x0020, 0);
    let br_unknown_cmd = a.bcs_placeholder();
    a.cmpi_w_dn(0x0100, 0);
    let br_direct_full = a.bcc_placeholder();
    a.or_w_dn_dm(3, 0);
    let direct_full_pc = a.pc();
    a.patch_branch(br_direct_full, direct_full_pc);
    a.move_w_dn_to_ind(0, 4); // Write to REG_VRAMRW
    a.bra_w(cmd_loop_pc);
    a.patch_branch(br_unknown_cmd, cmd_loop_pc);

    // $0000: End of command list (or return from $0008 sub-list)
    let c0_pc = a.pc();
    a.patch_branch(br_c0, c0_pc);
    a.tst_w_dn(7);
    let br_end_stream = a.beq_placeholder();
    a.subq_w_dn(1, 7);
    a.move_l_pop_an(0);
    a.bra_w(cmd_loop_pc);
    let end_stream_pc = a.pc();
    a.patch_branch(br_null_stream, end_stream_pc);
    a.patch_branch(br_end_stream, end_stream_pc);
    a.rts();

    // $0001: Set data format (`hi_byte << 8 | flags`, bit 0 = 0:byte / 1:word)
    let c1_pc = a.pc();
    a.patch_branch(br_c1, c1_pc);
    a.move_w_post_to_dn(0, 1);
    a.move_w_dn_to_dm(1, 3);
    a.andi_w_dn(0xFF00, 3);
    a.move_w_dn_to_dm(1, 4);
    a.andi_w_dn(0x0001, 4);
    a.bra_w(cmd_loop_pc);

    // $0002: Set end code
    let c2_pc = a.pc();
    a.patch_branch(br_c2, c2_pc);
    a.move_w_post_to_dn(0, 5);
    a.bra_w(cmd_loop_pc);

    // $0003: Set VRAM base address
    let c3_pc = a.pc();
    a.patch_branch(br_c3, c3_pc);
    a.move_w_post_to_dn(0, 6);
    a.move_w_dn_to_abs(6, 0x003C_0000);
    a.bra_w(cmd_loop_pc);

    // $0004: Set 32-bit data pointer & output until end code
    let c4_pc = a.pc();
    a.patch_branch(br_c4, c4_pc);
    a.movea_l_post(0, 2); // A2 = (A0)+
    let br_call_out_4 = a.bsr_placeholder();
    a.bra_w(cmd_loop_pc);

    // $0005: Set VRAM auto-increment (`REG_VRAMMOD`)
    let c5_pc = a.pc();
    a.patch_branch(br_c5, c5_pc);
    a.move_w_post_to_abs(0, 0x003C_0004);
    a.bra_w(cmd_loop_pc);

    // $0006: Resume data output from saved A2
    let c6_pc = a.pc();
    a.patch_branch(br_c6, c6_pc);
    let br_call_out_6 = a.bsr_placeholder();
    a.bra_w(cmd_loop_pc);

    // $0007: Newline (`base_vram += 1`, write `REG_VRAMADDR`)
    let c7_pc = a.pc();
    a.patch_branch(br_c7, c7_pc);
    a.addq_w_dn(1, 6);
    a.move_w_dn_to_abs(6, 0x003C_0000);
    a.bra_w(cmd_loop_pc);

    // $0008: Call sub-command-list (32-bit pointer, up to 4 levels)
    let c8_pc = a.pc();
    a.patch_branch(br_c8, c8_pc);
    a.movea_l_post(0, 1); // A1 = sub-list pointer
    a.cmpi_w_dn(4, 7);
    let br_c8_full = a.bcc_placeholder();
    a.move_l_push_an(0);
    a.addq_w_dn(1, 7);
    a.movea_l_an(1, 0);
    a.bra_w(cmd_loop_pc);
    a.patch_branch(br_c8_full, cmd_loop_pc);

    // $0009: Output inline data starting at A0 until end code, then align A0 to even word
    let c9_pc = a.pc();
    a.patch_branch(br_c9, c9_pc);
    a.movea_l_an(0, 2); // A2 = A0
    let br_call_out_9 = a.bsr_placeholder();
    a.movea_l_an(2, 0); // A0 = updated A2
    a.move_l_an_to_dn(0, 0);
    a.btst_imm_dn(0, 0);
    let br_c9_even = a.beq_placeholder();
    a.addq_l_an(1, 0);
    a.bra_w(cmd_loop_pc);
    a.patch_branch(br_c9_even, cmd_loop_pc);

    // Helper: `mess_output_from_a2` — writes bytes or words from A2 until D5 (`end_code`),
    // capped at 1280 tiles to prevent infinite loops on unterminated streams.
    let mess_out_data_pc = a.pc();
    a.patch_branch(br_call_out_4, mess_out_data_pc);
    a.patch_branch(br_call_out_6, mess_out_data_pc);
    a.patch_branch(br_call_out_9, mess_out_data_pc);
    a.cmpa_l_imm(0x0000_0000, 2);
    let br_out_null = a.beq_placeholder();
    a.move_w_imm_dn(2, 1279);
    a.tst_w_dn(4);
    let br_out_words = a.bne_placeholder();

    // Byte output loop:
    let out_byte_loop = a.pc();
    a.moveq(0, 0);
    a.move_b_post_to_dn(2, 0);
    a.cmp_b_dn_dm(5, 0);
    let br_out_byte_end = a.beq_placeholder();
    a.or_w_dn_dm(3, 0);
    a.move_w_dn_to_ind(0, 4);
    a.dbra(2, out_byte_loop);
    a.rts();

    // Word output loop:
    let out_word_loop = a.pc();
    a.patch_branch(br_out_words, out_word_loop);
    a.move_w_post_to_dn(2, 0);
    a.cmp_w_dn_dm(5, 0);
    let br_out_word_end = a.beq_placeholder();
    a.move_w_dn_to_ind(0, 4);
    a.dbra(2, out_word_loop);
    let out_done_pc = a.pc();
    a.patch_branch(br_out_null, out_done_pc);
    a.patch_branch(br_out_byte_end, out_done_pc);
    a.patch_branch(br_out_word_end, out_done_pc);
    a.rts();

    // 15. Cold-boot IPL3 ack stub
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

/// Builds a 100% clean-room 256-byte Z80 `SM1` board sound-handshake ROM mapped whenever
/// `REG_BRDFIX` (`use_bios_fix == true`) is active or cartridge M-ROM is absent.
///
/// Responds cleanly to real BYO 128 KiB BIOS commands on `$320000`:
/// - `$01` (slot switch / Z80 check): disables NMI, copies RAM wait loop to `$FF80`, replies
///   `$01` on port `$0C`, and jumps to `$0000` once a follow-up command (`$03`) arrives.
/// - `$03` (soft reset): replies `$00` on port `$0C`, clears command latch, and restarts `$0000`.
/// - Other commands (e.g. `$02`): acknowledges on port `$0C` and returns via `RETN`.
pub fn build_clean_room_sm1_rom() -> Vec<u8> {
    let mut rom = vec![0x00u8; NEOGEO_SM1_BYTES];

    // $0000: Reset entrypoint (must NOT clear `sound_cmd`/`z80_nmi_pending` before `OUT ($08)`
    // so commands written by 68k immediately after reset are preserved and handled on NMI).
    let reset: &[u8] = &[
        0xF3, // DI
        0x31, 0xFC, 0xFF, // LD SP, $FFFC
        0xED, 0x56, // IM 1
        0xAF, // XOR A
        0xD3, 0x0C, // OUT ($0C), A  (sound_reply = $00)
        0xD3, 0x08, // OUT ($08), A  (enable Z80 NMI)
        0xFB, // EI
        0x18, 0xFE, // JR -2         (idle loop waiting for NMI)
    ];
    rom[0x00..reset.len()].copy_from_slice(reset);

    // $0038: IM 1 IRQ handler
    rom[0x38..0x3B].copy_from_slice(&[0xFB, 0xED, 0x4D]); // EI; RETI

    // $0066: NMI handler (assembled with computed displacements)
    let mut nmi = Vec::with_capacity(96);
    let base = 0x0066usize;
    nmi.extend_from_slice(&[
        0xF5, // PUSH AF
        0xDB, 0x00, // IN A, ($00)   (read 68k command & ack NMI)
        0xFE, 0x01, // CP $01
        0x28, 0x00, // JR Z, handle_01 (patched below)
    ]);
    let jr_01_pos = nmi.len() - 1;
    nmi.extend_from_slice(&[
        0xFE, 0x03, // CP $03
        0x28, 0x00, // JR Z, handle_03 (patched below)
    ]);
    let jr_03_pos = nmi.len() - 1;
    // Default command ack: echo command to ($0C), clear ($00), RETN
    nmi.extend_from_slice(&[
        0xD3, 0x0C, // OUT ($0C), A
        0xAF, // XOR A
        0xD3, 0x00, // OUT ($00), A
        0xF1, // POP AF
        0xED, 0x45, // RETN
    ]);

    // handle_03: soft reset -> reply $00, clear ($00), JP $0000
    let handle_03_off = nmi.len();
    nmi[jr_03_pos] = (handle_03_off as isize - (jr_03_pos as isize + 1)) as u8;
    nmi.extend_from_slice(&[
        0xF3, // DI
        0xAF, // XOR A
        0xD3, 0x00, // OUT ($00), A
        0xD3, 0x0C, // OUT ($0C), A
        0xC3, 0x00, 0x00, // JP $0000
    ]);

    // Trampoline payload copied to Z80 RAM $FF80 on command $01:
    //   LD A, $01; OUT ($0C), A; XOR A; OUT ($00), A;
    //   wait: IN A, ($00); OR A; JR Z, wait; XOR A; OUT ($00), A; JP $0000
    let tramp: &[u8] = &[
        0x3E, 0x01, // LD A, $01
        0xD3, 0x0C, // OUT ($0C), A  (reply $01 to 68k!)
        0xAF, // XOR A
        0xD3, 0x00, // OUT ($00), A  (clear sound_cmd)
        0xDB, 0x00, // wait: IN A, ($00)
        0xB7, // OR A
        0x28, 0xFB, // JR Z, wait    (-5 bytes)
        0xAF, // XOR A
        0xD3, 0x00, // OUT ($00), A  (clear follow-up cmd before reset)
        0xC3, 0x00, 0x00, // JP $0000      (boot newly mapped M1 or SM1)
    ];

    // handle_01: DI; OUT ($18), A; LDIR trampoline -> $FF80; JP $FF80
    let handle_01_off = nmi.len();
    nmi[jr_01_pos] = (handle_01_off as isize - (jr_01_pos as isize + 1)) as u8;
    let tramp_rom_addr = (base + handle_01_off + 17) as u16;
    nmi.extend_from_slice(&[
        0xF3, // DI (1)
        0xD3,
        0x18, // OUT ($18), A  (disable NMI) (3)
        0x21,
        (tramp_rom_addr & 0xFF) as u8,
        (tramp_rom_addr >> 8) as u8, // LD HL, tramp_rom_addr (6)
        0x11,
        0x80,
        0xFF, // LD DE, $FF80 (9)
        0x01,
        tramp.len() as u8,
        0x00, // LD BC, tramp.len() (12)
        0xED,
        0xB0, // LDIR (14)
        0xC3,
        0x80,
        0xFF, // JP $FF80 (17)
    ]);
    debug_assert_eq!(base + nmi.len(), usize::from(tramp_rom_addr));
    nmi.extend_from_slice(tramp);

    rom[base..base + nmi.len()].copy_from_slice(&nmi);
    rom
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
