// SPDX-License-Identifier: MIT
//! Clean-room synthetic Z80 smoke ROM builders for Sega Master System and Game Gear.
//!
//! Used by CLI benchmarks (`≥ 25× realtime`), E2E/parity suites, and unit/integration tests
//! with zero proprietary ROM/BIOS bytes.

use crate::cartridge::compute_sega_checksum;

/// Tiny zero-dependency Z80 bytecode emitter for clean-room synthetic test ROMs.
struct Z80Emit {
    buf: Vec<u8>,
    cursor: usize,
}

impl Z80Emit {
    fn new(size: usize) -> Self {
        Self {
            buf: vec![0x00; size],
            cursor: 0,
        }
    }

    fn org(&mut self, addr: usize) {
        self.cursor = addr;
    }

    fn pos(&self) -> u16 {
        self.cursor as u16
    }

    fn bytes(&mut self, slice: &[u8]) {
        self.buf[self.cursor..self.cursor + slice.len()].copy_from_slice(slice);
        self.cursor += slice.len();
    }

    fn b(&mut self, val: u8) {
        self.buf[self.cursor] = val;
        self.cursor += 1;
    }

    fn u16_le(&mut self, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.b(lo);
        self.b(hi);
    }

    fn di(&mut self) {
        self.b(0xF3);
    }
    fn ei(&mut self) {
        self.b(0xFB);
    }
    fn im1(&mut self) {
        self.bytes(&[0xED, 0x56]);
    }
    fn halt(&mut self) {
        self.b(0x76);
    }
    fn reti(&mut self) {
        self.bytes(&[0xED, 0x4D]);
    }
    fn retn(&mut self) {
        self.bytes(&[0xED, 0x45]);
    }
    fn push_af(&mut self) {
        self.b(0xF5);
    }
    fn pop_af(&mut self) {
        self.b(0xF1);
    }

    fn ld_a(&mut self, imm: u8) {
        self.bytes(&[0x3E, imm]);
    }
    fn ld_b(&mut self, imm: u8) {
        self.bytes(&[0x06, imm]);
    }
    fn ld_c(&mut self, imm: u8) {
        self.bytes(&[0x0E, imm]);
    }
    fn ld_sp(&mut self, addr: u16) {
        self.b(0x31);
        self.u16_le(addr);
    }
    fn ld_hl(&mut self, addr: u16) {
        self.b(0x21);
        self.u16_le(addr);
    }
    fn ld_bc(&mut self, val: u16) {
        self.b(0x01);
        self.u16_le(val);
    }
    fn ld_a_mem(&mut self, addr: u16) {
        self.b(0x3A);
        self.u16_le(addr);
    }
    fn ld_mem_a(&mut self, addr: u16) {
        self.b(0x32);
        self.u16_le(addr);
    }
    fn out_n_a(&mut self, port: u8) {
        self.bytes(&[0xD3, port]);
    }
    fn in_a_n(&mut self, port: u8) {
        self.bytes(&[0xDB, port]);
    }
    fn and_n(&mut self, imm: u8) {
        self.bytes(&[0xE6, imm]);
    }
    fn or_a(&mut self) {
        self.b(0xB7);
    }
    fn cpl(&mut self) {
        self.b(0x2F);
    }
    fn add_a_a(&mut self) {
        self.b(0x87);
    }
    fn inc_a(&mut self) {
        self.b(0x3C);
    }
    fn dec_a(&mut self) {
        self.b(0x3D);
    }
    fn xor_a(&mut self) {
        self.b(0xAF);
    }
    fn dec_bc(&mut self) {
        self.b(0x0B);
    }
    fn ld_a_b(&mut self) {
        self.b(0x78);
    }
    fn or_c(&mut self) {
        self.b(0xB1);
    }
    fn djnz(&mut self, target: u16) {
        let next = self.pos().wrapping_add(2);
        let rel = (target as i32 - next as i32) as i8;
        self.bytes(&[0x10, rel as u8]);
    }
    fn jp(&mut self, addr: u16) {
        self.b(0xC3);
        self.u16_le(addr);
    }
    fn jp_z(&mut self, addr: u16) {
        self.b(0xCA);
        self.u16_le(addr);
    }
    fn jp_nz(&mut self, addr: u16) {
        self.b(0xC2);
        self.u16_le(addr);
    }
    fn otir(&mut self) {
        self.bytes(&[0xED, 0xB3]);
    }

    fn vdp_reg(&mut self, reg: u8, val: u8) {
        self.ld_a(val);
        self.out_n_a(0xBF);
        self.ld_a(0x80 | (reg & 0x0F));
        self.out_n_a(0xBF);
    }

    fn vdp_vram_write_addr(&mut self, addr: u16) {
        self.ld_a((addr & 0xFF) as u8);
        self.out_n_a(0xBF);
        self.ld_a(0x40 | (((addr >> 8) & 0x3F) as u8));
        self.out_n_a(0xBF);
    }

    fn vdp_cram_write_addr(&mut self, addr: u8) {
        self.ld_a(addr);
        self.out_n_a(0xBF);
        self.ld_a(0xC0);
        self.out_n_a(0xBF);
    }

    fn write_tmr_sega_header(&mut self, region_and_size: u8) {
        let off = 0x7FF0usize;
        self.buf[off..off + 8].copy_from_slice(b"TMR SEGA");
        self.buf[off + 8] = 0x00;
        self.buf[off + 9] = 0x00;
        self.buf[off + 12] = 0x01;
        self.buf[off + 13] = 0x00;
        self.buf[off + 14] = 0x00;
        self.buf[off + 15] = region_and_size;
        let chk = compute_sega_checksum(&self.buf, off);
        self.buf[off + 10..off + 12].copy_from_slice(&chk.to_le_bytes());
    }
}

/// Builds a 64 KiB clean-room Sega Master System synthetic smoke ROM.
///
/// Exercises:
/// - Z80 boot + `IM 1` VINT (`$0038`) + HINT mid-screen parallax scroll split (`R10 = 96`)
/// - Pause NMI handler (`$0066`) incrementing WRAM `$C013` and toggling CRAM color 1
/// - Mode 4 192-line tiles, 6-bit CRAM palette, background tilemap, sprites (`$3F00`), H-scroll
/// - SN76489 PSG tone + YM2413 FM Sound Unit (`$F0..$F2`) melody note
/// - Player 1 joypad polling (`$DC`) updating WRAM `$C016` and live sprite X position (`$C017`)
/// - Sega mapper battery SRAM (`$FFFC = $08`) writing signature `"WML"` + boot counter at `$8000`
///
/// WRAM telemetry addresses:
/// - `$C010`: VBlank handshake flag
/// - `$C011`: VINT frame counter
/// - `$C012`: HINT line-IRQ counter
/// - `$C013`: Pause NMI counter
/// - `$C014`: Top-half H-scroll (`R8`)
/// - `$C015`: Bottom-half parallax H-scroll (`R8` set by HINT)
/// - `$C016`: Active-high P1 button state (`!IN($DC)`)
/// - `$C017`: Active sprite 0 X coordinate
pub fn build_synthetic_sms_smoke_rom() -> Vec<u8> {
    let mut e = Z80Emit::new(64 * 1024);

    // $0000: Reset vector
    e.org(0x0000);
    e.di();
    e.im1();
    e.ld_sp(0xDFF0);
    e.jp(0x0100);

    // $0038: Maskable IRQ vector -> jump to full handler at $0080 (never collides with $0066 NMI!)
    e.org(0x0038);
    e.jp(0x0080);

    // $0066: Pause button NMI handler
    e.org(0x0066);
    e.push_af();
    e.ld_a_mem(0xC013);
    e.inc_a();
    e.ld_mem_a(0xC013);
    e.pop_af();
    e.retn();

    // $0080: Full VINT + HINT handler
    e.org(0x0080);
    e.push_af();
    e.in_a_n(0xBF); // Read VDP status (clears VINT & HINT)
    e.and_n(0x80);
    let jp_hint_patch = e.pos();
    e.jp_z(0x0000);
    // VINT path
    e.ld_a(1);
    e.ld_mem_a(0xC010);
    e.ld_a_mem(0xC011);
    e.inc_a();
    e.ld_mem_a(0xC011);
    e.ld_a_mem(0xC014);
    e.out_n_a(0xBF);
    e.ld_a(0x88); // R8 = top H-scroll
    e.out_n_a(0xBF);
    e.pop_af();
    e.ei();
    e.reti();

    let hint_label = e.pos();
    let [lo, hi] = hint_label.to_le_bytes();
    e.buf[usize::from(jp_hint_patch) + 1] = lo;
    e.buf[usize::from(jp_hint_patch) + 2] = hi;
    // HINT path: increment $C012 and apply bottom-half parallax R8
    e.ld_a_mem(0xC012);
    e.inc_a();
    e.ld_mem_a(0xC012);
    e.ld_a_mem(0xC015);
    e.out_n_a(0xBF);
    e.ld_a(0x88);
    e.out_n_a(0xBF);
    e.pop_af();
    e.ei();
    e.reti();

    // $0100: Main initialization
    e.org(0x0100);
    // Clear telemetry WRAM ($C010..=$C01F)
    e.ld_a(0);
    for addr in 0xC010..=0xC017u16 {
        e.ld_mem_a(addr);
    }
    e.ld_a(64);
    e.ld_mem_a(0xC017); // Initial sprite X = 64

    // Configure VDP Mode 4 (192 lines, HINT enabled, VINT enabled, Display ON, R10 = 95)
    e.vdp_reg(0, 0x16); // R0: HINT enable (bit 4) + Mode 4 (bit 2) + M2 (bit 1)
    e.vdp_reg(1, 0xE0); // R1: Display ON (bit 6) + VINT enable (bit 5)
    e.vdp_reg(2, 0xFF); // R2: Name table $3800
    e.vdp_reg(5, 0xFF); // R5: SAT $3F00
    e.vdp_reg(6, 0xFB); // R6: Sprite pattern base $0000
    e.vdp_reg(7, 0x01); // R7: Backdrop palette entry 16+1
    e.vdp_reg(8, 0x00); // R8: H-scroll 0
    e.vdp_reg(9, 0x00); // R9: V-scroll 0
    e.vdp_reg(10, 95); // R10: HINT at scanline 95

    // Upload 32-byte SMS CRAM palette from $0400
    e.vdp_cram_write_addr(0x00);
    e.ld_hl(0x0400);
    e.ld_b(32);
    e.ld_c(0xBE);
    e.otir();

    // Upload 4 4bpp tiles (128 bytes) from $0420 to VRAM $0000
    e.vdp_vram_write_addr(0x0000);
    e.ld_hl(0x0420);
    e.ld_b(128);
    e.ld_c(0xBE);
    e.otir();

    // Fill 32×28 name table ($3800) with repeating visible pattern tiles 1 and 2
    // Unrolled 4 tiles per DJNZ iteration (224 × 4 = 896 tiles in ~29k T-states -> completes in frame 1).
    e.vdp_vram_write_addr(0x3800);
    e.ld_b(224);
    let fill_loop = e.pos();
    for _ in 0..2 {
        e.ld_a(1);
        e.out_n_a(0xBE);
        e.xor_a();
        e.out_n_a(0xBE);
        e.ld_a(2);
        e.out_n_a(0xBE);
        e.xor_a();
        e.out_n_a(0xBE);
    }
    e.djnz(fill_loop);

    // Setup 2 sprites in SAT ($3F00): Y coords + $D0 terminator
    e.vdp_vram_write_addr(0x3F00);
    e.ld_a(48); // Sprite 0 Y
    e.out_n_a(0xBE);
    e.ld_a(80); // Sprite 1 Y
    e.out_n_a(0xBE);
    e.ld_a(0xD0); // Terminator
    e.out_n_a(0xBE);

    e.vdp_vram_write_addr(0x3F80);
    e.ld_a(64); // Sprite 0 X
    e.out_n_a(0xBE);
    e.ld_a(3); // Sprite 0 tile 3
    e.out_n_a(0xBE);
    e.ld_a(128); // Sprite 1 X
    e.out_n_a(0xBE);
    e.ld_a(3); // Sprite 1 tile 3
    e.out_n_a(0xBE);

    // Exercise Sega Mapper Battery SRAM ($FFFC = $08 -> SRAM bank 0 at $8000)
    e.ld_a(0x08);
    e.ld_mem_a(0xFFFC);
    e.ld_a(b'W');
    e.ld_mem_a(0x8000);
    e.ld_a(b'M');
    e.ld_mem_a(0x8001);
    e.ld_a(b'S');
    e.ld_mem_a(0x8002);
    e.ld_a_mem(0x8003);
    e.inc_a();
    e.ld_mem_a(0x8003);
    e.ld_a(0x00);
    e.ld_mem_a(0xFFFC);

    // Start SN76489 PSG Ch 0 ~440 Hz tone (period = 254 = 0x0FE) at volume 3
    e.ld_a(0x8E); // Ch0 tone low nibble = 0xE
    e.out_n_a(0x7F);
    e.ld_a(0x0F); // Ch0 tone high 6 bits = 0x0F -> 0x0FE
    e.out_n_a(0x7F);
    e.ld_a(0x93); // Ch0 volume = 3
    e.out_n_a(0x7F);

    // Probe & start YM2413 FM Sound Unit (if present/Auto): PSG+FM ($F2 = $03), Ch0 note
    e.ld_a(0x03);
    e.out_n_a(0xF2);
    e.ld_a(0x30);
    e.out_n_a(0xF0);
    e.ld_a(0x32); // Patch 3 (Piano), vol 2
    e.out_n_a(0xF1);
    e.ld_a(0x10);
    e.out_n_a(0xF0);
    e.ld_a(0xAC); // F-num low
    e.out_n_a(0xF1);
    e.ld_a(0x20);
    e.out_n_a(0xF0);
    e.ld_a(0x18); // Key-on + block 4
    e.out_n_a(0xF1);

    e.ei();

    // Main VBlank-synced game loop (uses HALT for authentic idle throughput)
    let main_loop = e.pos();
    let wait_vbl = e.pos();
    e.halt();
    e.ld_a_mem(0xC010);
    e.or_a();
    e.jp_z(wait_vbl);
    e.ld_a(0);
    e.ld_mem_a(0xC010);

    // Poll P1 joypad ($DC), invert to active-high, store at $C016
    e.in_a_n(0xDC);
    e.cpl();
    e.ld_mem_a(0xC016);

    // Advance smooth H-scroll ($C014) and 2× bottom parallax ($C015)
    e.ld_a_mem(0xC014);
    e.inc_a();
    e.ld_mem_a(0xC014);
    e.add_a_a();
    e.ld_mem_a(0xC015);

    // Move sprite 0 X on Right (bit 3) / Left (bit 2)
    e.ld_a_mem(0xC016);
    e.and_n(0x08); // Right
    let skip_right = e.pos();
    e.jp_z(0x0000);
    e.ld_a_mem(0xC017);
    e.inc_a();
    e.ld_mem_a(0xC017);
    let after_right = e.pos();
    let [rlo, rhi] = after_right.to_le_bytes();
    e.buf[usize::from(skip_right) + 1] = rlo;
    e.buf[usize::from(skip_right) + 2] = rhi;

    e.ld_a_mem(0xC016);
    e.and_n(0x04); // Left
    let skip_left = e.pos();
    e.jp_z(0x0000);
    e.ld_a_mem(0xC017);
    e.dec_a();
    e.ld_mem_a(0xC017);
    let after_left = e.pos();
    let [llo, lhi] = after_left.to_le_bytes();
    e.buf[usize::from(skip_left) + 1] = llo;
    e.buf[usize::from(skip_left) + 2] = lhi;

    // Write updated sprite 0 X to SAT ($3F80)
    e.vdp_vram_write_addr(0x3F80);
    e.ld_a_mem(0xC017);
    e.out_n_a(0xBE);

    e.jp(main_loop);

    // $0400: 32-byte SMS 6-bit CRAM palette (--BBGGRR)
    e.org(0x0400);
    let sms_pal: [u8; 32] = [
        0x30, 0x03, 0x0C, 0x0F, 0x3C, 0x3F, 0x2A, 0x15, 0x33, 0x07, 0x1C, 0x23, 0x2F, 0x38, 0x1F,
        0x3F, 0x00, 0x10, 0x03, 0x0F, 0x0C, 0x3C, 0x33, 0x3F, 0x2A, 0x15, 0x30, 0x07, 0x1C, 0x2F,
        0x38, 0x3F,
    ];
    e.bytes(&sms_pal);

    // $0420: Four 4bpp planar tiles (32 bytes each = 128 bytes)
    e.org(0x0420);
    // Tile 0: transparent/color 0
    e.bytes(&[0x00; 32]);
    // Tile 1: checkerboard of colors 1 and 2
    for row in 0..8usize {
        let m = if (row & 2) == 0 { 0xCC } else { 0x33 };
        e.bytes(&[m, !m, 0x00, 0x00]);
    }
    // Tile 2: diagonal stripes colors 3 and 4
    for row in 0..8usize {
        let m = 0xF0u8.rotate_right(row as u32);
        e.bytes(&[m, m, !m, 0x00]);
    }
    // Tile 3: solid bright sprite block (color 3 = yellow/gold in sprite palette)
    for _ in 0..8 {
        e.bytes(&[0xFF, 0xFF, 0x00, 0x00]);
    }

    // Export SMS region ($4) + 64 KiB ROM code ($C) -> $4C
    e.write_tmr_sega_header(0x4C);
    e.buf
}

/// Builds a 64 KiB clean-room Sega Game Gear synthetic smoke ROM.
///
/// Exercises:
/// - `"TMR SEGA"` header with Game Gear Export region (`0x6`) for automatic `GameGear` profile
/// - 12-bit Game Gear CRAM (2-byte latch writes) + visible tiles/sprite inside centered `160×144`
///   viewport `(48..208, 24..168)`
/// - Game Gear `$06` stereo panning + SN76489 PSG tones
/// - Game Gear Start button polled via Port `$00` bit 7 (active low -> increments `$C020`)
///   while verifying NMI (`$0066` -> `$C021`) is NEVER triggered by Start!
pub fn build_synthetic_gg_smoke_rom() -> Vec<u8> {
    let mut e = Z80Emit::new(64 * 1024);

    // $0000: Reset
    e.org(0x0000);
    e.di();
    e.im1();
    e.ld_sp(0xDFF0);
    e.jp(0x0100);

    // $0038: VINT
    e.org(0x0038);
    e.push_af();
    e.in_a_n(0xBF);
    e.ld_a(1);
    e.ld_mem_a(0xC010);
    e.ld_a_mem(0xC011);
    e.inc_a();
    e.ld_mem_a(0xC011);
    e.pop_af();
    e.ei();
    e.reti();

    // $0066: NMI sentinel (must remain 0 when GG Start is pressed!)
    e.org(0x0066);
    e.push_af();
    e.ld_a_mem(0xC021);
    e.inc_a();
    e.ld_mem_a(0xC021);
    e.pop_af();
    e.retn();

    // $0100: Init
    e.org(0x0100);
    e.ld_a(0);
    e.ld_mem_a(0xC010);
    e.ld_mem_a(0xC011);
    e.ld_mem_a(0xC020);
    e.ld_mem_a(0xC021);

    e.vdp_reg(0, 0x06); // Mode 4
    e.vdp_reg(1, 0xE0); // Display ON + VINT ON
    e.vdp_reg(2, 0xFF); // Name table $3800
    e.vdp_reg(5, 0xFF); // SAT $3F00
    e.vdp_reg(6, 0xFB);
    e.vdp_reg(7, 0x00);
    e.vdp_reg(8, 0x00);
    e.vdp_reg(9, 0x00);
    e.vdp_reg(10, 0xFF);

    // Upload 64 bytes (32 × 12-bit GG CRAM colors) from $0300
    e.vdp_cram_write_addr(0x00);
    e.ld_hl(0x0300);
    e.ld_b(64);
    e.ld_c(0xBE);
    e.otir();

    // Upload 2 tiles (64 bytes) from $0340 to VRAM $0000
    e.vdp_vram_write_addr(0x0000);
    e.ld_hl(0x0340);
    e.ld_b(64);
    e.ld_c(0xBE);
    e.otir();

    // Fill 32×28 name table with tile 1 (visible throughout 160×144 centered GG window)
    e.vdp_vram_write_addr(0x3800);
    e.ld_bc(32 * 28);
    let fill_loop = e.pos();
    e.ld_a(1);
    e.out_n_a(0xBE);
    e.ld_a(0);
    e.out_n_a(0xBE);
    e.dec_bc();
    e.ld_a_b();
    e.or_c();
    e.jp_nz(fill_loop);

    // Place a sprite right inside GG viewport: X=100 (in 48..208), Y=80 (in 24..168)
    e.vdp_vram_write_addr(0x3F00);
    e.ld_a(80);
    e.out_n_a(0xBE);
    e.ld_a(0xD0);
    e.out_n_a(0xBE);
    e.vdp_vram_write_addr(0x3F80);
    e.ld_a(100);
    e.out_n_a(0xBE);
    e.ld_a(1);
    e.out_n_a(0xBE);

    // Game Gear Stereo panning ($06): Ch 0 Left-only (bit 4), Ch 1 Right-only (bit 1) -> 0x12
    e.ld_a(0x12);
    e.out_n_a(0x06);
    // Ch 0 ~440 Hz tone (panned LEFT)
    e.ld_a(0x8E);
    e.out_n_a(0x7F);
    e.ld_a(0x0F);
    e.out_n_a(0x7F);
    e.ld_a(0x92);
    e.out_n_a(0x7F);
    // Ch 1 ~660 Hz tone (panned RIGHT)
    e.ld_a(0xAA);
    e.out_n_a(0x7F);
    e.ld_a(0x0A);
    e.out_n_a(0x7F);
    e.ld_a(0xB2);
    e.out_n_a(0x7F);

    e.ei();

    // Main loop: wait VINT, poll Port $00 bit 7 (GG Start active-low)
    let main_loop = e.pos();
    let wait_vbl = e.pos();
    e.halt();
    e.ld_a_mem(0xC010);
    e.or_a();
    e.jp_z(wait_vbl);
    e.ld_a(0);
    e.ld_mem_a(0xC010);

    e.in_a_n(0x00);
    e.and_n(0x80); // 0 = Start pressed, 0x80 = released
    let skip_start = e.pos();
    e.jp_nz(0x0000);
    e.ld_a_mem(0xC020);
    e.inc_a();
    e.ld_mem_a(0xC020);
    let after_start = e.pos();
    let [slo, shi] = after_start.to_le_bytes();
    e.buf[usize::from(skip_start) + 1] = slo;
    e.buf[usize::from(skip_start) + 2] = shi;

    e.jp(main_loop);

    // $0300: 64-byte Game Gear 12-bit CRAM (little-endian 0000_BBBB_GGGG_RRRR)
    e.org(0x0300);
    for i in 0..32u16 {
        let word: u16 = match i {
            0 => 0x0421,  // Deep navy
            1 => 0x0F82,  // Vibrant cyan-blue
            2 => 0x02F8,  // Bright emerald
            3 => 0x04EF,  // Warm gold
            17 => 0x012F, // Bright red-orange sprite
            _ => ((i & 0x0F) << 8) | ((i & 0x07) << 5) | (i & 0x0F),
        };
        e.u16_le(word);
    }

    // $0340: Tile 0 (transparent) + Tile 1 (vivid 2-color block using color indices 1 & 2)
    e.org(0x0340);
    e.bytes(&[0x00; 32]);
    for row in 0..8usize {
        let m = if (row & 4) == 0 { 0xF0 } else { 0x0F };
        e.bytes(&[m, !m, 0x00, 0x00]);
    }

    // Game Gear Export region ($6) + 64 KiB ROM code ($C) -> $6C
    e.write_tmr_sega_header(0x6C);
    e.buf
}
