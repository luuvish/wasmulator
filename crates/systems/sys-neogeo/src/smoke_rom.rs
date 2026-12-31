// SPDX-License-Identifier: MIT
//! Built-in clean-room synthetic SNK Neo Geo smoke & benchmark `.neo` ROM builder.
//!
//! Assembles a 100% original unencrypted `.neo` container (`build_synthetic_smoke_rom()`) with
//! real Motorola 68000 P-ROM, Zilog Z80A M-ROM, clean-room 8×8 S-ROM, 16×16 C-ROM sprite tiles,
//! clean-room encoded YM2610 ADPCM-A V1-ROM, and Delta-T ADPCM-B V2-ROM exercising:
//! - Clean-room HLE BIOS boot -> `$3A0013` vector swap -> cartridge `USER` (`$000122`)
//! - LSPC2 `320×224` rendering: dual-color Scanline Raster IRQ (`IPL2` `$68`) backdrop split,
//!   sticky-chained multi-sprite strip with live X/Y shrink (`SCB2`), 4-frame auto-animation
//!   (`SCB1` bit 2), top-priority Fix layer HUD (`$7000..$74FF`), and P1/P2 interactive sprites
//! - 68k ↔ Z80 NMI command latch (`$320000` <-> Z80 `$00`/`$0C`), YM2610 Timer B IRQ (`$0038`),
//!   4-op FM + SSG + ADPCM-A (V1 LRU) + ADPCM-B (V2 LRU) stereo 48 kHz Sinc audio
//! - AES Memory Card (`$800001`) and MVS Backup NVRAM (`$D00000`) persistent write verification.

use alloc::vec;
use alloc::vec::Vec;

use wasmulator_sound_opn::{encode_adpcm_a_sample, encode_sample, ADPCM_STEP_MIN};

use crate::hle_bios::build_clean_room_sfix_rom;
use crate::storage::NEO_HEADER_BYTES;

/// Well-known guest Work RAM, Z80 RAM, and Backup RAM addresses maintained by
/// [`build_synthetic_smoke_rom`] for deterministic verification & benchmarking.
pub mod smoke_addrs {
    /// 68000 Work RAM 16-bit VBlank frame counter (`$100000`).
    pub const WRAM_FRAME_COUNTER: u32 = 0x0010_0000;
    /// 68000 Work RAM 16-bit Scanline Raster IRQ (`IPL2`) counter (`$100002`).
    pub const WRAM_RASTER_COUNT: u32 = 0x0010_0002;
    /// 68000 Work RAM P1 interactive sprite X coordinate (`$100004`, starts at `120`).
    pub const WRAM_P1_X: u32 = 0x0010_0004;
    /// 68000 Work RAM P1 interactive sprite Y coordinate (`$100006`, starts at `96`).
    pub const WRAM_P1_Y: u32 = 0x0010_0006;
    /// 68000 Work RAM P2 interactive sprite X coordinate (`$100008`, starts at `184`).
    pub const WRAM_P2_X: u32 = 0x0010_0008;
    /// 68000 Work RAM P2 interactive sprite Y coordinate (`$10000A`, starts at `96`).
    pub const WRAM_P2_Y: u32 = 0x0010_000A;
    /// 68000 Work RAM last polled `$300000` P1 active-LOW byte (`$10000C`).
    pub const WRAM_P1_RAW: u32 = 0x0010_000C;
    /// 68000 Work RAM last polled `$340000` P2 active-LOW byte (`$10000D`).
    pub const WRAM_P2_RAW: u32 = 0x0010_000D;
    /// 68000 Work RAM last Z80 reply byte read from `$320000` (`$10000E`).
    pub const WRAM_Z80_REPLY: u32 = 0x0010_000E;
    /// 68000 Work RAM live X-shrink phase (`0..15`, `$100010`).
    pub const WRAM_SHRINK_PHASE: u32 = 0x0010_0010;
    /// AES Memory Card odd-byte magic signature (`$800001` -> `0xA5`).
    pub const MEMCARD_MAGIC_ADDR: u32 = 0x0080_0001;
    /// AES Memory Card odd-byte live frame counter low byte (`$800003`).
    pub const MEMCARD_FRAME_ADDR: u32 = 0x0080_0003;
    /// MVS Backup NVRAM magic signature word (`$D00000` -> `0x5AA5`).
    pub const NVRAM_MAGIC_ADDR: u32 = 0x00D0_0000;
    /// MVS Backup NVRAM live frame counter word (`$D00002`).
    pub const NVRAM_FRAME_ADDR: u32 = 0x00D0_0002;
    /// Z80 RAM last received 68k sound command (`$F800`).
    pub const Z80_LAST_CMD: u16 = 0xF800;
    /// Z80 RAM NMI invocation counter (`$F801`).
    pub const Z80_NMI_COUNT: u16 = 0xF801;
    /// Z80 RAM YM2610 Timer IRQ invocation counter (`$F802`).
    pub const Z80_IRQ_COUNT: u16 = 0xF802;
    /// Z80 RAM idle heartbeat counter (`$F803`).
    pub const Z80_HEARTBEAT: u16 = 0xF803;
}

/// Minimal big-endian Motorola 68000 assembler for clean-room synthetic Neo Geo P-ROMs.
struct M68kAsm {
    buf: Vec<u8>,
    origin: u32,
}

impl M68kAsm {
    fn new(origin: u32) -> Self {
        Self {
            buf: Vec::with_capacity(4096),
            origin,
        }
    }

    fn pc(&self) -> u32 {
        self.origin + self.buf.len() as u32
    }

    fn w16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn w32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn move_sr_imm(&mut self, sr: u16) {
        self.w16(0x46FC);
        self.w16(sr);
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

    fn move_b_abs_to_d0(&mut self, addr: u32) {
        self.w16(0x1039);
        self.w32(addr);
    }

    fn move_b_d0_to_abs(&mut self, addr: u32) {
        self.w16(0x13C0);
        self.w32(addr);
    }

    fn move_b_abs_to_abs(&mut self, src: u32, dst: u32) {
        self.w16(0x13F9);
        self.w32(src);
        self.w32(dst);
    }

    fn move_w_abs_to_d0(&mut self, addr: u32) {
        self.w16(0x3039);
        self.w32(addr);
    }

    fn move_w_d0_to_abs(&mut self, addr: u32) {
        self.w16(0x33C0);
        self.w32(addr);
    }

    fn movea_l_imm(&mut self, an: u16, imm: u32) {
        self.w16(0x207C | ((an & 7) << 9));
        self.w32(imm);
    }

    fn move_w_imm_an(&mut self, an: u16, imm: u16) {
        self.w16(0x30BC | ((an & 7) << 9));
        self.w16(imm);
    }

    fn addq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5079 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn subq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5179 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn btst_imm_d0(&mut self, bit: u8) {
        self.w16(0x0800);
        self.w16(u16::from(bit));
    }

    fn bne_s(&mut self, skip_bytes: i8) {
        self.w16(0x6600 | u16::from(skip_bytes as u8));
    }

    fn lsl_w_imm_d0(&mut self, shift: u16) {
        // LSL.W #count, D0 (`count = 1..=8`, 8 encoded as 0)
        self.w16(0xE148 | ((shift & 7) << 9));
    }

    fn ori_w_imm_d0(&mut self, imm: u16) {
        self.w16(0x0040);
        self.w16(imm);
    }

    fn andi_w_imm_d0(&mut self, imm: u16) {
        self.w16(0x0240);
        self.w16(imm);
    }

    fn move_w_imm_d1(&mut self, imm: u16) {
        self.w16(0x323C);
        self.w16(imm);
    }

    fn sub_w_d0_d1(&mut self) {
        // SUB.W D0, D1 -> D1 = D1 - D0
        self.w16(0x9240);
    }

    fn move_w_d1_d0(&mut self) {
        self.w16(0x3001);
    }

    fn movem_push_d0_d1_a0(&mut self) {
        // D0=15, D1=14, A0=7 -> 0xC080
        self.w16(0x48E7);
        self.w16(0xC080);
    }

    fn movem_pop_d0_d1_a0(&mut self) {
        // D0=0, D1=1, A0=8 -> 0x0103
        self.w16(0x4CDF);
        self.w16(0x0103);
    }

    fn jmp_abs(&mut self, target: u32) {
        self.w16(0x4EF9);
        self.w32(target);
    }

    fn stop(&mut self, sr: u16) {
        self.w16(0x4E72);
        self.w16(sr);
    }

    fn rte(&mut self) {
        self.w16(0x4E73);
    }

    /// Emits `SCB3` write for sprite `spr` at Work RAM `y_addr` with `height` tiles (non-sticky).
    fn emit_update_sprite_y(&mut self, spr: u16, y_addr: u32, height: u16) {
        self.move_w_imm_abs(0x8200 + spr, 0x003C_0000);
        self.move_w_abs_to_d0(y_addr);
        self.move_w_imm_d1(496);
        self.sub_w_d0_d1(); // D1 = 496 - y
        self.move_w_d1_d0();
        self.andi_w_imm_d0(0x01FF);
        self.lsl_w_imm_d0(7);
        self.ori_w_imm_d0(height & 0x003F);
        self.move_w_d0_to_abs(0x003C_0002);
    }

    /// Emits `SCB4` write for sprite `spr` at Work RAM `x_addr`.
    fn emit_update_sprite_x(&mut self, spr: u16, x_addr: u32) {
        self.move_w_imm_abs(0x8400 + spr, 0x003C_0000);
        self.move_w_abs_to_d0(x_addr);
        self.andi_w_imm_d0(0x01FF);
        self.lsl_w_imm_d0(7);
        self.move_w_d0_to_abs(0x003C_0002);
    }
}

/// Encodes one `16×16` 4bpp sprite tile (`pixels[y][x]` in `0..=15`) into exact 128-byte
/// Neo Geo interleaved `.neo` C-ROM format (bytes `0..64` = right 8px half, `64..128` = left 8px).
pub fn encode_crom_tile(pixels: &[[u8; 16]; 16]) -> [u8; 128] {
    let mut tile = [0u8; 128];
    for (y, row) in pixels.iter().enumerate() {
        // Right half (x = 8..16) -> offset y * 4
        let mut r_bp = [0u8; 4];
        // Left half (x = 0..8) -> offset 64 + y * 4
        let mut l_bp = [0u8; 4];
        for bit in 0..8usize {
            let pl = row[bit] & 0x0F;
            let pr = row[8 + bit] & 0x0F;
            for p in 0..4usize {
                if (pl & (1 << p)) != 0 {
                    l_bp[p] |= 1 << bit;
                }
                if (pr & (1 << p)) != 0 {
                    r_bp[p] |= 1 << bit;
                }
            }
        }
        // Authentic `.neo` / `ROM_LOAD16_BYTE` interleave stores `[bp0, bp2, bp1, bp3]`.
        let r_off = y * 4;
        tile[r_off..r_off + 4].copy_from_slice(&[r_bp[0], r_bp[2], r_bp[1], r_bp[3]]);
        let l_off = 64 + y * 4;
        tile[l_off..l_off + 4].copy_from_slice(&[l_bp[0], l_bp[2], l_bp[1], l_bp[3]]);
    }
    tile
}

/// Builds clean-room `64 KiB` C-ROM (`512` `16×16` tiles) containing distinct geometric patterns
/// (solid bars, diagonal stripes, 4-frame animated spinner tiles `4..7`, and player badges).
fn build_smoke_crom() -> Vec<u8> {
    let mut crom = vec![0u8; 64 * 1024];

    // Tile 1: Framed emerald/gold block (sticky chain segment)
    let mut t1 = [[0u8; 16]; 16];
    for (y, row) in t1.iter_mut().enumerate() {
        for (x, px) in row.iter_mut().enumerate() {
            *px = if x == 0 || x == 15 || y == 0 || y == 15 {
                2
            } else if (x + y) % 4 == 0 {
                3
            } else {
                4
            };
        }
    }
    crom[128..256].copy_from_slice(&encode_crom_tile(&t1));

    // Tile 2: Player 1 crimson diamond sprite
    let mut t2 = [[0u8; 16]; 16];
    for (y, row) in t2.iter_mut().enumerate() {
        for (x, px) in row.iter_mut().enumerate() {
            let dist = (x as i32 - 7).abs() + (y as i32 - 7).abs();
            *px = if dist <= 3 {
                1
            } else if dist <= 6 {
                5
            } else if dist == 7 {
                2
            } else {
                0
            };
        }
    }
    crom[2 * 128..3 * 128].copy_from_slice(&encode_crom_tile(&t2));

    // Tile 3: Player 2 cyan star badge
    let mut t3 = [[0u8; 16]; 16];
    for (y, row) in t3.iter_mut().enumerate() {
        for (x, px) in row.iter_mut().enumerate() {
            *px = if x == 7 || x == 8 || y == 7 || y == 8 {
                6
            } else if (3..=12).contains(&x) && (3..=12).contains(&y) {
                7
            } else {
                0
            };
        }
    }
    crom[3 * 128..4 * 128].copy_from_slice(&encode_crom_tile(&t3));

    // Tiles 4..8: 4-frame auto-animation spinner (distinct quadrant lit on each frame!)
    for frame in 0..4usize {
        let mut tf = [[0u8; 16]; 16];
        for (y, row) in tf.iter_mut().enumerate() {
            for (x, px) in row.iter_mut().enumerate() {
                let quad = (if y >= 8 { 2 } else { 0 }) | (if x >= 8 { 1 } else { 0 });
                *px = if quad == frame {
                    (2 + frame as u8) & 0x0F
                } else if x == 0 || x == 15 || y == 0 || y == 15 {
                    1
                } else {
                    8
                };
            }
        }
        let base = (4 + frame) * 128;
        crom[base..base + 128].copy_from_slice(&encode_crom_tile(&tf));
    }

    crom
}

/// Builds clean-room encoded YM2610 ADPCM-A sample ROM (`4 KiB` V1-ROM: synthetic percussive wave).
fn build_smoke_v1_rom() -> Vec<u8> {
    let mut out = vec![0u8; 4096];
    let mut acc = 0i32;
    let mut step_idx = 0u8;
    for (i, byte) in out.iter_mut().enumerate() {
        let phase0 = ((i * 2) % 32) as i32;
        let pcm0 = if phase0 < 16 { 1200 } else { -1200 };
        let hi = encode_adpcm_a_sample(pcm0, &mut acc, &mut step_idx);
        let phase1 = ((i * 2 + 1) % 32) as i32;
        let pcm1 = if phase1 < 16 { 1200 } else { -1200 };
        let lo = encode_adpcm_a_sample(pcm1, &mut acc, &mut step_idx);
        *byte = (hi << 4) | (lo & 0x0F);
    }
    out
}

/// Builds clean-room encoded YM2610 Delta-T ADPCM-B sample ROM (`4 KiB` V2-ROM: synthetic triangle).
fn build_smoke_v2_rom() -> Vec<u8> {
    let mut out = vec![0u8; 4096];
    let mut sig = 0i32;
    let mut step = ADPCM_STEP_MIN;
    for (i, byte) in out.iter_mut().enumerate() {
        let s0 = (((i * 2) % 64) as i32 - 32) * 500;
        let hi = encode_sample(s0 as i16, &mut sig, &mut step);
        let s1 = (((i * 2 + 1) % 64) as i32 - 32) * 500;
        let lo = encode_sample(s1 as i16, &mut sig, &mut step);
        *byte = (hi << 4) | (lo & 0x0F);
    }
    out
}

/// Builds the clean-room `64 KiB` Z80A M-ROM sound driver exercising YM2610 FM + SSG + ADPCM-A +
/// ADPCM-B, Timer B IRQ (`$0038`), and 68k↔Z80 NMI command/reply latch (`$0066`).
fn build_smoke_mrom() -> Vec<u8> {
    let mut mrom = vec![0x00u8; 64 * 1024];

    // ---- $0000: Cold Reset -> jump to init at $0100 ----
    mrom[0x0000] = 0xF3; // DI
    mrom[0x0001] = 0x31; // LD SP, $FFFE
    mrom[0x0002] = 0xFE;
    mrom[0x0003] = 0xFF;
    mrom[0x0004] = 0xC3; // JP $0100
    mrom[0x0005] = 0x00;
    mrom[0x0006] = 0x01;

    // ---- $0038: IM 1 IRQ Handler (YM2610 Timer B) ----
    let irq_code: &[u8] = &[
        0xF5, // PUSH AF
        0x3E, 0x27, // LD A, $27 (Timer control)
        0xD3, 0x04, // OUT ($04), A
        0x3E, 0x2A, // LD A, $2A (Reset Timer B flag, keep Timer B running & enabled)
        0xD3, 0x05, // OUT ($05), A
        0x3A, 0x02, 0xF8, // LD A, ($F802)
        0x3C, // INC A
        0x32, 0x02, 0xF8, // LD ($F802), A
        0xF1, // POP AF
        0xFB, // EI
        0xED, 0x4D, // RETI
    ];
    mrom[0x0038..0x0038 + irq_code.len()].copy_from_slice(irq_code);

    // ---- $0066: NMI Handler (68k command latch at port $00 -> reply at port $0C) ----
    let nmi_code: &[u8] = &[
        0xF5, // PUSH AF
        0xDB, 0x00, // IN A, ($00) (read 68k command)
        0x32, 0x00, 0xF8, // LD ($F800), A
        0xF6, 0x80, // OR $80 (echo ack signature back to 68k)
        0xD3, 0x0C, // OUT ($0C), A (Z80 -> 68k reply latch)
        0x3A, 0x01, 0xF8, // LD A, ($F801)
        0x3C, // INC A
        0x32, 0x01, 0xF8, // LD ($F801), A
        // Trigger ADPCM-A Ch 1 on command
        0x3E, 0x00, // LD A, $00 (Port 1 ADPCM-A Key-On)
        0xD3, 0x06, // OUT ($06), A
        0x3E, 0x02, // LD A, $02 (Ch 1 Key-On)
        0xD3, 0x07, // OUT ($07), A
        0xF1, // POP AF
        0xED, 0x45, // RETN
    ];
    mrom[0x0066..0x0066 + nmi_code.len()].copy_from_slice(nmi_code);

    // ---- $0100: Main Init (YM2610 SSG + FM Ch1 + ADPCM-A + ADPCM-B + Timer B + NMI Enable) ----
    let mut c = Vec::with_capacity(256);
    c.extend_from_slice(&[0xED, 0x56]); // IM 1
                                        // Clear Z80 status bytes $F800..$F803
    c.extend_from_slice(&[
        0xAF, 0x32, 0x00, 0xF8, 0x32, 0x01, 0xF8, 0x32, 0x02, 0xF8, 0x32, 0x03, 0xF8,
    ]);

    let emit_p0 = |v: &mut Vec<u8>, reg: u8, val: u8| {
        v.extend_from_slice(&[0x3E, reg, 0xD3, 0x04, 0x3E, val, 0xD3, 0x05]);
    };
    let emit_p1 = |v: &mut Vec<u8>, reg: u8, val: u8| {
        v.extend_from_slice(&[0x3E, reg, 0xD3, 0x06, 0x3E, val, 0xD3, 0x07]);
    };

    // 1. YM2610 SSG Ch A: audible 440 Hz tone
    emit_p0(&mut c, 0x00, 0x1C);
    emit_p0(&mut c, 0x01, 0x01);
    emit_p0(&mut c, 0x07, 0x3E); // Enable Tone A only
    emit_p0(&mut c, 0x08, 0x0B); // Volume = 11

    // 2. YM2610 FM Port 0 Channel 1 (internal slot 1: regs +1): Algorithm 7, Stereo L+R
    emit_p0(&mut c, 0xB1, 0x07);
    emit_p0(&mut c, 0xB5, 0xC0); // L+R pan
    emit_p0(&mut c, 0x31, 0x01); // Op1 MUL=1
    emit_p0(&mut c, 0x41, 0x14); // Op1 TL=20
    emit_p0(&mut c, 0x51, 0x1F); // Op1 AR=31
    emit_p0(&mut c, 0x81, 0x0F); // Op1 SL=0, RR=15
    emit_p0(&mut c, 0xA5, 0x22); // Ch1 Block 4, FNum hi
    emit_p0(&mut c, 0xA1, 0x80); // Ch1 FNum lo
    emit_p0(&mut c, 0x28, 0xF1); // Key-On Ch1 (all 4 ops)

    // 3. YM2610 ADPCM-A Ch 0 & Ch 1 (Port 1): V1-ROM 0x0000..0x0FFF
    emit_p1(&mut c, 0x01, 0x3F); // Master ATL = max
    emit_p1(&mut c, 0x08, 0xDF); // Ch0 L+R, level=31
    emit_p1(&mut c, 0x10, 0x00); // Ch0 Start lo = 0
    emit_p1(&mut c, 0x18, 0x00); // Ch0 Start hi = 0
    emit_p1(&mut c, 0x20, 0x0F); // Ch0 End lo = $0F -> $0FFF
    emit_p1(&mut c, 0x28, 0x00); // Ch0 End hi = 0
    emit_p1(&mut c, 0x09, 0xDF); // Ch1 L+R, level=31
    emit_p1(&mut c, 0x11, 0x00);
    emit_p1(&mut c, 0x19, 0x00);
    emit_p1(&mut c, 0x21, 0x0F);
    emit_p1(&mut c, 0x29, 0x00);
    emit_p1(&mut c, 0x00, 0x01); // Key-On Ch0 immediately!

    // 4. YM2610 Delta-T ADPCM-B (Port 0 $10..$1B): V2-ROM 0x0000..0x0FFF repeating
    emit_p0(&mut c, 0x11, 0xC0); // L+R pan
    emit_p0(&mut c, 0x12, 0x00); // Start lo = 0
    emit_p0(&mut c, 0x13, 0x00); // Start hi = 0
    emit_p0(&mut c, 0x14, 0x0F); // End lo = $0F -> $0FFF
    emit_p0(&mut c, 0x15, 0x00); // End hi = 0
    emit_p0(&mut c, 0x19, 0x00); // Delta-N lo
    emit_p0(&mut c, 0x1A, 0x38); // Delta-N hi (~12.1 kHz)
    emit_p0(&mut c, 0x1B, 0xB0); // Volume
    emit_p0(&mut c, 0x10, 0x90); // START + REPEAT

    // 5. YM2610 Timer B enabled (fires IRQ ~every 9 ms -> Z80 $0038)
    emit_p0(&mut c, 0x26, 0xE0);
    emit_p0(&mut c, 0x27, 0x2A);

    // 6. Reply ready `$55` (`OUT ($0C), A`) BEFORE enabling Z80 NMI (`OUT ($08), A`) + `EI`
    //    so a pending 68k command NMI fires cleanly after ready-reply rather than being overwritten.
    c.extend_from_slice(&[0x3E, 0x55, 0xD3, 0x0C, 0xD3, 0x08, 0xFB]);

    // 7. Heartbeat loop: INC ($F803) forever
    let loop_addr = 0x0100u16 + c.len() as u16;
    c.extend_from_slice(&[
        0x21,
        0x03,
        0xF8, // LD HL, $F803
        0x34, // INC (HL)
        0xC3, // JP loop_addr
        (loop_addr & 0xFF) as u8,
        (loop_addr >> 8) as u8,
    ]);

    mrom[0x0100..0x0100 + c.len()].copy_from_slice(&c);
    mrom
}

/// Builds the clean-room `64 KiB` Motorola 68000 P-ROM with valid `"NEO-GEO"` header (`$100`),
/// cart exception vectors (`$64` VBlank, `$68` Scanline Raster IRQ), and `USER` entry (`$122`).
fn build_smoke_prom() -> Vec<u8> {
    let mut prom = vec![0x00u8; 64 * 1024];

    // Assemble code at $000200
    let mut a = M68kAsm::new(0x0000_0200);

    // ---- USER Entry Point ($000200) ----
    let user_pc = a.pc();
    a.move_sr_imm(0x2700);
    a.move_b_imm_abs(0x00, 0x0030_0001); // Kick watchdog
    a.move_w_imm_abs(0x0007, 0x003C_000C); // Ack all LSPC2 IRQs
    a.move_b_imm_abs(0x00, 0x003A_001F); // Palette bank 0
    a.move_b_imm_abs(0x00, 0x003A_0001); // No shadow
    a.move_b_imm_abs(0x00, 0x003A_001B); // Cart S-ROM Fix layer

    // Initialize Work RAM state variables
    a.move_w_imm_abs(0, smoke_addrs::WRAM_FRAME_COUNTER);
    a.move_w_imm_abs(0, smoke_addrs::WRAM_RASTER_COUNT);
    a.move_w_imm_abs(120, smoke_addrs::WRAM_P1_X);
    a.move_w_imm_abs(96, smoke_addrs::WRAM_P1_Y);
    a.move_w_imm_abs(184, smoke_addrs::WRAM_P2_X);
    a.move_w_imm_abs(96, smoke_addrs::WRAM_P2_Y);
    a.move_w_imm_abs(0, smoke_addrs::WRAM_SHRINK_PHASE);

    // Initialize Palette Bank 0 (backdrop + palette 0 colors 1..8)
    a.move_w_imm_abs(0x0125, 0x0040_1FFE); // Top backdrop: deep navy
    a.move_w_imm_abs(0x7FFF, 0x0040_0002); // Color 1: white
    a.move_w_imm_abs(0x0FE2, 0x0040_0004); // Color 2: gold
    a.move_w_imm_abs(0x02E6, 0x0040_0006); // Color 3: mint
    a.move_w_imm_abs(0x0173, 0x0040_0008); // Color 4: emerald
    a.move_w_imm_abs(0x0E23, 0x0040_000A); // Color 5: crimson
    a.move_w_imm_abs(0x02DF, 0x0040_000C); // Color 6: cyan
    a.move_w_imm_abs(0x016B, 0x0040_000E); // Color 7: cobalt
    a.move_w_imm_abs(0x0648, 0x0040_0010); // Color 8: slate

    // Write Fix Layer HUD Banner `"NEOGEO SMOKE"` across row 3 (visible row 1), cols 14..26
    a.move_w_imm_abs(32, 0x003C_0004); // VRAMMOD = +32 (advance 1 column per write!)
    a.move_w_imm_abs(0x7000 + 14 * 32 + 3, 0x003C_0000);
    a.movea_l_imm(0, 0x003C_0002);
    for &ch in b"NEOGEO SMOKE" {
        a.move_w_imm_an(0, u16::from(ch));
    }
    a.move_w_imm_abs(1, 0x003C_0004); // Restore VRAMMOD = +1

    // Configure SCB1 tiles for Sprites 1, 2, 3 (sticky chain, height=2, tile 1),
    // Sprite 4 (auto-anim 4-frame, base tile 4, height=1),
    // Sprite 5 (P1 sprite, tile 2, height=1), Sprite 6 (P2 sprite, tile 3, height=1).
    for spr in 1u16..=3 {
        a.move_w_imm_abs(spr * 64, 0x003C_0000);
        a.move_w_imm_an(0, 0x0001); // Tile 1
        a.move_w_imm_an(0, 0x0000); // Pal 0
        a.move_w_imm_an(0, 0x0001); // Tile 1 (row 2)
        a.move_w_imm_an(0, 0x0000);
    }
    // Sprite 4: 4-frame auto-animation (`word1 bit 2 = 0x0004`), base tile 4
    a.move_w_imm_abs(4 * 64, 0x003C_0000);
    a.move_w_imm_an(0, 0x0004);
    a.move_w_imm_an(0, 0x0004);
    // Sprite 5: P1 diamond (tile 2)
    a.move_w_imm_abs(5 * 64, 0x003C_0000);
    a.move_w_imm_an(0, 0x0002);
    a.move_w_imm_an(0, 0x0000);
    // Sprite 6: P2 badge (tile 3)
    a.move_w_imm_abs(6 * 64, 0x003C_0000);
    a.move_w_imm_an(0, 0x0003);
    a.move_w_imm_an(0, 0x0000);

    // SCB2 shrink defaults: Sprites 1..=6 start at full scale ($0FFF)
    a.move_w_imm_abs(0x8001, 0x003C_0000);
    for _ in 1..=6 {
        a.move_w_imm_an(0, 0x0FFF);
    }

    // SCB3 Y / sticky / height:
    // Sprite 1: y = 40 -> raw_y = 496 - 40 = 456, non-sticky, height = 2
    // Sprite 2 & 3: sticky bit = 0x0040! (chains horizontally after Sprite 1!)
    // Sprite 4: y = 40, height = 1 (auto-anim spinner)
    // Sprite 5 & 6: y = 96, height = 1 (P1/P2 sprites)
    a.move_w_imm_abs(0x8201, 0x003C_0000);
    a.move_w_imm_an(0, ((496 - 40) << 7) | 2); // Sprite 1
    a.move_w_imm_an(0, 0x0040); // Sprite 2 (sticky)
    a.move_w_imm_an(0, 0x0040); // Sprite 3 (sticky)
    a.move_w_imm_an(0, ((496 - 40) << 7) | 1); // Sprite 4
    a.move_w_imm_an(0, ((496 - 96) << 7) | 1); // Sprite 5
    a.move_w_imm_an(0, ((496 - 96) << 7) | 1); // Sprite 6

    // SCB4 X positions: Sprite 1 at x=32, Sprite 4 at x=240, Sprite 5 at x=120, Sprite 6 at x=184
    a.move_w_imm_abs(0x8401, 0x003C_0000);
    a.move_w_imm_an(0, 32 << 7);
    a.move_w_imm_an(0, 0); // sticky ignores SCB4
    a.move_w_imm_an(0, 0); // sticky ignores SCB4
    a.move_w_imm_an(0, 240 << 7);
    a.move_w_imm_an(0, 120 << 7);
    a.move_w_imm_an(0, 184 << 7);

    // Send initial sound command $01 to Z80 via $320000 (triggers Z80 NMI!)
    a.move_b_imm_abs(0x01, 0x0032_0000);

    // Configure LSPC2 Scanline Raster Timer IRQ (IPL2):
    // Reload = 128 * 384 = 49_152 pixels (~mid-screen split around active y = 112)
    // LSPCMODE = AA speed 2 (0x0200) | reload on VBlank (0x0040) | timer IRQ enable (0x0010)
    a.move_w_imm_abs(0x0250, 0x003C_0006);
    a.move_w_imm_abs(0x0000, 0x003C_0008);
    a.move_w_imm_abs(49_152, 0x003C_000A);

    // Enable 68000 interrupts and wait cleanly for VBlank & Raster IRQs in low-overhead STOP loop
    a.move_sr_imm(0x2000);
    let main_loop = a.pc();
    a.stop(0x2000);
    a.jmp_abs(main_loop);

    // ---- IPL1 VBlank Interrupt Handler ($000064) ----
    let vblank_pc = a.pc();
    a.movem_push_d0_d1_a0();
    a.move_b_imm_abs(0x00, 0x0030_0001); // Kick watchdog
    a.move_w_imm_abs(0x0004, 0x003C_000C); // Ack VBlank IRQ (IPL1)
    a.move_w_imm_abs(0x0125, 0x0040_1FFE); // Restore top-half deep navy backdrop
    a.addq_w_abs(1, smoke_addrs::WRAM_FRAME_COUNTER);

    // Read Z80 reply latch ($320000) into Work RAM
    a.move_b_abs_to_abs(0x0032_0000, smoke_addrs::WRAM_Z80_REPLY);

    // Poll Player 1 ($300000, active-LOW: 0=Up, 1=Down, 2=Left, 3=Right)
    a.move_b_abs_to_d0(0x0030_0000);
    a.move_b_d0_to_abs(smoke_addrs::WRAM_P1_RAW);
    a.btst_imm_d0(0);
    a.bne_s(6);
    a.subq_w_abs(2, smoke_addrs::WRAM_P1_Y);
    a.btst_imm_d0(1);
    a.bne_s(6);
    a.addq_w_abs(2, smoke_addrs::WRAM_P1_Y);
    a.btst_imm_d0(2);
    a.bne_s(6);
    a.subq_w_abs(2, smoke_addrs::WRAM_P1_X);
    a.btst_imm_d0(3);
    a.bne_s(6);
    a.addq_w_abs(2, smoke_addrs::WRAM_P1_X);

    // Poll Player 2 ($340000, active-LOW: 0=Up, 1=Down, 2=Left, 3=Right)
    a.move_b_abs_to_d0(0x0034_0000);
    a.move_b_d0_to_abs(smoke_addrs::WRAM_P2_RAW);
    a.btst_imm_d0(0);
    a.bne_s(6);
    a.subq_w_abs(2, smoke_addrs::WRAM_P2_Y);
    a.btst_imm_d0(1);
    a.bne_s(6);
    a.addq_w_abs(2, smoke_addrs::WRAM_P2_Y);
    a.btst_imm_d0(2);
    a.bne_s(6);
    a.subq_w_abs(2, smoke_addrs::WRAM_P2_X);
    a.btst_imm_d0(3);
    a.bne_s(6);
    a.addq_w_abs(2, smoke_addrs::WRAM_P2_X);

    // Update Sprite 5 (P1) and Sprite 6 (P2) positions in SCB3/SCB4
    a.emit_update_sprite_y(5, smoke_addrs::WRAM_P1_Y, 1);
    a.emit_update_sprite_x(5, smoke_addrs::WRAM_P1_X);
    a.emit_update_sprite_y(6, smoke_addrs::WRAM_P2_Y, 1);
    a.emit_update_sprite_x(6, smoke_addrs::WRAM_P2_X);

    // Animate sticky-chained Sprites 1..=3 X/Y shrink smoothly in SCB2 ($8001..$8003)
    a.addq_w_abs(1, smoke_addrs::WRAM_SHRINK_PHASE);
    a.move_w_abs_to_d0(smoke_addrs::WRAM_SHRINK_PHASE);
    a.andi_w_imm_d0(0x0007);
    a.ori_w_imm_d0(0x0008); // h_shrink cycles 8..15 (9..16 px wide)
    a.lsl_w_imm_d0(8);
    a.ori_w_imm_d0(0x00C0); // v_shrink = 0xC0 (75% height)
    a.move_w_imm_abs(0x8001, 0x003C_0000);
    a.move_w_imm_abs(1, 0x003C_0004);
    a.move_w_d0_to_abs(0x003C_0002);
    a.move_w_d0_to_abs(0x003C_0002);
    a.move_w_d0_to_abs(0x003C_0002);

    // Persist magic + frame counter to AES Memory Card ($800001/$800003)
    a.move_b_imm_abs(0x00, 0x003A_0005); // REG_CRDUNLOCK1
    a.move_b_imm_abs(0x00, 0x003A_0017); // REG_CRDUNLOCK2
    a.move_b_imm_abs(0xA5, smoke_addrs::MEMCARD_MAGIC_ADDR);
    a.move_b_abs_to_abs(
        smoke_addrs::WRAM_FRAME_COUNTER + 1,
        smoke_addrs::MEMCARD_FRAME_ADDR,
    );
    a.move_b_imm_abs(0x00, 0x003A_0015); // REG_CRDLOCK1
    a.move_b_imm_abs(0x00, 0x003A_0007); // REG_CRDLOCK2

    // Persist magic + frame counter to MVS Backup NVRAM ($D00000/$D00002)
    a.move_b_imm_abs(0x00, 0x003A_001D); // REG_SRAMUNLOCK
    a.move_w_imm_abs(0x5AA5, smoke_addrs::NVRAM_MAGIC_ADDR);
    a.move_w_abs_to_d0(smoke_addrs::WRAM_FRAME_COUNTER);
    a.move_w_d0_to_abs(smoke_addrs::NVRAM_FRAME_ADDR);
    a.move_b_imm_abs(0x00, 0x003A_000D); // REG_SRAMLOCK

    a.movem_pop_d0_d1_a0();
    a.rte();

    // ---- IPL2 Scanline Raster Timer Interrupt Handler ($000068) ----
    let raster_pc = a.pc();
    a.move_w_imm_abs(0x0002, 0x003C_000C); // Ack Timer IRQ (IPL2)
    a.addq_w_abs(1, smoke_addrs::WRAM_RASTER_COUNT);
    a.move_w_imm_abs(0x0412, 0x0040_1FFE); // Bottom-half warm burgundy raster split!
    a.rte();

    // ---- Default RTE ----
    let default_rte_pc = a.pc();
    a.rte();

    // Write assembled code into P-ROM at $000200
    prom[0x0200..0x0200 + a.buf.len()].copy_from_slice(&a.buf);

    // Populate Cartridge 68000 Exception Vector Table ($000000..$0000FF)
    let put_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };
    put_u32(&mut prom, 0x00, 0x0010_F300); // Initial SSP
    put_u32(&mut prom, 0x04, user_pc); // Initial PC
    for v in 2..64usize {
        put_u32(&mut prom, v * 4, default_rte_pc);
    }
    put_u32(&mut prom, 0x64, vblank_pc); // IPL1: VBlank
    put_u32(&mut prom, 0x68, raster_pc); // IPL2: Scanline Raster Timer

    // Standard Neo Geo Cartridge Header (`$000100..$000140`)
    prom[0x0100..0x0107].copy_from_slice(b"NEO-GEO");
    prom[0x0107] = 0x00;
    prom[0x0108..0x010A].copy_from_slice(&0x9999u16.to_be_bytes()); // Synthetic homebrew NGH
    put_u32(&mut prom, 0x010A, 0x0001_0000); // 64 KiB P-ROM size
                                             // `$000122`: `JMP USER` (`4EF9 <user_pc>`)
    prom[0x0122..0x0124].copy_from_slice(&0x4EF9u16.to_be_bytes());
    put_u32(&mut prom, 0x0124, user_pc);
    // `$000128` PLAYER_START, `$00012E` DEMO_END, `$000134` COIN_SOUND -> `RTS`
    for off in [0x0128usize, 0x012E, 0x0134] {
        prom[off..off + 2].copy_from_slice(&0x4E75u16.to_be_bytes());
    }

    prom
}

/// Packs raw unencrypted P, S, M, V1, V2, C ROM byte slices into a valid unencrypted `.neo`
/// container (`NEO\x01` 4096-byte header + concatenated ROM payloads).
#[allow(clippy::too_many_arguments)]
pub fn pack_unencrypted_neo_container(
    name: &str,
    manufacturer: &str,
    ngh: u32,
    p_rom: &[u8],
    s_rom: &[u8],
    m_rom: &[u8],
    v1_rom: &[u8],
    v2_rom: &[u8],
    c_rom: &[u8],
) -> Vec<u8> {
    let total = NEO_HEADER_BYTES
        + p_rom.len()
        + s_rom.len()
        + m_rom.len()
        + v1_rom.len()
        + v2_rom.len()
        + c_rom.len();
    let mut out = vec![0u8; total];
    out[0..4].copy_from_slice(b"NEO\x01");
    out[4..8].copy_from_slice(&(p_rom.len() as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(s_rom.len() as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(m_rom.len() as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(v1_rom.len() as u32).to_le_bytes());
    out[20..24].copy_from_slice(&(v2_rom.len() as u32).to_le_bytes());
    out[24..28].copy_from_slice(&(c_rom.len() as u32).to_le_bytes());
    out[28..32].copy_from_slice(&2026u32.to_le_bytes()); // Year
    out[32..36].copy_from_slice(&1u32.to_le_bytes()); // Genre
    out[36..40].copy_from_slice(&0u32.to_le_bytes()); // Screenshot
    out[40..44].copy_from_slice(&ngh.to_le_bytes());

    let name_bytes = name.as_bytes();
    let nlen = name_bytes.len().min(32);
    out[44..44 + nlen].copy_from_slice(&name_bytes[..nlen]);
    let manu_bytes = manufacturer.as_bytes();
    let mlen = manu_bytes.len().min(16);
    out[77..77 + mlen].copy_from_slice(&manu_bytes[..mlen]);

    let mut cur = NEO_HEADER_BYTES;
    for part in [p_rom, s_rom, m_rom, v1_rom, v2_rom, c_rom] {
        out[cur..cur + part.len()].copy_from_slice(part);
        cur += part.len();
    }
    out
}

/// Builds the 100% clean-room built-in SNK Neo Geo synthetic smoke & benchmark `.neo` ROM.
pub fn build_synthetic_smoke_rom() -> Vec<u8> {
    let p_rom = build_smoke_prom();
    let s_rom = build_clean_room_sfix_rom();
    let m_rom = build_smoke_mrom();
    let v1_rom = build_smoke_v1_rom();
    let v2_rom = build_smoke_v2_rom();
    let c_rom = build_smoke_crom();
    pack_unencrypted_neo_container(
        "WASMULATOR NEOGEO SMOKE",
        "CLEAN-ROOM",
        0x9999,
        &p_rom,
        &s_rom,
        &m_rom,
        &v1_rom,
        &v2_rom,
        &c_rom,
    )
}
