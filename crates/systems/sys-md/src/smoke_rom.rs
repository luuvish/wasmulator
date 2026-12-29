// SPDX-License-Identifier: MIT
//! Clean-room synthetic Sega Mega Drive / Genesis smoke & benchmark ROM builder.
//!
//! Assembles a 100% original 64 KiB Mega Drive cartridge ROM (`build_synthetic_smoke_rom()`)
//! with valid 68000 exception vectors, Mega Drive header (`"SEGA MEGA DRIVE "`, `"RA"` 8 KiB
//! battery SRAM, `"JUE"` region, valid checksum), and working 68000 + Z80 machine code that:
//! - Initializes YM7101 VDP (`H40` 320×224, `VINT`, `HINT` mid-frame water palette split,
//!   Plane A, Plane B, Sprite 0, CRAM gradient, and H-scroll).
//! - Boots the Z80 via `BUSREQ`/`RESET`, uploading a Z80 sound program that configures
//!   YM2612 Ch1 FM + SN76489 PSG Ch0 tones and ticks a heartbeat byte at Z80 RAM `$1000`.
//! - Reads Player 1 controller input (`$A10003`) every VBlank to move Sprite 0 on screen.
//! - Enables battery SRAM (`$A130F1`) and persists a live signature + frame counter.

/// Well-known guest addresses used by [`build_synthetic_smoke_rom`] for deterministic tests.
pub mod smoke_addrs {
    /// 68000 Work RAM 16-bit frame counter (`0xFF0000`).
    pub const WRAM_FRAME_COUNTER: u32 = 0x00FF_0000;
    /// 68000 Work RAM 16-bit HINT counter (`0xFF0002`).
    pub const WRAM_HINT_COUNTER: u32 = 0x00FF_0002;
    /// 68000 Work RAM Sprite 0 raw X coordinate (`0xFF0004`, starts at `128 + 140 = 268`).
    pub const WRAM_SPRITE_X: u32 = 0x00FF_0004;
    /// 68000 Work RAM Sprite 0 raw Y coordinate (`0xFF0006`, starts at `128 + 96 = 224`).
    pub const WRAM_SPRITE_Y: u32 = 0x00FF_0006;
    /// 68000 Work RAM last polled Player 1 pad byte (TH=1) (`0xFF0008`).
    pub const WRAM_PAD1_HI: u32 = 0x00FF_0008;
    /// 68000 Work RAM last polled Player 1 pad byte (TH=0) (`0xFF0009`).
    pub const WRAM_PAD1_LO: u32 = 0x00FF_0009;
    /// Battery SRAM odd-lane magic signature byte (`0x200001`, written as `0x5A`).
    pub const SRAM_MAGIC_ADDR: u32 = 0x0020_0001;
    /// Battery SRAM odd-lane live frame counter low byte (`0x200003`).
    pub const SRAM_FRAME_ADDR: u32 = 0x0020_0003;
    /// Z80 RAM heartbeat counter (`0x1000`, incremented continuously by Z80 driver).
    pub const Z80_HEARTBEAT_ADDR: u16 = 0x1000;
}

/// Minimal big-endian Motorola 68000 code emitter for clean-room synthetic test ROMs.
struct M68kAsm {
    buf: Vec<u8>,
    origin: u32,
}

impl M68kAsm {
    fn new(origin: u32) -> Self {
        Self {
            buf: Vec::with_capacity(2048),
            origin,
        }
    }

    fn pc(&self) -> u32 {
        self.origin + self.buf.len() as u32
    }

    fn w16(&mut self, val: u16) {
        self.buf.extend_from_slice(&val.to_be_bytes());
    }

    fn w32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_be_bytes());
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

    fn movea_l_imm(&mut self, an: u16, imm: u32) {
        self.w16(0x207C | ((an & 7) << 9));
        self.w32(imm);
    }

    fn move_w_imm_an(&mut self, an: u16, imm: u16) {
        self.w16(0x30BC | ((an & 7) << 9));
        self.w16(imm);
    }

    fn move_l_imm_an(&mut self, an: u16, imm: u32) {
        self.w16(0x20BC | ((an & 7) << 9));
        self.w32(imm);
    }

    fn move_w_abs_to_an(&mut self, src_addr: u32, an: u16) {
        self.w16(0x30B9 | ((an & 7) << 9));
        self.w32(src_addr);
    }

    fn move_b_abs_to_d0(&mut self, src_addr: u32) {
        self.w16(0x1039);
        self.w32(src_addr);
    }

    fn move_b_d0_to_abs(&mut self, dst_addr: u32) {
        self.w16(0x13C0);
        self.w32(dst_addr);
    }

    fn move_b_abs_to_abs(&mut self, src_addr: u32, dst_addr: u32) {
        self.w16(0x13F9);
        self.w32(src_addr);
        self.w32(dst_addr);
    }

    fn moveq(&mut self, dn: u16, imm: i8) {
        self.w16(0x7000 | ((dn & 7) << 9) | u16::from(imm as u8));
    }

    fn move_w_imm_dn(&mut self, dn: u16, imm: u16) {
        self.w16(0x303C | ((dn & 7) << 9));
        self.w16(imm);
    }

    fn move_b_a0_post_to_a1_post(&mut self) {
        self.w16(0x12D8);
    }

    fn dbra(&mut self, dn: u16, target_pc: u32) {
        self.w16(0x51C8 | (dn & 7));
        let disp = target_pc.wrapping_sub(self.pc()) as i16;
        self.w16(disp as u16);
    }

    fn btst_imm_d0(&mut self, bit: u8) {
        self.w16(0x0800);
        self.w16(u16::from(bit));
    }

    fn bne_s(&mut self, skip_bytes: i8) {
        self.w16(0x6600 | u16::from(skip_bytes as u8));
    }

    fn bra_s(&mut self, disp: i8) {
        self.w16(0x6000 | u16::from(disp as u8));
    }

    fn addq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5079 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn subq_w_abs(&mut self, imm: u16, addr: u32) {
        self.w16(0x5179 | ((imm & 7) << 9));
        self.w32(addr);
    }

    fn stop(&mut self, sr_imm: u16) {
        self.w16(0x4E72);
        self.w16(sr_imm);
    }

    fn rte(&mut self) {
        self.w16(0x4E73);
    }

    fn movem_push_d0_a0_a1(&mut self) {
        self.w16(0x48E7);
        self.w16(0x80C0);
    }

    fn movem_pop_d0_a0_a1(&mut self) {
        self.w16(0x4CDF);
        self.w16(0x0301);
    }
}

/// Builds a compact clean-room Z80 sound driver uploaded to Z80 RAM `$0000`.
///
/// Configures YM2612 Ch1 FM audible sine carrier + SN76489 PSG Ch0 square tone,
/// then continuously increments the heartbeat counter at Z80 RAM `$1000`.
fn build_z80_sound_driver() -> Vec<u8> {
    let mut z = Vec::with_capacity(128);
    // DI; LD SP, 0x1FFF
    z.extend_from_slice(&[0xF3, 0x31, 0xFF, 0x1F]);
    // LD HL, 0x4000 (YM2612 Port 0)
    z.extend_from_slice(&[0x21, 0x00, 0x40]);

    let ym_writes: &[(u8, u8)] = &[
        (0x22, 0x00), // LFO off
        (0x2B, 0x00), // DAC off
        (0xB0, 0x07), // Ch1 Algorithm 7 (4 carriers), Feedback 0
        (0xB4, 0xC0), // Ch1 stereo L+R
        (0x30, 0x01), // Op1 MUL=1
        (0x40, 0x10), // Op1 TL=16
        (0x50, 0x1F), // Op1 AR=31
        (0x60, 0x00), // Op1 D1R=0
        (0x70, 0x00), // Op1 D2R=0
        (0x80, 0x0F), // Op1 SL=0, RR=15
        (0xA4, 0x22), // Ch1 Octave 4, FNum hi
        (0xA0, 0x84), // Ch1 FNum lo (~440 Hz)
        (0x28, 0xF0), // Ch1 Key-On all 4 operators
    ];
    for &(reg, val) in ym_writes {
        // LD (HL), reg; INC L; LD (HL), val; DEC L
        z.extend_from_slice(&[0x36, reg, 0x2C, 0x36, val, 0x2D]);
    }

    // SN76489 PSG Ch0 square wave (~443 Hz, attenuation 2)
    for &b in &[0x8Cu8, 0x0Fu8, 0x92u8] {
        z.extend_from_slice(&[0x3E, b, 0x32, 0x11, 0x7F]);
    }

    // Heartbeat loop: LD HL, 0x1000; loop: INC (HL); JR loop
    z.extend_from_slice(&[0x21, 0x00, 0x10, 0x34, 0x18, 0xFD]);
    z
}

#[inline]
const fn vdp_vram_write_cmd(addr: u16) -> u32 {
    let lo = ((addr & 0x3FFF) as u32) | 0x4000;
    let hi = (addr >> 14) as u32;
    (lo << 16) | hi
}

#[inline]
const fn vdp_cram_write_cmd(idx: u16) -> u32 {
    let addr = (idx & 0x3F) << 1;
    let lo = ((addr & 0x3FFF) as u32) | 0xC000;
    lo << 16
}

/// Builds a 100% clean-room 64 KiB synthetic Sega Mega Drive smoke & benchmark cartridge ROM.
pub fn build_synthetic_smoke_rom() -> Vec<u8> {
    const ROM_SIZE: usize = 65_536;
    const ENTRY_PC: u32 = 0x000200;
    const HINT_PC: u32 = 0x000600;
    const VINT_PC: u32 = 0x000640;
    const Z80_DATA_PC: u32 = 0x000900;

    let mut rom = vec![0u8; ROM_SIZE];

    // ---- 1. 68000 Exception Vector Table (`0x000000..=0x0000FF`) ----
    let write_u32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };
    write_u32(&mut rom, 0x00, 0x00FF_FE00); // Initial SSP
    write_u32(&mut rom, 0x04, ENTRY_PC); // Initial PC
                                         // Default unused exception vectors to an RTE stub at `0x0005FC`
    for vec_idx in 2..64usize {
        write_u32(&mut rom, vec_idx * 4, 0x0000_05FC);
    }
    write_u32(&mut rom, 28 * 4, HINT_PC); // Level 4 Autovector (HINT)
    write_u32(&mut rom, 30 * 4, VINT_PC); // Level 6 Autovector (VINT)
    rom[0x05FC..0x05FE].copy_from_slice(&0x4E73u16.to_be_bytes()); // RTE

    // ---- 2. Standard Sega Mega Drive Cartridge Header (`0x000100..=0x0001FF`) ----
    rom[0x100..0x110].copy_from_slice(b"SEGA MEGA DRIVE ");
    rom[0x110..0x120].copy_from_slice(b"(C)WASM 2026.DEC");
    let title = b"WASMULATOR MD CLEAN-ROOM SMOKE TEST             ";
    rom[0x120..0x150].copy_from_slice(title);
    rom[0x150..0x180].copy_from_slice(title);
    rom[0x180..0x18E].copy_from_slice(b"GM WM-00011-00");
    rom[0x190..0x1A0].copy_from_slice(b"J6              ");
    write_u32(&mut rom, 0x1A0, 0x0000_0000); // ROM start
    write_u32(&mut rom, 0x1A4, (ROM_SIZE - 1) as u32); // ROM end
    write_u32(&mut rom, 0x1A8, 0x00FF_0000); // RAM start
    write_u32(&mut rom, 0x1AC, 0x00FF_FFFF); // RAM end
                                             // Battery-backed odd-lane 8 KiB SRAM (`0x200001..=0x203FFF`)
    rom[0x1B0..0x1B4].copy_from_slice(&[b'R', b'A', 0xF8, 0x20]);
    write_u32(&mut rom, 0x1B4, 0x0020_0001);
    write_u32(&mut rom, 0x1B8, 0x0020_3FFF);
    rom[0x1F0..0x200].copy_from_slice(b"JUE             ");

    // ---- 3. Embed Z80 sound driver binary at `Z80_DATA_PC` ----
    let z80_drv = build_z80_sound_driver();
    let z80_len = z80_drv.len();
    rom[Z80_DATA_PC as usize..Z80_DATA_PC as usize + z80_len].copy_from_slice(&z80_drv);

    // ---- 4. 68000 Cold-Boot Initialization Routine (`ENTRY_PC = 0x000200`) ----
    let mut a = M68kAsm::new(ENTRY_PC);

    // Clean-room TMSS latch write ('SEGA' -> $A14000)
    a.move_l_imm_abs(0x5345_4741, 0x00A1_4000);

    // Setup VDP registers via A1 = $C00004 (ctrl), A2 = $C00000 (data)
    a.movea_l_imm(1, 0x00C0_0004);
    a.movea_l_imm(2, 0x00C0_0000);

    let vdp_regs: &[(u8, u8)] = &[
        (0, 0x14),  // HINT enabled (IE1=1), Mode 5
        (1, 0x74),  // Display ON, VINT enabled (IE0=1), DMA enabled, V28, Mode 5
        (2, 0x30),  // Plane A nametable @ $C000
        (3, 0x2C),  // Window nametable @ $B000
        (4, 0x07),  // Plane B nametable @ $E000
        (5, 0x6C),  // SAT @ $D800
        (7, 0x00),  // Backdrop = Palette 0, Color 0
        (10, 111),  // HINT every 112 lines (mid-frame water split!)
        (11, 0x00), // Full-screen H-scroll & V-scroll
        (12, 0x81), // H40 (320px), progressive
        (13, 0x37), // H-scroll table @ $DC00
        (15, 0x02), // Auto-increment = 2 bytes
        (16, 0x01), // Plane size = 64×32 cells
        (17, 0x00), // Window H disabled
        (18, 0x00), // Window V disabled
    ];
    for &(reg, val) in vdp_regs {
        a.move_w_imm_an(1, 0x8000 | (u16::from(reg) << 8) | u16::from(val));
    }

    // Load CRAM colors (Palette 0 = sky/terrain/hills, Palette 1 = gold/red sprite)
    a.move_l_imm_an(1, vdp_cram_write_cmd(0));
    let pal0: [u16; 16] = [
        0x0E62, 0x02A2, 0x04E4, 0x0080, 0x0EE0, 0x00EE, 0x0E0E, 0x0EEE, 0x0444, 0x0888, 0x0CCC,
        0x004E, 0x008E, 0x00CE, 0x026C, 0x0AAA,
    ];
    for &c in &pal0 {
        a.move_w_imm_an(2, c);
    }
    let pal1: [u16; 16] = [
        0x0000, 0x00EE, 0x008E, 0x002E, 0x0EEE, 0x0EA0, 0x0E40, 0x080E, 0x0222, 0x0444, 0x0666,
        0x0888, 0x0AAA, 0x0CCC, 0x0EEE, 0x00E0,
    ];
    for &c in &pal1 {
        a.move_w_imm_an(2, c);
    }

    // Upload Tile 1 (Plane B checkerboard, colors 1 & 2), Tile 2 (Plane A stripes, colors 3 & 4),
    // and Tile 3 (Sprite solid gold box, colors 1 & 4) into VRAM `$0020..$007F`.
    a.move_l_imm_an(1, vdp_vram_write_cmd(0x0020));
    // Tile 1 (16 words: includes transparent color 0 on left/right columns so backdrop HINT split is visible!)
    for row in 0..8u16 {
        let pat = if (row & 4) == 0 {
            0x0011_2200u32
        } else {
            0x0022_1100u32
        };
        a.move_l_imm_an(2, pat);
    }
    // Tile 2 (16 words)
    for row in 0..8u16 {
        let pat = if (row & 2) == 0 {
            0x0033_3300u32
        } else {
            0x0044_4400u32
        };
        a.move_l_imm_an(2, pat);
    }
    // Tile 3 (16 words — Sprite 0)
    for row in 0..8u16 {
        let pat = if row == 0 || row == 7 {
            0x4444_4444u32
        } else {
            0x4111_1114u32
        };
        a.move_l_imm_an(2, pat);
    }

    // Fill Plane B ($E000, 64×32 = 2048 tiles) with Tile 1
    a.move_l_imm_an(1, vdp_vram_write_cmd(0xE000));
    a.move_w_imm_dn(0, 2047);
    let pb_loop = a.pc();
    a.move_w_imm_an(2, 0x0001);
    a.dbra(0, pb_loop);

    // Fill Plane A ($C000, 64×32 = 2048 tiles) with Tile 2 on row 10..15 (visible parallax band)
    a.move_l_imm_an(1, vdp_vram_write_cmd(0xC500));
    a.move_w_imm_dn(0, 64 * 6 - 1);
    let pa_loop = a.pc();
    a.move_w_imm_an(2, 0x0002);
    a.dbra(0, pa_loop);

    // Initialize Sprite 0 in WRAM (`X = 268`, `Y = 224`) and SAT `$D800` (2×2 cells, Tile 3, Pal 1, high prio)
    a.move_w_imm_abs(0, smoke_addrs::WRAM_FRAME_COUNTER);
    a.move_w_imm_abs(0, smoke_addrs::WRAM_HINT_COUNTER);
    a.move_w_imm_abs(128 + 140, smoke_addrs::WRAM_SPRITE_X);
    a.move_w_imm_abs(128 + 96, smoke_addrs::WRAM_SPRITE_Y);

    a.move_l_imm_an(1, vdp_vram_write_cmd(0xD800));
    a.move_w_imm_an(2, 128 + 96); // Y
    a.move_w_imm_an(2, 0x0500); // Size 2×2 (16×16), link = 0
    a.move_w_imm_an(2, 0xA003); // High prio, Pal 1, Tile 3
    a.move_w_imm_an(2, 128 + 140); // X

    // Configure Controller Port 1 CTRL = 0x40 (TH output)
    a.move_b_imm_abs(0x40, 0x00A1_0009);
    a.move_b_imm_abs(0x40, 0x00A1_0003);

    // Upload Z80 sound driver via BUSREQ & RESET
    a.move_w_imm_abs(0x0100, 0x00A1_1100); // Request Z80 bus
    a.move_w_imm_abs(0x0100, 0x00A1_1200); // Release Z80 reset (so busreq grants cleanly)
    a.movea_l_imm(0, Z80_DATA_PC);
    a.movea_l_imm(1, 0x00A0_0000);
    a.move_w_imm_dn(0, (z80_len - 1) as u16);
    let z_copy_loop = a.pc();
    a.move_b_a0_post_to_a1_post();
    a.dbra(0, z_copy_loop);
    a.move_w_imm_abs(0x0000, 0x00A1_1200); // Pulse Z80 reset low
    a.move_w_imm_abs(0x0000, 0x00A1_1100); // Release Z80 bus
    a.move_w_imm_abs(0x0100, 0x00A1_1200); // Start Z80 execution!

    // Enable SRAM ($A130F1 = 1) and write magic signature 0x5A at $200001
    a.move_b_imm_abs(0x01, 0x00A1_30F1);
    a.move_b_imm_abs(0x5A, smoke_addrs::SRAM_MAGIC_ADDR);

    // Main loop: enable interrupts (IPM=0) and wait cleanly for VINT/HINT
    let main_loop = a.pc();
    a.stop(0x2000);
    let back_disp = main_loop.wrapping_sub(a.pc() + 2) as i8;
    a.bra_s(back_disp);

    assert!(a.pc() < HINT_PC, "entry code overlapped HINT handler");
    rom[ENTRY_PC as usize..ENTRY_PC as usize + a.buf.len()].copy_from_slice(&a.buf);

    // ---- 5. HINT Handler (`HINT_PC = 0x000600`) — Mid-Frame Water Palette Split ----
    let mut h = M68kAsm::new(HINT_PC);
    h.addq_w_abs(1, smoke_addrs::WRAM_HINT_COUNTER);
    // Swap backdrop CRAM color 0 to deep underwater blue (`0x0A40`)
    h.move_l_imm_abs(vdp_cram_write_cmd(0), 0x00C0_0004);
    h.move_w_imm_abs(0x0A40, 0x00C0_0000);
    h.rte();
    assert!(h.pc() < VINT_PC, "HINT handler overlapped VINT handler");
    rom[HINT_PC as usize..HINT_PC as usize + h.buf.len()].copy_from_slice(&h.buf);

    // ---- 6. VINT Handler (`VINT_PC = 0x000640`) — Controller, Sprite, Scroll & SRAM ----
    let mut v = M68kAsm::new(VINT_PC);
    v.movem_push_d0_a0_a1();
    v.movea_l_imm(1, 0x00C0_0000);

    // Restore top-of-frame sky CRAM color 0 (`0x0E62`)
    v.move_l_imm_abs(vdp_cram_write_cmd(0), 0x00C0_0004);
    v.move_w_imm_an(1, 0x0E62);

    // Increment 68k WRAM frame counter & persist low byte to SRAM `$200003`
    v.addq_w_abs(1, smoke_addrs::WRAM_FRAME_COUNTER);
    v.move_b_abs_to_abs(
        smoke_addrs::WRAM_FRAME_COUNTER + 1,
        smoke_addrs::SRAM_FRAME_ADDR,
    );

    // Update Plane A H-Scroll at VRAM `$DC00` with frame counter
    v.move_l_imm_abs(vdp_vram_write_cmd(0xDC00), 0x00C0_0004);
    v.move_w_abs_to_an(smoke_addrs::WRAM_FRAME_COUNTER, 1);

    // Poll Player 1 pad: TH = 1 (`C, B, Right, Left, Down, Up` active-LOW)
    v.move_b_imm_abs(0x40, 0x00A1_0003);
    v.move_b_abs_to_d0(0x00A1_0003);
    v.move_b_d0_to_abs(smoke_addrs::WRAM_PAD1_HI);

    // Move Sprite 0 X/Y by ±2 px on Right/Left/Down/Up press (active-LOW bits 3/2/1/0)
    // Bit 3 = Right
    v.btst_imm_d0(3);
    v.bne_s(6); // skip 6-byte ADDQ.W #2, (abs.L)
    v.addq_w_abs(2, smoke_addrs::WRAM_SPRITE_X);
    // Bit 2 = Left
    v.btst_imm_d0(2);
    v.bne_s(6);
    v.subq_w_abs(2, smoke_addrs::WRAM_SPRITE_X);
    // Bit 1 = Down
    v.btst_imm_d0(1);
    v.bne_s(6);
    v.addq_w_abs(2, smoke_addrs::WRAM_SPRITE_Y);
    // Bit 0 = Up
    v.btst_imm_d0(0);
    v.bne_s(6);
    v.subq_w_abs(2, smoke_addrs::WRAM_SPRITE_Y);

    // Poll TH = 0 (`Start, A, 0, 0, Down, Up`) and store into WRAM_PAD1_LO
    v.move_b_imm_abs(0x00, 0x00A1_0003);
    v.move_b_abs_to_d0(0x00A1_0003);
    v.move_b_d0_to_abs(smoke_addrs::WRAM_PAD1_LO);
    v.move_b_imm_abs(0x40, 0x00A1_0003);

    // Write updated Sprite 0 Y (`$D800`) and X (`$D806`) to VRAM SAT
    v.move_l_imm_abs(vdp_vram_write_cmd(0xD800), 0x00C0_0004);
    v.move_w_abs_to_an(smoke_addrs::WRAM_SPRITE_Y, 1);
    v.move_l_imm_abs(vdp_vram_write_cmd(0xD806), 0x00C0_0004);
    v.move_w_abs_to_an(smoke_addrs::WRAM_SPRITE_X, 1);

    v.moveq(0, 0);
    v.movem_pop_d0_a0_a1();
    v.rte();

    assert!(v.pc() < Z80_DATA_PC, "VINT handler overlapped Z80 driver");
    rom[VINT_PC as usize..VINT_PC as usize + v.buf.len()].copy_from_slice(&v.buf);

    // ---- 7. Compute standard 16-bit big-endian ROM header checksum (`0x000200..ROM_SIZE`) ----
    let mut sum = 0u16;
    for chunk in rom[0x200..].chunks_exact(2) {
        sum = sum.wrapping_add(u16::from_be_bytes([chunk[0], chunk[1]]));
    }
    rom[0x18E..0x190].copy_from_slice(&sum.to_be_bytes());

    rom
}
