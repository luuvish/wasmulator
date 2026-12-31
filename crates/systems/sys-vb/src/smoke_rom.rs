// SPDX-License-Identifier: MIT
//! Clean-room built-in synthetic NEC V810 Nintendo Virtual Boy smoke ROM
//! (`build_synthetic_smoke_rom()`).
//!
//! Real assembled NEC V810 machine code (ZERO commercial assets/titles/hashes) exercising:
//! - NEC V810 FPU (`CVT.WS`, `ADDF.S`, `MULF.S`, `TRNC.SW`) computing smooth float telemetry
//! - NEC V810 Bitstring instructions (`MOVBSU` / `ORBSU`) writing direct stereoscopic wireframe
//!   bars into authentic column-major dual-eye VIP framebuffers (`L0/L1`, `R0/R1`) after `XPEND`
//! - VIP 32-World Stereoscopic rendering across ALL 4 hardware World types:
//!   - World 31: **Normal BG** (`BGM = 0`) starfield/grid with positive depth parallax
//!   - World 30: **H-Bias BG** (`BGM = 1`) per-scanline horizontal L/R wave skew via Param RAM
//!   - World 29: **Affine BG** (`BGM = 2`) perspective floor via `(mx, mp, my, dx, dy)` Param Table
//!   - World 28: **OBJ** (`BGM = 3`, `SPT3`) dual-D-pad-controlled stereo sprites with `JP` depth
//!   - World 27: `END = 1` terminator
//! - Authentic `BRT1`/`BRT2`/`BRT3` (`32/64/32`), `BKCOL`, and Column-Table shading (`$3DC00..$3DFFF`)
//! - VSU 6-channel stereo audio: Wave RAMs, Channel 1 wavetable, Channel 5 Frequency Sweep &
//!   32-byte Modulation Table, and Channel 6 8-tap LFSR Noise
//! - Hardware Timer IRQ (Level 1) + VIP IRQ (Level 4: `GAMESTART` + `XPEND`)
//! - Cartridge Battery SRAM (`$0600_0000`) persistent signature & frame counter writes
//! - Dual-D-Pad (`L-Pad`, `R-Pad`, `A`, `B`, `L`, `R`, `Start`, `Select`) gamepad serial reads.

use alloc::vec;
use alloc::vec::Vec;
use wasmulator_cpu_v810::{bs_subop, ext_subop, sys_reg};

/// Fixed `16 KiB` power-of-two size for the built-in clean-room synthetic smoke ROM.
pub const SMOKE_ROM_BYTES: usize = 16 * 1024;

/// Well-known WRAM & SRAM telemetry addresses written by the synthetic V810 smoke ROM.
pub mod smoke_addrs {
    /// Incremented every frame by the main loop (`u32`).
    pub const FRAME_COUNT: u32 = 0x0500_0000;
    /// Incremented by the Level 4 VIP ISR on `GAMESTART` (`u32`).
    pub const VIP_GAMESTART_COUNT: u32 = 0x0500_0004;
    /// Incremented by the Level 4 VIP ISR on `XPEND` (`u32`).
    pub const VIP_XPEND_COUNT: u32 = 0x0500_0008;
    /// Incremented by the Level 1 Hardware Timer ISR (`u32`).
    pub const TIMER_IRQ_COUNT: u32 = 0x0500_000C;
    /// Latest latched 16-bit Virtual Boy hardware gamepad serial word (`(SDHR << 8) | SDLR`).
    pub const GAMEPAD_STATE: u32 = 0x0500_0010;
    /// Integer result computed via V810 IEEE-754 FPU (`CVT.WS`, `ADDF.S`, `MULF.S`, `TRNC.SW`).
    pub const FPU_RESULT: u32 = 0x0500_0014;
    /// L-Pad controlled sprite X coordinate (`i32`, starts at `120`).
    pub const LPAD_X: u32 = 0x0500_0018;
    /// L-Pad controlled sprite Y coordinate (`i32`, starts at `96`).
    pub const LPAD_Y: u32 = 0x0500_001C;
    /// R-Pad controlled sprite X coordinate (`i32`, starts at `240`).
    pub const RPAD_X: u32 = 0x0500_0020;
    /// R-Pad controlled sprite Y coordinate (`i32`, starts at `96`).
    pub const RPAD_Y: u32 = 0x0500_0024;
    /// Bitstring source pattern buffer in WRAM (`16` bytes = `4` words).
    pub const BITSTRING_SRC: u32 = 0x0500_0040;
    /// Pending VIP event bitmask written by VIP ISR and consumed by main loop (`u32`).
    pub const VIP_EVENT_FLAG: u32 = 0x0500_0050;
    /// Cartridge Battery SRAM signature (`0x5642_534D` = `"VBSM"` LE) + frame counter.
    pub const SRAM_MAGIC: u32 = 0x0600_0000;
    pub const SRAM_FRAME_COUNT: u32 = 0x0600_0004;
    pub const SRAM_LAST_PAD: u32 = 0x0600_0008;
}

/// Tiny zero-dependency NEC V810 little-endian instruction assembler for clean-room smoke ROMs.
struct V810Asm {
    buf: Vec<u8>,
}

impl V810Asm {
    fn new(size: usize) -> Self {
        Self {
            buf: vec![0x00u8; size],
        }
    }

    #[inline]
    fn emit16(&mut self, pos: &mut usize, hw: u16) {
        let b = hw.to_le_bytes();
        self.buf[*pos] = b[0];
        self.buf[*pos + 1] = b[1];
        *pos += 2;
    }

    #[inline]
    fn emit32(&mut self, pos: &mut usize, hw0: u16, hw1: u16) {
        self.emit16(pos, hw0);
        self.emit16(pos, hw1);
    }

    #[inline]
    fn fmt1(op: u8, r1: u8, r2: u8) -> u16 {
        ((u16::from(op) & 0x3F) << 10) | ((u16::from(r2) & 0x1F) << 5) | (u16::from(r1) & 0x1F)
    }

    #[inline]
    fn mov_imm5(&mut self, pos: &mut usize, imm5: i8, r2: u8) {
        self.emit16(pos, Self::fmt1(0x10, (imm5 as u8) & 0x1F, r2));
    }

    #[inline]
    fn mov_reg(&mut self, pos: &mut usize, r1: u8, r2: u8) {
        self.emit16(pos, Self::fmt1(0x00, r1, r2));
    }

    #[inline]
    fn add_imm5(&mut self, pos: &mut usize, imm5: i8, r2: u8) {
        self.emit16(pos, Self::fmt1(0x11, (imm5 as u8) & 0x1F, r2));
    }

    #[inline]
    fn cmp_imm5(&mut self, pos: &mut usize, imm5: i8, r2: u8) {
        self.emit16(pos, Self::fmt1(0x13, (imm5 as u8) & 0x1F, r2));
    }

    #[inline]
    fn cmp_reg(&mut self, pos: &mut usize, r1: u8, r2: u8) {
        self.emit16(pos, Self::fmt1(0x03, r1, r2));
    }

    #[inline]
    fn shl_imm5(&mut self, pos: &mut usize, imm5: u8, r2: u8) {
        self.emit16(pos, Self::fmt1(0x14, imm5 & 0x1F, r2));
    }

    #[inline]
    fn shr_imm5(&mut self, pos: &mut usize, imm5: u8, r2: u8) {
        self.emit16(pos, Self::fmt1(0x15, imm5 & 0x1F, r2));
    }

    #[inline]
    fn or_reg(&mut self, pos: &mut usize, r1: u8, r2: u8) {
        self.emit16(pos, Self::fmt1(0x0C, r1, r2));
    }

    #[inline]
    fn movhi(&mut self, pos: &mut usize, imm16: u16, r1: u8, r2: u8) {
        self.emit32(pos, Self::fmt1(0x2F, r1, r2), imm16);
    }

    #[inline]
    fn ori(&mut self, pos: &mut usize, imm16: u16, r1: u8, r2: u8) {
        self.emit32(pos, Self::fmt1(0x2C, r1, r2), imm16);
    }

    #[inline]
    fn andi(&mut self, pos: &mut usize, imm16: u16, r1: u8, r2: u8) {
        self.emit32(pos, Self::fmt1(0x2D, r1, r2), imm16);
    }

    #[inline]
    fn addi(&mut self, pos: &mut usize, imm16: i16, r1: u8, r2: u8) {
        self.emit32(pos, Self::fmt1(0x29, r1, r2), imm16 as u16);
    }

    /// Loads an exact 32-bit constant into `reg` using `MOVHI` + `ORI` (zero sign-ext pitfalls).
    fn mov32(&mut self, pos: &mut usize, val: u32, reg: u8) {
        let hi = (val >> 16) as u16;
        let lo = (val & 0xFFFF) as u16;
        if hi == 0 && lo == 0 {
            self.mov_imm5(pos, 0, reg);
        } else if hi == 0 {
            self.ori(pos, lo, 0, reg);
        } else if lo == 0 {
            self.movhi(pos, hi, 0, reg);
        } else {
            self.movhi(pos, hi, 0, reg);
            self.ori(pos, lo, reg, reg);
        }
    }

    #[inline]
    fn ld_b(&mut self, pos: &mut usize, disp: i16, r1: u8, r2: u8) {
        self.emit32(pos, Self::fmt1(0x30, r1, r2), disp as u16);
    }

    #[inline]
    fn ld_h(&mut self, pos: &mut usize, disp: i16, r1: u8, r2: u8) {
        self.emit32(pos, Self::fmt1(0x31, r1, r2), disp as u16);
    }

    #[inline]
    fn ld_w(&mut self, pos: &mut usize, disp: i16, r1: u8, r2: u8) {
        self.emit32(pos, Self::fmt1(0x33, r1, r2), disp as u16);
    }

    #[inline]
    fn st_b(&mut self, pos: &mut usize, r2: u8, disp: i16, r1: u8) {
        self.emit32(pos, Self::fmt1(0x34, r1, r2), disp as u16);
    }

    #[inline]
    fn st_h(&mut self, pos: &mut usize, r2: u8, disp: i16, r1: u8) {
        self.emit32(pos, Self::fmt1(0x35, r1, r2), disp as u16);
    }

    #[inline]
    fn st_w(&mut self, pos: &mut usize, r2: u8, disp: i16, r1: u8) {
        self.emit32(pos, Self::fmt1(0x37, r1, r2), disp as u16);
    }

    #[inline]
    fn ldsr(&mut self, pos: &mut usize, r2: u8, sys_id: u8) {
        self.emit16(pos, Self::fmt1(0x1C, sys_id, r2));
    }

    #[inline]
    fn cli(&mut self, pos: &mut usize) {
        self.emit16(pos, Self::fmt1(0x16, 0, 0));
    }

    #[inline]
    fn halt(&mut self, pos: &mut usize) {
        self.emit16(pos, Self::fmt1(0x1A, 0, 0));
    }

    #[inline]
    fn reti(&mut self, pos: &mut usize) {
        self.emit16(pos, Self::fmt1(0x19, 0, 0));
    }

    #[inline]
    fn bitstring(&mut self, pos: &mut usize, subop: u8) {
        self.emit16(pos, Self::fmt1(0x1F, subop, 0));
    }

    #[inline]
    fn ext_op(&mut self, pos: &mut usize, subop: u8, r1: u8, r2: u8) {
        self.emit32(
            pos,
            Self::fmt1(0x3E, r1, r2),
            (u16::from(subop) & 0x3F) << 10,
        );
    }

    #[inline]
    fn jr_to(&mut self, pos: &mut usize, target: usize) {
        let disp = (target as isize - *pos as isize) as i32;
        let raw26 = (disp as u32) & 0x03FF_FFFE;
        let hw0 = (0x2Au16 << 10) | ((raw26 >> 16) as u16 & 0x03FF);
        let hw1 = (raw26 & 0xFFFF) as u16;
        self.emit32(pos, hw0, hw1);
    }

    #[inline]
    fn bcond_to(&mut self, pos: &mut usize, cond: u8, target: usize) {
        let disp = (target as isize - *pos as isize) as i32;
        debug_assert!((-256..=254).contains(&disp));
        let hw0 = 0x8000 | ((u16::from(cond) & 0x0F) << 9) | ((disp as u16) & 0x01FE);
        self.emit16(pos, hw0);
    }

    #[inline]
    fn patch_bcond(&mut self, at: usize, cond: u8, target: usize) {
        let disp = (target as isize - at as isize) as i32;
        debug_assert!((-256..=254).contains(&disp));
        let hw0 = 0x8000 | ((u16::from(cond) & 0x0F) << 9) | ((disp as u16) & 0x01FE);
        let b = hw0.to_le_bytes();
        self.buf[at] = b[0];
        self.buf[at + 1] = b[1];
    }
}

/// Condition codes for `Bcond`.
const COND_BE: u8 = 0x2;
const COND_BLT: u8 = 0x6;
const COND_BNE: u8 = 0xA;

/// Builds the 16 KiB clean-room synthetic Nintendo Virtual Boy V810 smoke ROM.
pub fn build_synthetic_smoke_rom() -> Vec<u8> {
    let mut a = V810Asm::new(SMOKE_ROM_BYTES);

    // Register convention throughout smoke ROM:
    //   r3 = SP ($0500_F000)
    //   r6 = WRAM base ($0500_0000)
    //   r7 = VIP regs base ($0005_F800)
    //   r8 = HW regs base ($0200_0000)
    //   r9 = VSU base ($0100_0000)

    let start_off: usize = 0x0000;
    let mut p = start_off;

    // 1. Reset CPU state: clear PSW (clears NP/EP/ID/I3..I0 so IRQs work!) and enable I-Cache (`CHCW = 2`).
    a.ldsr(&mut p, 0, sys_reg::PSW);
    a.mov_imm5(&mut p, 2, 1);
    a.ldsr(&mut p, 1, sys_reg::CHCW);

    // Initialize base pointers in GPRs.
    a.mov32(&mut p, 0x0500_F000, 3); // SP
    a.mov32(&mut p, 0x0500_0000, 6); // WRAM
    a.mov32(&mut p, 0x0005_F800, 7); // VIP regs
    a.mov32(&mut p, 0x0200_0000, 8); // HW regs
    a.mov32(&mut p, 0x0100_0000, 9); // VSU

    // 2. Initialize WRAM telemetry & initial Dual-D-Pad cursor coordinates.
    a.st_w(&mut p, 0, 0x00, 6); // FRAME_COUNT = 0
    a.st_w(&mut p, 0, 0x04, 6); // VIP_GAMESTART_COUNT = 0
    a.st_w(&mut p, 0, 0x08, 6); // VIP_XPEND_COUNT = 0
    a.st_w(&mut p, 0, 0x0C, 6); // TIMER_IRQ_COUNT = 0
    a.st_w(&mut p, 0, 0x10, 6); // GAMEPAD_STATE = 0
    a.st_w(&mut p, 0, 0x50, 6); // VIP_EVENT_FLAG = 0
    a.mov32(&mut p, 120, 10);
    a.st_w(&mut p, 10, 0x18, 6); // LPAD_X = 120
    a.mov32(&mut p, 96, 10);
    a.st_w(&mut p, 10, 0x1C, 6); // LPAD_Y = 96
    a.mov32(&mut p, 240, 10);
    a.st_w(&mut p, 10, 0x20, 6); // RPAD_X = 240
    a.mov32(&mut p, 96, 10);
    a.st_w(&mut p, 10, 0x24, 6); // RPAD_Y = 96

    // Pre-fill WRAM Bitstring source pattern (`0xFFFF_FFFF` = 16 vertical shade-3 pixels per word!).
    a.mov32(&mut p, 0xFFFF_FFFF, 10);
    a.st_w(&mut p, 10, 0x40, 6);
    a.mov32(&mut p, 0xAAAA_AAAA, 10);
    a.st_w(&mut p, 10, 0x44, 6);

    // 3. Program VIP Brightness (`BRT1=32, BRT2=64, BRT3=32`), `BKCOL=0`, `FRMCYC=0`, Palettes.
    a.mov32(&mut p, 32, 10);
    a.st_h(&mut p, 10, 0x24, 7); // BRT1 = 32
    a.mov32(&mut p, 64, 10);
    a.st_h(&mut p, 10, 0x26, 7); // BRT2 = 64
    a.mov32(&mut p, 32, 10);
    a.st_h(&mut p, 10, 0x28, 7); // BRT3 = 32
    a.st_h(&mut p, 0, 0x2E, 7); // FRMCYC = 0
    a.st_h(&mut p, 0, 0x70, 7); // BKCOL = 0
    a.mov32(&mut p, 0x00E4, 10); // Palette 0: 1->1, 2->2, 3->3 (`0b11_10_01_00 = 0xE4`)
    a.st_h(&mut p, 10, 0x60, 7); // GPLT0
    a.st_h(&mut p, 10, 0x68, 7); // JPLT0
    a.mov32(&mut p, 0x00FC, 10); // Palette 1: bright accent
    a.st_h(&mut p, 10, 0x62, 7); // GPLT1
    a.st_h(&mut p, 10, 0x6A, 7); // JPLT1

    // 4. Populate VIP Column Tables (`$0003_DC00` Left & `$0003_DE00` Right, 96 entries)
    //    with authentic mirror-velocity Column Length values (`0xFE` at slow outer edges,
    //    `0x50` across the fast screen center, Repeat = `0x00` in high byte).
    a.mov32(&mut p, 0x0003_DC00, 10); // Left col table ptr
    a.mov32(&mut p, 0x0003_DE00, 11); // Right col table ptr
    a.mov_imm5(&mut p, 0, 12); // i = 0
    a.mov32(&mut p, 96, 13); // limit = 96
    let col_loop = p;
    // val = (i < 8) ? 0xFE : 0x50 (hardware velocity curve: slow edge, fast center)
    a.cmp_imm5(&mut p, 8, 12);
    let b_center = p;
    a.emit16(&mut p, 0); // placeholder BGE
    a.mov32(&mut p, 0x00FE, 14);
    let b_store_col = p;
    a.emit16(&mut p, 0); // placeholder BR
    let col_center = p;
    a.mov32(&mut p, 0x0050, 14);
    let col_store = p;
    a.st_h(&mut p, 14, 0, 10);
    a.st_h(&mut p, 14, 0, 11);
    a.add_imm5(&mut p, 2, 10);
    a.add_imm5(&mut p, 2, 11);
    a.add_imm5(&mut p, 1, 12);
    a.cmp_reg(&mut p, 13, 12);
    a.bcond_to(&mut p, COND_BLT, col_loop);
    a.patch_bcond(b_center, 0xE, col_center); // BGE
    a.patch_bcond(b_store_col, 0x5, col_store); // BR

    // 5. Upload 4 crisp 8×8 2bpp characters to contiguous Character RAM (`$0007_8000`):
    //    Tile 0 = empty, Tile 1 = grid border (shade 1), Tile 2 = checkerboard (shades 2/1),
    //    Tile 3 = solid diamond sprite (shades 3/2), Tile 4 = stripe bar (shade 2/3).
    a.mov32(&mut p, 0x0007_8000, 10);
    // Tile 1 (`+0x10`): top & left border pixels (shade 1 = 0x5555 top row, 0x0001 other rows)
    a.mov32(&mut p, 0x5555, 11);
    a.st_h(&mut p, 11, 0x10, 10);
    a.mov32(&mut p, 0x0001, 11);
    for row in 1..8i16 {
        a.st_h(&mut p, 11, 0x10 + row * 2, 10);
    }
    // Tile 2 (`+0x20`): checkerboard (shades 2 & 1 -> `0xAA55` / `0x55AA`)
    a.mov32(&mut p, 0xAA55, 11);
    a.mov32(&mut p, 0x55AA, 12);
    for row in 0..8i16 {
        let reg = if (row & 2) == 0 { 11 } else { 12 };
        a.st_h(&mut p, reg, 0x20 + row * 2, 10);
    }
    // Tile 3 (`+0x30`): bright 8×8 sprite block (shade 3 = 0xFFFF core, shade 2 rim)
    a.mov32(&mut p, 0x0AA0, 11);
    a.mov32(&mut p, 0x3FFC, 12);
    a.mov32(&mut p, 0xFFFF, 13);
    a.st_h(&mut p, 11, 0x30, 10);
    a.st_h(&mut p, 12, 0x32, 10);
    a.st_h(&mut p, 13, 0x34, 10);
    a.st_h(&mut p, 13, 0x36, 10);
    a.st_h(&mut p, 13, 0x38, 10);
    a.st_h(&mut p, 13, 0x3A, 10);
    a.st_h(&mut p, 12, 0x3C, 10);
    a.st_h(&mut p, 11, 0x3E, 10);
    // Tile 4 (`+0x40`): H-Bias wave band tile (shades 2/3 horizontal bars)
    a.mov32(&mut p, 0xAAAA, 11);
    a.mov32(&mut p, 0xFFFF, 12);
    for row in 0..8i16 {
        let reg = if (row & 1) == 0 { 11 } else { 12 };
        a.st_h(&mut p, reg, 0x40 + row * 2, 10);
    }

    // 6. Populate BGMaps 0, 1, 2 (`$0002_0000`, `$0002_2000`, `$0002_4000`):
    //    - BGMap 0 (Normal BG grid): fill 64×64 cells with Tile 1 (`0x0001`).
    //    - BGMap 1 (H-Bias band): fill first 8 rows with alternating Tile 4 / Tile 0.
    //    - BGMap 2 (Affine floor): fill 64×64 cells with Tile 2 (`0x0002`).
    a.mov32(&mut p, 0x0002_0000, 10);
    a.mov32(&mut p, 0x0002_4000, 11);
    a.mov_imm5(&mut p, 0, 12);
    a.mov32(&mut p, 4096, 13);
    a.mov32(&mut p, 0x0001, 14); // Tile 1
    a.mov32(&mut p, 0x0002, 15); // Tile 2
    let bg_loop = p;
    a.st_h(&mut p, 14, 0, 10);
    a.st_h(&mut p, 15, 0, 11);
    a.add_imm5(&mut p, 2, 10);
    a.add_imm5(&mut p, 2, 11);
    a.add_imm5(&mut p, 1, 12);
    a.cmp_reg(&mut p, 13, 12);
    a.bcond_to(&mut p, COND_BLT, bg_loop);

    // Fill BGMap 1 (`$0002_2000`) 64×8 cells with checkerboard of Tile 4 (`0x0004`) and Tile 0.
    a.mov32(&mut p, 0x0002_2000, 10);
    a.mov_imm5(&mut p, 0, 12);
    a.mov32(&mut p, 512, 13);
    a.mov32(&mut p, 0x0004, 14);
    let bg1_loop = p;
    a.andi(&mut p, 1, 12, 15);
    let b_skip_t4 = p;
    a.emit16(&mut p, 0); // BE
    a.st_h(&mut p, 14, 0, 10);
    let bg1_next = p;
    a.add_imm5(&mut p, 2, 10);
    a.add_imm5(&mut p, 1, 12);
    a.cmp_reg(&mut p, 13, 12);
    a.bcond_to(&mut p, COND_BLT, bg1_loop);
    a.patch_bcond(b_skip_t4, COND_BE, bg1_next);

    // 7. Populate H-Bias Param Table at `$0003_0000` (PARAM_BASE = `0x8000` in halfwords from `$20000`)
    //    for 32 scanlines with distinct Left/Right horizontal offsets (`-row`, `+row`).
    a.mov32(&mut p, 0x0003_0000, 10);
    a.mov_imm5(&mut p, 0, 12);
    a.mov32(&mut p, 32, 13);
    let hb_loop = p;
    a.mov_imm5(&mut p, 0, 14);
    a.emit16(&mut p, V810Asm::fmt1(0x02, 12, 14)); // sub r12, r14 => -row (Left skew)
    a.st_h(&mut p, 14, 0, 10);
    a.st_h(&mut p, 12, 2, 10); // +row (Right skew)
    a.add_imm5(&mut p, 4, 10);
    a.add_imm5(&mut p, 1, 12);
    a.cmp_reg(&mut p, 13, 12);
    a.bcond_to(&mut p, COND_BLT, hb_loop);

    // 8. Populate Affine Param Table at `$0003_1000` (PARAM_BASE = `0x8800`) for 64 floor scanlines:
    //    Perspective zoom `dx = 1024 - row * 8` (2.0 down to 1.0), `dy = 0`, `my = row * 16` (13.3),
    //    with depth parallax `mp = 4 - (row >> 4)`.
    a.mov32(&mut p, 0x0003_1000, 10);
    a.mov_imm5(&mut p, 0, 12);
    a.mov32(&mut p, 64, 13);
    let af_loop = p;
    // mx = 0
    a.st_h(&mut p, 0, 0, 10);
    // mp = 4 - (row >> 4)
    a.mov_reg(&mut p, 12, 14);
    a.shr_imm5(&mut p, 4, 14);
    a.mov_imm5(&mut p, 4, 15);
    a.emit16(&mut p, V810Asm::fmt1(0x02, 14, 15)); // r15 = 4 - (row >> 4)
    a.st_h(&mut p, 15, 2, 10);
    // my = row << 4 (13.3 fixed-point: 2.0 texels per row)
    a.mov_reg(&mut p, 12, 14);
    a.shl_imm5(&mut p, 4, 14);
    a.st_h(&mut p, 14, 4, 10);
    // dx = 1024 - (row << 3)
    a.mov_reg(&mut p, 12, 14);
    a.shl_imm5(&mut p, 3, 14);
    a.mov32(&mut p, 1024, 15);
    a.emit16(&mut p, V810Asm::fmt1(0x02, 14, 15));
    a.st_h(&mut p, 15, 6, 10);
    // dy = 0
    a.st_h(&mut p, 0, 8, 10);
    a.addi(&mut p, 16, 10, 10);
    a.add_imm5(&mut p, 1, 12);
    a.cmp_reg(&mut p, 13, 12);
    a.bcond_to(&mut p, COND_BLT, af_loop);

    // 9. Configure 5 VIP Worlds (Worlds 31..=27 at `$0003_D800 + w * 0x20`):
    //    - World 31 (`$3DBE0`): Normal BG (`LON|RON|BGM=0|BGMap=0 = 0xC000`), GX=0, GP=4, GY=0, W=383, H=223, MP=-3
    a.mov32(&mut p, 0x0003_DBE0, 10);
    a.mov32(&mut p, 0xC000, 11);
    a.st_h(&mut p, 11, 0x00, 10); // HEADER
    a.st_h(&mut p, 0, 0x02, 10); // GX = 0
    a.mov_imm5(&mut p, 4, 11);
    a.st_h(&mut p, 11, 0x04, 10); // GP = +4 (deep background stereo offset)
    a.st_h(&mut p, 0, 0x06, 10); // GY = 0
    a.st_h(&mut p, 0, 0x08, 10); // MX = 0
    a.mov_imm5(&mut p, -3, 11);
    a.st_h(&mut p, 11, 0x0A, 10); // MP = -3
    a.st_h(&mut p, 0, 0x0C, 10); // MY = 0
    a.mov32(&mut p, 383, 11);
    a.st_h(&mut p, 11, 0x0E, 10); // W = 383 (384 px)
    a.mov32(&mut p, 223, 11);
    a.st_h(&mut p, 11, 0x10, 10); // H = 223 (224 px)

    //    - World 30 (`$3DBC0`): H-Bias BG (`LON|RON|BGM=1|BGMap=1 = 0xD001`), GY=16, W=383, H=31, PARAM_BASE=0x8000
    a.mov32(&mut p, 0x0003_DBC0, 10);
    a.mov32(&mut p, 0xD001, 11);
    a.st_h(&mut p, 11, 0x00, 10);
    a.st_h(&mut p, 0, 0x02, 10); // GX = 0
    a.st_h(&mut p, 0, 0x04, 10); // GP = 0
    a.mov32(&mut p, 16, 11);
    a.st_h(&mut p, 11, 0x06, 10); // GY = 16
    a.st_h(&mut p, 0, 0x08, 10); // MX = 0
    a.st_h(&mut p, 0, 0x0C, 10); // MY = 0
    a.mov32(&mut p, 383, 11);
    a.st_h(&mut p, 11, 0x0E, 10); // W = 383
    a.mov32(&mut p, 31, 11);
    a.st_h(&mut p, 11, 0x10, 10); // H = 31 (32 rows)
    a.mov32(&mut p, 0x8000, 11);
    a.st_h(&mut p, 11, 0x12, 10); // PARAM_BASE -> $30000

    //    - World 29 (`$3DBA0`): Affine BG (`LON|RON|BGM=2|BGMap=2 = 0xE002`), GY=144, W=383, H=63, PARAM_BASE=0x8800
    a.mov32(&mut p, 0x0003_DBA0, 10);
    a.mov32(&mut p, 0xE002, 11);
    a.st_h(&mut p, 11, 0x00, 10);
    a.st_h(&mut p, 0, 0x02, 10); // GX = 0
    a.st_h(&mut p, 0, 0x04, 10); // GP = 0
    a.mov32(&mut p, 144, 11);
    a.st_h(&mut p, 11, 0x06, 10); // GY = 144
    a.mov32(&mut p, 383, 11);
    a.st_h(&mut p, 11, 0x0E, 10); // W = 383
    a.mov32(&mut p, 63, 11);
    a.st_h(&mut p, 11, 0x10, 10); // H = 63 (64 rows)
    a.mov32(&mut p, 0x8800, 11);
    a.st_h(&mut p, 11, 0x12, 10); // PARAM_BASE -> $31000

    //    - World 28 (`$3DB80`): OBJ World (`LON|RON|BGM=3 = 0xF000`), uses SPT3 (`1` down to `0`)!
    a.mov32(&mut p, 0x0003_DB80, 10);
    a.mov32(&mut p, 0xF000, 11);
    a.st_h(&mut p, 11, 0x00, 10);

    //    - World 27 (`$3DB60`): END World (`0x0040`).
    a.mov32(&mut p, 0x0003_DB60, 10);
    a.mov32(&mut p, 0x0040, 11);
    a.st_h(&mut p, 11, 0x00, 10);

    // Configure SPT3 = 1, SPT2 = 0x3FF (sentinel so Group 3 renders objects 1 and 0!).
    a.mov_imm5(&mut p, 1, 10);
    a.st_h(&mut p, 10, 0x4E, 7); // SPT3 = 1
    a.mov32(&mut p, 0x03FF, 10);
    a.st_h(&mut p, 10, 0x4C, 7); // SPT2 = 1023

    // 10. Program VSU Wave RAM 0 (triangle wave) + Modulation RAM (vibrato) + Channels 1, 5 (Mod), 6 (Noise)!
    a.mov32(&mut p, 0x0100_0000, 10); // Wave RAM 0
    a.mov32(&mut p, 0x0100_0280, 11); // Mod RAM
    a.mov_imm5(&mut p, 0, 12);
    a.mov32(&mut p, 32, 13);
    let wave_loop = p;
    // Wave sample = (i < 16) ? (i * 4) : ((31 - i) * 4)
    a.cmp_imm5(&mut p, 15, 12);
    let b_wave_hi = p;
    a.emit16(&mut p, 0); // BGT
    a.mov_reg(&mut p, 12, 14);
    a.shl_imm5(&mut p, 2, 14);
    let b_wave_st = p;
    a.emit16(&mut p, 0); // BR
    let wave_hi = p;
    a.mov32(&mut p, 31, 14);
    a.emit16(&mut p, V810Asm::fmt1(0x02, 12, 14)); // 31 - i
    a.shl_imm5(&mut p, 2, 14);
    let wave_st = p;
    a.st_b(&mut p, 14, 0, 10);
    // Mod RAM = (i & 1) ? +4 : -4
    a.andi(&mut p, 1, 12, 15);
    let b_mod_neg = p;
    a.emit16(&mut p, 0); // BE
    a.mov_imm5(&mut p, 4, 15);
    let b_mod_st = p;
    a.emit16(&mut p, 0); // BR
    let mod_neg = p;
    a.mov_imm5(&mut p, -4, 15);
    let mod_st = p;
    a.st_b(&mut p, 15, 0, 11);
    a.add_imm5(&mut p, 4, 10);
    a.add_imm5(&mut p, 4, 11);
    a.add_imm5(&mut p, 1, 12);
    a.cmp_reg(&mut p, 13, 12);
    a.bcond_to(&mut p, COND_BLT, wave_loop);
    a.patch_bcond(b_wave_hi, 0xF, wave_hi); // BGT
    a.patch_bcond(b_wave_st, 0x5, wave_st); // BR
    a.patch_bcond(b_mod_neg, COND_BE, mod_neg);
    a.patch_bcond(b_mod_st, 0x5, mod_st);

    // Enable VSU Channel 1 (`$0100_0400`): Wave 0, 440 Hz (`freq = 0x69D`), L=12/R=8, Env=12.
    a.mov32(&mut p, 0xC8, 10);
    a.st_b(&mut p, 10, 0x0404, 9); // S1LRV
    a.mov32(&mut p, 0x9D, 10);
    a.st_b(&mut p, 10, 0x0408, 9); // S1FQL
    a.mov_imm5(&mut p, 6, 10);
    a.st_b(&mut p, 10, 0x040C, 9); // S1FQH
    a.mov32(&mut p, 0xC0, 10);
    a.st_b(&mut p, 10, 0x0410, 9); // S1EV0
    a.st_b(&mut p, 0, 0x0414, 9); // S1EV1
    a.st_b(&mut p, 0, 0x0418, 9); // S1RAM = Wave 0
    a.mov32(&mut p, 0x80, 10);
    a.st_b(&mut p, 10, 0x0400, 9); // S1INT = enable

    // Enable VSU Channel 5 (`$0100_0500`): Wave 0, Modulation Table repeat mode (`S5EV1 = 0x70`, `S5SWP = 0x10`).
    a.mov32(&mut p, 0x8C, 10);
    a.st_b(&mut p, 10, 0x0504, 9); // S5LRV (panned right)
    a.mov32(&mut p, 0x40, 10);
    a.st_b(&mut p, 10, 0x0508, 9); // S5FQL
    a.mov_imm5(&mut p, 5, 10);
    a.st_b(&mut p, 10, 0x050C, 9); // S5FQH
    a.mov32(&mut p, 0xA0, 10);
    a.st_b(&mut p, 10, 0x0510, 9); // S5EV0
    a.mov32(&mut p, 0x70, 10);
    a.st_b(&mut p, 10, 0x0514, 9); // S5EV1 (Mod + Repeat + Enable)
    a.st_b(&mut p, 0, 0x0518, 9); // S5RAM = Wave 0
    a.mov32(&mut p, 0x10, 10);
    a.st_b(&mut p, 10, 0x051C, 9); // S5SWP (fast clock, interval 1)
    a.mov32(&mut p, 0x80, 10);
    a.st_b(&mut p, 10, 0x0500, 9); // S5INT = enable

    // Enable VSU Channel 6 (`$0100_0540`): 8-tap LFSR Noise (tap 0, subtle stereo shimmer).
    a.mov32(&mut p, 0x44, 10);
    a.st_b(&mut p, 10, 0x0544, 9); // S6LRV
    a.mov32(&mut p, 0x80, 10);
    a.st_b(&mut p, 10, 0x0548, 9); // S6FQL
    a.mov_imm5(&mut p, 6, 10);
    a.st_b(&mut p, 10, 0x054C, 9); // S6FQH
    a.mov32(&mut p, 0x60, 10);
    a.st_b(&mut p, 10, 0x0550, 9); // S6EV0
    a.mov32(&mut p, 0x00, 10);
    a.st_b(&mut p, 10, 0x0554, 9); // S6EV1 (tap 0)
    a.mov32(&mut p, 0x80, 10);
    a.st_b(&mut p, 10, 0x0540, 9); // S6INT = enable

    // 11. Write Battery SRAM signature (`"VBSM"` = `0x5642_534D`) at `$0600_0000`.
    a.mov32(&mut p, 0x0600_0000, 10);
    a.mov32(&mut p, 0x5642_534D, 11);
    a.st_w(&mut p, 11, 0, 10);

    // 12. Start 16-bit Hardware Timer (`100 µs`, reload = 50 -> 5 ms = ~4 IRQs/frame, Level 1).
    a.mov32(&mut p, 50, 10);
    a.st_b(&mut p, 10, 0x18, 8); // TLR = 50
    a.st_b(&mut p, 0, 0x1C, 8); // THR = 0
    a.mov32(&mut p, 0x0D, 10); // T_ENB | Z_STAT_CLR | T_INT (100 us)
    a.st_b(&mut p, 10, 0x20, 8); // TCR

    // 13. Enable VIP Display (`DPCTRL = DPRST|DISP|SYNCE|RE = 0x0303`), Drawing (`XPCTRL = XPEN = 0x0002`),
    //     and VIP IRQs (`INTENB = GAMESTART|XPEND = 0x4008`), then enable CPU interrupts (`CLI`).
    a.mov32(&mut p, 0x4008, 10);
    a.st_h(&mut p, 10, 0x02, 7); // INTENB
    a.mov32(&mut p, 0x0303, 10);
    a.st_h(&mut p, 10, 0x22, 7); // DPCTRL
    a.mov32(&mut p, 0x0002, 10);
    a.st_h(&mut p, 10, 0x42, 7); // XPCTRL
    a.cli(&mut p);

    // =========================================================================
    // MAIN FRAME LOOP: Wait for VIP XPEND via HALT, read Dual-D-Pad, run FPU,
    // update Worlds/OBJs/SRAM, and draw direct Bitstring wireframe bars!
    // =========================================================================
    let main_loop = p;
    a.halt(&mut p);

    // Check if XPEND flag (`bit 14 = 0x4000`) was signaled by VIP ISR.
    a.ld_w(&mut p, 0x50, 6, 10);
    a.andi(&mut p, 0x4000, 10, 11);
    a.cmp_imm5(&mut p, 0, 11);
    a.bcond_to(&mut p, COND_BE, main_loop);
    // Clear XPEND flag in WRAM (`VIP_EVENT_FLAG &= !0x4000`).
    a.andi(&mut p, 0xBFFF, 10, 10);
    a.st_w(&mut p, 10, 0x50, 6);

    // Increment WRAM FRAME_COUNT and persist to Cartridge Battery SRAM (`$0600_0004`).
    a.ld_w(&mut p, 0x00, 6, 12);
    a.add_imm5(&mut p, 1, 12);
    a.st_w(&mut p, 12, 0x00, 6);
    a.mov32(&mut p, 0x0600_0000, 13);
    a.st_w(&mut p, 12, 0x04, 13); // SRAM_FRAME_COUNT

    // Exercise NEC V810 IEEE-754 FPU (`CVT.WS`, `MULF.S`, `ADDF.S`, `TRNC.SW`):
    // fpu_res = trunc(float(frame_count) * 1.5f + 10.0f)
    a.ext_op(&mut p, ext_subop::CVT_WS, 12, 14); // r14 = float(frame_count)
    a.mov32(&mut p, 0x3FC0_0000, 15); // 1.5f
    a.ext_op(&mut p, ext_subop::MULF_S, 15, 14); // r14 *= 1.5f
    a.mov32(&mut p, 0x4120_0000, 15); // 10.0f
    a.ext_op(&mut p, ext_subop::ADDF_S, 15, 14); // r14 += 10.0f
    a.ext_op(&mut p, ext_subop::TRNC_SW, 14, 15); // r15 = trunc(r14)
    a.st_w(&mut p, 15, 0x14, 6); // FPU_RESULT

    // Perform authentic Hardware Gamepad Serial Read (`SCR = 0x84`, wait `SI-Stat == 0`).
    a.mov32(&mut p, 0x84, 10); // K_INT_INH | HW_SI
    a.st_b(&mut p, 10, 0x28, 8);
    let pad_wait = p;
    a.ld_b(&mut p, 0x28, 8, 10);
    a.andi(&mut p, 0x02, 10, 10);
    a.cmp_imm5(&mut p, 0, 10);
    a.bcond_to(&mut p, COND_BNE, pad_wait);
    // Combine `(SDHR << 8) | SDLR` into r16 and store in WRAM & SRAM!
    a.ld_b(&mut p, 0x10, 8, 16);
    a.andi(&mut p, 0xFF, 16, 16);
    a.ld_b(&mut p, 0x14, 8, 17);
    a.andi(&mut p, 0xFF, 17, 17);
    a.shl_imm5(&mut p, 8, 17);
    a.or_reg(&mut p, 17, 16);
    a.st_w(&mut p, 16, 0x10, 6); // GAMEPAD_STATE
    a.st_w(&mut p, 16, 0x08, 13); // SRAM_LAST_PAD

    // Update L-Pad sprite (OBJ 0) coordinates from `K_LU`/`K_LD`/`K_LL`/`K_LR` (`0x0800/0x0400/0x0200/0x0100`).
    a.ld_w(&mut p, 0x18, 6, 18); // LPAD_X
    a.ld_w(&mut p, 0x1C, 6, 19); // LPAD_Y
                                 // L_RIGHT (0x0100)
    a.andi(&mut p, 0x0100, 16, 10);
    let b1 = p;
    a.emit16(&mut p, 0);
    a.add_imm5(&mut p, 2, 18);
    let t1 = p;
    a.patch_bcond(b1, COND_BE, t1);
    // L_LEFT (0x0200)
    a.andi(&mut p, 0x0200, 16, 10);
    let b2 = p;
    a.emit16(&mut p, 0);
    a.add_imm5(&mut p, -2, 18);
    let t2 = p;
    a.patch_bcond(b2, COND_BE, t2);
    // L_DOWN (0x0400)
    a.andi(&mut p, 0x0400, 16, 10);
    let b3 = p;
    a.emit16(&mut p, 0);
    a.add_imm5(&mut p, 2, 19);
    let t3 = p;
    a.patch_bcond(b3, COND_BE, t3);
    // L_UP (0x0800)
    a.andi(&mut p, 0x0800, 16, 10);
    let b4 = p;
    a.emit16(&mut p, 0);
    a.add_imm5(&mut p, -2, 19);
    let t4 = p;
    a.patch_bcond(b4, COND_BE, t4);
    a.st_w(&mut p, 18, 0x18, 6);
    a.st_w(&mut p, 19, 0x1C, 6);

    // Update R-Pad sprite (OBJ 1) coordinates from `K_RU`/`K_RR`/`K_RL`/`K_RD` (`0x0040/0x0080/0x4000/0x8000`).
    a.ld_w(&mut p, 0x20, 6, 20); // RPAD_X
    a.ld_w(&mut p, 0x24, 6, 21); // RPAD_Y
                                 // R_RIGHT (0x0080)
    a.andi(&mut p, 0x0080, 16, 10);
    let b5 = p;
    a.emit16(&mut p, 0);
    a.add_imm5(&mut p, 2, 20);
    let t5 = p;
    a.patch_bcond(b5, COND_BE, t5);
    // R_LEFT (0x4000)
    a.andi(&mut p, 0x4000, 16, 10);
    let b6 = p;
    a.emit16(&mut p, 0);
    a.add_imm5(&mut p, -2, 20);
    let t6 = p;
    a.patch_bcond(b6, COND_BE, t6);
    // R_DOWN (0x8000)
    a.andi(&mut p, 0x8000, 16, 10);
    let b7 = p;
    a.emit16(&mut p, 0);
    a.add_imm5(&mut p, 2, 21);
    let t7 = p;
    a.patch_bcond(b7, COND_BE, t7);
    // R_UP (0x0040)
    a.andi(&mut p, 0x0040, 16, 10);
    let b8 = p;
    a.emit16(&mut p, 0);
    a.add_imm5(&mut p, -2, 21);
    let t8 = p;
    a.patch_bcond(b8, COND_BE, t8);
    a.st_w(&mut p, 20, 0x20, 6);
    a.st_w(&mut p, 21, 0x24, 6);

    // Write OBJ 0 (L-Pad sprite, pop-out JP = -4) and OBJ 1 (R-Pad sprite, deep JP = +6) at `$0003_E000`.
    a.mov32(&mut p, 0x0003_E000, 10);
    // OBJ 0: JX = r18, JP = LON|RON|(-4) = 0xFFFC, JY = r19, JCA = Tile 3 (`0x0003`)
    a.st_h(&mut p, 18, 0x00, 10);
    a.mov32(&mut p, 0xFFFC, 11);
    a.st_h(&mut p, 11, 0x02, 10);
    a.st_h(&mut p, 19, 0x04, 10);
    a.mov32(&mut p, 0x0003, 11);
    a.st_h(&mut p, 11, 0x06, 10);
    // OBJ 1: JX = r20, JP = LON|RON|(+6) = 0xC006, JY = r21, JCA = Tile 3 + Plt1 + HFlip (`0x6003`)
    a.st_h(&mut p, 20, 0x08, 10);
    a.mov32(&mut p, 0xC006, 11);
    a.st_h(&mut p, 11, 0x0A, 10);
    a.st_h(&mut p, 21, 0x0C, 10);
    a.mov32(&mut p, 0x6003, 11);
    a.st_h(&mut p, 11, 0x0E, 10);

    // Scroll World 31 Normal BG horizontally by `frame_count` (`MX` at `$0003_DBE8`).
    a.mov32(&mut p, 0x0003_DBE8, 10);
    a.st_h(&mut p, 12, 0, 10);

    // Direct V810 Bitstring (`MOVBSU` + `ORBSU`) column-major framebuffer wireframe bar!
    // Determine which framebuffer was just drawn (opposite of active `DPSTTS.FCLK` -> check `XPSTTS` / `frame_count & 1`):
    // Draw vertical 32-pixel stereo bar into BOTH `L0`/`L1` (x = 188) and `R0`/`R1` (x = 196) so it always
    // composites crisply on top of the VIP Worlds with distinct stereo parallax!
    // Left eye column x = 188 -> byte offset = 188 * 64 + 20 = 0x2F14 (y = 80..95, word-aligned!).
    a.mov32(&mut p, 0x0500_0040, 22); // BITSTRING_SRC
                                      // Draw into L0 (`$0000_2F14`) via MOVBSU (32 bits = 16 vertical pixels)
    a.mov_imm5(&mut p, 0, 26); // dst bit offset = 0
    a.mov_imm5(&mut p, 0, 27); // src bit offset = 0
    a.mov32(&mut p, 32, 28); // len = 32 bits
    a.mov32(&mut p, 0x0000_2F14, 29); // L0 col 188, y=80..95
    a.mov_reg(&mut p, 22, 30);
    a.bitstring(&mut p, bs_subop::MOVBSU);
    // Draw into L1 (`$0000_AF14`) via ORBSU
    a.mov_imm5(&mut p, 0, 26);
    a.mov_imm5(&mut p, 0, 27);
    a.mov32(&mut p, 32, 28);
    a.mov32(&mut p, 0x0000_AF14, 29); // L1 col 188, y=80..95
    a.mov_reg(&mut p, 22, 30);
    a.bitstring(&mut p, bs_subop::ORBSU);
    // Draw into R0 (`$0001_3114`, col 196 = 196*64 + 20 = 0x3114) via MOVBSU
    a.mov_imm5(&mut p, 0, 26);
    a.mov_imm5(&mut p, 0, 27);
    a.mov32(&mut p, 32, 28);
    a.mov32(&mut p, 0x0001_3114, 29); // R0 col 196, y=80..95
    a.mov_reg(&mut p, 22, 30);
    a.bitstring(&mut p, bs_subop::MOVBSU);
    // Draw into R1 (`$0001_B114`) via ORBSU
    a.mov_imm5(&mut p, 0, 26);
    a.mov_imm5(&mut p, 0, 27);
    a.mov32(&mut p, 32, 28);
    a.mov32(&mut p, 0x0001_B114, 29); // R1 col 196, y=80..95
    a.mov_reg(&mut p, 22, 30);
    a.bitstring(&mut p, bs_subop::ORBSU);

    // Jump back to top of main loop.
    a.jr_to(&mut p, main_loop);

    // =========================================================================
    // LEVEL 1 HARDWARE TIMER ISR (`$FFFF_FE10` -> `timer_isr`)
    // Saves r23/r24 on stack, increments `TIMER_IRQ_COUNT`, clears `Z-Stat`, RETI.
    // =========================================================================
    let timer_isr = (p + 3) & !3;
    p = timer_isr;
    a.addi(&mut p, -8, 3, 3);
    a.st_w(&mut p, 23, 0, 3);
    a.st_w(&mut p, 24, 4, 3);
    // Increment TIMER_IRQ_COUNT (`$0500_000C`)
    a.ld_w(&mut p, 0x0C, 6, 23);
    a.add_imm5(&mut p, 1, 23);
    a.st_w(&mut p, 23, 0x0C, 6);
    // Clear Z-Stat (`TCR = T_ENB | Z_STAT_CLR | T_INT = 0x0D`)
    a.mov32(&mut p, 0x0D, 24);
    a.st_b(&mut p, 24, 0x20, 8);
    a.ld_w(&mut p, 0, 3, 23);
    a.ld_w(&mut p, 4, 3, 24);
    a.addi(&mut p, 8, 3, 3);
    a.reti(&mut p);

    // =========================================================================
    // LEVEL 4 VIP ISR (`$FFFF_FE40` -> `vip_isr`)
    // Saves r23/r24/r25, reads & clears `INTPND`, updates GAMESTART/XPEND counters
    // and `VIP_EVENT_FLAG` in WRAM, RETI.
    // =========================================================================
    let vip_isr = (p + 3) & !3;
    p = vip_isr;
    a.addi(&mut p, -12, 3, 3);
    a.st_w(&mut p, 23, 0, 3);
    a.st_w(&mut p, 24, 4, 3);
    a.st_w(&mut p, 25, 8, 3);
    // r23 = INTPND & 0xFFFF
    a.ld_h(&mut p, 0x00, 7, 23);
    a.andi(&mut p, 0xFFFF, 23, 23);
    // Acknowledge all pending VIP interrupts (`INTCLR = r23`)
    a.st_h(&mut p, 23, 0x04, 7);
    // OR into WRAM VIP_EVENT_FLAG (`$0500_0050`)
    a.ld_w(&mut p, 0x50, 6, 24);
    a.or_reg(&mut p, 23, 24);
    a.st_w(&mut p, 24, 0x50, 6);
    // If GAMESTART (`0x0008`), increment `VIP_GAMESTART_COUNT` (`$0500_0004`)
    a.andi(&mut p, 0x0008, 23, 25);
    let b_no_gs = p;
    a.emit16(&mut p, 0);
    a.ld_w(&mut p, 0x04, 6, 24);
    a.add_imm5(&mut p, 1, 24);
    a.st_w(&mut p, 24, 0x04, 6);
    let after_gs = p;
    a.patch_bcond(b_no_gs, COND_BE, after_gs);
    // If XPEND (`0x4000`), increment `VIP_XPEND_COUNT` (`$0500_0008`)
    a.andi(&mut p, 0x4000, 23, 25);
    let b_no_xp = p;
    a.emit16(&mut p, 0);
    a.ld_w(&mut p, 0x08, 6, 24);
    a.add_imm5(&mut p, 1, 24);
    a.st_w(&mut p, 24, 0x08, 6);
    let after_xp = p;
    a.patch_bcond(b_no_xp, COND_BE, after_xp);
    a.ld_w(&mut p, 0, 3, 23);
    a.ld_w(&mut p, 4, 3, 24);
    a.ld_w(&mut p, 8, 3, 25);
    a.addi(&mut p, 12, 3, 3);
    a.reti(&mut p);

    // Ensure code fits well below footer (`0x3DE0`).
    debug_assert!(p < SMOKE_ROM_BYTES - 0x220);

    // =========================================================================
    // STANDARD VIRTUAL BOY ROM FOOTER (`end - 0x220 = 0x3DE0`)
    // =========================================================================
    let footer = SMOKE_ROM_BYTES - 0x220;
    let title = b"WASMULATOR VB SMOKE ";
    a.buf[footer..footer + 20].copy_from_slice(title);
    a.buf[footer + 25..footer + 27].copy_from_slice(b"WM");
    a.buf[footer + 27..footer + 31].copy_from_slice(b"SMKE");
    a.buf[footer + 31] = 0x00;

    // =========================================================================
    // HARDWARE INTERRUPT & RESET VECTOR TABLE (`0x3E00..0x3FFF`)
    // =========================================================================
    // Level 0 Gamepad IRQ (`$FFFF_FE00` -> `0x3E00`): RETI
    let mut v0 = SMOKE_ROM_BYTES - 0x200;
    a.reti(&mut v0);

    // Level 1 Hardware Timer IRQ (`$FFFF_FE10` -> `0x3E10`): JR timer_isr
    let mut v1 = SMOKE_ROM_BYTES - 0x1F0;
    a.jr_to(&mut v1, timer_isr);

    // Level 2 Exp IRQ (`$FFFF_FE20`): RETI
    let mut v2 = SMOKE_ROM_BYTES - 0x1E0;
    a.reti(&mut v2);

    // Level 3 Link IRQ (`$FFFF_FE30`): RETI
    let mut v3 = SMOKE_ROM_BYTES - 0x1D0;
    a.reti(&mut v3);

    // Level 4 VIP IRQ (`$FFFF_FE40` -> `0x3E40`): JR vip_isr
    let mut v4 = SMOKE_ROM_BYTES - 0x1C0;
    a.jr_to(&mut v4, vip_isr);

    // Reset Vector (`$FFFF_FFF0` -> `0x3FF0`): JR start_off
    let mut vr = SMOKE_ROM_BYTES - 0x10;
    a.jr_to(&mut vr, start_off);

    a.buf
}
