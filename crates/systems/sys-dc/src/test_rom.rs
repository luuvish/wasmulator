// SPDX-License-Identifier: MIT
//! Clean-room built-in Sega Dreamcast SH-4 smoke workload, SH-4 ELF32 builder, and synthetic
//! ISO9660 / `.gdi` GD-ROM disc builder (**zero external or proprietary binaries**).
//!
//! The built-in SH-4 smoke workload (`build_synthetic_smoke_bin`) executes live SH-4 code every
//! frame exercising:
//! - Hitachi SH-4 Dual-Bank FPU **`FTRV`** (4×4 matrix × vec4) & **`FIPR`** (dot product)
//! - Store Queue (`SQ0` + `QACR0` + `PREF @Rn`) TA polygon submission across ALL required lists:
//!   - **Opaque** (`ListType::Opaque`, shadow-affected base quad + `FTRV`-transformed triangle)
//!   - **2-Volume Modifier Shadow** (`ListType::OpaqueModifierVolume` `Include` + `Exclude`)
//!   - **Translucent OIT** (`ListType::Translucent`, overlapping depth-interleaved translucent tris)
//!   - **Punch-Through** (`ListType::PunchThrough`, textured 8×8 ARGB4444 alpha-tested quad)
//! - Yamaha AICA 44.1 kHz PCM16 channel playback (resampled to 48 kHz via 16-tap+ SIMD Sinc DRC)
//! - Maple Bus DMA 4P controller polling (`D-Pad` / `A` / `LX` / `LY` / `LT` / `RT`), Puru Puru
//!   **Jump Pack Rumble** (triggered on P1 `A` or `RT`), and live animated **`48 × 32` VMU LCD**
//!   rendered on **`display_id = 1`**
//! - Holly `VBLANK_IN` (`SB_IML6NRM`) interrupt handling & `SLEEP` O(1) idle pacing.

use wasmulator_cdrom_drive::{build_mode1_sector, ISO9660_STANDARD_ID, USER_DATA_SIZE};
use wasmulator_dc_pvr2::{
    ta_cmd_end_of_list, ta_cmd_polygon_global, ta_vtx_type0, ta_vtx_type17_mv, ta_vtx_type3,
    ListType,
};

use crate::loader::{ELF_MACHINE_SH, ELF_MAGIC};
use crate::maple::{cmd as maple_cmd, func as maple_func};

/// Main RAM telemetry addresses updated by the built-in SH-4 smoke workload every frame
/// (useful for deterministic inspection in unit & parity tests).
pub mod smoke_addr {
    /// `u32`: VBlank frame counter incremented by the SH-4 IRQ handler at `VBR + 0x600`.
    pub const FRAME_COUNTER: u32 = 0x0009_0000;
    /// `4 × f32`: `FTRV` / `FIPR` transformed vertex output `[x, y, z, dot]`.
    pub const FPU_RESULT: u32 = 0x0009_0010;
    /// `u32`: Last Maple Port A `GET_COND` buttons/triggers word (`buttons | rtrig<<16 | ltrig<<24`).
    pub const MAPLE_BTN_WORD: u32 = 0x0009_0020;
    /// `u32`: Last Maple Port A `GET_COND` analog stick word (`joyx | joyy<<8 | ...`).
    pub const MAPLE_JOY_WORD: u32 = 0x0009_0024;
    /// `u32`: Active Puru Puru Jump Pack effect word written into Maple DMA descriptor.
    pub const RUMBLE_CMD_WORD: u32 = 0x0008_0090;
    /// `192 B`: Dynamic `48 × 32` monochrome VMU LCD bitmap sent via Maple `BLOCK_WRITE`.
    pub const VMU_LCD_SRC: u32 = 0x0008_00B4;
}

/// Minimal clean-room Hitachi SH-4 16-bit Little-Endian instruction assembler.
#[derive(Clone, Debug, Default)]
pub struct Sh4Asm {
    pub code: Vec<u16>,
    pub base_vaddr: u32,
    lit_fixups: Vec<(usize, u32)>,
}

impl Sh4Asm {
    pub fn new(base_vaddr: u32) -> Self {
        Self {
            code: Vec::new(),
            base_vaddr,
            lit_fixups: Vec::new(),
        }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.code.len()
    }

    #[inline]
    pub fn vaddr(&self) -> u32 {
        self.base_vaddr.wrapping_add((self.code.len() * 2) as u32)
    }

    #[inline]
    pub fn emit(&mut self, w: u16) {
        self.code.push(w);
    }

    pub fn nop(&mut self) {
        self.emit(0x0009);
    }
    pub fn rts(&mut self) {
        self.emit(0x000B);
    }
    pub fn rte(&mut self) {
        self.emit(0x002B);
    }
    pub fn sleep(&mut self) {
        self.emit(0x001B);
    }
    pub fn frchg(&mut self) {
        self.emit(0xFBFD);
    }

    pub fn mov_imm(&mut self, rn: u8, imm8: i8) {
        self.emit(0xE000 | (u16::from(rn & 15) << 8) | u16::from(imm8 as u8));
    }

    pub fn mov_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x6003 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// Emits `MOV.L @(disp, PC), Rn` patched cleanly when `emit_literal_pool()` runs.
    pub fn mov_lit32(&mut self, rn: u8, value: u32) {
        let idx = self.code.len();
        self.emit(0xD000 | (u16::from(rn & 15) << 8));
        self.lit_fixups.push((idx, value));
    }

    pub fn mov_l_load(&mut self, rm: u8, rn: u8) {
        self.emit(0x6002 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn mov_l_load_post(&mut self, rm: u8, rn: u8) {
        self.emit(0x6006 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn mov_l_load_disp(&mut self, rm: u8, disp4: u8, rn: u8) {
        self.emit(
            0x5000
                | (u16::from(rn & 15) << 8)
                | (u16::from(rm & 15) << 4)
                | u16::from(disp4 & 15),
        );
    }

    pub fn mov_l_store(&mut self, rm: u8, rn: u8) {
        self.emit(0x2002 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn mov_w_store(&mut self, rm: u8, rn: u8) {
        self.emit(0x2001 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn mov_l_store_disp(&mut self, rm: u8, disp4: u8, rn: u8) {
        self.emit(
            0x1000
                | (u16::from(rn & 15) << 8)
                | (u16::from(rm & 15) << 4)
                | u16::from(disp4 & 15),
        );
    }

    pub fn add_imm(&mut self, rn: u8, imm8: i8) {
        self.emit(0x7000 | (u16::from(rn & 15) << 8) | u16::from(imm8 as u8));
    }

    pub fn add_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x300C | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn and_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x2009 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn or_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x200B | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn shll2(&mut self, rn: u8) {
        self.emit(0x4008 | (u16::from(rn & 15) << 8));
    }

    pub fn shlr8(&mut self, rn: u8) {
        self.emit(0x4019 | (u16::from(rn & 15) << 8));
    }

    pub fn shlr16(&mut self, rn: u8) {
        self.emit(0x4029 | (u16::from(rn & 15) << 8));
    }

    pub fn tst_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x2008 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn cmp_hi(&mut self, rm: u8, rn: u8) {
        self.emit(0x3006 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn dt(&mut self, rn: u8) {
        self.emit(0x4010 | (u16::from(rn & 15) << 8));
    }

    pub fn pref(&mut self, rn: u8) {
        self.emit(0x0083 | (u16::from(rn & 15) << 8));
    }

    pub fn jsr(&mut self, rn: u8) {
        self.emit(0x400B | (u16::from(rn & 15) << 8));
    }

    pub fn bra_to(&mut self, target_idx: usize) {
        let cur = self.code.len() as isize;
        let disp = (target_idx as isize) - (cur + 2);
        self.emit(0xA000 | ((disp as u16) & 0x0FFF));
    }

    pub fn bt_to(&mut self, target_idx: usize) {
        let cur = self.code.len() as isize;
        let disp = (target_idx as isize) - (cur + 2);
        self.emit(0x8900 | u16::from(disp as i8 as u8));
    }

    pub fn bf_to(&mut self, target_idx: usize) {
        let cur = self.code.len() as isize;
        let disp = (target_idx as isize) - (cur + 2);
        self.emit(0x8B00 | u16::from(disp as i8 as u8));
    }

    pub fn fmov_load_post(&mut self, rm: u8, frn: u8) {
        self.emit(0xF009 | (u16::from(frn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    pub fn fmov_store(&mut self, frm: u8, rn: u8) {
        self.emit(0xF00A | (u16::from(rn & 15) << 8) | (u16::from(frm & 15) << 4));
    }

    pub fn ftrv(&mut self, fvn: u8) {
        self.emit(0xF1FD | (u16::from(fvn & 3) << 10));
    }

    pub fn fipr(&mut self, fvm: u8, fvn: u8) {
        self.emit(0xF0ED | (u16::from(fvn & 3) << 10) | (u16::from(fvm & 3) << 8));
    }

    /// Emits a 4-byte-aligned 32-bit literal pool and patches all pending `mov_lit32` instructions.
    pub fn emit_literal_pool(&mut self) {
        if self.lit_fixups.is_empty() {
            return;
        }
        // Align pool to 4-byte boundary.
        if (self.code.len() & 1) != 0 {
            self.nop();
        }
        let mut emitted: Vec<(u32, usize)> = Vec::new();
        let fixups = core::mem::take(&mut self.lit_fixups);
        for (insn_idx, val) in fixups {
            let pool_word_idx = if let Some(&(_, idx)) = emitted.iter().find(|&&(v, _)| v == val) {
                idx
            } else {
                let idx = self.code.len();
                let lo = (val & 0xFFFF) as u16;
                let hi = (val >> 16) as u16;
                self.emit(lo);
                self.emit(hi);
                emitted.push((val, idx));
                idx
            };
            let insn_vaddr = self.base_vaddr + (insn_idx as u32) * 2;
            let pool_vaddr = self.base_vaddr + (pool_word_idx as u32) * 2;
            let base = (insn_vaddr & !3) + 4;
            let disp = (pool_vaddr - base) / 4;
            debug_assert!(disp <= 255, "SH-4 literal pool displacement overflow: {disp}");
            self.code[insn_idx] |= (disp as u16) & 0xFF;
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.code.len() * 2);
        for &w in &self.code {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Builds the complete clean-room built-in SH-4 Dreamcast smoke binary (`1ST_READ.BIN` layout
/// loaded at `0x8C01_0000`), exercising SH-4 FPU `FTRV`/`FIPR`, Store Queue TA submission across
/// Opaque + 2-Volume Modifier Shadow + Translucent OIT + Punch-Through, AICA 44.1 kHz audio,
/// Maple 4P + Analog Triggers + Jump Pack Rumble + live `48 × 32` VMU LCD on `display_id = 1`.
pub fn build_synthetic_smoke_bin() -> Vec<u8> {
    const BASE_VADDR: u32 = 0x8C01_0000;
    const DATA_OFF: usize = 0x1000; // 0x8C01_1000
    const MATRIX_ADDR: u32 = BASE_VADDR + DATA_OFF as u32; // 64 B (16 f32)
    const VEC_ADDR: u32 = MATRIX_ADDR + 64; // 32 B (8 f32: FV0 + FV4)
    const TA_PKTS_ADDR: u32 = MATRIX_ADDR + 0x100; // 0x8C01_1100
    const MAPLE_CHAIN_SRC: u32 = MATRIX_ADDR + 0x800; // 0x8C01_1800 (copied to 0x8C08_0000)
    const MAPLE_CHAIN_DST: u32 = 0x8C08_0000;
    const IRQ_HANDLER_SRC: u32 = MATRIX_ADDR + 0xA00; // 0x8C01_1A00 (copied to 0x8C00_0600)

    // Pre-build TA 32-byte packet stream covering all 4 required PowerVR2 lists!
    let mut ta_packets: Vec<[u32; 8]> = Vec::new();

    // 1. Opaque List (`ListType::Opaque = 0`): shadow-affected quad + FTRV-transformed triangle
    let opaque_isp = 6u32 << 29; // GEq depth, no cull, depth write on
    let opaque_tsp = (1u32 << 29) | (2u32 << 22); // One/Zero, fog off
    // `para_ctrl_low`: bit 7 = shadow affected, bit 1 = gouraud
    ta_packets.push(ta_cmd_polygon_global(
        0x82,
        ListType::Opaque,
        opaque_isp,
        opaque_tsp,
        0,
    ));
    // Large shadow-receiving ground quad (2 triangles via 4-vertex strip)
    ta_packets.push(ta_vtx_type0(80.0, 380.0, 0.25, 0xFF3A_78C0, false));
    ta_packets.push(ta_vtx_type0(80.0, 100.0, 0.25, 0xFF50_9CE0, false));
    ta_packets.push(ta_vtx_type0(560.0, 380.0, 0.25, 0xFF2E_64A8, false));
    ta_packets.push(ta_vtx_type0(560.0, 100.0, 0.25, 0xFF42_88D0, true));

    // Opaque foreground triangle (vertex 0 X is patched dynamically by FTRV output!)
    let dyn_vtx_packet_index = ta_packets.len();
    ta_packets.push(ta_cmd_polygon_global(
        0x82,
        ListType::Opaque,
        opaque_isp,
        opaque_tsp,
        0,
    ));
    ta_packets.push(ta_vtx_type0(320.0, 90.0, 0.70, 0xFFFF_D040, false));
    ta_packets.push(ta_vtx_type0(200.0, 330.0, 0.70, 0xFFFF_6020, false));
    ta_packets.push(ta_vtx_type0(440.0, 330.0, 0.70, 0xFF40_E0A0, true));
    ta_packets.push(ta_cmd_end_of_list());

    // 2. Opaque Modifier Volume (`ListType::OpaqueModifierVolume = 1`): 2-Volume Shadow Cone
    // Include volume (bits 31..29 = 1) + Exclude cap (bits 31..29 = 2)
    let mv_include_isp = 1u32 << 29;
    ta_packets.push(ta_cmd_polygon_global(
        0x00,
        ListType::OpaqueModifierVolume,
        mv_include_isp,
        0,
        0,
    ));
    let (mv0, mv1) = ta_vtx_type17_mv(
        [240.0, 140.0, 0.85],
        [460.0, 140.0, 0.85],
        [350.0, 340.0, 0.85],
        true,
    );
    ta_packets.push(mv0);
    ta_packets.push(mv1);
    let mv_exclude_isp = 2u32 << 29;
    ta_packets.push(ta_cmd_polygon_global(
        0x00,
        ListType::OpaqueModifierVolume,
        mv_exclude_isp,
        0,
        0,
    ));
    let (mv2, mv3) = ta_vtx_type17_mv(
        [240.0, 140.0, 0.15],
        [460.0, 140.0, 0.15],
        [350.0, 340.0, 0.15],
        true,
    );
    ta_packets.push(mv2);
    ta_packets.push(mv3);
    ta_packets.push(ta_cmd_end_of_list());

    // 3. Translucent List (`ListType::Translucent = 2`): Two overlapping OIT triangles at
    //    different 1/w depths (nearer cyan submitted BEFORE farther crimson -> OIT sorts!)
    let trans_isp = (6u32 << 29) | (1u32 << 26); // GEq, depth write off
    let trans_tsp = (4u32 << 29) | (5u32 << 26) | (2u32 << 22) | (1u32 << 20); // SrcAlpha/InvSrcAlpha, use_alpha
    ta_packets.push(ta_cmd_polygon_global(
        0x02,
        ListType::Translucent,
        trans_isp,
        trans_tsp,
        0,
    ));
    // Near translucent cyan triangle (1/w = 0.80)
    ta_packets.push(ta_vtx_type0(260.0, 160.0, 0.80, 0x8020_E8FF, false));
    ta_packets.push(ta_vtx_type0(180.0, 310.0, 0.80, 0x8020_E8FF, false));
    ta_packets.push(ta_vtx_type0(380.0, 310.0, 0.80, 0x8020_E8FF, true));
    // Farther translucent crimson triangle overlapping it (1/w = 0.55)
    ta_packets.push(ta_cmd_polygon_global(
        0x02,
        ListType::Translucent,
        trans_isp,
        trans_tsp,
        0,
    ));
    ta_packets.push(ta_vtx_type0(340.0, 150.0, 0.55, 0x80FF_3060, false));
    ta_packets.push(ta_vtx_type0(240.0, 320.0, 0.55, 0x80FF_3060, false));
    ta_packets.push(ta_vtx_type0(450.0, 320.0, 0.55, 0x80FF_3060, true));
    ta_packets.push(ta_cmd_end_of_list());

    // 4. Punch-Through List (`ListType::PunchThrough = 4`): Textured 8×8 ARGB4444 quad
    let pt_isp = 6u32 << 29; // GEq, depth write on
    let pt_tsp = (1u32 << 29) | (2u32 << 22) | (1u32 << 20) | (1u32 << 6); // 8×8 (u=0,v=0), ModulateAlpha, use_alpha
    let pt_tcw = (2u32 << 27) | (1u32 << 26) | (0x0010_0000 >> 3); // ARGB4444, non-twiddled, VRAM 0x10_0000
    ta_packets.push(ta_cmd_polygon_global(
        0x0A, // textured (bit 3) + gouraud (bit 1)
        ListType::PunchThrough,
        pt_isp,
        pt_tsp,
        pt_tcw,
    ));
    ta_packets.push(ta_vtx_type3(
        460.0, 80.0, 0.90, 0.0, 0.0, 0xFFFF_FFFF, 0, false,
    ));
    ta_packets.push(ta_vtx_type3(
        460.0, 160.0, 0.90, 0.0, 1.0, 0xFFFF_FFFF, 0, false,
    ));
    ta_packets.push(ta_vtx_type3(
        540.0, 80.0, 0.90, 1.0, 0.0, 0xFFFF_FFFF, 0, false,
    ));
    ta_packets.push(ta_vtx_type3(
        540.0, 160.0, 0.90, 1.0, 1.0, 0xFFFF_FFFF, 0, true,
    ));
    ta_packets.push(ta_cmd_end_of_list());

    let ta_packet_count = ta_packets.len() as u32;
    let dyn_vtx_x_addr = TA_PKTS_ADDR + ((dyn_vtx_packet_index + 1) as u32) * 32 + 4;

    // Pre-build 3-descriptor Maple DMA chain (copied once at init to 0x8C08_0000):
    // Desc 0 (offset 0x00, 16 B): GET_COND Port A controller -> recv 0x0C08_1000
    // Desc 1 (offset 0x10, 20 B): SET_COND Port A2 Puru Puru Jump Pack -> recv 0x0C08_1140
    //   wait: place Desc 1 at offset 0x10 (recv=0x0C08_1140), cmd at 0x18, func at 0x1C, effect at 0x20?
    //   Let's put exact clean offsets:
    //   - Desc 0 (0x000..0x010): 4 words (header, recv=0x0C08_1000, cmd=GET_COND, func=CONTROLLER)
    //   - Desc 1 (0x010..0x024): wait - align cleanly by putting effect at smoke_addr::RUMBLE_CMD_WORD (0x8C08_0090)!
    //   Let's place:
    //   - Desc 0 (0x000..0x010): GET_COND Port A controller (len_words=1, recv=0x0C08_1000)
    //   - Desc 1 (0x010..0x020): NOP? No, Maple descriptors are contiguous!
    //     Desc 0: 4 words (0x00..0x10)
    //     Desc 1: SET_COND Jump Pack: 5 words (0x10..0x24):
    //       0x10: desc0 (port=0, len_words=2)
    //       0x14: recv = 0x0C08_1140
    //       0x18: cmd_word = SET_COND | (0x02<<8) | (0x00<<16) | (2<<24)
    //       0x1C: func = MAPLE_FUNC_PURUPURU
    //       0x20: effect_word (0x8C08_0020! Wait: let's update smoke_addr or place LCD before Jump Pack!)
    //     Even cleaner:
    //     Desc 0 (0x000..0x010, 4 words): GET_COND Port A controller (recv=0x0C08_1000)
    //     Desc 1 (0x010..0x024, 5 words): SET_COND Port A2 Jump Pack (recv=0x0C08_1140, effect at +0x20)
    //     Desc 2 (0x024..0x0FC, 54 words, LAST): BLOCK_WRITE Port A1 VMU LCD (len_words=50: func + addr + 48 bitmap words starting at +0x38, recv=0x0C08_1100)!
    let mut maple_chain: Vec<u32> = vec![
        // Desc 0: GET_COND Port A Controller (port 0, dest 0x20, src 0x00, 1 payload word)
        1, // not last, port 0, len_words = 1
        0x0C08_1000,
        u32::from(maple_cmd::GET_COND) | (0x20 << 8) | (1 << 24),
        maple_func::CONTROLLER,
        // Desc 1: SET_COND Port A2 Puru Puru Jump Pack (port 0, dest 0x02, src 0x00, 2 payload words)
        2, // not last, port 0, len_words = 2
        0x0C08_1140,
        u32::from(maple_cmd::SET_COND) | (0x02 << 8) | (2 << 24),
        maple_func::PURUPURU,
    ];
    let maple_rumble_word_off = maple_chain.len() * 4; // 0x20
    maple_chain.push(0); // effect word patched dynamically by SH-4!
    // Desc 2 (LAST): BLOCK_WRITE Port A1 VMU LCD (port 0, dest 0x01, src 0x00, 50 payload words)
    maple_chain.push(0x8000_0000 | 50); // LAST, port 0, len_words = 50
    maple_chain.push(0x0C08_1100);
    maple_chain.push(u32::from(maple_cmd::BLOCK_WRITE) | (0x01 << 8) | (50 << 24));
    maple_chain.push(maple_func::LCD);
    maple_chain.push(0); // partition 0, phase 0, block 0
    let maple_lcd_off = maple_chain.len() * 4; // 0x38
    // Seed initial clean-room 48×32 border + wave bitmap (48 words = 192 bytes)
    let init_lcd = crate::vmu::build_default_vmu_lcd_bitmap();
    for i in 0..48 {
        let o = i * 4;
        maple_chain.push(u32::from_le_bytes([
            init_lcd[o],
            init_lcd[o + 1],
            init_lcd[o + 2],
            init_lcd[o + 3],
        ]));
    }
    let maple_chain_words = maple_chain.len() as u32;
    let maple_rumble_vaddr = MAPLE_CHAIN_DST + maple_rumble_word_off as u32;
    let maple_lcd_vaddr = MAPLE_CHAIN_DST + maple_lcd_off as u32;

    // Build tiny SH-4 VBlank IRQ handler (copied to `0x8C00_0600` = `VBR + 0x600`):
    // Bank 1 R0..R3 are automatically active on IRQ entry and restored by `RTE`!
    let mut irq = Sh4Asm::new(0x8C00_0600);
    irq.mov_lit32(0, 0xA05F_6900); // SB_ISTNRM
    irq.mov_imm(1, 0x08); // VBLANK_IN bit 3
    irq.mov_l_store(1, 0); // clear VBLANK_IN
    irq.mov_lit32(2, 0x8C00_0000 | smoke_addr::FRAME_COUNTER);
    irq.mov_l_load(2, 3);
    irq.add_imm(3, 1);
    irq.mov_l_store(3, 2);
    irq.rte();
    irq.nop();
    irq.emit_literal_pool();
    let irq_bytes = irq.to_bytes();

    // Assemble main SH-4 program at `0x8C01_0000`:
    let mut asm = Sh4Asm::new(BASE_VADDR);

    // --- 1. Copy VBlank IRQ handler to 0x8C00_0600 ---
    asm.mov_lit32(1, IRQ_HANDLER_SRC);
    asm.mov_lit32(2, 0x8C00_0600);
    asm.mov_imm(3, irq_bytes.len().div_ceil(4) as i8);
    let cp_irq = asm.pos();
    asm.mov_l_load_post(1, 0);
    asm.mov_l_store(0, 2);
    asm.add_imm(2, 4);
    asm.dt(3);
    asm.bf_to(cp_irq);

    // --- 2. Copy Maple DMA chain template to 0x8C08_0000 ---
    asm.mov_lit32(1, MAPLE_CHAIN_SRC);
    asm.mov_lit32(2, MAPLE_CHAIN_DST);
    asm.mov_lit32(3, maple_chain_words);
    let cp_maple = asm.pos();
    asm.mov_l_load_post(1, 0);
    asm.mov_l_store(0, 2);
    asm.add_imm(2, 4);
    asm.dt(3);
    asm.bf_to(cp_maple);

    // --- 3. Configure Store Queues QACR0/QACR1 = 0x10 (TA FIFO 0x1000_0000) ---
    asm.mov_lit32(1, 0xFF00_0038);
    asm.mov_imm(0, 0x10);
    asm.mov_l_store(0, 1); // QACR0 = 0x10
    asm.mov_l_store_disp(0, 1, 1); // QACR1 = 0x10

    // --- 4. Upload 8×8 ARGB4444 punch-through checkerboard texture to VRAM 0xA410_0000 ---
    asm.mov_lit32(1, 0xA410_0000);
    asm.mov_lit32(2, 0xF4F8_0000); // alternating opaque cyan-gold (0xF4F8) & transparent (0x0000)
    asm.mov_imm(3, 32); // 32 dwords = 64 ARGB4444 texels (8×8)
    let tex_loop = asm.pos();
    asm.mov_l_store(2, 1);
    asm.add_imm(1, 4);
    asm.dt(3);
    asm.bf_to(tex_loop);

    // --- 5. Configure PowerVR2 display & render registers (`0xA05F_8000`) ---
    asm.mov_lit32(8, 0xA05F_8000);
    asm.mov_lit32(0, 0x0010_1830);
    asm.mov_lit32(1, 0xA05F_8040); // VO_BORDER_COL
    asm.mov_l_store(0, 1);
    asm.mov_imm(0, 0x05); // FB_R_CTRL: RGB565 (1<<2) | enable (1)
    asm.mov_l_store_disp(0, 1, 1); // +0x04 = 0x44 FB_R_CTRL
    asm.mov_imm(0, 0x01); // FB_W_CTRL: RGB565
    asm.mov_l_store_disp(0, 2, 1); // +0x08 = 0x48 FB_W_CTRL
    asm.mov_lit32(0, 160); // FB_W_LINESTRIDE: 640 * 2 / 8 = 160
    asm.mov_l_store_disp(0, 3, 1); // +0x0C = 0x4C FB_W_LINESTRIDE
    asm.mov_imm(0, 0);
    asm.mov_l_store_disp(0, 4, 1); // +0x10 = 0x50 FB_R_SOF1 = 0
    asm.mov_lit32(0, (479 << 10) | 319); // FB_R_SIZE: 640×480 RGB565
    asm.mov_l_store_disp(0, 7, 1); // +0x1C = 0x5C FB_R_SIZE
    asm.mov_imm(0, 0);
    asm.mov_l_store_disp(0, 8, 1); // +0x20 = 0x60 FB_W_SOF1 = 0
    asm.mov_lit32(0, 639 << 16); // FB_X_CLIP: 0..639
    asm.mov_l_store_disp(0, 10, 1); // +0x28 = 0x68 FB_X_CLIP
    asm.mov_lit32(0, 479 << 16); // FB_Y_CLIP: 0..479
    asm.mov_l_store_disp(0, 11, 1); // +0x2C = 0x6C FB_Y_CLIP
    asm.mov_lit32(0, 0x0000_0180); // FPU_SHAD_SCALE: 0.5 intensity + enable
    asm.mov_l_store_disp(0, 13, 1); // +0x34 = 0x74 FPU_SHAD_SCALE
    asm.mov_lit32(1, 0xA05F_811C); // PT_ALPHA_REF
    asm.mov_lit32(0, 0x0000_0080);
    asm.mov_l_store(0, 1);

    // --- 6. Initialize AICA 44.1 kHz PCM16 waveform (64 samples @ Wave RAM 0x1000) & Ch 0 ---
    asm.mov_lit32(1, 0xA080_1000);
    asm.mov_lit32(2, 0x3000_D000); // alternating +12288 / -12288 16-bit PCM pairs
    asm.mov_imm(3, 32); // 32 dwords = 64 samples
    let aica_wave = asm.pos();
    asm.mov_l_store(2, 1);
    asm.add_imm(1, 4);
    asm.dt(3);
    asm.bf_to(aica_wave);

    asm.mov_lit32(1, 0xA070_0000); // AICA Channel 0 regs
    asm.mov_lit32(0, 0x1000);
    asm.mov_l_store_disp(0, 1, 1); // +0x04 CH_SA_LO = 0x1000
    asm.mov_imm(0, 0);
    asm.mov_l_store_disp(0, 2, 1); // +0x08 CH_LSA = 0
    asm.mov_imm(0, 64);
    asm.mov_l_store_disp(0, 3, 1); // +0x0C CH_LEA = 64
    asm.mov_imm(0, 0x1F);
    asm.mov_l_store_disp(0, 4, 1); // +0x10 CH_ADSR1 = AR=31
    asm.mov_l_store_disp(0, 5, 1); // +0x14 CH_ADSR2 = RR=31
    asm.mov_imm(0, 0);
    asm.mov_l_store_disp(0, 6, 1); // +0x18 CH_PITCH = 0 (nominal 1× rate)
    asm.mov_lit32(0, 0x0F00);
    asm.mov_l_store_disp(0, 9, 1); // +0x24 CH_VOL_PAN (DISDL=15, pan=center)
    asm.mov_lit32(2, 0xA070_2800); // COMMON_CTRL
    asm.mov_imm(0, 0x0F); // MVOL = 15
    asm.mov_l_store(0, 2);
    asm.mov_lit32(0, 0xC200); // KYONEX | KYONB | LPCTL=1 (looping PCM16)
    asm.mov_l_store(0, 1);

    // --- 7. Enable Holly VBLANK_IN IRQ (Level 6 -> INTEVT 0x320) ---
    asm.mov_lit32(1, 0xA05F_6930); // SB_IML6NRM
    asm.mov_imm(0, 0x08); // VBLANK_IN
    asm.mov_l_store(0, 1);

    // Emit first literal pool before main loop (keeps all PC-rel offsets well within 1 KiB!)
    let main_loop_jump = asm.pos();
    asm.bra_to(0); // patched below
    asm.nop();
    asm.emit_literal_pool();
    let main_loop = asm.pos();
    // Patch jump over first literal pool
    {
        let disp = (main_loop as isize) - ((main_loop_jump + 2) as isize);
        asm.code[main_loop_jump] = 0xA000 | ((disp as u16) & 0x0FFF);
    }

    // ==================== MAIN FRAME LOOP ====================
    // A. SH-4 FPU `FTRV` (4×4 matrix × vec4) & `FIPR` (dot product)
    asm.mov_lit32(1, MATRIX_ADDR);
    for fr in 0u8..16 {
        asm.fmov_load_post(1, fr);
    }
    asm.frchg(); // Move loaded 4×4 matrix into XMTRX (XF0..XF15)
    asm.mov_lit32(1, VEC_ADDR);
    for fr in 0u8..8 {
        asm.fmov_load_post(1, fr); // FV0 = input pos, FV4 = light/normal vec
    }
    asm.ftrv(0); // FV0 = XMTRX * FV0
    asm.fipr(1, 0); // FR3 = dot(FV4, FV0)
    asm.mov_lit32(2, 0x8C00_0000 | smoke_addr::FPU_RESULT);
    for fr in 0u8..4 {
        asm.fmov_store(fr, 2);
        asm.add_imm(2, 4);
    }
    // Patch dynamic opaque triangle vertex 0 X with FTRV result FR0!
    asm.mov_lit32(2, dyn_vtx_x_addr);
    asm.fmov_store(0, 2);

    // B. Animate 48×32 VMU LCD bitmap row based on frame counter & execute Maple DMA
    asm.mov_lit32(1, 0x8C00_0000 | smoke_addr::FRAME_COUNTER);
    asm.mov_l_load(1, 4); // R4 = frame_counter
    asm.mov_lit32(2, maple_lcd_vaddr + 24); // row 4 of 48×32 VMU LCD (6 bytes/row)
    asm.mov_reg(4, 0);
    asm.shll2(0);
    asm.shll2(0);
    asm.or_reg(4, 0);
    asm.mov_l_store(0, 2); // live animated pattern inside VMU LCD!

    // Trigger Maple DMA (`SB_MDSTAR = 0x0C08_0000`, `SB_MDEN = 1`, `SB_MDST = 1`)
    asm.mov_lit32(1, 0xA05F_6C00);
    asm.mov_lit32(0, MAPLE_CHAIN_DST & 0x1FFF_FFFF);
    asm.mov_l_store_disp(0, 1, 1); // +0x04 SB_MDSTAR
    asm.mov_imm(0, 1);
    asm.mov_l_store_disp(0, 5, 1); // +0x14 SB_MDEN = 1
    asm.mov_l_store_disp(0, 6, 1); // +0x18 SB_MDST = 1 (executes GET_COND + SET_COND + LCD!)

    // Read Maple Port A GET_COND response (`0x8C08_1008` buttons/triggers, `0x8C08_100C` joy)
    asm.mov_lit32(1, 0x8C08_1008);
    asm.mov_l_load(1, 5); // R5 = buttons | (rtrig << 16) | (ltrig << 24)
    asm.mov_l_load_disp(1, 1, 6); // R6 = joyx | (joyy << 8) | ...
    asm.mov_lit32(2, 0x8C00_0000 | smoke_addr::MAPLE_BTN_WORD);
    asm.mov_l_store(5, 2);
    asm.mov_l_store_disp(6, 1, 2);

    // Drive Puru Puru Jump Pack rumble if P1 `A` (bit 2 == 0) OR `rtrig > 0x40`!
    asm.mov_lit32(7, 0); // default rumble = off
    asm.mov_imm(0, 0x04); // A button mask (active-low)
    asm.tst_reg(0, 5); // T = 1 if A is pressed (`(R5 & 4) == 0`)
    let check_rtrig = asm.pos();
    asm.bf_to(0); // patched
    asm.mov_lit32(7, 0x2030_7011); // active Puru Puru vibration effect
    let store_rumble_jump = asm.pos();
    asm.bra_to(0); // patched
    asm.nop();
    let rtrig_label = asm.pos();
    {
        let disp = (rtrig_label as isize) - ((check_rtrig + 2) as isize);
        asm.code[check_rtrig] = 0x8B00 | u16::from(disp as i8 as u8);
    }
    asm.mov_reg(5, 0);
    asm.shlr16(0);
    asm.mov_lit32(1, 0x00FF);
    asm.and_reg(1, 0); // R0 = rtrig (0..255)
    asm.mov_imm(1, 0x40);
    asm.cmp_hi(1, 0); // T = 1 if rtrig > 0x40
    let store_rumble_label = asm.pos();
    asm.bf_to(0); // patched below
    asm.mov_lit32(7, 0x2030_7011);
    let after_rumble = asm.pos();
    {
        let disp1 = (after_rumble as isize) - ((store_rumble_jump + 2) as isize);
        asm.code[store_rumble_jump] = 0xA000 | ((disp1 as u16) & 0x0FFF);
        let disp2 = (after_rumble as isize) - ((store_rumble_label + 2) as isize);
        asm.code[store_rumble_label] = 0x8B00 | u16::from(disp2 as i8 as u8);
    }
    asm.mov_lit32(2, maple_rumble_vaddr);
    asm.mov_l_store(7, 2);

    // Emit second literal pool cleanly before Store Queue TA submission loop.
    let ta_section_jump = asm.pos();
    asm.bra_to(0);
    asm.nop();
    asm.emit_literal_pool();
    let ta_section = asm.pos();
    {
        let disp = (ta_section as isize) - ((ta_section_jump + 2) as isize);
        asm.code[ta_section_jump] = 0xA000 | ((disp as u16) & 0x0FFF);
    }

    // C. Submit all 4 TA polygon lists via SH-4 Store Queue (`SQ0` + `PREF @0xE000_0000`)!
    asm.mov_lit32(1, 0xA05F_8144); // TA_LIST_INIT
    asm.mov_lit32(0, 0x8000_0000);
    asm.mov_l_store(0, 1);

    asm.mov_lit32(1, TA_PKTS_ADDR); // source packet cursor
    asm.mov_lit32(2, 0xE000_0000); // SQ0 base
    asm.mov_lit32(3, ta_packet_count);
    let sq_loop = asm.pos();
    for w in 0u8..8 {
        asm.mov_l_load_post(1, 0);
        asm.mov_l_store_disp(0, w, 2);
    }
    asm.pref(2); // Flush 32-byte Store Queue burst to 0x1000_0000 TA FIFO!
    asm.dt(3);
    asm.bf_to(sq_loop);

    // Trigger PowerVR2 `STARTRENDER` (`0xA05F_8014`)
    asm.mov_lit32(1, 0xA05F_8014);
    asm.mov_imm(0, 1);
    asm.mov_l_store(0, 1);

    // D. Wait for next Holly VBlank-in IRQ via O(1) `SLEEP` and repeat!
    asm.sleep();
    asm.bra_to(main_loop);
    asm.nop();
    asm.emit_literal_pool();

    let code_bytes = asm.to_bytes();
    assert!(
        code_bytes.len() <= DATA_OFF,
        "smoke code ({}) exceeded DATA_OFF ({DATA_OFF})",
        code_bytes.len()
    );

    // Assemble final flat binary image (`0x2000` bytes).
    let mut bin = vec![0u8; 0x2000];
    bin[..code_bytes.len()].copy_from_slice(&code_bytes);

    // Write 4×4 transform matrix at `DATA_OFF` (column-major SH-4 XMTRX: translates x by +20.0, scales 1.0):
    // Col 0 = [1, 0, 0, 0], Col 1 = [0, 1, 0, 0], Col 2 = [0, 0, 1, 0], Col 3 = [20.0, 0, 0, 1]
    let matrix: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, // col 0
        0.0, 1.0, 0.0, 0.0, // col 1
        0.0, 0.0, 1.0, 0.0, // col 2
        20.0, 0.0, 0.0, 1.0, // col 3 (translation +20.0 on X -> 300.0 + 20.0 = 320.0)
    ];
    for (i, &f) in matrix.iter().enumerate() {
        let o = DATA_OFF + i * 4;
        bin[o..o + 4].copy_from_slice(&f.to_bits().to_le_bytes());
    }

    // Write input vectors FV0 = [300.0, 90.0, 0.70, 1.0] and FV4 = [0.5, 0.5, 0.5, 0.5]
    let vecs: [f32; 8] = [300.0, 90.0, 0.70, 1.0, 0.5, 0.5, 0.5, 0.5];
    for (i, &f) in vecs.iter().enumerate() {
        let o = DATA_OFF + 64 + i * 4;
        bin[o..o + 4].copy_from_slice(&f.to_bits().to_le_bytes());
    }

    // Write pre-built TA 32-byte packets at `DATA_OFF + 0x100`
    let ta_off = DATA_OFF + 0x100;
    for (p_idx, pkt) in ta_packets.iter().enumerate() {
        for (w_idx, &w) in pkt.iter().enumerate() {
            let o = ta_off + p_idx * 32 + w_idx * 4;
            bin[o..o + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    // Write Maple DMA chain template at `DATA_OFF + 0x800`
    let maple_off = DATA_OFF + 0x800;
    for (i, &w) in maple_chain.iter().enumerate() {
        let o = maple_off + i * 4;
        bin[o..o + 4].copy_from_slice(&w.to_le_bytes());
    }

    // Write VBlank IRQ handler at `DATA_OFF + 0xA00`
    let irq_off = DATA_OFF + 0xA00;
    bin[irq_off..irq_off + irq_bytes.len()].copy_from_slice(&irq_bytes);

    bin
}

/// Wraps any SH-4 binary payload into a valid little-endian 32-bit SH-4 ELF executable (`EM_SH`).
pub fn build_sh4_elf(entry_vaddr: u32, payload: &[u8]) -> Vec<u8> {
    let ehdr_len = 52usize;
    let phdr_len = 32usize;
    let data_off = (ehdr_len + phdr_len) as u32;
    let mut elf = vec![0u8; ehdr_len + phdr_len + payload.len()];

    // ELF32 Header (52 bytes)
    elf[0..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = 1; // ELFCLASS32
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&ELF_MACHINE_SH.to_le_bytes()); // EM_SH (42)
    elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    elf[24..28].copy_from_slice(&entry_vaddr.to_le_bytes()); // e_entry
    elf[28..32].copy_from_slice(&(ehdr_len as u32).to_le_bytes()); // e_phoff
    elf[40..42].copy_from_slice(&(ehdr_len as u16).to_le_bytes()); // e_ehsize
    elf[42..44].copy_from_slice(&(phdr_len as u16).to_le_bytes()); // e_phentsize
    elf[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // Program Header 0 (PT_LOAD)
    let p = ehdr_len;
    elf[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[p + 4..p + 8].copy_from_slice(&data_off.to_le_bytes()); // p_offset
    elf[p + 8..p + 12].copy_from_slice(&entry_vaddr.to_le_bytes()); // p_vaddr
    elf[p + 12..p + 16].copy_from_slice(&entry_vaddr.to_le_bytes()); // p_paddr
    elf[p + 16..p + 20].copy_from_slice(&(payload.len() as u32).to_le_bytes()); // p_filesz
    elf[p + 20..p + 24].copy_from_slice(&(payload.len() as u32).to_le_bytes()); // p_memsz
    elf[p + 24..p + 28].copy_from_slice(&7u32.to_le_bytes()); // PF_R | PF_W | PF_X
    elf[p + 28..p + 32].copy_from_slice(&4u32.to_le_bytes()); // p_align

    elf[ehdr_len + phdr_len..].copy_from_slice(payload);
    elf
}

/// Builds a valid synthetic Dreamcast ISO9660 + `IP.BIN` + `1ST_READ.BIN` disc image (raw 2352B
/// Mode 1 sectors) starting at `base_lba` (use `0` for standalone ISO or `45_000` for GD-ROM
/// high-density Track 3!).
pub fn build_synthetic_gdrom_track_2352(
    boot_bin: &[u8],
    base_lba: u32,
    title: &str,
    area_symbols: &str,
) -> Vec<u8> {
    let boot_sectors = boot_bin.len().div_ceil(USER_DATA_SIZE).max(1) as u32;
    let total_sectors = 20 + boot_sectors;
    let mut track = Vec::with_capacity((total_sectors as usize) * 2352);

    let root_dir_lba = base_lba + 18;
    let boot_file_lba = base_lba + 19;

    for s in 0..total_sectors {
        let mut user = [0u8; USER_DATA_SIZE];
        if s == 0 {
            // Sector 0: Clean-room IP.BIN metadata header (zero proprietary boot code!)
            user.fill(b' ');
            user[0x00..0x10].copy_from_slice(b"SEGA SEGAKATANA ");
            user[0x10..0x20].copy_from_slice(b"SEGA ENTERPRISES");
            let area = area_symbols.as_bytes();
            let alen = area.len().min(8);
            user[0x30..0x30 + alen].copy_from_slice(&area[..alen]);
            let boot = b"1ST_READ.BIN";
            user[0x60..0x60 + boot.len()].copy_from_slice(boot);
            let tb = title.as_bytes();
            let tlen = tb.len().min(128);
            user[0x80..0x80 + tlen].copy_from_slice(&tb[..tlen]);
        } else if s == 16 {
            // Sector 16: ISO9660 Primary Volume Descriptor (`CD001`)
            user[0] = 0x01;
            user[1..6].copy_from_slice(ISO9660_STANDARD_ID);
            user[6] = 0x01;
            user[8..18].copy_from_slice(b"DREAMCAST ");
            user[40..50].copy_from_slice(b"WASM_DC   ");
            let vol_size = base_lba + total_sectors;
            user[80..84].copy_from_slice(&vol_size.to_le_bytes());
            user[84..88].copy_from_slice(&vol_size.to_be_bytes());
            user[128..130].copy_from_slice(&(USER_DATA_SIZE as u16).to_le_bytes());
            user[130..132].copy_from_slice(&(USER_DATA_SIZE as u16).to_be_bytes());
            // Root directory record at offset 156 (34 bytes)
            user[156] = 34;
            user[158..162].copy_from_slice(&root_dir_lba.to_le_bytes());
            user[162..166].copy_from_slice(&root_dir_lba.to_be_bytes());
            user[166..170].copy_from_slice(&(USER_DATA_SIZE as u32).to_le_bytes());
            user[170..174].copy_from_slice(&(USER_DATA_SIZE as u32).to_be_bytes());
            user[156 + 25] = 0x02; // directory
            user[156 + 32] = 1;
            user[156 + 33] = 0x00;
        } else if s == 17 {
            // Sector 17: ISO9660 Volume Descriptor Set Terminator
            user[0] = 0xFF;
            user[1..6].copy_from_slice(ISO9660_STANDARD_ID);
            user[6] = 0x01;
        } else if s == 18 {
            // Sector 18: Root Directory containing `.`, `..`, and `1ST_READ.BIN;1`
            let mut pos = 0usize;
            // `.` entry
            user[pos] = 34;
            user[pos + 2..pos + 6].copy_from_slice(&root_dir_lba.to_le_bytes());
            user[pos + 10..pos + 14].copy_from_slice(&(USER_DATA_SIZE as u32).to_le_bytes());
            user[pos + 25] = 0x02;
            user[pos + 32] = 1;
            user[pos + 33] = 0x00;
            pos += 34;
            // `..` entry
            user[pos] = 34;
            user[pos + 2..pos + 6].copy_from_slice(&root_dir_lba.to_le_bytes());
            user[pos + 10..pos + 14].copy_from_slice(&(USER_DATA_SIZE as u32).to_le_bytes());
            user[pos + 25] = 0x02;
            user[pos + 32] = 1;
            user[pos + 33] = 0x01;
            pos += 34;
            // `1ST_READ.BIN;1` entry
            let name = b"1ST_READ.BIN;1";
            let rec_len = (33 + name.len() + 1) & !1;
            user[pos] = rec_len as u8;
            user[pos + 2..pos + 6].copy_from_slice(&boot_file_lba.to_le_bytes());
            user[pos + 6..pos + 10].copy_from_slice(&boot_file_lba.to_be_bytes());
            let sz = boot_bin.len() as u32;
            user[pos + 10..pos + 14].copy_from_slice(&sz.to_le_bytes());
            user[pos + 14..pos + 18].copy_from_slice(&sz.to_be_bytes());
            user[pos + 25] = 0x00; // regular file
            user[pos + 32] = name.len() as u8;
            user[pos + 33..pos + 33 + name.len()].copy_from_slice(name);
        } else if s >= 19 && s < 19 + boot_sectors {
            let off = ((s - 19) as usize) * USER_DATA_SIZE;
            if off < boot_bin.len() {
                let take = (boot_bin.len() - off).min(USER_DATA_SIZE);
                user[..take].copy_from_slice(&boot_bin[off..off + take]);
            }
        }
        let mut sec = [0u8; 2352];
        build_mode1_sector(base_lba + s, &user, &mut sec);
        track.extend_from_slice(&sec);
    }
    track
}
