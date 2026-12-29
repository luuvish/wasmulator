// SPDX-License-Identifier: MIT
//! Clean-room Hitachi HG51B169 Cx4 vector/3D/sprite coprocessor.
//!
//! Features:
//! - Full `$7F40..=$7FFF` MMIO register block + 3 KiB Data RAM (`$6000..=$6BFF`)
//! - Hardware DMA transfer (`$7F40..=$7F47`) and 2 × 512-byte instruction cache paging
//! - Clean-room HLE for all standard Cx4 commands (`0x00` OAM build, `0x01` 3D wireframe,
//!   `0x05` prop/scale, `0x0D` vector length/normalize, `0x10`, `0x13`, `0x15`, `0x1F`,
//!   `0x22`, `0x25`, `0x2D`, `0x40`, `0x54`, `0x5C`, `0x89`)
//! - Clean-room HG51B169 16-bit RISC instruction runner for custom ROM programs

use crate::math::{atan2_u16, clamp_i16, cos_q30, isqrt_u64, sin_q30};
use crate::serde_arrays;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

/// Cx4 internal Data RAM size (3 KiB, mapped at `$6000..=$6BFF`).
pub const CX4_RAM_SIZE: usize = 3072;
/// Number of 16-bit instructions per HG51B169 cache page (256 × 16-bit = 512 bytes).
pub const CX4_CACHE_WORDS: usize = 256;

/// Clean-room Hitachi HG51B169 Cx4 coprocessor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cx4 {
    /// 3 KiB internal Data RAM (`$6000..=$6BFF`).
    #[serde(with = "serde_arrays")]
    ram: [u8; CX4_RAM_SIZE],
    /// 16 × 24-bit General Purpose Registers `R0..R15` (`$7F80..=$7FAF`).
    regs: [u32; 16],
    /// 32-byte vector/working register block (`$7F60..=$7F7F`).
    vectors: [u8; 32],

    // DMA registers (`$7F40..=$7F47`)
    dma_src: u32,
    dma_len: u16,
    dma_dst: u16,

    // Program cache & control registers (`$7F48..=$7F5F`)
    cache_page_select: u8,
    p_base: u32,
    cache_lock: u8,
    p_page: u16,
    pc: u8,
    timing: u8,
    irq_mask: u8,
    rom_config: u8,
    suspend: u8,
    status: u8,
    cache_page_tags: [u16; 2],
    cache_page_loaded: [bool; 2],

    /// 2 × 256 × 16-bit instruction cache pages for HG51B169 custom program execution.
    #[serde(with = "serde_arrays")]
    prog_cache_0: [u16; CX4_CACHE_WORDS],
    #[serde(with = "serde_arrays")]
    prog_cache_1: [u16; CX4_CACHE_WORDS],

    // HG51B169 instruction runner internal state
    acc: u32,
    mar: u32,
    mbr: u8,
    dpr: u16,
    mdr: u32,
    mul_res: u64,
    flag_z: bool,
    flag_c: bool,
    flag_n: bool,
    flag_v: bool,
    call_stack: [u16; 8],
    sp: u8,
    /// When `true`, `$7F4F` writes run the HG51B169 instruction runner instead of HLE dispatch.
    lle_runner_mode: bool,
    /// Last HLE command executed (for debug inspection).
    last_command: u8,
    /// Remaining simulated busy cycles (clears status bit 6 on `step`).
    busy_cycles: u32,
}

impl Default for Cx4 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cx4 {
    /// Creates a new Cx4 coprocessor in clean-room HLE mode (with HG51B169 runner available).
    pub fn new() -> Self {
        let mut chip = Self {
            ram: [0; CX4_RAM_SIZE],
            regs: [0; 16],
            vectors: [0; 32],
            dma_src: 0,
            dma_len: 0,
            dma_dst: 0,
            cache_page_select: 0,
            p_base: 0,
            cache_lock: 0,
            p_page: 0,
            pc: 0,
            timing: 0x33,
            irq_mask: 0,
            rom_config: 0,
            suspend: 0,
            status: 0,
            cache_page_tags: [0xFFFF; 2],
            cache_page_loaded: [false; 2],
            prog_cache_0: [0; CX4_CACHE_WORDS],
            prog_cache_1: [0; CX4_CACHE_WORDS],
            acc: 0,
            mar: 0,
            mbr: 0,
            dpr: 0,
            mdr: 0,
            mul_res: 0,
            flag_z: false,
            flag_c: false,
            flag_n: false,
            flag_v: false,
            call_stack: [0; 8],
            sp: 0,
            lle_runner_mode: false,
            last_command: 0,
            busy_cycles: 0,
        };
        chip.reset();
        chip
    }

    /// Resets Cx4 registers, RAM, and cache state.
    pub fn reset(&mut self) {
        self.ram.fill(0);
        self.regs = [0; 16];
        self.vectors = [0; 32];
        self.dma_src = 0;
        self.dma_len = 0;
        self.dma_dst = 0;
        self.cache_page_select = 0;
        self.p_base = 0;
        self.cache_lock = 0;
        self.p_page = 0;
        self.pc = 0;
        self.timing = 0x33;
        self.irq_mask = 0;
        self.rom_config = 0;
        self.suspend = 0;
        self.status = 0;
        self.cache_page_tags = [0xFFFF; 2];
        self.cache_page_loaded = [false; 2];
        self.prog_cache_0.fill(0);
        self.prog_cache_1.fill(0);
        self.acc = 0;
        self.mar = 0;
        self.mbr = 0;
        self.dpr = 0;
        self.mdr = 0;
        self.mul_res = 0;
        self.flag_z = false;
        self.flag_c = false;
        self.flag_n = false;
        self.flag_v = false;
        self.call_stack = [0; 8];
        self.sp = 0;
        self.last_command = 0;
        self.busy_cycles = 0;
    }

    /// Enables or disables forcing the HG51B169 instruction runner on `$7F4F` writes.
    #[inline]
    pub fn set_lle_runner_mode(&mut self, enabled: bool) {
        self.lle_runner_mode = enabled;
    }

    /// Returns a read-only view of the 3 KiB internal Data RAM (`$6000..=$6BFF`).
    #[inline]
    pub const fn ram(&self) -> &[u8; CX4_RAM_SIZE] {
        &self.ram
    }

    /// Returns a mutable view of the 3 KiB internal Data RAM.
    #[inline]
    pub fn ram_mut(&mut self) -> &mut [u8; CX4_RAM_SIZE] {
        &mut self.ram
    }

    /// Returns 24-bit general purpose register `R[n]`.
    #[inline]
    pub const fn reg(&self, n: usize) -> u32 {
        self.regs[n & 15] & 0x00FF_FFFF
    }

    /// Sets 24-bit general purpose register `R[n]`.
    #[inline]
    pub fn set_reg(&mut self, n: usize, val: u32) {
        self.regs[n & 15] = val & 0x00FF_FFFF;
    }

    /// Returns 24-bit HG51B169 accumulator `A`.
    #[inline]
    pub const fn acc(&self) -> u32 {
        self.acc & 0x00FF_FFFF
    }

    /// Advances busy-cycle timer.
    #[inline]
    pub fn step(&mut self, cycles: u32) {
        if self.busy_cycles > 0 {
            self.busy_cycles = self.busy_cycles.saturating_sub(cycles);
            if self.busy_cycles == 0 {
                self.status &= !0x40;
            }
        }
    }

    /// Reads a byte from Cx4 address space (`$6000..=$6BFF` RAM or `$7F40..=$7FFF` registers).
    pub fn read(&self, addr: u16) -> u8 {
        match addr {
            0x6000..=0x6BFF => self.ram[(addr - 0x6000) as usize],
            0x7F40 => (self.dma_src & 0xFF) as u8,
            0x7F41 => ((self.dma_src >> 8) & 0xFF) as u8,
            0x7F42 => ((self.dma_src >> 16) & 0xFF) as u8,
            0x7F43 => (self.dma_len & 0xFF) as u8,
            0x7F44 => (self.dma_len >> 8) as u8,
            0x7F45 => (self.dma_dst & 0xFF) as u8,
            0x7F46 => (self.dma_dst >> 8) as u8,
            0x7F48 => self.cache_page_select,
            0x7F49 => (self.p_base & 0xFF) as u8,
            0x7F4A => ((self.p_base >> 8) & 0xFF) as u8,
            0x7F4B => ((self.p_base >> 16) & 0xFF) as u8,
            0x7F4C => self.cache_lock,
            0x7F4D => (self.p_page & 0xFF) as u8,
            0x7F4E => (self.p_page >> 8) as u8,
            0x7F4F => self.pc,
            0x7F50 => self.timing,
            0x7F51 => self.irq_mask,
            0x7F52 => self.rom_config,
            0x7F53..=0x7F5D => self.suspend,
            0x7F5E => self.status,
            0x7F5F => self.cache_lock,
            0x7F60..=0x7F7F => self.vectors[(addr - 0x7F60) as usize],
            0x7F80..=0x7FAF => {
                let off = (addr - 0x7F80) as usize;
                let reg_idx = off / 3;
                let byte_idx = off % 3;
                ((self.regs[reg_idx] >> (byte_idx * 8)) & 0xFF) as u8
            }
            _ => 0x00,
        }
    }

    /// Writes a byte to Cx4 address space (`$6000..=$6BFF` RAM or `$7F40..=$7FFF` registers).
    pub fn write(&mut self, addr: u16, value: u8, rom: &[u8]) {
        match addr {
            0x6000..=0x6BFF => self.ram[(addr - 0x6000) as usize] = value,
            0x7F40 => self.dma_src = (self.dma_src & 0xFFFF00) | (value as u32),
            0x7F41 => self.dma_src = (self.dma_src & 0xFF00FF) | ((value as u32) << 8),
            0x7F42 => self.dma_src = (self.dma_src & 0x00FFFF) | ((value as u32) << 16),
            0x7F43 => self.dma_len = (self.dma_len & 0xFF00) | (value as u16),
            0x7F44 => self.dma_len = (self.dma_len & 0x00FF) | ((value as u16) << 8),
            0x7F45 => self.dma_dst = (self.dma_dst & 0xFF00) | (value as u16),
            0x7F46 => self.dma_dst = (self.dma_dst & 0x00FF) | ((value as u16) << 8),
            0x7F47 => self.perform_dma(rom),
            0x7F48 => {
                self.cache_page_select = value & 0x01;
                self.load_cache_page(self.cache_page_select as usize, rom);
            }
            0x7F49 => self.p_base = (self.p_base & 0xFFFF00) | (value as u32),
            0x7F4A => self.p_base = (self.p_base & 0xFF00FF) | ((value as u32) << 8),
            0x7F4B => self.p_base = (self.p_base & 0x00FFFF) | ((value as u32) << 16),
            0x7F4C => self.cache_lock = value,
            0x7F4D => self.p_page = (self.p_page & 0xFF00) | (value as u16),
            0x7F4E => self.p_page = (self.p_page & 0x00FF) | ((value as u16) << 8),
            0x7F4F => {
                self.pc = value;
                let run_lle = self.lle_runner_mode
                    || (!self.dispatch_hle_command(value, rom)
                        && self.cache_page_loaded[(self.cache_page_select & 1) as usize]);
                if run_lle {
                    let _ = self.execute_program(rom, 4096);
                }
            }
            0x7F50 => self.timing = value,
            0x7F51 => self.irq_mask = value & 0x01,
            0x7F52 => self.rom_config = value & 0x01,
            0x7F53 => {
                self.suspend = value;
                self.status &= !0x40;
            }
            0x7F55..=0x7F5D => {
                self.suspend = value;
            }
            0x7F5E => {
                // Writing $7F5E clears IRQ flag (bit 1).
                self.status &= !0x02;
            }
            0x7F5F => self.cache_lock = value,
            0x7F60..=0x7F7F => self.vectors[(addr - 0x7F60) as usize] = value,
            0x7F80..=0x7FAF => {
                let off = (addr - 0x7F80) as usize;
                let reg_idx = off / 3;
                let byte_idx = off % 3;
                let shift = byte_idx * 8;
                let mask = !(0xFFu32 << shift);
                self.regs[reg_idx] = (self.regs[reg_idx] & mask) | ((value as u32) << shift);
            }
            _ => {}
        }
    }

    // -------------------------------------------------------------------------
    // ROM Mapping, DMA, and Instruction Cache Paging
    // -------------------------------------------------------------------------

    /// Maps a 24-bit SNES LoROM address used by Cx4 DMA/ROM reads into flat ROM offset.
    #[inline]
    fn read_rom_byte(snes_addr: u32, rom: &[u8]) -> u8 {
        if rom.is_empty() {
            return 0x00;
        }
        let bank = ((snes_addr >> 16) & 0x7F) as usize;
        let offset = (snes_addr & 0x7FFF) as usize;
        let flat = (bank << 15) | offset;
        rom[flat % rom.len()]
    }

    fn perform_dma(&mut self, rom: &[u8]) {
        let len = self.dma_len as usize;
        let mut src = self.dma_src;
        let mut dst = self.dma_dst.wrapping_sub(0x6000) as usize;
        for _ in 0..len {
            let byte = Self::read_rom_byte(src, rom);
            if dst < CX4_RAM_SIZE {
                self.ram[dst] = byte;
            }
            src = src.wrapping_add(1) & 0x00FF_FFFF;
            dst = dst.wrapping_add(1);
        }
        self.dma_src = src;
        self.dma_dst = self.dma_dst.wrapping_add(self.dma_len);
        self.dma_len = 0;
    }

    /// Loads 256 × 16-bit instructions from `p_base + (p_page << 9)` into cache page `0` or `1`.
    pub fn load_cache_page(&mut self, page_slot: usize, rom: &[u8]) {
        let slot = page_slot & 1;
        let base_addr = self.p_base.wrapping_add((self.p_page as u32) << 9);
        let target = if slot == 0 {
            &mut self.prog_cache_0
        } else {
            &mut self.prog_cache_1
        };
        for (i, word) in target.iter_mut().enumerate() {
            let lo = Self::read_rom_byte(base_addr.wrapping_add((i * 2) as u32), rom);
            let hi = Self::read_rom_byte(base_addr.wrapping_add((i * 2 + 1) as u32), rom);
            *word = u16::from_le_bytes([lo, hi]);
        }
        self.cache_page_tags[slot] = self.p_page;
        self.cache_page_loaded[slot] = true;
    }

    // -------------------------------------------------------------------------
    // Clean-Room HLE Command Dispatch
    // -------------------------------------------------------------------------

    #[inline]
    fn read_ram_u16(&self, off: usize) -> u16 {
        if off + 1 >= CX4_RAM_SIZE {
            return 0;
        }
        u16::from_le_bytes([self.ram[off], self.ram[off + 1]])
    }

    #[inline]
    fn read_ram_i16(&self, off: usize) -> i16 {
        self.read_ram_u16(off) as i16
    }

    #[inline]
    fn write_ram_u16(&mut self, off: usize, val: u16) {
        if off + 1 >= CX4_RAM_SIZE {
            return;
        }
        let [lo, hi] = val.to_le_bytes();
        self.ram[off] = lo;
        self.ram[off + 1] = hi;
    }

    #[inline]
    const fn sign_extend_24(val: u32) -> i32 {
        let v = val & 0x00FF_FFFF;
        if (v & 0x0080_0000) != 0 {
            (v | 0xFF00_0000) as i32
        } else {
            v as i32
        }
    }

    fn dispatch_hle_command(&mut self, cmd: u8, _rom: &[u8]) -> bool {
        let effective_cmd = if cmd == 0x00 { self.ram[0x01F] } else { cmd };
        self.last_command = effective_cmd;

        match effective_cmd {
            // 0x00: Sprite / OAM table builder
            0x00 => self.op_build_oam(),
            // 0x01: 3D Wireframe projection + Bresenham tile rasterizer
            0x01 => self.op_wireframe(),
            // 0x05: Prop / Scale / Rotate sprite coordinates
            0x05 => self.op_prop_scale(),
            // 0x0D: Set Vector Length / Normalize
            0x0D => self.op_vector_length(),
            // 0x10: Vector scale / velocity multiply
            0x10 => {
                let vx = Self::sign_extend_24(self.regs[0]) as i64;
                let scale = Self::sign_extend_24(self.regs[1]) as i64;
                let vy = Self::sign_extend_24(self.regs[2]) as i64;
                self.regs[0] = (((vx * scale) >> 8) as u32) & 0x00FF_FFFF;
                self.regs[2] = (((vy * scale) >> 8) as u32) & 0x00FF_FFFF;
            }
            // 0x13: Trapezoid / Polygon horizontal scanline fill into RAM canvas ($6300..)
            0x13 => self.op_trapezoid_fill(),
            // 0x15: Pythagorean distance R0 = sqrt(R0^2 + R1^2)
            0x15 => {
                let x = Self::sign_extend_24(self.regs[0]) as i64;
                let y = Self::sign_extend_24(self.regs[1]) as i64;
                let sq = (x * x + y * y) as u64;
                self.regs[0] = isqrt_u64(sq) & 0x00FF_FFFF;
            }
            // 0x1F: Atan2 angle from (dx=R0, dy=R1) -> 9-bit angle (0..511) in R0, 16-bit in R1
            0x1F => {
                let x = Self::sign_extend_24(self.regs[0]);
                let y = Self::sign_extend_24(self.regs[1]);
                let a16 = atan2_u16(y, x);
                self.regs[0] = ((a16 >> 7) as u32) & 0x01FF;
                self.regs[1] = a16 as u32;
            }
            // 0x22: Line / Trapezoid slope setup: R0 = ((x1 - x0) << 8) / dy
            0x22 => {
                let x0 = Self::sign_extend_24(self.regs[0]) as i64;
                let x1 = Self::sign_extend_24(self.regs[1]) as i64;
                let dy = Self::sign_extend_24(self.regs[2]) as i64;
                let slope = if dy != 0 { ((x1 - x0) << 8) / dy } else { 0 };
                self.regs[0] = (slope as u32) & 0x00FF_FFFF;
            }
            // 0x25: Signed 24x24 multiply -> R0 = (prod >> 8), R1 = (prod & 0xFFFFFF)
            0x25 => {
                let a = Self::sign_extend_24(self.regs[0]) as i64;
                let b = Self::sign_extend_24(self.regs[1]) as i64;
                let prod = a * b;
                self.regs[0] = ((prod >> 8) as u32) & 0x00FF_FFFF;
                self.regs[1] = (prod as u32) & 0x00FF_FFFF;
            }
            // 0x2D: 2D Transform / Rotate (x=R0, y=R1, 9-bit angle=R2)
            0x2D => {
                let x = Self::sign_extend_24(self.regs[0]) as i64;
                let y = Self::sign_extend_24(self.regs[1]) as i64;
                let angle16 = ((self.regs[2] & 0x01FF) as u16) << 7;
                let s = sin_q30(angle16) as i64;
                let c = cos_q30(angle16) as i64;
                let rx = (x * c - y * s + (1 << 29)) >> 30;
                let ry = (x * s + y * c + (1 << 29)) >> 30;
                self.regs[0] = (rx as u32) & 0x00FF_FFFF;
                self.regs[1] = (ry as u32) & 0x00FF_FFFF;
            }
            // 0x40: Sum of squares R0 = R0^2 + R1^2 + R2^2
            0x40 => {
                let x = Self::sign_extend_24(self.regs[0]) as i64;
                let y = Self::sign_extend_24(self.regs[1]) as i64;
                let z = Self::sign_extend_24(self.regs[2]) as i64;
                let sum = (x * x + y * y + z * z) as u64;
                self.regs[0] = (sum as u32) & 0x00FF_FFFF;
            }
            // 0x54: Clear OAM & wireframe working area (`$6200..$6600`)
            0x54 => {
                self.ram[0x200..0x600].fill(0);
            }
            // 0x5C: Immediate diagnostic / presence test
            0x5C => {
                for i in 0..16usize {
                    self.ram[i] = i as u8;
                }
                self.regs[0] = 0;
            }
            // 0x89: Immediate Sin/Cos lookup (9-bit angle in R0 -> Q16 sin in R0, Q16 cos in R1)
            0x89 => {
                let angle16 = ((self.regs[0] & 0x01FF) as u16) << 7;
                let s = (sin_q30(angle16) as i64) >> 14;
                let c = (cos_q30(angle16) as i64) >> 14;
                self.regs[0] = (s as u32) & 0x00FF_FFFF;
                self.regs[1] = (c as u32) & 0x00FF_FFFF;
            }
            _ => return false,
        }

        self.status &= !0x40;
        true
    }

    /// `0x00` — Build SNES OAM low (`ram[0x200..0x400]`) and high (`ram[0x400..0x420]`) tables.
    ///
    /// Reads sprite count from `ram[0x620]`, camera `(cam_x, cam_y)` from `ram[0x621..0x625]`,
    /// and 8-byte sprite descriptors starting at `ram[0x626]`:
    /// `[world_x: i16, world_y: i16, tile: u8, attr: u8, flags: u8 (bit 0 = large size), _pad: u8]`.
    fn op_build_oam(&mut self) {
        let count = (self.ram[0x620] as usize).min(128);
        let cam_x = self.read_ram_i16(0x621) as i32;
        let cam_y = self.read_ram_i16(0x623) as i32;

        // Clear high OAM table.
        self.ram[0x400..0x420].fill(0);

        let mut oam_idx = 0usize;
        for i in 0..count {
            let desc = 0x626 + i * 8;
            if desc + 7 >= CX4_RAM_SIZE {
                break;
            }
            let wx = self.read_ram_i16(desc) as i32;
            let wy = self.read_ram_i16(desc + 2) as i32;
            let tile = self.ram[desc + 4];
            let attr = self.ram[desc + 5];
            let size_bit = self.ram[desc + 6] & 0x01;

            let sx = wx - cam_x;
            let sy = wy - cam_y;

            // Clip sprites completely off-screen horizontally/vertically.
            if !(-64..=255).contains(&sx) || !(-64..=239).contains(&sy) {
                continue;
            }

            let base = 0x200 + oam_idx * 4;
            self.ram[base] = (sx & 0xFF) as u8;
            self.ram[base + 1] = (sy & 0xFF) as u8;
            self.ram[base + 2] = tile;
            self.ram[base + 3] = attr;

            let hi_byte = 0x400 + (oam_idx >> 2);
            let shift = (oam_idx & 3) * 2;
            let x_msb = u8::from(!(0..256).contains(&sx));
            let two_bits = x_msb | (size_bit << 1);
            self.ram[hi_byte] |= two_bits << shift;

            oam_idx += 1;
            if oam_idx >= 128 {
                break;
            }
        }
        // Hide remaining OAM slots off-screen at Y = 0xE0.
        for slot in oam_idx..128 {
            self.ram[0x200 + slot * 4 + 1] = 0xE0;
        }
        self.ram[0x625] = oam_idx as u8;
    }

    /// `0x01` — 3D Wireframe vertex transform, perspective projection & Bresenham line rasterizer.
    ///
    /// Parameters in Cx4 RAM:
    /// - `ram[0x680..0x686]`: Euler angles `(rx, ry, rz)` (16-bit full circle)
    /// - `ram[0x686..0x688]`: Distance / focal Z (`dist`, default 256)
    /// - `ram[0x688..0x68A]`: Center `(cx, cy)` (default `(32, 32)` on 64×64 2bpp tile canvas)
    /// - `ram[0x68A]`: vertex count `V` (max 32), `ram[0x68B]`: edge count `E` (max 48)
    /// - `ram[0x700..]`: `V` vertices of `[x: i16, y: i16, z: i16]` (6 bytes each)
    /// - `ram[0x800..]`: `E` edges of `[v0: u8, v1: u8]` (2 bytes each)
    ///
    /// Renders into a 64×32 pixel (8×4 tiles, 2bpp = 512 bytes) SNES tile canvas at
    /// `ram[0x300..0x500]` and writes projected 2D `(x, y)` pairs into `ram[0x500..]`.
    fn op_wireframe(&mut self) {
        let rx = self.read_ram_u16(0x680);
        let ry = self.read_ram_u16(0x682);
        let rz = self.read_ram_u16(0x684);
        let dist = (self.read_ram_i16(0x686) as i64).max(32);
        let cx = if self.ram[0x688] == 0 {
            16
        } else {
            self.ram[0x688] as i32
        };
        let cy = if self.ram[0x689] == 0 {
            16
        } else {
            self.ram[0x689] as i32
        };
        let v_count = (self.ram[0x68A] as usize).min(32);
        let e_count = (self.ram[0x68B] as usize).min(48);

        // Clear 64x32 (8x4 tiles, 2bpp = 512 bytes) tile buffer at ram[0x300..0x500].
        self.ram[0x300..0x500].fill(0);

        let (sx, cx_a) = (sin_q30(rx) as i64, cos_q30(rx) as i64);
        let (sy, cy_a) = (sin_q30(ry) as i64, cos_q30(ry) as i64);
        let (sz, cz_a) = (sin_q30(rz) as i64, cos_q30(rz) as i64);

        let mut projected = [(0i32, 0i32); 32];
        for (i, slot) in projected.iter_mut().enumerate().take(v_count) {
            let base = 0x700 + i * 6;
            let mut x = self.read_ram_i16(base) as i64;
            let mut y = self.read_ram_i16(base + 2) as i64;
            let mut z = self.read_ram_i16(base + 4) as i64;

            // Rotate X
            let y1 = (y * cx_a - z * sx) >> 30;
            let z1 = (y * sx + z * cx_a) >> 30;
            y = y1;
            z = z1;
            // Rotate Y
            let x2 = (x * cy_a + z * sy) >> 30;
            let z2 = (z * cy_a - x * sy) >> 30;
            x = x2;
            z = z2;
            // Rotate Z
            let x3 = (x * cz_a - y * sz) >> 30;
            let y3 = (x * sz + y * cz_a) >> 30;
            x = x3;
            y = y3;

            let denom = (dist + z).max(16);
            let px = cx + ((x * dist) / denom) as i32;
            let py = cy + ((y * dist) / denom) as i32;
            *slot = (px, py);

            // Store projected 2D coordinates into ram[0x500 + i*4] for inspection/OAM use.
            self.write_ram_u16(0x500 + i * 4, clamp_i16(px as i64) as u16);
            self.write_ram_u16(0x500 + i * 4 + 2, clamp_i16(py as i64) as u16);
        }

        for e in 0..e_count {
            let v0 = self.ram[0x800 + e * 2] as usize;
            let v1 = self.ram[0x800 + e * 2 + 1] as usize;
            if v0 < v_count && v1 < v_count {
                let (x0, y0) = projected[v0];
                let (x1, y1) = projected[v1];
                self.draw_line_2bpp(x0, y0, x1, y1, 1);
            }
        }
    }

    fn draw_line_2bpp(&mut self, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: u8) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;

        for _ in 0..128 {
            self.plot_canvas_pixel_2bpp(x0, y0, color);
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = err * 2;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }

    fn plot_canvas_pixel_2bpp(&mut self, x: i32, y: i32, color: u8) {
        if !(0..64).contains(&x) || !(0..32).contains(&y) {
            return;
        }
        let tile_x = (x as usize) >> 3;
        let tile_y = (y as usize) >> 3;
        let tile_idx = tile_y * 8 + tile_x; // 8 tiles wide × 4 tiles tall
        let row = (y as usize) & 7;
        let bit = 1u8 << (7 - ((x as usize) & 7));
        let addr = 0x300 + tile_idx * 16 + row * 2;
        if (color & 1) != 0 {
            self.ram[addr] |= bit;
        }
        if (color & 2) != 0 {
            self.ram[addr + 1] |= bit;
        }
    }

    /// `0x05` — Prop / Scale / Rotate sprite transform.
    fn op_prop_scale(&mut self) {
        let x = Self::sign_extend_24(self.regs[0]) as i64;
        let y = Self::sign_extend_24(self.regs[1]) as i64;
        let scale_x = Self::sign_extend_24(self.regs[2]) as i64;
        let scale_y = Self::sign_extend_24(self.regs[3]) as i64;
        let angle16 = ((self.regs[4] & 0x01FF) as u16) << 7;

        let sx = (x * scale_x) >> 8;
        let sy = (y * scale_y) >> 8;
        let s = sin_q30(angle16) as i64;
        let c = cos_q30(angle16) as i64;
        let rx = (sx * c - sy * s + (1 << 29)) >> 30;
        let ry = (sx * s + sy * c + (1 << 29)) >> 30;
        self.regs[0] = (rx as u32) & 0x00FF_FFFF;
        self.regs[1] = (ry as u32) & 0x00FF_FFFF;
    }

    /// `0x0D` — Set Vector Length / Normalize `(R0, R1)` to length `R2`.
    fn op_vector_length(&mut self) {
        let dx = Self::sign_extend_24(self.regs[0]) as i64;
        let dy = Self::sign_extend_24(self.regs[1]) as i64;
        let target_len = Self::sign_extend_24(self.regs[2]) as i64;
        let len = isqrt_u64((dx * dx + dy * dy) as u64) as i64;
        if len == 0 {
            self.regs[0] = 0;
            self.regs[1] = 0;
        } else {
            let nx = (dx * target_len) / len;
            let ny = (dy * target_len) / len;
            self.regs[0] = (nx as u32) & 0x00FF_FFFF;
            self.regs[1] = (ny as u32) & 0x00FF_FFFF;
        }
    }

    /// `0x13` — Trapezoid horizontal scanline fill into 64×32 2bpp canvas (`ram[0x300..0x500]`).
    fn op_trapezoid_fill(&mut self) {
        let y_start = (self.regs[0] & 0x1F) as i32;
        let y_end = (self.regs[1] & 0x1F) as i32;
        let mut x_left = Self::sign_extend_24(self.regs[2]) as i64; // 16.8 fixed point
        let mut x_right = Self::sign_extend_24(self.regs[3]) as i64;
        let dx_left = Self::sign_extend_24(self.regs[4]) as i64;
        let dx_right = Self::sign_extend_24(self.regs[5]) as i64;

        for y in y_start..=y_end {
            let xl = (x_left >> 8).clamp(0, 63) as i32;
            let xr = (x_right >> 8).clamp(0, 63) as i32;
            let (lo, hi) = if xl <= xr { (xl, xr) } else { (xr, xl) };
            for x in lo..=hi {
                self.plot_canvas_pixel_2bpp(x, y, 3);
            }
            x_left += dx_left;
            x_right += dx_right;
        }
    }

    // -------------------------------------------------------------------------
    // Clean-Room HG51B169 16-bit RISC Custom Program Runner
    // -------------------------------------------------------------------------

    /// Executes HG51B169 instructions from the active program cache page until `STOP` (`0xFC00`)
    /// or `max_steps` instructions have executed. Returns the number of instructions executed.
    ///
    /// Clean-room HG51B169 opcode layout (16-bit instruction word):
    /// - `0x0000`: `NOP`
    /// - `0x0800 | addr8`: `JMP addr8`
    /// - `0x0C00 | addr8`: `BEQ addr8` (jump if `Z`)
    /// - `0x0E00 | addr8`: `BNE addr8` (jump if `!Z`)
    /// - `0x2800 | addr8`: `JSR addr8`
    /// - `0x3C00`: `RTS`
    /// - `0x6000 | (r << 8) | imm8`: `LD A, imm8` (`r==0`) or `LD R[r], imm8`
    /// - `0x6400 | r`: `LD A, R[r]`
    /// - `0x6800 | r`: `ST R[r], A`
    /// - `0x7000 | r`: `RDRAM A, (R[r])` (reads byte from Cx4 RAM at `R[r]` into `A`)
    /// - `0x7400 | r`: `WRRAM (R[r]), A` (writes low byte of `A` to Cx4 RAM at `R[r]`)
    /// - `0x7800 | r`: `RDROM A, (R[r])` (reads byte from ROM at `R[r]` into `A`)
    /// - `0x8000 | r`: `ADD A, R[r]`
    /// - `0x8400 | imm8`: `ADD A, #imm8`
    /// - `0x8800 | r`: `SUB A, R[r]`
    /// - `0x8C00 | r`: `CMP A, R[r]`
    /// - `0x9000 | r`: `AND A, R[r]`
    /// - `0x9400 | r`: `OR A, R[r]`
    /// - `0x9800 | r`: `XOR A, R[r]`
    /// - `0xA000 | amt4`: `SHL A, amt`
    /// - `0xA400 | amt4`: `SHR A, amt`
    /// - `0xA800 | amt4`: `ASR A, amt`
    /// - `0xB000 | r`: `MUL A, R[r]` (signed 24×24 -> `mul_res`, `A = mul_res & 0xFFFFFF`)
    /// - `0xFC00`: `STOP`
    pub fn execute_program(&mut self, rom: &[u8], max_steps: u32) -> u32 {
        let mut steps = 0u32;
        self.status |= 0x40;

        while steps < max_steps {
            let slot = (self.cache_page_select & 1) as usize;
            let insn = if slot == 0 {
                self.prog_cache_0[self.pc as usize]
            } else {
                self.prog_cache_1[self.pc as usize]
            };
            self.pc = self.pc.wrapping_add(1);
            steps += 1;

            let op_hi = insn & 0xFC00;
            let arg8 = (insn & 0x00FF) as u8;
            let reg = (insn & 0x000F) as usize;

            match op_hi {
                0x0000 => {} // NOP
                0x0800 => self.pc = arg8,
                0x0C00 => {
                    if self.flag_z {
                        self.pc = arg8;
                    }
                }
                0x1000 => {
                    if !self.flag_z {
                        self.pc = arg8;
                    }
                }
                0x2800 => {
                    self.call_stack[self.sp as usize] = self.pc as u16;
                    self.sp = (self.sp + 1) & 7;
                    self.pc = arg8;
                }
                0x3C00 => {
                    self.sp = self.sp.wrapping_sub(1) & 7;
                    self.pc = self.call_stack[self.sp as usize] as u8;
                }
                0x6000 => {
                    // LD A, #imm8 (when bits 9..8 == 0)
                    self.acc = arg8 as u32;
                    self.update_zn24(self.acc);
                }
                0x6400 => {
                    self.acc = self.regs[reg] & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0x6800 => {
                    self.regs[reg] = self.acc & 0x00FF_FFFF;
                }
                0x7000 => {
                    let addr = (self.regs[reg] as usize) % CX4_RAM_SIZE;
                    self.dpr = addr as u16;
                    self.acc = self.ram[addr] as u32;
                    self.update_zn24(self.acc);
                }
                0x7400 => {
                    let addr = (self.regs[reg] as usize) % CX4_RAM_SIZE;
                    self.dpr = addr as u16;
                    self.ram[addr] = (self.acc & 0xFF) as u8;
                }
                0x7800 => {
                    self.mar = self.regs[reg] & 0x00FF_FFFF;
                    self.mbr = Self::read_rom_byte(self.mar, rom);
                    self.acc = self.mbr as u32;
                    self.update_zn24(self.acc);
                }
                0x8000 => {
                    let sum = (self.acc & 0x00FF_FFFF) + (self.regs[reg] & 0x00FF_FFFF);
                    self.flag_c = sum > 0x00FF_FFFF;
                    self.acc = sum & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0x8400 => {
                    let sum = (self.acc & 0x00FF_FFFF) + (arg8 as u32);
                    self.flag_c = sum > 0x00FF_FFFF;
                    self.acc = sum & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0x8800 => {
                    let a = self.acc & 0x00FF_FFFF;
                    let b = self.regs[reg] & 0x00FF_FFFF;
                    self.flag_c = a >= b;
                    self.acc = a.wrapping_sub(b) & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0x8C00 => {
                    let a = self.acc & 0x00FF_FFFF;
                    let b = self.regs[reg] & 0x00FF_FFFF;
                    self.flag_c = a >= b;
                    let diff = a.wrapping_sub(b) & 0x00FF_FFFF;
                    self.update_zn24(diff);
                }
                0x9000 => {
                    self.acc = (self.acc & self.regs[reg]) & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0x9400 => {
                    self.acc = (self.acc | self.regs[reg]) & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0x9800 => {
                    self.acc = (self.acc ^ self.regs[reg]) & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0xA000 => {
                    let amt = (insn & 0x1F) as u32;
                    self.acc = (self.acc.wrapping_shl(amt)) & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0xA400 => {
                    let amt = (insn & 0x1F) as u32;
                    self.acc = (self.acc & 0x00FF_FFFF).wrapping_shr(amt);
                    self.update_zn24(self.acc);
                }
                0xA800 => {
                    let amt = (insn & 0x1F) as u32;
                    let s = Self::sign_extend_24(self.acc) >> amt;
                    self.acc = (s as u32) & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0xB000 => {
                    let a = Self::sign_extend_24(self.acc) as i64;
                    let b = Self::sign_extend_24(self.regs[reg]) as i64;
                    let prod = a.wrapping_mul(b);
                    self.mul_res = prod as u64;
                    self.acc = (prod as u32) & 0x00FF_FFFF;
                    self.update_zn24(self.acc);
                }
                0xFC00 => {
                    // STOP
                    break;
                }
                _ => {}
            }
        }

        self.status &= !0x40;
        steps
    }

    #[inline]
    fn update_zn24(&mut self, val: u32) {
        let v = val & 0x00FF_FFFF;
        self.flag_z = v == 0;
        self.flag_n = (v & 0x0080_0000) != 0;
    }

    /// Produces a structured register snapshot for debug inspection.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        let mut out = Vec::with_capacity(24);
        const RNAMES: [&str; 16] = [
            "R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13",
            "R14", "R15",
        ];
        for (i, &name) in RNAMES.iter().enumerate() {
            out.push(RegisterEntry::new(name, self.regs[i], 24));
        }
        out.push(RegisterEntry::new("A", self.acc, 24));
        out.push(RegisterEntry::new("PC", self.pc as u32, 8));
        out.push(RegisterEntry::new("PAGE", self.p_page as u32, 16));
        out.push(RegisterEntry::new("PBASE", self.p_base, 24));
        out.push(RegisterEntry::new("STAT", self.status as u32, 8));
        out.push(RegisterEntry::new("CMD", self.last_command as u32, 8));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn test_cx4_dma_and_math_commands() {
        let mut rom = vec![0u8; 65_536];
        rom[0x100..0x108].copy_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);

        let mut cx4 = Cx4::new();
        // DMA 8 bytes from $00:8100 (flat 0x100) into Cx4 RAM $6020.
        cx4.write(0x7F40, 0x00, &rom);
        cx4.write(0x7F41, 0x81, &rom);
        cx4.write(0x7F42, 0x00, &rom);
        cx4.write(0x7F43, 0x08, &rom);
        cx4.write(0x7F44, 0x00, &rom);
        cx4.write(0x7F45, 0x20, &rom);
        cx4.write(0x7F46, 0x60, &rom);
        cx4.write(0x7F47, 0x01, &rom);
        assert_eq!(
            &cx4.ram()[0x20..0x28],
            &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]
        );

        // 0x15 Pythagorean: sqrt(300^2 + 400^2) = 500
        cx4.set_reg(0, 300);
        cx4.set_reg(1, 400);
        cx4.write(0x7F4F, 0x15, &rom);
        assert_eq!(cx4.reg(0), 500);

        // 0x1F Atan2: (dx=100, dy=100) -> 45 deg = 64 in 9-bit angle (0..512)
        cx4.set_reg(0, 100);
        cx4.set_reg(1, 100);
        cx4.write(0x7F4F, 0x1F, &rom);
        assert_eq!(cx4.reg(0), 64);

        // 0x2D Rotate 2D: (100, 0) by 90 deg (9-bit angle = 128) -> (0, 100)
        cx4.set_reg(0, 100);
        cx4.set_reg(1, 0);
        cx4.set_reg(2, 128);
        cx4.write(0x7F4F, 0x2D, &rom);
        assert_eq!(cx4.reg(0), 0);
        assert_eq!(cx4.reg(1), 100);

        // 0x0D Vector length: normalize (30, 40) to length 100 -> (60, 80)
        cx4.set_reg(0, 30);
        cx4.set_reg(1, 40);
        cx4.set_reg(2, 100);
        cx4.write(0x7F4F, 0x0D, &rom);
        assert_eq!(cx4.reg(0), 60);
        assert_eq!(cx4.reg(1), 80);

        // 0x89 Sin/Cos of 90 deg (128): sin ~ 65536, cos ~ 0
        cx4.set_reg(0, 128);
        cx4.write(0x7F4F, 0x89, &rom);
        assert!((cx4.reg(0) as i32 - 65_536).abs() <= 2);
        assert_eq!(cx4.reg(1), 0);

        // 0x05 Prop/Scale: (10, 20) scaled by (2.0x = 512, 1.5x = 384), angle 0 -> (20, 30)
        cx4.set_reg(0, 10);
        cx4.set_reg(1, 20);
        cx4.set_reg(2, 512);
        cx4.set_reg(3, 384);
        cx4.set_reg(4, 0);
        cx4.write(0x7F4F, 0x05, &rom);
        assert_eq!((cx4.reg(0), cx4.reg(1)), (20, 30));

        // 0x10 Vector scale, 0x22 Slope, 0x25 Multiply, 0x40 Sum of squares
        cx4.set_reg(0, 100);
        cx4.set_reg(1, 512); // 2.0 in 8.8
        cx4.set_reg(2, 50);
        cx4.write(0x7F4F, 0x10, &rom);
        assert_eq!((cx4.reg(0), cx4.reg(2)), (200, 100));

        cx4.set_reg(0, 10);
        cx4.set_reg(1, 30);
        cx4.set_reg(2, 4);
        cx4.write(0x7F4F, 0x22, &rom);
        assert_eq!(cx4.reg(0), (20 << 8) / 4);

        cx4.set_reg(0, 16);
        cx4.set_reg(1, 32);
        cx4.write(0x7F4F, 0x25, &rom);
        assert_eq!(cx4.reg(0), 2);
        assert_eq!(cx4.reg(1), 512);

        cx4.set_reg(0, 3);
        cx4.set_reg(1, 4);
        cx4.set_reg(2, 12);
        cx4.write(0x7F4F, 0x40, &rom);
        assert_eq!(cx4.reg(0), 169);

        // 0x13 Trapezoid fill -> non-zero canvas, then 0x54 Clear -> zero canvas, 0x5C Test
        cx4.set_reg(0, 0);
        cx4.set_reg(1, 3);
        cx4.set_reg(2, 4 << 8);
        cx4.set_reg(3, 12 << 8);
        cx4.set_reg(4, 0);
        cx4.set_reg(5, 0);
        cx4.write(0x7F4F, 0x13, &rom);
        assert!(cx4.ram()[0x300..0x500].iter().any(|&b| b != 0));
        cx4.write(0x7F4F, 0x54, &rom);
        assert!(cx4.ram()[0x300..0x500].iter().all(|&b| b == 0));
        cx4.write(0x7F4F, 0x5C, &rom);
        assert_eq!(cx4.ram()[5], 5);
    }

    #[test]
    fn test_cx4_oam_build_and_wireframe() {
        let rom = vec![0u8; 32_768];
        let mut cx4 = Cx4::new();

        // Build OAM (cmd 0x00 via ram[0x01F] = 0x00, write 0x00 to $7F4F)
        cx4.ram_mut()[0x01F] = 0x00;
        cx4.ram_mut()[0x620] = 2; // 2 sprites
        cx4.write_ram_u16(0x621, 10); // cam_x = 10
        cx4.write_ram_u16(0x623, 20); // cam_y = 20

        // Sprite 0: world (50, 60) -> screen (40, 40), tile 0x12, attr 0x34, large=1
        cx4.write_ram_u16(0x626, 50);
        cx4.write_ram_u16(0x628, 60);
        cx4.ram_mut()[0x62A] = 0x12;
        cx4.ram_mut()[0x62B] = 0x34;
        cx4.ram_mut()[0x62C] = 0x01;

        // Sprite 1: world (0, 30) -> screen (-10, 10) -> X MSB = 1, large = 0
        cx4.write_ram_u16(0x62E, 0);
        cx4.write_ram_u16(0x630, 30);
        cx4.ram_mut()[0x632] = 0x56;
        cx4.ram_mut()[0x633] = 0x78;
        cx4.ram_mut()[0x634] = 0x00;

        cx4.write(0x7F4F, 0x00, &rom);
        assert_eq!(cx4.ram()[0x625], 2);
        assert_eq!(&cx4.ram()[0x200..0x204], &[40, 40, 0x12, 0x34]);
        assert_eq!(&cx4.ram()[0x204..0x208], &[(-10i8) as u8, 10, 0x56, 0x78]);
        // High OAM byte 0: sprite 0 = 0b10 (size=1, xmsb=0), sprite 1 = 0b01 (size=0, xmsb=1) -> 0b00_00_01_10 = 0x06
        assert_eq!(cx4.ram()[0x400], 0x06);

        // Wireframe (0x01): simple square in XY plane at Z=0
        cx4.ram_mut()[0x01F] = 0x01;
        cx4.write_ram_u16(0x680, 0);
        cx4.write_ram_u16(0x682, 0);
        cx4.write_ram_u16(0x684, 0);
        cx4.write_ram_u16(0x686, 128);
        cx4.ram_mut()[0x688] = 32;
        cx4.ram_mut()[0x689] = 16;
        cx4.ram_mut()[0x68A] = 4; // 4 vertices
        cx4.ram_mut()[0x68B] = 4; // 4 edges
        let verts = [(-10i16, -8i16, 0i16), (10, -8, 0), (10, 8, 0), (-10, 8, 0)];
        for (i, (x, y, z)) in verts.iter().enumerate() {
            cx4.write_ram_u16(0x700 + i * 6, *x as u16);
            cx4.write_ram_u16(0x702 + i * 6, *y as u16);
            cx4.write_ram_u16(0x704 + i * 6, *z as u16);
        }
        let edges = [(0u8, 1u8), (1, 2), (2, 3), (3, 0)];
        for (i, (a, b)) in edges.iter().enumerate() {
            cx4.ram_mut()[0x800 + i * 2] = *a;
            cx4.ram_mut()[0x801 + i * 2] = *b;
        }
        cx4.write(0x7F4F, 0x00, &rom);
        // Canvas ram[0x300..0x500] must contain drawn wireframe bits.
        assert!(cx4.ram()[0x300..0x500].iter().any(|&b| b != 0));
    }

    #[test]
    fn test_cx4_custom_hg51b169_program_runner_and_serde() {
        // Place a small HG51B169 program in ROM at $00:8000 (flat 0x0000):
        //   0: LD A, #15         (0x600F)
        //   1: ST R1, A          (0x6801)
        //   2: LD A, #4          (0x6004)
        //   3: MUL A, R1         (0xB001) -> A = 60
        //   4: ADD A, #7         (0x8407) -> A = 67
        //   5: ST R0, A          (0x6800)
        //   6: WRRAM (R2), A     (0x7402) -> ram[R2] = 67
        //   7: STOP              (0xFC00)
        let program: [u16; 8] = [
            0x600F, 0x6801, 0x6004, 0xB001, 0x8407, 0x6800, 0x7402, 0xFC00,
        ];
        let mut rom = vec![0u8; 32_768];
        for (i, &w) in program.iter().enumerate() {
            let [lo, hi] = w.to_le_bytes();
            rom[i * 2] = lo;
            rom[i * 2 + 1] = hi;
        }

        let mut cx4 = Cx4::new();
        cx4.set_lle_runner_mode(true);
        cx4.set_reg(2, 0x0010); // RAM write destination
                                // p_base = $008000, p_page = 0, load page 0
        cx4.write(0x7F49, 0x00, &rom);
        cx4.write(0x7F4A, 0x80, &rom);
        cx4.write(0x7F4B, 0x00, &rom);
        cx4.write(0x7F4D, 0x00, &rom);
        cx4.write(0x7F4E, 0x00, &rom);
        cx4.write(0x7F48, 0x00, &rom); // load cache page 0
        cx4.write(0x7F4F, 0x00, &rom); // execute from PC = 0

        assert_eq!(cx4.acc(), 67);
        assert_eq!(cx4.reg(0), 67);
        assert_eq!(cx4.ram()[0x0010], 67);

        // Serde round-trip
        let bytes = postcard::to_allocvec(&cx4).unwrap();
        let restored: Cx4 = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(cx4, restored);
    }
}
