// SPDX-License-Identifier: MIT
//! Clean-room GBA HLE BIOS (`16 KiB` virtual vector image, protected read-latch behavior when
//! `PC >= 0x4000`, clean-room IRQ trampoline via `0x0300_7FFC`, and documented SWI dispatch).
//!
//! Strictly clean-room MIT from public mathematical and ABI specifications:
//! **zero proprietary BIOS bytes**. Seamlessly bypassed whenever an optional local BYO
//! `gba-bios` (`16 KiB`) image is mounted.

/// Exact size of the GBA BIOS region (`16 KiB`, `0x0000_0000..0x0000_3FFF`).
pub const GBA_BIOS_BYTES: usize = 16 * 1024;

/// Documented GBA BIOS read-latch value immediately after boot sequence (`PC >= 0x4000`).
pub const BIOS_LATCH_POST_BOOT: u32 = 0xE129_F000;
/// Documented GBA BIOS read-latch value immediately after returning from a `SWI`.
pub const BIOS_LATCH_POST_SWI: u32 = 0xE3A0_2004;
/// Documented GBA BIOS read-latch value immediately after returning from an `IRQ`.
pub const BIOS_LATCH_POST_IRQ: u32 = 0xE55E_C002;
/// Documented public return value of `SWI 0x0D GetBiosChecksum` on retail GBA hardware.
pub const GBA_BIOS_CHECKSUM: u32 = 0xBAAE_187F;

/// Static-dispatch guest memory interface used by clean-room GBA HLE SWIs.
pub trait GbaHleMemory {
    fn read_u8(&self, addr: u32) -> u8;
    fn read_u16(&self, addr: u32) -> u16;
    fn read_u32(&self, addr: u32) -> u32;
    fn write_u8(&mut self, addr: u32, val: u8);
    fn write_u16(&mut self, addr: u32, val: u16);
    fn write_u32(&mut self, addr: u32, val: u32);
    fn register_ram_reset(&mut self, flags: u8);
    fn set_sound_bias_level(&mut self, high: bool);
}

/// Side-effect outcome returned by [`execute_gba_hle_swi`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GbaSwiOutcome {
    /// SWI completed normally (`regs[0..4]` updated).
    Completed,
    /// `SWI 0x00 SoftReset` requested.
    SoftReset,
    /// `SWI 0x02 Halt` requested CPU halt until `(IE & IF) != 0`.
    Halt,
    /// `SWI 0x03 Stop` requested low-power stop.
    Stop,
    /// `SWI 0x04 IntrWait` / `SWI 0x05 VBlankIntrWait` waiting on `mask`.
    IntrWait { discard_old: bool, mask: u16 },
    /// Unrecognized SWI number (clean no-op fallback).
    Unhandled(u8),
}

/// Reads one 32-bit instruction word from the clean-room `16 KiB` virtual HLE BIOS image.
///
/// Layout (100% clean-room MIT ARMv4T machine code):
/// - `0x0000..0x001F`: Standard ARM exception vector table (`Reset`, `Undef`, `SWI -> 0x0060`,
///   `PAbt`, `DAbt`, `IRQ -> 0x0128`, `FIQ`).
/// - `0x0060..0x00D7`: Clean-room SVC-mode `IntrWait`/`VBlankIntrWait` loop (used when
///   `[0x0300_7FFC]` user IRQ handler is installed). Atomically checks `BIOS_INTR_CHECK`
///   (`0x03FF_FFF8`), writes `HALTCNT = 0` (`0x0400_0301`), unmasks `CPSR.I` so the real user
///   IRQ handler runs, clears matched bits, and returns via `MOVS PC, LR`.
/// - `0x0128..0x0147`: Clean-room IRQ trampoline saving `{R0-R3, R12, LR}`, passing
///   `R0 = 0x0400_0000` (I/O base expected by GBA IRQ handlers), loading user handler pointer
///   from `[0x03FF_FFFC]` (`0x0300_7FFC`), calling it with ARM/Thumb interworking (`BXNE`),
///   and returning via `SUBS PC, LR, #4`.
#[inline]
pub const fn hle_bios_word(addr: u32) -> u32 {
    match addr & 0x3FFC {
        // Exception Vector Table (`0x0000..0x001C`)
        0x0000 => 0xEAFF_FFFE, // Reset: B 0x0000
        0x0004 => 0xE25E_F000, // Undef: SUBS PC, LR, #0
        0x0008 => 0xEA00_0014, // SWI:   B 0x0060 (SVC IntrWait trampoline)
        0x000C => 0xE25E_F004, // PAbt:  SUBS PC, LR, #4
        0x0010 => 0xE25E_F008, // DAbt:  SUBS PC, LR, #8
        0x0014 => 0xE1A0_0000, // Reserved: NOP
        0x0018 => 0xEA00_0042, // IRQ:   B 0x0128 (IRQ user handler trampoline)
        0x001C => 0xE25E_F004, // FIQ:   SUBS PC, LR, #4

        // Clean-room SVC IntrWait (`0x0060..0x00D4`): R0 = discard_old, R1 = irq_mask
        0x0060 => 0xE3A0_3301, // MOV R3, #0x0400_0000
        0x0064 => 0xE243_2008, // SUB R2, R3, #8         (R2 = 0x03FF_FFF8 = BIOS_INTR_CHECK)
        0x0068 => 0xE350_0000, // CMP R0, #0
        0x006C => 0x0A00_0004, // BEQ 0x0084             (-> wait_loop)
        0x0070 => 0xE3A0_0000, // MOV R0, #0
        0x0074 => 0xE583_0208, // STR R0, [R3, #0x208]   (IME = 0)
        0x0078 => 0xE1D2_00B0, // LDRH R0, [R2]          (read BIOS_INTR_CHECK)
        0x007C => 0xE1C0_0001, // BIC R0, R0, R1         (discard old flags)
        0x0080 => 0xE1C2_00B0, // STRH R0, [R2]
        // wait_loop (`0x0084`):
        0x0084 => 0xE3A0_0000, // MOV R0, #0
        0x0088 => 0xE583_0208, // STR R0, [R3, #0x208]   (IME = 0)
        0x008C => 0xE1D2_00B0, // LDRH R0, [R2]          (read BIOS_INTR_CHECK)
        0x0090 => 0xE110_0001, // TST R0, R1
        0x0094 => 0x1A00_000A, // BNE 0x00C4             (-> done)
        0x0098 => 0xE3A0_0001, // MOV R0, #1
        0x009C => 0xE583_0208, // STR R0, [R3, #0x208]   (IME = 1)
        0x00A0 => 0xE3A0_0000, // MOV R0, #0
        0x00A4 => 0xE5C3_0301, // STRB R0, [R3, #0x301]  (HALTCNT = 0 -> Halt until IRQ)
        0x00A8 => 0xE10F_0000, // MRS R0, CPSR
        0x00AC => 0xE3C0_0080, // BIC R0, R0, #0x80      (unmask CPSR.I)
        0x00B0 => 0xE121_F000, // MSR CPSR_c, R0         (pending IRQ services immediately)
        0x00B4 => 0xE1A0_0000, // NOP
        0x00B8 => 0xE380_0080, // ORR R0, R0, #0x80      (re-mask CPSR.I)
        0x00BC => 0xE121_F000, // MSR CPSR_c, R0
        0x00C0 => 0xEAFF_FFEF, // B 0x0084               (-> wait_loop)
        // done (`0x00C4`):
        0x00C4 => 0xE1C0_0001, // BIC R0, R0, R1         (acknowledge matched flags)
        0x00C8 => 0xE1C2_00B0, // STRH R0, [R2]
        0x00CC => 0xE3A0_0001, // MOV R0, #1
        0x00D0 => 0xE583_0208, // STR R0, [R3, #0x208]   (IME = 1)
        0x00D4 => 0xE1B0_F00E, // MOVS PC, LR            (return to caller + restore CPSR)

        // Clean-room IRQ Trampoline (`0x0128..0x0144`)
        0x0128 => 0xE92D_500F, // STMFD SP!, {R0-R3, R12, LR}
        0x012C => 0xE3A0_0301, // MOV R0, #0x0400_0000   (GBA ABI: R0 = I/O base)
        0x0130 => 0xE510_1004, // LDR R1, [R0, #-4]      (user IRQ handler at 0x0300_7FFC)
        0x0134 => 0xE351_0000, // CMP R1, #0
        0x0138 => 0x11A0_E00F, // MOVNE LR, PC           (LR = 0x0140)
        0x013C => 0x112F_FF11, // BXNE R1                (ARM or Thumb user handler)
        0x0140 => 0xE8BD_500F, // LDMFD SP!, {R0-R3, R12, LR}
        0x0144 => 0xE25E_F004, // SUBS PC, LR, #4

        _ => 0xE1A0_0000, // NOP
    }
}

/// Clean-room GBA HLE BIOS SWI dispatcher implementing all documented public GBA BIOS SWIs.
pub fn execute_gba_hle_swi<M: GbaHleMemory>(
    swi_num: u8,
    regs: &mut [u32; 16],
    mem: &mut M,
) -> GbaSwiOutcome {
    match swi_num {
        // 0x00: SoftReset
        0x00 => GbaSwiOutcome::SoftReset,

        // 0x01: RegisterRamReset(r0 = flags)
        0x01 => {
            mem.register_ram_reset((regs[0] & 0xFF) as u8);
            GbaSwiOutcome::Completed
        }

        // 0x02: Halt
        0x02 => GbaSwiOutcome::Halt,

        // 0x03: Stop
        0x03 => GbaSwiOutcome::Stop,

        // 0x04: IntrWait(r0 = discard_old, r1 = irq_mask)
        0x04 => GbaSwiOutcome::IntrWait {
            discard_old: regs[0] != 0,
            mask: (regs[1] & 0xFFFF) as u16,
        },

        // 0x05: VBlankIntrWait() -> IntrWait(1, 1 << 0)
        0x05 => {
            regs[0] = 1;
            regs[1] = 1;
            GbaSwiOutcome::IntrWait {
                discard_old: true,
                mask: 1,
            }
        }

        // 0x06: Div(r0 = numerator, r1 = denominator) -> r0 = quot, r1 = rem, r3 = |quot|
        0x06 => {
            swi_div(regs[0] as i32, regs[1] as i32, regs);
            GbaSwiOutcome::Completed
        }

        // 0x07: DivArm(r0 = denominator, r1 = numerator) -> r0 = quot, r1 = rem, r3 = |quot|
        0x07 => {
            swi_div(regs[1] as i32, regs[0] as i32, regs);
            GbaSwiOutcome::Completed
        }

        // 0x08: Sqrt(r0 = val) -> r0 = floor(sqrt(val))
        0x08 => {
            regs[0] = isqrt_u32(regs[0]);
            GbaSwiOutcome::Completed
        }

        // 0x09: ArcTan(r0 = tan_s1_14) -> r0 = angle (-0x4000..=0x4000)
        0x09 => {
            let tan_fixed = (regs[0] as i16) as f64 / 16384.0;
            let angle = (tan_fixed.atan() * (32768.0 / core::f64::consts::PI)).round() as i32;
            regs[0] = (angle.clamp(-0x4000, 0x4000) as i16) as i32 as u32;
            GbaSwiOutcome::Completed
        }

        // 0x0A: ArcTan2(r0 = x, r1 = y) -> r0 = angle (0x0000..=0xFFFF)
        0x0A => {
            let x = (regs[0] as i16) as f64;
            let y = (regs[1] as i16) as f64;
            let out = if x == 0.0 && y == 0.0 {
                0u32
            } else {
                let mut rad = y.atan2(x);
                if rad < 0.0 {
                    rad += core::f64::consts::TAU;
                }
                let scaled = (rad * (65536.0 / core::f64::consts::TAU)).round() as i32;
                (scaled as u32) & 0xFFFF
            };
            regs[0] = out;
            GbaSwiOutcome::Completed
        }

        // 0x0B: CpuSet(r0 = src, r1 = dst, r2 = mode)
        0x0B => {
            swi_cpu_set(regs[0], regs[1], regs[2], mem);
            GbaSwiOutcome::Completed
        }

        // 0x0C: CpuFastSet(r0 = src, r1 = dst, r2 = mode)
        0x0C => {
            swi_cpu_fast_set(regs[0], regs[1], regs[2], mem);
            GbaSwiOutcome::Completed
        }

        // 0x0D: GetBiosChecksum -> 0xBAAE_187F
        0x0D => {
            regs[0] = GBA_BIOS_CHECKSUM;
            GbaSwiOutcome::Completed
        }

        // 0x0E: BgAffineSet(r0 = src, r1 = dst, r2 = count)
        0x0E => {
            swi_bg_affine_set(regs[0], regs[1], regs[2], mem);
            GbaSwiOutcome::Completed
        }

        // 0x0F: ObjAffineSet(r0 = src, r1 = dst, r2 = count, r3 = stride)
        0x0F => {
            swi_obj_affine_set(regs[0], regs[1], regs[2], regs[3], mem);
            GbaSwiOutcome::Completed
        }

        // 0x10: BitUnPack(r0 = src, r1 = dst, r2 = unpack_info)
        0x10 => {
            swi_bit_unpack(regs[0], regs[1], regs[2], mem);
            GbaSwiOutcome::Completed
        }

        // 0x11: LZ77UnCompWram (8-bit writes)
        0x11 => {
            swi_lz77_uncomp(regs[0], regs[1], false, mem);
            GbaSwiOutcome::Completed
        }

        // 0x12: LZ77UnCompVram (16-bit writes)
        0x12 => {
            swi_lz77_uncomp(regs[0], regs[1], true, mem);
            GbaSwiOutcome::Completed
        }

        // 0x13: HuffUnComp
        0x13 => {
            swi_huff_uncomp(regs[0], regs[1], mem);
            GbaSwiOutcome::Completed
        }

        // 0x14: RLUnCompWram (8-bit writes)
        0x14 => {
            swi_rl_uncomp(regs[0], regs[1], false, mem);
            GbaSwiOutcome::Completed
        }

        // 0x15: RLUnCompVram (16-bit writes)
        0x15 => {
            swi_rl_uncomp(regs[0], regs[1], true, mem);
            GbaSwiOutcome::Completed
        }

        // 0x16: Diff8bitUnFilterWram (8-bit writes)
        0x16 => {
            swi_diff_unfilter(regs[0], regs[1], false, false, mem);
            GbaSwiOutcome::Completed
        }

        // 0x17: Diff8bitUnFilterVram (16-bit writes)
        0x17 => {
            swi_diff_unfilter(regs[0], regs[1], false, true, mem);
            GbaSwiOutcome::Completed
        }

        // 0x18: Diff16bitUnFilter (16-bit writes)
        0x18 => {
            swi_diff_unfilter(regs[0], regs[1], true, true, mem);
            GbaSwiOutcome::Completed
        }

        // 0x19: SoundBias(r0 = level: 0 -> 0x000, non-zero -> 0x200)
        0x19 => {
            mem.set_sound_bias_level(regs[0] != 0);
            GbaSwiOutcome::Completed
        }

        // 0x1F: MidiKey2Freq(r0 = wave_data_ptr, r1 = midi_key, r2 = fine_adjust)
        0x1F => {
            let base_freq = mem.read_u32(regs[0].wrapping_add(4));
            let mk = regs[1] & 0xFF;
            let fp = regs[2] & 0xFF;
            let exp = (180.0 - f64::from(mk) - f64::from(fp) / 256.0) / 12.0;
            let freq = (f64::from(base_freq) / 2.0_f64.powf(exp)).clamp(0.0, f64::from(u32::MAX));
            regs[0] = freq as u32;
            GbaSwiOutcome::Completed
        }

        // 0x25: MultiBoot -> 1 (no link cable connected)
        0x25 => {
            regs[0] = 1;
            GbaSwiOutcome::Completed
        }

        // 0x1A..=0x1E, 0x20..=0x2A: Clean sound-driver & music-player stubs
        0x1A..=0x1E | 0x20..=0x24 | 0x26..=0x2A => GbaSwiOutcome::Completed,

        other => GbaSwiOutcome::Unhandled(other),
    }
}

#[inline]
fn swi_div(num: i32, den: i32, regs: &mut [u32; 16]) {
    let (quot, rem) = if den == 0 {
        (if num < 0 { -1 } else { 1 }, num)
    } else if num == i32::MIN && den == -1 {
        (i32::MIN, 0)
    } else {
        (num / den, num % den)
    };
    regs[0] = quot as u32;
    regs[1] = rem as u32;
    regs[3] = quot.unsigned_abs();
}

/// Exact integer square root (`floor(sqrt(x))`) for `SWI 0x08 Sqrt`.
#[inline]
pub const fn isqrt_u32(x: u32) -> u32 {
    let mut rem = x;
    let mut root = 0u32;
    let mut bit = 1u32 << 30;
    while bit > rem {
        bit >>= 2;
    }
    while bit != 0 {
        if rem >= root + bit {
            rem -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

fn swi_cpu_set<M: GbaHleMemory>(src: u32, dst: u32, mode: u32, mem: &mut M) {
    let count = mode & 0x001F_FFFF;
    let fill = (mode & (1 << 24)) != 0;
    let word32 = (mode & (1 << 26)) != 0;
    if word32 {
        let mut s = src & !3;
        let mut d = dst & !3;
        let fill_val = if fill { mem.read_u32(s) } else { 0 };
        for _ in 0..count {
            let v = if fill { fill_val } else { mem.read_u32(s) };
            mem.write_u32(d, v);
            if !fill {
                s = s.wrapping_add(4);
            }
            d = d.wrapping_add(4);
        }
    } else {
        let mut s = src & !1;
        let mut d = dst & !1;
        let fill_val = if fill { mem.read_u16(s) } else { 0 };
        for _ in 0..count {
            let v = if fill { fill_val } else { mem.read_u16(s) };
            mem.write_u16(d, v);
            if !fill {
                s = s.wrapping_add(2);
            }
            d = d.wrapping_add(2);
        }
    }
}

fn swi_cpu_fast_set<M: GbaHleMemory>(src: u32, dst: u32, mode: u32, mem: &mut M) {
    let raw_count = mode & 0x001F_FFFF;
    let count = (raw_count + 7) & !7;
    let fill = (mode & (1 << 24)) != 0;
    let mut s = src & !3;
    let mut d = dst & !3;
    let fill_val = if fill { mem.read_u32(s) } else { 0 };
    for _ in 0..count {
        let v = if fill { fill_val } else { mem.read_u32(s) };
        mem.write_u32(d, v);
        if !fill {
            s = s.wrapping_add(4);
        }
        d = d.wrapping_add(4);
    }
}

fn swi_bg_affine_set<M: GbaHleMemory>(src: u32, dst: u32, count: u32, mem: &mut M) {
    let mut s = src;
    let mut d = dst;
    for _ in 0..count {
        let orig_x = mem.read_u32(s) as i32;
        let orig_y = mem.read_u32(s.wrapping_add(4)) as i32;
        let disp_x = mem.read_u16(s.wrapping_add(8)) as i16 as i32;
        let disp_y = mem.read_u16(s.wrapping_add(10)) as i16 as i32;
        let scale_x = mem.read_u16(s.wrapping_add(12)) as i16 as f64;
        let scale_y = mem.read_u16(s.wrapping_add(14)) as i16 as f64;
        let angle_raw = mem.read_u16(s.wrapping_add(16)) >> 8;
        s = s.wrapping_add(20);

        let theta = f64::from(angle_raw) * (core::f64::consts::TAU / 256.0);
        let (sin_t, cos_t) = theta.sin_cos();

        let pa = (cos_t * scale_x) as i32 as i16;
        let pb = (-sin_t * scale_x) as i32 as i16;
        let pc = (sin_t * scale_y) as i32 as i16;
        let pd = (cos_t * scale_y) as i32 as i16;

        let start_x = orig_x
            .wrapping_sub(i32::from(pa).wrapping_mul(disp_x))
            .wrapping_sub(i32::from(pb).wrapping_mul(disp_y));
        let start_y = orig_y
            .wrapping_sub(i32::from(pc).wrapping_mul(disp_x))
            .wrapping_sub(i32::from(pd).wrapping_mul(disp_y));

        mem.write_u16(d, pa as u16);
        mem.write_u16(d.wrapping_add(2), pb as u16);
        mem.write_u16(d.wrapping_add(4), pc as u16);
        mem.write_u16(d.wrapping_add(6), pd as u16);
        mem.write_u32(d.wrapping_add(8), start_x as u32);
        mem.write_u32(d.wrapping_add(12), start_y as u32);
        d = d.wrapping_add(16);
    }
}

fn swi_obj_affine_set<M: GbaHleMemory>(src: u32, dst: u32, count: u32, stride: u32, mem: &mut M) {
    let mut s = src;
    let mut d = dst;
    let step = if stride == 0 { 2 } else { stride };
    for _ in 0..count {
        let scale_x = mem.read_u16(s) as i16 as f64;
        let scale_y = mem.read_u16(s.wrapping_add(2)) as i16 as f64;
        let angle_raw = mem.read_u16(s.wrapping_add(4)) >> 8;
        s = s.wrapping_add(8);

        let theta = f64::from(angle_raw) * (core::f64::consts::TAU / 256.0);
        let (sin_t, cos_t) = theta.sin_cos();

        let pa = (cos_t * scale_x) as i32 as i16;
        let pb = (-sin_t * scale_x) as i32 as i16;
        let pc = (sin_t * scale_y) as i32 as i16;
        let pd = (cos_t * scale_y) as i32 as i16;

        mem.write_u16(d, pa as u16);
        d = d.wrapping_add(step);
        mem.write_u16(d, pb as u16);
        d = d.wrapping_add(step);
        mem.write_u16(d, pc as u16);
        d = d.wrapping_add(step);
        mem.write_u16(d, pd as u16);
        d = d.wrapping_add(step);
    }
}

fn swi_bit_unpack<M: GbaHleMemory>(src: u32, dst: u32, info_ptr: u32, mem: &mut M) {
    let src_len = u32::from(mem.read_u16(info_ptr));
    let src_width = mem.read_u8(info_ptr.wrapping_add(2));
    let dst_width = mem.read_u8(info_ptr.wrapping_add(3));
    let offset_word = mem.read_u32(info_ptr.wrapping_add(4));
    let data_offset = offset_word & 0x7FFF_FFFF;
    let zero_flag = (offset_word & 0x8000_0000) != 0;

    if !matches!(src_width, 1 | 2 | 4 | 8) || !matches!(dst_width, 1 | 2 | 4 | 8 | 16 | 32) {
        return;
    }

    let src_mask = (1u32 << src_width) - 1;
    let dst_mask = if dst_width == 32 {
        u32::MAX
    } else {
        (1u32 << dst_width) - 1
    };

    let mut dst_addr = dst & !3;
    let mut out_word = 0u32;
    let mut out_bits = 0u32;

    for i in 0..src_len {
        let byte = u32::from(mem.read_u8(src.wrapping_add(i)));
        let mut bit = 0u8;
        while bit < 8 {
            let unit = (byte >> bit) & src_mask;
            let val = if unit == 0 && !zero_flag {
                0
            } else {
                unit.wrapping_add(data_offset) & dst_mask
            };
            out_word |= val << out_bits;
            out_bits += u32::from(dst_width);
            if out_bits >= 32 {
                mem.write_u32(dst_addr, out_word);
                dst_addr = dst_addr.wrapping_add(4);
                out_word = 0;
                out_bits = 0;
            }
            bit += src_width;
        }
    }
    if out_bits > 0 {
        mem.write_u32(dst_addr, out_word);
    }
}

fn swi_lz77_uncomp<M: GbaHleMemory>(src: u32, dst: u32, vram_16bit: bool, mem: &mut M) {
    let header = mem.read_u32(src);
    let mut remaining = (header >> 8) as usize;
    let mut s = src.wrapping_add(4);
    let mut d = dst;

    let mut half_buf = 0u16;
    let mut half_odd = false;
    let mut window = [0u8; 4096];
    let mut win_pos = 0usize;

    let mut emit = |byte: u8, window: &mut [u8; 4096], win_pos: &mut usize, mem: &mut M| {
        window[*win_pos & 4095] = byte;
        *win_pos += 1;
        if vram_16bit {
            if !half_odd {
                half_buf = u16::from(byte);
                half_odd = true;
            } else {
                half_buf |= u16::from(byte) << 8;
                mem.write_u16(d, half_buf);
                d = d.wrapping_add(2);
                half_odd = false;
            }
        } else {
            mem.write_u8(d, byte);
            d = d.wrapping_add(1);
        }
    };

    while remaining > 0 {
        let flags = mem.read_u8(s);
        s = s.wrapping_add(1);
        for bit in (0..8).rev() {
            if remaining == 0 {
                break;
            }
            if ((flags >> bit) & 1) == 0 {
                let b = mem.read_u8(s);
                s = s.wrapping_add(1);
                emit(b, &mut window, &mut win_pos, mem);
                remaining -= 1;
            } else {
                let b0 = usize::from(mem.read_u8(s));
                let b1 = usize::from(mem.read_u8(s.wrapping_add(1)));
                s = s.wrapping_add(2);
                let len = (b0 >> 4) + 3;
                let disp = (((b0 & 0x0F) << 8) | b1) + 1;
                for _ in 0..len {
                    if remaining == 0 {
                        break;
                    }
                    let back_idx = win_pos.wrapping_sub(disp) & 4095;
                    let b = window[back_idx];
                    emit(b, &mut window, &mut win_pos, mem);
                    remaining -= 1;
                }
            }
        }
    }
    if vram_16bit && half_odd {
        mem.write_u16(d, half_buf);
    }
}

fn swi_huff_uncomp<M: GbaHleMemory>(src: u32, dst: u32, mem: &mut M) {
    let header = mem.read_u32(src);
    let data_bits = header & 0x0F;
    if data_bits != 4 && data_bits != 8 {
        return;
    }
    let mut remaining = (header >> 8) as usize;
    let tree_size_raw = u32::from(mem.read_u8(src.wrapping_add(4)));
    let tree_root_addr = src.wrapping_add(5);
    let mut stream_addr = src.wrapping_add(4 + (tree_size_raw + 1) * 2);
    let mut d = dst & !3;

    let mut out_word = 0u32;
    let mut out_bits = 0u32;
    let mut cur_node_addr = tree_root_addr;
    let mut cur_node = mem.read_u8(cur_node_addr);

    while remaining > 0 {
        let bits = mem.read_u32(stream_addr);
        stream_addr = stream_addr.wrapping_add(4);
        for bit_idx in (0..32).rev() {
            if remaining == 0 {
                break;
            }
            let dir = (bits >> bit_idx) & 1;
            let is_leaf = if dir == 0 {
                (cur_node & 0x80) != 0
            } else {
                (cur_node & 0x40) != 0
            };
            let next_offset = u32::from(cur_node & 0x3F) * 2 + 2;
            cur_node_addr = (cur_node_addr & !1)
                .wrapping_add(next_offset)
                .wrapping_add(dir);
            cur_node = mem.read_u8(cur_node_addr);

            if is_leaf {
                let sym = if data_bits == 4 {
                    u32::from(cur_node & 0x0F)
                } else {
                    u32::from(cur_node)
                };
                out_word |= sym << out_bits;
                out_bits += data_bits;
                if out_bits >= 32 {
                    mem.write_u32(d, out_word);
                    d = d.wrapping_add(4);
                    out_word = 0;
                    out_bits = 0;
                    remaining = remaining.saturating_sub(4);
                }
                cur_node_addr = tree_root_addr;
                cur_node = mem.read_u8(cur_node_addr);
            }
        }
    }
    if out_bits > 0 {
        mem.write_u32(d, out_word);
    }
}

fn swi_rl_uncomp<M: GbaHleMemory>(src: u32, dst: u32, vram_16bit: bool, mem: &mut M) {
    let header = mem.read_u32(src);
    let mut remaining = (header >> 8) as usize;
    let mut s = src.wrapping_add(4);
    let mut d = dst;

    let mut half_buf = 0u16;
    let mut half_odd = false;
    let mut emit = |byte: u8, mem: &mut M| {
        if vram_16bit {
            if !half_odd {
                half_buf = u16::from(byte);
                half_odd = true;
            } else {
                half_buf |= u16::from(byte) << 8;
                mem.write_u16(d, half_buf);
                d = d.wrapping_add(2);
                half_odd = false;
            }
        } else {
            mem.write_u8(d, byte);
            d = d.wrapping_add(1);
        }
    };

    while remaining > 0 {
        let flag = mem.read_u8(s);
        s = s.wrapping_add(1);
        if (flag & 0x80) == 0 {
            let count = usize::from(flag & 0x7F) + 1;
            for _ in 0..count {
                if remaining == 0 {
                    break;
                }
                let b = mem.read_u8(s);
                s = s.wrapping_add(1);
                emit(b, mem);
                remaining -= 1;
            }
        } else {
            let count = usize::from(flag & 0x7F) + 3;
            let b = mem.read_u8(s);
            s = s.wrapping_add(1);
            for _ in 0..count {
                if remaining == 0 {
                    break;
                }
                emit(b, mem);
                remaining -= 1;
            }
        }
    }
    if vram_16bit && half_odd {
        mem.write_u16(d, half_buf);
    }
}

fn swi_diff_unfilter<M: GbaHleMemory>(
    src: u32,
    dst: u32,
    is_16bit: bool,
    vram_16bit: bool,
    mem: &mut M,
) {
    let header = mem.read_u32(src);
    let total_bytes = (header >> 8) as usize;
    let mut s = src.wrapping_add(4);
    let mut d = dst;

    if is_16bit {
        let mut accum = 0u16;
        let count = total_bytes / 2;
        for _ in 0..count {
            accum = accum.wrapping_add(mem.read_u16(s));
            s = s.wrapping_add(2);
            mem.write_u16(d, accum);
            d = d.wrapping_add(2);
        }
    } else {
        let mut accum = 0u8;
        let mut half_buf = 0u16;
        let mut half_odd = false;
        for _ in 0..total_bytes {
            accum = accum.wrapping_add(mem.read_u8(s));
            s = s.wrapping_add(1);
            if vram_16bit {
                if !half_odd {
                    half_buf = u16::from(accum);
                    half_odd = true;
                } else {
                    half_buf |= u16::from(accum) << 8;
                    mem.write_u16(d, half_buf);
                    d = d.wrapping_add(2);
                    half_odd = false;
                }
            } else {
                mem.write_u8(d, accum);
                d = d.wrapping_add(1);
            }
        }
        if vram_16bit && half_odd {
            mem.write_u16(d, half_buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FlatMem {
        ram: Vec<u8>,
        reset_flags: u8,
        bias_high: bool,
    }

    impl FlatMem {
        fn new(size: usize) -> Self {
            Self {
                ram: vec![0u8; size],
                reset_flags: 0,
                bias_high: true,
            }
        }
    }

    impl GbaHleMemory for FlatMem {
        fn read_u8(&self, addr: u32) -> u8 {
            self.ram.get(addr as usize).copied().unwrap_or(0)
        }
        fn read_u16(&self, addr: u32) -> u16 {
            let a = (addr & !1) as usize;
            u16::from_le_bytes([self.read_u8(a as u32), self.read_u8((a + 1) as u32)])
        }
        fn read_u32(&self, addr: u32) -> u32 {
            let a = (addr & !3) as usize;
            u32::from_le_bytes([
                self.read_u8(a as u32),
                self.read_u8((a + 1) as u32),
                self.read_u8((a + 2) as u32),
                self.read_u8((a + 3) as u32),
            ])
        }
        fn write_u8(&mut self, addr: u32, val: u8) {
            if let Some(s) = self.ram.get_mut(addr as usize) {
                *s = val;
            }
        }
        fn write_u16(&mut self, addr: u32, val: u16) {
            let a = (addr & !1) as usize;
            let le = val.to_le_bytes();
            self.write_u8(a as u32, le[0]);
            self.write_u8((a + 1) as u32, le[1]);
        }
        fn write_u32(&mut self, addr: u32, val: u32) {
            let a = (addr & !3) as usize;
            let le = val.to_le_bytes();
            for (i, &b) in le.iter().enumerate() {
                self.write_u8((a + i) as u32, b);
            }
        }
        fn register_ram_reset(&mut self, flags: u8) {
            self.reset_flags = flags;
        }
        fn set_sound_bias_level(&mut self, high: bool) {
            self.bias_high = high;
        }
    }

    #[test]
    fn hle_swis_math_affine_decompress_and_midi() {
        let mut mem = FlatMem::new(4096);
        let mut regs = [0u32; 16];

        // Div & DivArm
        regs[0] = (-75i32) as u32;
        regs[1] = 8;
        assert_eq!(
            execute_gba_hle_swi(0x06, &mut regs, &mut mem),
            GbaSwiOutcome::Completed
        );
        assert_eq!(regs[0] as i32, -9);
        assert_eq!(regs[1] as i32, -3);
        assert_eq!(regs[3], 9);

        regs[0] = 7;
        regs[1] = 100;
        assert_eq!(
            execute_gba_hle_swi(0x07, &mut regs, &mut mem),
            GbaSwiOutcome::Completed
        );
        assert_eq!(regs[0], 14);
        assert_eq!(regs[1], 2);

        // Sqrt, ArcTan, ArcTan2, GetBiosChecksum
        regs[0] = 10_000;
        execute_gba_hle_swi(0x08, &mut regs, &mut mem);
        assert_eq!(regs[0], 100);

        regs[0] = 0x4000; // tan(45 deg) = 1.0 in 1.14 -> ~0x2000
        execute_gba_hle_swi(0x09, &mut regs, &mut mem);
        assert!(((regs[0] as i16) - 0x2000).abs() <= 2);

        regs[0] = 0;
        regs[1] = 100;
        execute_gba_hle_swi(0x0A, &mut regs, &mut mem);
        assert_eq!(regs[0], 0x4000);

        execute_gba_hle_swi(0x0D, &mut regs, &mut mem);
        assert_eq!(regs[0], GBA_BIOS_CHECKSUM);

        // BgAffineSet: 90 deg rotation (angle = 0x4000 -> 64/256), scale 1.0 (0x0100)
        mem.write_u32(0x100, 100 << 8); // origX
        mem.write_u32(0x104, 200 << 8); // origY
        mem.write_u16(0x108, 10); // dispX
        mem.write_u16(0x10A, 20); // dispY
        mem.write_u16(0x10C, 0x0100); // scaleX
        mem.write_u16(0x10E, 0x0100); // scaleY
        mem.write_u16(0x110, 0x4000); // 90 deg
        regs[0] = 0x100;
        regs[1] = 0x200;
        regs[2] = 1;
        execute_gba_hle_swi(0x0E, &mut regs, &mut mem);
        assert_eq!(mem.read_u16(0x200) as i16, 0); // cos(90) = 0
        assert_eq!(mem.read_u16(0x202) as i16, -0x0100); // -sin(90) = -1.0
        assert_eq!(mem.read_u16(0x204) as i16, 0x0100); // sin(90) = +1.0
        assert_eq!(mem.read_u16(0x206) as i16, 0); // cos(90) = 0

        // RLUnCompWram + Diff8bitUnFilterWram
        // RL: 5 bytes of 0x02 (header=0x30 | (5<<8), flag=0x80|2 -> repeat 5, byte=0x02)
        mem.write_u32(0x300, 0x0000_0530);
        mem.write_u8(0x304, 0x82);
        mem.write_u8(0x305, 0x02);
        regs[0] = 0x300;
        regs[1] = 0x320;
        execute_gba_hle_swi(0x14, &mut regs, &mut mem);
        assert_eq!(&mem.ram[0x320..0x325], &[2, 2, 2, 2, 2]);

        // Diff8bitUnFilterWram on [1, 2, 3, 4] -> [1, 3, 6, 10]
        mem.write_u32(0x400, 0x0000_0481);
        mem.ram[0x404..0x408].copy_from_slice(&[1, 2, 3, 4]);
        regs[0] = 0x400;
        regs[1] = 0x420;
        execute_gba_hle_swi(0x16, &mut regs, &mut mem);
        assert_eq!(&mem.ram[0x420..0x424], &[1, 3, 6, 10]);

        // MidiKey2Freq: key 180, fine 0 -> exact base_freq!
        mem.write_u32(0x504, 16_777_216);
        regs[0] = 0x500;
        regs[1] = 180;
        regs[2] = 0;
        execute_gba_hle_swi(0x1F, &mut regs, &mut mem);
        assert_eq!(regs[0], 16_777_216);

        // SoundBias & RegisterRamReset
        regs[0] = 0;
        execute_gba_hle_swi(0x19, &mut regs, &mut mem);
        assert!(!mem.bias_high);
        regs[0] = 0xFF;
        execute_gba_hle_swi(0x01, &mut regs, &mut mem);
        assert_eq!(mem.reset_flags, 0xFF);
    }
}
