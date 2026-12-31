// SPDX-License-Identifier: MIT
//! Clean-room Sega Saturn Big-Endian SH-2 assembler (`Sh2Asm`), Big-Endian ELF32 builder,
//! synthetic Saturn `.iso`/`.cue` disc builder (with `"SEGA SEGASATURN"` `IP.BIN`, ISO9660
//! `0.BIN`, and optional Red Book CD-DA audio track), and the flagship **`BuiltInSmoke`**
//! clean-room Saturn smoke workload exercising:
//! - Master + Slave SH-2 synchronized via `MINIT` (`0x2100_0000`) / `SINIT` (`0x2180_0000`) `FTI`
//! - `14.3 MHz` SCU DSP (`MUL` + `AD2` + `DMA D0` -> WRAM-H + `ENDI` raising `DSP_END` IRQ)
//! - VDP1 distorted textured quad + Gouraud shading + mesh transparency + Virtual RTT (`WGP1`)
//! - VDP2 `NBG0` + `RBG0` rotation + Color Calculation + Color Offset
//! - Reused Motorola 68EC000 running in SCSP Sound RAM driving live SCSP PCM stereo audio
//! - SMPC `INTBACK` polling 6-button & 3D Control Pad (`LX/LY/LT/RT`) input!

use wasmulator_cdrom_drive::{
    build_mode1_sector, ISO9660_PVD_LBA, ISO9660_STANDARD_ID, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};

use crate::loader::{ELF_MACHINE_SH, ELF_MAGIC, SATURN_BOOT_ENTRY_PC};

/// Well-known WRAM-H cache-through telemetry & mailbox addresses used by `BuiltInSmoke`.
pub mod smoke_addr {
    pub const FRAME_COUNT: u32 = 0x2601_0000;
    pub const SLAVE_TICKS: u32 = 0x2601_0004;
    pub const DSP_RESULT: u32 = 0x2601_0008;
    pub const DSP_IRQ_COUNT: u32 = 0x2601_000C;
    pub const LAST_PAD_LO: u32 = 0x2601_0010;
    pub const LAST_PAD_HI: u32 = 0x2601_0014;
    pub const M68K_HEARTBEAT: u32 = 0x2601_0018;
    pub const VBLANK_FLAG: u32 = 0x2601_0020;
    pub const SLAVE_CODE: u32 = 0x0600_6000;
    pub const VBLANK_ISR: u32 = 0x0600_6100;
    pub const DSP_ISR: u32 = 0x0600_6140;
}

/// Expected SCU DSP calculation result (`100 * 42 = 4200`) written via `DMA D0` to `DSP_RESULT`.
pub const SMOKE_EXPECTED_DSP_RESULT: u32 = 4_200;

/// Minimal clean-room Big-Endian Hitachi SH-2 assembler with 32-bit literal pool support.
#[derive(Clone, Debug)]
pub struct Sh2Asm {
    base_pc: u32,
    code: Vec<u16>,
    /// Deferred `(insn_index, target_reg, literal_u32)` patched into an aligned pool at `finish()`.
    lit_patches: Vec<(usize, u8, u32)>,
}

impl Sh2Asm {
    pub fn new(base_pc: u32) -> Self {
        Self {
            base_pc,
            code: Vec::new(),
            lit_patches: Vec::new(),
        }
    }

    #[inline]
    pub fn cur_pc(&self) -> u32 {
        self.base_pc.wrapping_add((self.code.len() as u32) * 2)
    }

    #[inline]
    pub fn cur_idx(&self) -> usize {
        self.code.len()
    }

    #[inline]
    pub fn emit(&mut self, word: u16) -> usize {
        let idx = self.code.len();
        self.code.push(word);
        idx
    }

    pub fn nop(&mut self) {
        self.emit(0x0009);
    }

    pub fn sleep(&mut self) {
        self.emit(0x001B);
    }

    pub fn rts(&mut self) {
        self.emit(0x000B);
    }

    pub fn rte(&mut self) {
        self.emit(0x002B);
    }

    /// `MOV #imm8, Rn` (`0xEnii`, sign-extended).
    pub fn mov_imm(&mut self, rn: u8, imm: i8) {
        self.emit(0xE000 | (u16::from(rn & 15) << 8) | u16::from(imm as u8));
    }

    /// `MOV Rm, Rn` (`0x6nm3`).
    pub fn mov_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x6003 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// Emits a `MOV.L @(disp, PC), Rn` loading an arbitrary 32-bit constant from the end pool.
    pub fn mov_l_const(&mut self, rn: u8, val: u32) {
        let idx = self.emit(0xD000 | (u16::from(rn & 15) << 8));
        self.lit_patches.push((idx, rn & 15, val));
    }

    /// `MOV.B Rm, @Rn` (`0x2nm0`).
    pub fn st_b(&mut self, rm: u8, rn: u8) {
        self.emit(0x2000 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `MOV.W Rm, @Rn` (`0x2nm1`).
    pub fn st_w(&mut self, rm: u8, rn: u8) {
        self.emit(0x2001 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `MOV.L Rm, @Rn` (`0x2nm2`).
    pub fn st_l(&mut self, rm: u8, rn: u8) {
        self.emit(0x2002 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `MOV.L Rm, @(disp*4, Rn)` (`0x1nmd`).
    pub fn st_l_disp(&mut self, rm: u8, rn: u8, disp4: u8) {
        self.emit(
            0x1000
                | (u16::from(rn & 15) << 8)
                | (u16::from(rm & 15) << 4)
                | u16::from(disp4 & 15),
        );
    }

    /// `MOV.B @Rm, Rn` (`0x6nm0`).
    pub fn ld_b(&mut self, rm: u8, rn: u8) {
        self.emit(0x6000 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `MOV.W @Rm, Rn` (`0x6nm1`).
    pub fn ld_w(&mut self, rm: u8, rn: u8) {
        self.emit(0x6001 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `MOV.L @Rm, Rn` (`0x6nm2`).
    pub fn ld_l(&mut self, rm: u8, rn: u8) {
        self.emit(0x6002 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `MOV.L @(disp*4, Rm), Rn` (`0x5nmd`).
    pub fn ld_l_disp(&mut self, rm: u8, disp4: u8, rn: u8) {
        self.emit(
            0x5000
                | (u16::from(rn & 15) << 8)
                | (u16::from(rm & 15) << 4)
                | u16::from(disp4 & 15),
        );
    }

    /// `MOV.L Rm, @-Rn` (`0x2nm6`).
    pub fn push_l(&mut self, rm: u8, rn: u8) {
        self.emit(0x2006 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `MOV.L @Rm+, Rn` (`0x6nm6`).
    pub fn pop_l(&mut self, rm: u8, rn: u8) {
        self.emit(0x6006 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `ADD #imm8, Rn` (`0x7nii`).
    pub fn add_imm(&mut self, rn: u8, imm: i8) {
        self.emit(0x7000 | (u16::from(rn & 15) << 8) | u16::from(imm as u8));
    }

    /// `ADD Rm, Rn` (`0x3nmC`).
    pub fn add_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x300C | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `SUB Rm, Rn` (`0x3nm8`).
    pub fn sub_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x3008 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `AND Rm, Rn` (`0x2nm9`).
    pub fn and_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x2009 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `AND #imm8, R0` (`0xC9ii`).
    pub fn and_imm_r0(&mut self, imm: u8) {
        self.emit(0xC900 | u16::from(imm));
    }

    /// `OR Rm, Rn` (`0x2nmB`).
    pub fn or_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x200B | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `TST Rm, Rn` (`0x2nm8`).
    pub fn tst_reg(&mut self, rm: u8, rn: u8) {
        self.emit(0x2008 | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `TST #imm8, R0` (`0xC8ii`).
    pub fn tst_imm_r0(&mut self, imm: u8) {
        self.emit(0xC800 | u16::from(imm));
    }

    /// `EXTU.B Rm, Rn` (`0x6nmC`).
    pub fn extu_b(&mut self, rm: u8, rn: u8) {
        self.emit(0x600C | (u16::from(rn & 15) << 8) | (u16::from(rm & 15) << 4));
    }

    /// `SHLL8 Rn` (`0x4n18`).
    pub fn shll8(&mut self, rn: u8) {
        self.emit(0x4018 | (u16::from(rn & 15) << 8));
    }

    /// `SHLL2 Rn` (`0x4n08`).
    pub fn shll2(&mut self, rn: u8) {
        self.emit(0x4008 | (u16::from(rn & 15) << 8));
    }

    /// `SHAR Rn` (`0x4n21`).
    pub fn shar(&mut self, rn: u8) {
        self.emit(0x4021 | (u16::from(rn & 15) << 8));
    }

    /// `LDC Rm, SR` (`0x4m0E`).
    pub fn ldc_sr(&mut self, rm: u8) {
        self.emit(0x400E | (u16::from(rm & 15) << 8));
    }

    /// `JSR @Rm` (`0x4m0B`).
    pub fn jsr(&mut self, rm: u8) {
        self.emit(0x400B | (u16::from(rm & 15) << 8));
    }

    /// `JMP @Rm` (`0x4m2B`).
    pub fn jmp(&mut self, rm: u8) {
        self.emit(0x402B | (u16::from(rm & 15) << 8));
    }

    /// `BT target_idx` (`0x89dd`).
    pub fn bt_to(&mut self, target_idx: usize) {
        let cur = self.code.len() as isize;
        let disp = (target_idx as isize) - (cur + 2);
        assert!((-128..=127).contains(&disp), "BT disp out of range: {disp}");
        self.emit(0x8900 | ((disp as i8) as u8 as u16));
    }

    /// `BF target_idx` (`0x8Bdd`).
    pub fn bf_to(&mut self, target_idx: usize) {
        let cur = self.code.len() as isize;
        let disp = (target_idx as isize) - (cur + 2);
        assert!((-128..=127).contains(&disp), "BF disp out of range: {disp}");
        self.emit(0x8B00 | ((disp as i8) as u8 as u16));
    }

    /// `BRA target_idx` (`0xAddd`, followed by delay slot!).
    pub fn bra_to(&mut self, target_idx: usize) {
        let cur = self.code.len() as isize;
        let disp = (target_idx as isize) - (cur + 2);
        assert!(
            (-2048..=2047).contains(&disp),
            "BRA disp out of range: {disp}"
        );
        self.emit(0xA000 | ((disp as u16) & 0x0FFF));
    }

    /// Emits a `MOV.L` to store 32-bit `val` at 32-bit `addr` (clobbers `R0`, `R1`).
    pub fn write32(&mut self, addr: u32, val: u32) {
        self.mov_l_const(0, addr);
        self.mov_l_const(1, val);
        self.st_l(1, 0);
    }

    /// Emits a `MOV.W` to store 16-bit `val` at 32-bit `addr` (clobbers `R0`, `R1`).
    pub fn write16(&mut self, addr: u32, val: u16) {
        self.mov_l_const(0, addr);
        self.mov_l_const(1, u32::from(val));
        self.st_w(1, 0);
    }

    /// Emits a `MOV.B` to store 8-bit `val` at 32-bit `addr` (clobbers `R0`, `R1`).
    pub fn write8(&mut self, addr: u32, val: u8) {
        self.mov_l_const(0, addr);
        self.mov_imm(1, val as i8);
        self.st_b(1, 0);
    }

    /// Flushes deduplicated 32-bit literals right after the current code (for long functions that
    /// exceed `MOV.L @(disp, PC)`'s 1020-byte reach) wrapped in a `BRA` skip!
    pub fn flush_literal_pool(&mut self) {
        if self.lit_patches.is_empty() {
            return;
        }
        let bra_idx = self.emit(0xA000); // patched after pool
        self.nop();
        self.emit_pool_entries();
        let after = self.code.len() as isize;
        let disp = after - (bra_idx as isize + 2);
        self.code[bra_idx] = 0xA000 | ((disp as u16) & 0x0FFF);
    }

    fn emit_pool_entries(&mut self) {
        if (self.cur_pc() & 3) != 0 {
            self.nop();
        }
        let mut placed: Vec<(u32, u32)> = Vec::new();
        let patches = core::mem::take(&mut self.lit_patches);
        for (insn_idx, rn, val) in patches {
            let lit_pc = if let Some(&(_, pc)) = placed.iter().find(|&&(v, _)| v == val) {
                pc
            } else {
                let pc = self.cur_pc();
                self.emit((val >> 16) as u16);
                self.emit(val as u16);
                placed.push((val, pc));
                pc
            };
            let insn_pc = self.base_pc.wrapping_add((insn_idx as u32) * 2);
            let base = (insn_pc.wrapping_add(4)) & !3;
            let delta = lit_pc
                .checked_sub(base)
                .expect("literal pool must follow MOV.L");
            assert!(
                delta % 4 == 0 && (delta / 4) <= 255,
                "MOV.L literal disp out of range: delta={delta}"
            );
            self.code[insn_idx] = 0xD000 | (u16::from(rn) << 8) | ((delta / 4) as u16);
        }
    }

    /// Finalizes the literal pool and emits Big-Endian bytes.
    pub fn finish(mut self) -> Vec<u8> {
        self.emit_pool_entries();
        let mut out = Vec::with_capacity(self.code.len() * 2);
        for w in self.code {
            out.extend_from_slice(&w.to_be_bytes());
        }
        out
    }
}

/// Encodes a clean-room RGB555 Saturn pixel (`bit 15 = 1 | (B<<10) | (G<<5) | R`).
#[inline]
pub const fn rgb555(r: u16, g: u16, b: u16) -> u16 {
    0x8000 | ((b & 31) << 10) | ((g & 31) << 5) | (r & 31)
}

/// Builds a Big-Endian 32-bit SH-2 ELF executable (`ELFCLASS32`, `ELFDATA2MSB`, `EM_SH = 42`)
/// suitable for testing `load_elf_sh2` (matching `libyaul` / Jo Engine Saturn ELFs).
pub fn build_sh2_elf(load_addr: u32, entry_pc: u32, payload: &[u8]) -> Vec<u8> {
    let ehdr_len = 52usize;
    let phdr_len = 32usize;
    let data_off = (ehdr_len + phdr_len) as u32;
    let mut elf = vec![0u8; data_off as usize + payload.len()];

    elf[0..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = 1; // ELFCLASS32
    elf[5] = 2; // ELFDATA2MSB (Big-Endian)
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&2u16.to_be_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&ELF_MACHINE_SH.to_be_bytes()); // EM_SH = 42
    elf[20..24].copy_from_slice(&1u32.to_be_bytes()); // EV_CURRENT
    elf[24..28].copy_from_slice(&entry_pc.to_be_bytes());
    elf[28..32].copy_from_slice(&(ehdr_len as u32).to_be_bytes()); // e_phoff
    elf[40..42].copy_from_slice(&(ehdr_len as u16).to_be_bytes()); // e_ehsize
    elf[42..44].copy_from_slice(&(phdr_len as u16).to_be_bytes()); // e_phentsize
    elf[44..46].copy_from_slice(&1u16.to_be_bytes()); // e_phnum

    // Single PT_LOAD segment
    let p = ehdr_len;
    elf[p..p + 4].copy_from_slice(&1u32.to_be_bytes()); // PT_LOAD
    elf[p + 4..p + 8].copy_from_slice(&data_off.to_be_bytes());
    elf[p + 8..p + 12].copy_from_slice(&load_addr.to_be_bytes());
    elf[p + 12..p + 16].copy_from_slice(&load_addr.to_be_bytes());
    elf[p + 16..p + 20].copy_from_slice(&(payload.len() as u32).to_be_bytes());
    elf[p + 20..p + 24].copy_from_slice(&(payload.len() as u32).to_be_bytes());
    elf[p + 24..p + 28].copy_from_slice(&7u32.to_be_bytes()); // PF_R|W|X
    elf[p + 28..p + 32].copy_from_slice(&4u32.to_be_bytes());

    elf[data_off as usize..].copy_from_slice(payload);
    elf
}

/// Builds a clean-room synthetic Sega Saturn `.iso` (2048 bytes/sector) containing a valid
/// `"SEGA SEGASATURN"` `IP.BIN` at LBA 0, ISO9660 PVD at LBA 16, Root Dir at LBA 18, and
/// `0.BIN` at LBA 20.
pub fn build_synthetic_saturn_iso(
    title: &str,
    area_symbols: &str,
    boot_bin: &[u8],
) -> Vec<u8> {
    let boot_secs = boot_bin.len().div_ceil(USER_DATA_SIZE).max(1);
    let total_secs = 24 + boot_secs;
    let mut iso = vec![0u8; total_secs * USER_DATA_SIZE];

    // LBA 0: IP.BIN
    let ip = &mut iso[0..USER_DATA_SIZE];
    ip[0x00..0x10].copy_from_slice(b"SEGA SEGASATURN ");
    ip[0x10..0x20].copy_from_slice(b"WASMULATOR TEST ");
    ip[0x20..0x2A].copy_from_slice(b"T-00001G  ");
    let area_b = area_symbols.as_bytes();
    let alen = area_b.len().min(16);
    ip[0x40..0x40 + alen].copy_from_slice(&area_b[..alen]);
    let title_b = title.as_bytes();
    let tlen = title_b.len().min(112);
    ip[0x60..0x60 + tlen].copy_from_slice(&title_b[..tlen]);
    ip[0xE0..0xE4].copy_from_slice(&0x1000u32.to_be_bytes()); // IP size
    ip[0xF0..0xF4].copy_from_slice(&SATURN_BOOT_ENTRY_PC.to_be_bytes()); // First read addr

    // LBA 16: ISO9660 Primary Volume Descriptor
    let pvd = &mut iso[(ISO9660_PVD_LBA as usize) * USER_DATA_SIZE
        ..(ISO9660_PVD_LBA as usize + 1) * USER_DATA_SIZE];
    pvd[0] = 0x01;
    pvd[1..6].copy_from_slice(ISO9660_STANDARD_ID);
    pvd[6] = 0x01;
    // Root directory record at offset 156 (34 bytes)
    pvd[156] = 34;
    pvd[158..162].copy_from_slice(&18u32.to_le_bytes()); // root LBA = 18
    pvd[162..166].copy_from_slice(&18u32.to_be_bytes());
    pvd[166..170].copy_from_slice(&(USER_DATA_SIZE as u32).to_le_bytes());
    pvd[170..174].copy_from_slice(&(USER_DATA_SIZE as u32).to_be_bytes());
    pvd[181] = 0x02; // directory flag
    pvd[188] = 1;
    pvd[189] = 0;

    // LBA 18: Root Directory containing `0.BIN;1` at LBA 20
    let dir = &mut iso[18 * USER_DATA_SIZE..19 * USER_DATA_SIZE];
    let fname = b"0.BIN;1";
    let rec_len = (33 + fname.len() + ((33 + fname.len()) & 1)) as u8;
    dir[0] = rec_len;
    dir[2..6].copy_from_slice(&20u32.to_le_bytes());
    dir[6..10].copy_from_slice(&20u32.to_be_bytes());
    dir[10..14].copy_from_slice(&(boot_bin.len() as u32).to_le_bytes());
    dir[14..18].copy_from_slice(&(boot_bin.len() as u32).to_be_bytes());
    dir[25] = 0x00; // regular file
    dir[32] = fname.len() as u8;
    dir[33..33 + fname.len()].copy_from_slice(fname);

    // LBA 20+: 0.BIN payload
    let start = 20 * USER_DATA_SIZE;
    iso[start..start + boot_bin.len()].copy_from_slice(boot_bin);
    iso
}

/// Builds a synthetic 2-track Sega Saturn `.cue` + Mode1/2352 data track + Red Book CD-DA
/// audio track (square/sine tone) for testing `.cue` mounting, CD Block TOC/sector reads, and
/// Red Book CD-DA playback into SCSP `EXTS`!
pub fn build_synthetic_saturn_cue_and_tracks(
    title: &str,
    area_symbols: &str,
    boot_bin: &[u8],
    audio_sectors: usize,
) -> (String, Vec<u8>, Vec<u8>) {
    let iso = build_synthetic_saturn_iso(title, area_symbols, boot_bin);
    let data_secs = iso.len() / USER_DATA_SIZE;
    let mut track1 = Vec::with_capacity(data_secs * RAW_SECTOR_SIZE);
    for lba in 0..data_secs {
        let mut raw = [0u8; RAW_SECTOR_SIZE];
        let mut data = [0u8; USER_DATA_SIZE];
        data.copy_from_slice(&iso[lba * USER_DATA_SIZE..(lba + 1) * USER_DATA_SIZE]);
        build_mode1_sector(lba as u32, &data, &mut raw);
        track1.extend_from_slice(&raw);
    }

    let mut track2 = Vec::with_capacity(audio_sectors * RAW_SECTOR_SIZE);
    for s in 0..audio_sectors {
        for i in 0..(RAW_SECTOR_SIZE / 4) {
            let phase = ((s * 588 + i) % 64) as i32;
            let val: i16 = if phase < 32 { 10_000 } else { -10_000 };
            let le = val.to_le_bytes();
            track2.extend_from_slice(&le); // Left
            track2.extend_from_slice(&le); // Right
        }
    }

    let cue = String::from(
        "FILE \"track01.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\nFILE \"track02.bin\" BINARY\n  TRACK 02 AUDIO\n    INDEX 01 00:00:00\n",
    );
    (cue, track1, track2)
}

/// Clean-room SCU DSP microcode words computing `100 * 42 = 4200` -> `DMA D0` writeback to
/// WRAM-H `0x0601_0008` (`smoke_addr::DSP_RESULT`) -> `ENDI` (raising `SCU_IRQ::DSP_END`!).
pub fn build_smoke_scu_dsp_program() -> [u32; 11] {
    // 0: MVI #100, RX         (10 | dst=4(RX) << 26 | 100)
    let i0 = (0b10 << 30) | (4 << 26) | 100;
    // 1: MVI #0, CT0          (10 | dst=12(CT0) << 26 | 0 -> use D1 MOV #0, CT0)
    let i1 = (1 << 12) | (12 << 8);
    // 2: MVI #42, MC0         (10 | dst=0(MC0) << 26 | 42)
    let i2 = (0b10 << 30) | 42;
    // 3: MOV #0, CT0          (D1: 01 | dst=12(CT0) | imm=0)
    let i3 = (1 << 12) | (12 << 8);
    // 4: MOV M0, Y            (Y-bus load Y bit 19 | src=0(M0))
    let i4 = 1 << 19;
    // 5: MOV MUL, P ; CLR A   (X-bus p_op=2 << 23 | Y-bus a_op=1 << 17)
    let i5 = (2 << 23) | (1 << 17);
    // 6: AD2 ; MOV ALU, A     (ALU=6(AD2) << 26 | Y-bus a_op=2 << 17)
    let i6 = (6 << 26) | (2 << 17);
    // 7: MOV #0, CT1 ; (next stores ALL->MC1)
    let i7 = (1 << 12) | (13 << 8);
    // 8: MOV ALL, MC1         (D1: 3 << 12 | dst=1(MC1) << 8 | src=9(ALL))
    let i8 = (3 << 12) | (1 << 8) | 9;
    // 9: MVI #(0x0601_0008 >> 2), WA0 ; (we'll set WA0 & CT1 then DMA!)
    // Actually pack cleanly in 11 words:
    let _ = i7;
    [
        i0,
        i1,
        i2,
        i3,
        i4,
        i5,
        i6,
        (1 << 12) | (13 << 8),                              // 7: MOV #0, CT1
        i8,                                                 // 8: MOV ALL, MC1 (MD1[0] = 4200)
        (0b10 << 30) | (7 << 26) | (0x0601_0008 >> 2),      // 9: MVI #0x01804002, WA0
        // We need CT1=0 before DMA! Put CT1 reset + DMA + ENDI via separate 13-word fn below.
        (0b1111 << 28) | (1 << 27),                         // 10: ENDI
    ]
}

/// Full 12-word SCU DSP smoke program including `CT1 = 0`, `DMAH RAM->D0 MD1, #1`, and `ENDI`.
pub fn build_smoke_scu_dsp_program_full() -> [u32; 12] {
    [
        (0b10 << 30) | (4 << 26) | 100,                     // 0: MVI #100, RX
        (1 << 12) | (12 << 8),                              // 1: MOV #0, CT0
        (0b10 << 30) | 42,                                  // 2: MVI #42, MC0 (MD0[0] = 42)
        (1 << 12) | (12 << 8),                              // 3: MOV #0, CT0
        1 << 19,                                            // 4: MOV M0, Y (RY = 42)
        (2 << 23) | (1 << 17),                              // 5: MOV MUL, P ; CLR A (P = 4200)
        (6 << 26) | (2 << 17),                              // 6: AD2 ; MOV ALU, A (AC = 4200)
        (1 << 12) | (13 << 8),                              // 7: MOV #0, CT1
        (3 << 12) | (1 << 8) | 9,                           // 8: MOV ALL, MC1 (MD1[0] = 4200)
        (0b10 << 30) | (7 << 26) | (0x0601_0008 >> 2),      // 9: MVI #(0x0601_0008>>2), WA0
        (1 << 12) | (13 << 8),                              // 10: MOV #0, CT1
        // Wait: we want DMA then ENDI! Let's return Vec<u32> of 13 words below.
        (0b1100 << 28) | (1 << 15) | (1 << 14) | (1 << 12) | (1 << 8) | 1,
    ]
}

/// Complete 13-word SCU DSP smoke program: computes `100 * 42 = 4200`, writes it via `DMA D0`
/// to `0x0601_0008`, and terminates with `ENDI` raising `SCU_IRQ::DSP_END`.
pub fn smoke_scu_dsp_words() -> [u32; 13] {
    let head = build_smoke_scu_dsp_program_full();
    let mut out = [0u32; 13];
    out[..12].copy_from_slice(&head);
    out[12] = (0b1111 << 28) | (1 << 27); // 12: ENDI
    out
}

/// Clean-room Motorola 68EC000 sound driver (loaded at SCSP Sound RAM `0x000100`, with SSP/PC
/// vectors at `0x000000` and 64-sample looping waveform at `0x001000`).
/// Sets `MVOL=15`, configures Slot 0 16-bit PCM looping tone (`KYONEX|KYONB|LPCTL=1`), and
/// increments a heartbeat counter at Sound RAM `0x000800`.
pub fn build_smoke_m68k_sound_driver() -> Vec<u16> {
    // Runs at 68k PC = 0x000100:
    //   MOVE.W #$000F, ($100400).L   ; MVOL = 15 (0 dB)
    //   MOVE.W #$1000, ($100002).L   ; Slot 0 SA_LO = 0x1000
    //   MOVE.W #$0000, ($100004).L   ; Slot 0 LSA = 0
    //   MOVE.W #$0040, ($100006).L   ; Slot 0 LEA = 64 samples
    //   MOVE.W #$001F, ($100008).L   ; Slot 0 AR = 31 (instant attack)
    //   MOVE.W #$001F, ($10000A).L   ; Slot 0 DL = 0, RR = 31
    //   MOVE.W #$0000, ($10000C).L   ; Slot 0 TL = 0 (max volume)
    //   MOVE.W #$0000, ($100010).L   ; Slot 0 OCT = 0, FNS = 0 (~689 Hz!)
    //   MOVE.W #$E000, ($100016).L   ; Slot 0 DISDL = 7, DIPAN = 0 (center)
    //   MOVE.W #$1820, ($100000).L   ; Slot 0 KYONEX | KYONB | LPCTL=1 (Normal loop)
    // loop:
    //   ADDQ.L #1, ($0800).W         ; increment Sound RAM heartbeat
    //   BRA.S  -6                    ; loop forever
    vec![
        0x33FC, 0x000F, 0x0010, 0x0400, // MOVE.W #$000F, $100400.L
        0x33FC, 0x1000, 0x0010, 0x0002, // MOVE.W #$1000, $100002.L
        0x33FC, 0x0000, 0x0010, 0x0004, // MOVE.W #$0000, $100004.L
        0x33FC, 0x0040, 0x0010, 0x0006, // MOVE.W #$0040, $100006.L
        0x33FC, 0x001F, 0x0010, 0x0008, // MOVE.W #$001F, $100008.L
        0x33FC, 0x001F, 0x0010, 0x000A, // MOVE.W #$001F, $10000A.L
        0x33FC, 0x0000, 0x0010, 0x000C, // MOVE.W #$0000, $10000C.L
        0x33FC, 0x0000, 0x0010, 0x0010, // MOVE.W #$0000, $100010.L
        0x33FC, 0xE000, 0x0010, 0x0016, // MOVE.W #$E000, $100016.L
        0x33FC, 0x1820, 0x0010, 0x0000, // MOVE.W #$1820, $100000.L
        0x52B8, 0x0800,                 // ADDQ.L #1, ($0800).W
        0x60FA,                         // BRA.S -6 (back to ADDQ.L)
    ]
}

/// Builds the complete clean-room Sega Saturn `BuiltInSmoke` binary loaded at `0x0600_4000`.
///
/// Exercises every Saturn subsystem deterministically on every frame:
/// 1. Dual SH-2 (`Master` + `Slave` woken via SMPC `SSHON` & synced via `MINIT`/`SINIT` `FTI`)
/// 2. `14.3 MHz` SCU DSP (`MUL` + `AD2` + `DMA D0` -> WRAM-H + `ENDI` IRQ)
/// 3. VDP1 distorted textured quad + Gouraud shading + mesh transparency + Virtual RTT (`WGP1`)
/// 4. VDP2 `NBG0` + `RBG0` rotation + Color Calculation + Color Offset
/// 5. Reused Motorola 68EC000 (`SNDON`) + SCSP PCM synthesis producing live stereo audio
/// 6. SMPC `INTBACK` reading 6-button / 3D Control Pad (`LX/LY/LT/RT`) input
pub fn build_synthetic_smoke_bin() -> Vec<u8> {
    let mut bin = vec![0u8; 0x2200]; // covers 0x0600_4000..0x0600_61FF

    // ---- 1. Slave SH-2 Task Routine at 0x0600_6000 (offset 0x2000 in bin) ----
    // Polls on-chip FRT FTCSR (0xFFFF_FE11) bit 7 (ICF set by Master MINIT pulse):
    //   clear ICF -> increment SLAVE_TICKS (0x2601_0004) -> pulse SINIT (0x2180_0000) -> loop!
    let mut slave = Sh2Asm::new(smoke_addr::SLAVE_CODE);
    slave.mov_l_const(1, 0xFFFF_FE11); // R1 = FRT FTCSR
    slave.mov_l_const(2, smoke_addr::SLAVE_TICKS); // R2 = SLAVE_TICKS
    slave.mov_l_const(3, 0x2180_0000); // R3 = SINIT (Master FTI trigger)
    let poll_idx = slave.cur_idx();
    slave.ld_b(1, 0); // R0 = FTCSR
    slave.tst_imm_r0(0x80); // T = 1 if ICF == 0
    slave.bt_to(poll_idx); // keep polling while ICF == 0
    // Clear ICF (write 0x00 to FTCSR)
    slave.mov_imm(0, 0);
    slave.st_b(0, 1);
    // Increment SLAVE_TICKS
    slave.ld_l(2, 4);
    slave.add_imm(4, 1);
    slave.st_l(4, 2);
    // Pulse SINIT -> triggers Master SH-2 FRT FTI!
    slave.st_w(0, 3);
    slave.bra_to(poll_idx);
    slave.nop();
    let slave_bytes = slave.finish();
    bin[0x2000..0x2000 + slave_bytes.len()].copy_from_slice(&slave_bytes);

    // ---- 2. Master VBlank-In SCU ISR at 0x0600_6100 (offset 0x2100) ----
    let mut vbl_isr = Sh2Asm::new(smoke_addr::VBLANK_ISR);
    vbl_isr.push_l(0, 15);
    vbl_isr.push_l(1, 15);
    vbl_isr.mov_l_const(0, smoke_addr::VBLANK_FLAG);
    vbl_isr.mov_imm(1, 1);
    vbl_isr.st_l(1, 0);
    vbl_isr.pop_l(15, 1);
    vbl_isr.pop_l(15, 0);
    vbl_isr.rte();
    vbl_isr.nop();
    let vbl_bytes = vbl_isr.finish();
    bin[0x2100..0x2100 + vbl_bytes.len()].copy_from_slice(&vbl_bytes);

    // ---- 3. Master SCU DSP-End ISR at 0x0600_6140 (offset 0x2140) ----
    let mut dsp_isr = Sh2Asm::new(smoke_addr::DSP_ISR);
    dsp_isr.push_l(0, 15);
    dsp_isr.push_l(1, 15);
    dsp_isr.mov_l_const(0, smoke_addr::DSP_IRQ_COUNT);
    dsp_isr.ld_l(0, 1);
    dsp_isr.add_imm(1, 1);
    dsp_isr.st_l(1, 0);
    dsp_isr.pop_l(15, 1);
    dsp_isr.pop_l(15, 0);
    dsp_isr.rte();
    dsp_isr.nop();
    let dsp_isr_bytes = dsp_isr.finish();
    bin[0x2140..0x2140 + dsp_isr_bytes.len()].copy_from_slice(&dsp_isr_bytes);

    // ---- 4. Master SH-2 Main Program at 0x0600_4000 (offset 0x0000) ----
    let mut m = Sh2Asm::new(SATURN_BOOT_ENTRY_PC);

    // Install VBlank-In (vec 0x40 -> 0x0600_0100) and DSP-End (vec 0x45 -> 0x0600_0114) ISRs
    m.write32(0x2600_0100, smoke_addr::VBLANK_ISR);
    m.write32(0x2600_0114, smoke_addr::DSP_ISR);
    // Unmask SCU VBLANK_IN (bit 0) + DSP_END (bit 5) => IMS = 0xFFFF_FFDE
    m.write32(0x25FE_00A0, 0xFFFF_FFDE);
    // Lower Master SH-2 SR.IMASK to 0 so SCU IRQs deliver immediately
    m.mov_imm(0, 0);
    m.ldc_sr(0);

    // ---- Setup VDP2 CRAM, Tiles, NBG0, RBG0, Color Calc & Color Offset ----
    m.write16(0x25F8_000E, 0x0000); // RAMCTL: 1024-color RGB555 CRAM
    // CRAM palette entries 0..6
    m.write16(0x25F0_0000, rgb555(2, 4, 10));
    m.write16(0x25F0_0002, rgb555(4, 10, 22));
    m.write16(0x25F0_0004, rgb555(6, 24, 30));
    m.write16(0x25F0_0006, rgb555(31, 22, 6));
    m.write16(0x25F0_0008, rgb555(28, 8, 24));
    m.write16(0x25F0_000A, rgb555(6, 28, 14));
    // Back screen single RGB555 color at VDP2 VRAM 0x0000
    m.write16(0x25E0_0000, rgb555(2, 4, 11));
    m.write16(0x25F8_00AC, 0x0000); // BKTAU
    m.write16(0x25F8_00AE, 0x0000); // BKTAL

    m.flush_literal_pool();

    // Populate VDP2 16-color 8x8 tile 1 (at VRAM 0x02020) and tile 2 (at VRAM 0x02040)
    // Tile 1: bordered cyan/blue pattern (8 rows × 4 bytes = 32 bytes)
    m.mov_l_const(2, 0x25E0_2020);
    m.mov_l_const(3, 0x2222_2222);
    m.mov_l_const(4, 0x2111_1112);
    m.st_l(3, 2);
    m.st_l_disp(4, 2, 1);
    m.st_l_disp(4, 2, 2);
    m.st_l_disp(4, 2, 3);
    m.st_l_disp(4, 2, 4);
    m.st_l_disp(4, 2, 5);
    m.st_l_disp(4, 2, 6);
    m.st_l_disp(3, 2, 7);

    // Tile 2 (at VRAM 0x02040): checkerboard amber/emerald for RBG0 floor!
    m.mov_l_const(2, 0x25E0_2040);
    m.mov_l_const(3, 0x3333_5555);
    m.mov_l_const(4, 0x5555_3333);
    m.st_l(3, 2);
    m.st_l_disp(3, 2, 1);
    m.st_l_disp(3, 2, 2);
    m.st_l_disp(3, 2, 3);
    m.st_l_disp(4, 2, 4);
    m.st_l_disp(4, 2, 5);
    m.st_l_disp(4, 2, 6);
    m.st_l_disp(4, 2, 7);

    // Fill NBG0 map (VRAM 0x04000, 64 entries) with tile 1 (char_num = 0x0101 -> 0x2020/32)
    m.mov_l_const(2, 0x25E0_4000);
    m.mov_l_const(3, 0x0101_0101);
    m.mov_imm(4, 64);
    let fill_nbg0 = m.cur_idx();
    m.st_l(3, 2);
    m.add_imm(2, 4);
    m.add_imm(4, -1);
    m.tst_reg(4, 4);
    m.bf_to(fill_nbg0);

    // Fill RBG0 map (VRAM 0x06000, 64 entries) with tile 2 (char_num = 0x0102 -> 0x2040/32)
    m.mov_l_const(2, 0x25E0_6000);
    m.mov_l_const(3, 0x0102_0102);
    m.mov_imm(4, 64);
    let fill_rbg0 = m.cur_idx();
    m.st_l(3, 2);
    m.add_imm(2, 4);
    m.add_imm(4, -1);
    m.tst_reg(4, 4);
    m.bf_to(fill_rbg0);

    m.flush_literal_pool();

    // Write VDP2 Rotation Parameter Table RA at VRAM 0x08000 (96 bytes):
    //   dxst = 0, dyst = 1.0 (0x0001_0000), dx = 1.0, dy = 0
    //   mat_a = 0.875 (0x0000_E000), mat_b = -0.25 (0xFFFF_C000), mat_d = 0.25 (0x0000_4000), mat_e = 0.875
    m.write32(0x25E0_8000, 0x0000_0000); // XST
    m.write32(0x25E0_8004, 0x0000_0000); // YST
    m.write32(0x25E0_800C, 0x0000_0000); // DXST
    m.write32(0x25E0_8010, 0x0001_0000); // DYST = 1.0
    m.write32(0x25E0_8014, 0x0001_0000); // DX = 1.0
    m.write32(0x25E0_8018, 0x0000_0000); // DY = 0.0
    m.write32(0x25E0_801C, 0x0000_E000); // MAT A
    m.write32(0x25E0_8020, 0xFFFF_C000); // MAT B
    m.write32(0x25E0_8028, 0x0000_4000); // MAT D
    m.write32(0x25E0_802C, 0x0000_E000); // MAT E

    // VDP2 layer registers: NBG0 + RBG0 + Color Calc + Color Offset + Sprite Priority 6
    m.write16(0x25F8_0028, 0x0000); // CHCTLA (NBG0 16-color 8x8 cell)
    m.write16(0x25F8_002A, 0x0000); // CHCTLB (RBG0 16-color 8x8 cell)
    m.write16(0x25F8_0030, 0x8000); // PNCN0 (1-word pattern name)
    m.write16(0x25F8_0038, 0x8000); // PNCR  (1-word pattern name)
    m.write16(0x25F8_0040, 0x0202); // MPABN0 (plane at 0x04000)
    m.write16(0x25F8_0042, 0x0202); // MPCDN0
    m.write16(0x25F8_0050, 0x0303); // MPABRA (RBG0 plane at 0x06000)
    m.write16(0x25F8_0052, 0x0303); // MPCDRA
    m.write16(0x25F8_00B0, 0x0000); // RPMD (Param A)
    m.write16(0x25F8_00BC, 0x0000); // RPTAU
    m.write16(0x25F8_00BE, 0x4000); // RPTAL (0x4000 << 1 = 0x08000)
    m.write16(0x25F8_00E0, 0x0020); // SPCTL: SPCLMD=1 (RGB555 sprites enabled!), Type 0
    m.write16(0x25F8_00F0, 0x0606); // PRISA (Sprite prio 0/1 = 6)
    m.write16(0x25F8_00F2, 0x0606); // PRISB (Sprite prio 2/3 = 6)
    m.write16(0x25F8_00F8, 0x0003); // PRINA (NBG0 prio 3)
    m.write16(0x25F8_00FC, 0x0002); // PRIR  (RBG0 prio 2)
    m.write16(0x25F8_00EC, 0x0041); // CCCTL (NBG0 + Sprite color calc)
    m.write16(0x25F8_0108, 0x0008); // CCRNA (NBG0 ratio 8)
    m.write16(0x25F8_0110, 0x0001); // CLOFEN (Color Offset A on NBG0)
    m.write16(0x25F8_0114, 0x0004); // COAR (+4)
    m.write16(0x25F8_0116, 0x0002); // COAG (+2)
    m.write16(0x25F8_0118, 0x0008); // COAB (+8)
    m.write16(0x25F8_0020, 0x0011); // BGON (NBG0 | RBG0)
    m.write16(0x25F8_0000, 0x8000); // TVMD (DISP=1, 320x224)

    m.flush_literal_pool();

    // ---- Setup VDP1 16x16 RGB555 Texture (VRAM 0x2000) & Gouraud Table (VRAM 0x3000) ----
    m.mov_l_const(2, 0x25C0_2000);
    m.mov_l_const(3, ((u32::from(rgb555(30, 26, 8))) << 16) | u32::from(rgb555(8, 28, 30)));
    m.mov_imm(4, 127); // 128 dwords = 256 pixels = 16x16 RGB555
    m.add_imm(4, 1);
    let fill_tex = m.cur_idx();
    m.st_l(3, 2);
    m.add_imm(2, 4);
    m.add_imm(4, -1);
    m.tst_reg(4, 4);
    m.bf_to(fill_tex);

    // Gouraud table at VDP1 VRAM 0x3000 (4 corners)
    m.write32(0x25C0_3000, 0x4A52_7E10);
    m.write32(0x25C0_3004, 0x03DF_7C1F);

    // VDP1 registers: 16bpp, auto-swap on VBlank, clear rect 320x224
    m.write16(0x25D0_0000, 0x0000); // TVMR
    m.write16(0x25D0_0002, 0x0000); // FBCR (auto swap)
    m.write16(0x25D0_0006, 0x0000); // EWDR (transparent)
    m.write16(0x25D0_0008, 0x0000); // EWLR
    m.write16(0x25D0_000A, (40 << 9) | 223); // EWRR

    m.flush_literal_pool();

    // ---- Load SCU DSP Microcode (13 words computing 100*42 -> DMA D0 -> WRAM-H + ENDI) ----
    m.write32(0x25FE_0080, 0x0000_8000); // PPAF: LE=1, PC=0, EX=0
    for &w in &smoke_scu_dsp_words() {
        m.write32(0x25FE_0084, w); // PPD
    }

    m.flush_literal_pool();

    // ---- Load 68EC000 Sound Driver + 64-Sample Waveform into SCSP Sound RAM (`0x25A0_0000`) ----
    m.write32(0x25A0_0000, 0x0000_2000); // 68k Reset SSP
    m.write32(0x25A0_0004, 0x0000_0100); // 68k Reset PC
    // Write 64-sample looping square/triangle PCM wave at Sound RAM 0x1000
    m.mov_l_const(2, 0x25A0_1000);
    m.mov_l_const(3, 0x3800_3800);
    m.mov_imm(4, 16);
    let wave_pos = m.cur_idx();
    m.st_l(3, 2);
    m.add_imm(2, 4);
    m.add_imm(4, -1);
    m.tst_reg(4, 4);
    m.bf_to(wave_pos);
    m.mov_l_const(3, 0xC800_C800);
    m.mov_imm(4, 16);
    let wave_neg = m.cur_idx();
    m.st_l(3, 2);
    m.add_imm(2, 4);
    m.add_imm(4, -1);
    m.tst_reg(4, 4);
    m.bf_to(wave_neg);

    let m68k_words = build_smoke_m68k_sound_driver();
    for (i, &w) in m68k_words.iter().enumerate() {
        m.write16(0x25A0_0100 + (i as u32) * 2, w);
    }
    // Issue SMPC SNDON (0x06) to release 68EC000!
    m.write8(0x2010_001F, 0x06);

    // ---- Start Slave SH-2 via Official Mailbox `0x2600_0250` + SMPC `SSHON` (`0x02`) ----
    m.write32(0x2600_0250, smoke_addr::SLAVE_CODE);
    m.write8(0x2010_001F, 0x02); // SSHON

    m.flush_literal_pool();

    // ========================================================================
    // Per-Frame Main Loop (`frame_loop`)
    // ========================================================================
    let frame_loop = m.cur_idx();

    // 1. Increment FRAME_COUNT (R8 holds current frame count)
    m.mov_l_const(2, smoke_addr::FRAME_COUNT);
    m.ld_l(2, 8);
    m.add_imm(8, 1);
    m.st_l(8, 2);

    // 2. Poll SMPC INTBACK (peripheral-only: IREG0=0x00, IREG1=0x0A, IREG2=0xF0, COMREG=0x10)
    m.write8(0x2010_0001, 0x00);
    m.write8(0x2010_0003, 0x0A);
    m.write8(0x2010_0005, 0xF0);
    m.write8(0x2010_001F, 0x10); // INTBACK

    // Pack OREG[0..=3] into LAST_PAD_LO and OREG[4..=7] into LAST_PAD_HI (3D Pad LX/LY/RT/LT!)
    m.mov_l_const(5, 0x2010_0021); // OREG0
    // Build word 0: (OREG0<<24)|(OREG1<<16)|(OREG2<<8)|OREG3
    m.ld_b(5, 6);
    m.extu_b(6, 6);
    m.shll8(6);
    m.add_imm(5, 2);
    m.ld_b(5, 0);
    m.extu_b(0, 0);
    m.or_reg(0, 6);
    m.shll8(6);
    m.add_imm(5, 2);
    m.ld_b(5, 0);
    m.extu_b(0, 0);
    m.or_reg(0, 6);
    m.shll8(6);
    m.add_imm(5, 2);
    m.ld_b(5, 0);
    m.extu_b(0, 0);
    m.or_reg(0, 6);
    m.mov_l_const(2, smoke_addr::LAST_PAD_LO);
    m.st_l(6, 2);

    // Build word 1: (OREG4<<24)|(OREG5<<16)|(OREG6<<8)|OREG7 (3D Pad X, Y, Rtrig, Ltrig)
    m.add_imm(5, 2);
    m.ld_b(5, 7);
    m.extu_b(7, 7); // R9 = analog_x (OREG4)
    m.mov_reg(7, 9);
    m.shll8(7);
    m.add_imm(5, 2);
    m.ld_b(5, 0);
    m.extu_b(0, 0); // R10 = analog_y (OREG5)
    m.mov_reg(0, 10);
    m.or_reg(0, 7);
    m.shll8(7);
    m.add_imm(5, 2);
    m.ld_b(5, 0);
    m.extu_b(0, 0);
    m.or_reg(0, 7);
    m.shll8(7);
    m.add_imm(5, 2);
    m.ld_b(5, 0);
    m.extu_b(0, 0);
    m.or_reg(0, 7);
    m.mov_l_const(2, smoke_addr::LAST_PAD_HI);
    m.st_l(7, 2);

    m.flush_literal_pool();

    // 3. Compute animated Local Coordinate X = 128 + ((frame & 31) * 2) + ((LX - 128) >> 2)
    //    (in Standard6Btn mode OREG4=0xF1; check OREG1==0x16 before adding analog stick!)
    m.mov_reg(8, 11);
    m.mov_imm(0, 31);
    m.and_reg(0, 11); // frame & 31
    m.add_reg(11, 11); // * 2
    m.add_imm(11, 120); // base X ~ 120..182

    // If OREG1 == 0x16 (3D Pad), add (LX - 128) >> 2 into R11!
    m.mov_l_const(5, 0x2010_0023); // OREG1 (dev_id)
    m.ld_b(5, 0);
    m.extu_b(0, 0);
    m.mov_imm(1, 0x16);
    m.sub_reg(1, 0);
    m.tst_reg(0, 0);
    let skip_3d = m.cur_idx();
    m.emit(0x8B00); // BF skip_3d (patched below)
    m.mov_imm(1, -128);
    m.add_reg(1, 9); // LX - 128
    m.shar(9);
    m.shar(9); // >> 2
    m.add_reg(9, 11);
    let after_3d = m.cur_idx();
    let bf_disp = (after_3d as isize) - (skip_3d as isize + 2);
    m.code[skip_3d] = 0x8B00 | ((bf_disp as i8) as u8 as u16);

    // 4. Write VDP1 Command Table at 0x25C0_0000:
    //    Cmd 0 (0x00): System Clip (319, 223)
    m.write16(0x25C0_0000, 0x0009);
    m.write16(0x25C0_0014, 319);
    m.write16(0x25C0_0016, 223);
    //    Cmd 1 (0x20): Local Coord (R11, 96)
    m.write16(0x25C0_0020, 0x000A);
    m.mov_l_const(2, 0x25C0_002C);
    m.st_w(11, 2); // XA = animated X
    m.write16(0x25C0_002E, 96); // YA = 96

    //    Cmd 2 (0x40): Distorted Textured Sprite (COMM=2) with Gouraud shading!
    m.write16(0x25C0_0040, 0x0002); // Distorted sprite
    m.write16(0x25C0_0044, 0x00EC); // CMDPMOD: RGB555 (CM=5) + Gouraud (CC=4) + SPD + ECD
    m.write16(0x25C0_0048, 0x0400); // CMDSRCA: 0x2000 >> 3
    m.write16(0x25C0_004A, 0x0210); // CMDSIZE: 16x16
    m.write16(0x25C0_004C, (-36i16) as u16); // XA
    m.write16(0x25C0_004E, (-32i16) as u16); // YA
    m.write16(0x25C0_0050, 32); // XB
    m.write16(0x25C0_0052, (-40i16) as u16); // YB
    m.write16(0x25C0_0054, 44); // XC
    m.write16(0x25C0_0056, 36); // YC
    m.write16(0x25C0_0058, (-28i16) as u16); // XD
    m.write16(0x25C0_005A, 32); // YD
    m.write16(0x25C0_005C, 0x0600); // CMDGRDA: 0x3000 >> 3

    m.flush_literal_pool();

    //    Cmd 3 (0x60): Mesh Transparent Polygon (COMM=4, CMDPMOD.MESH = 0x0100)
    m.write16(0x25C0_0060, 0x0004); // Non-textured Polygon
    m.write16(0x25C0_0064, 0x01C0); // CMDPMOD: MESH=1 + ECD + SPD
    m.write16(0x25C0_0066, rgb555(28, 12, 30)); // CMDCOLR
    m.write16(0x25C0_006C, 16); // XA
    m.write16(0x25C0_006E, 10); // YA
    m.write16(0x25C0_0070, 68); // XB
    m.write16(0x25C0_0072, 10); // YB
    m.write16(0x25C0_0074, 68); // XC
    m.write16(0x25C0_0076, 56); // YC
    m.write16(0x25C0_0078, 16); // XD
    m.write16(0x25C0_007A, 56); // YD

    //    Cmd 4 (0x80): End Command (0x8000)
    m.write16(0x25C0_0080, 0x8000);

    //    Trigger VDP1 Immediate Draw (PTMR = 1)
    m.write16(0x25D0_0004, 0x0001);

    // 5. Animate VDP2 NBG0 horizontal scroll (`SCXIN0 = frame`)
    m.mov_l_const(2, 0x25F8_0070);
    m.st_w(8, 2);

    // 6. Pulse MINIT (`0x2100_0000`) -> triggers Slave SH-2 FRT FTI!
    m.write16(0x2100_0000, 0x0000);

    // 7. Start SCU DSP execution (`PPAF = 0x0001_8000` => LE=1, PC=0, EX=1)
    m.write32(0x25FE_0080, 0x0001_8000);

    // 8. Mirror 68EC000 SCSP heartbeat (`0x25A0_0800`) into WRAM-H `M68K_HEARTBEAT`
    m.mov_l_const(2, 0x25A0_0800);
    m.ld_l(2, 0);
    m.mov_l_const(3, smoke_addr::M68K_HEARTBEAT);
    m.st_l(0, 3);

    // 9. Wait for next VBlank-In SCU IRQ using O(1) SH-2 `SLEEP`!
    m.mov_l_const(2, smoke_addr::VBLANK_FLAG);
    m.mov_imm(0, 0);
    m.st_l(0, 2);
    let wait_vbl = m.cur_idx();
    m.sleep();
    m.ld_l(2, 0);
    m.tst_reg(0, 0);
    m.bt_to(wait_vbl);
    m.bra_to(frame_loop);
    m.nop();

    let master_bytes = m.finish();
    assert!(
        master_bytes.len() <= 0x2000,
        "BuiltInSmoke master code ({}) exceeded 8 KiB",
        master_bytes.len()
    );
    bin[..master_bytes.len()].copy_from_slice(&master_bytes);
    bin
}
