// SPDX-License-Identifier: MIT
//! Complete clean-room HLE MS-DOS 6.22 Kernel & Memory/CD-ROM Extenders (`#![forbid(unsafe_code)]`):
//! - **DOS Kernel (`INT 20h`, `INT 21h`, `INT 27h`)**:
//!   PSP (`256 B`) setup, `.COM` & **MZ `.EXE`** binary loader with relocation table patching,
//!   Conventional RAM MCB allocator (`48h`/`49h`/`4Ah`), Console I/O (`01h`..`0Ch`),
//!   Emulated `C:\` FAT VFS + ISO-9660 `D:\` file/directory services (`0Eh`/`19h`/`1Ah`/`2Fh`/
//!   `3Bh`..`47h`/`4Eh`/`4Fh`/`56h`/`57h`), Interrupt Vectors (`25h`/`35h`), Date/Time, Version.
//! - **Microsoft Mouse Driver (`INT 33h`)**: Full cursor, buttons, press/release counters,
//!   min/max range, and relative mickeys (`00h`..`21h`).
//! - **EMS 4.0 (`INT 67h`)**: `64 KiB` Page Frame at `$D0000..=$DFFFF` (`4 × 16 KiB` pages)
//!   backed by Extended RAM (`40h`..`58h`).
//! - **XMS 3.0 (`INT 2Fh AX=4300h/4310h` + far-call stub)**: A20 control, HMA, EMB alloc/free/
//!   lock/move (`00h`..`8Fh`).
//! - **DPMI 0.9 (`INT 2Fh AX=1687h` + Real->32-bit PM Switch + `INT 31h` via `on_pm_int`/`on_pm_trap`)**:
//!   GDT/LDT/IDT builder, LDT descriptor ops (`0000h..000Ch`), DOS block ops (`0100h..0102h`),
//!   Real-mode interrupt simulation (`0300h`), Extended memory alloc (`0500h..0503h`),
//!   and Physical Address Mapping (`0800h`, mapping SVGA VBE LFB `0xE000_0000` cleanly!).
//! - **MSCDEX (`INT 2Fh AX=15xxh`)**: Drive detect, version `2.23`, absolute sector read (`1508h`),
//!   and CD-DA Audio Play/Stop/Resume device driver requests (`1510h`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{TrackMode, USER_DATA_SIZE};
use wasmulator_cpu_x86::{cr0, eflags, reg, seg, SegmentReg, SystemSegReg, X86Bus, X86State};

use crate::bus::DosBus;
use crate::chipset::to_bcd;
use crate::hle_bios::{
    bda_kbd_clear, bda_kbd_peek, bda_kbd_pop, bios_teletype_char, handle_int_10, handle_int_13,
    handle_int_14, handle_int_15, handle_int_16, handle_int_1a, reg8, set_iret_cf, stub_off,
    write_ivt, HLE_BIOS_SEG,
};

/// Base segment of the DOS Environment MCB (`0x0F00` -> phys `0x0F000`, `512 B` below first PSP).
pub const DOS_ENV_MCB_SEG: u16 = 0x0F00;
/// Size of the DOS Environment MCB in paragraphs (`32 × 16 = 512 B`).
pub const DOS_ENV_MCB_PARAS: u16 = 0x0020;

/// Base segment of user program PSP & MCB pool (`0x1000` -> phys `0x10000`, `576 KiB` free below `0xA000`).
pub const DOS_FIRST_PSP_SEG: u16 = 0x1000;
/// End of conventional RAM in paragraphs (`640 KiB = 0xA000` paragraphs).
pub const DOS_CONV_END_PARA: u16 = 0xA000;
/// Physical address of DPMI GDT/IDT/LDT descriptor tables inside reserved `$E0000..=$EFFFF` scratch.
pub const DPMI_GDT_PHYS: u32 = 0x000E_0000;
pub const DPMI_IDT_PHYS: u32 = 0x000E_1000;
pub const DPMI_LDT_PHYS: u32 = 0x000E_2000;
/// EMS 4.0 64 KiB page frame segment (`$D0000..=$DFFFF`).
pub const EMS_PAGE_FRAME_SEG: u16 = 0xD000;
/// EMS 4.0 logical page size (`16 KiB`).
pub const EMS_PAGE_BYTES: usize = 16 * 1024;
/// Offset in Extended RAM where EMS 4.0 logical pages begin (`0`, up to `4 MiB` = 256 pages).
pub const EMS_EXT_POOL_BASE: usize = 0x0000_0000;
/// Offset in Extended RAM where XMS 3.0 & DPMI blocks begin (`1 MiB` into ext_ram -> phys `2 MiB`).
pub const XMS_DPMI_EXT_BASE: usize = 0x0010_0000;

/// Open DOS file handle entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosOpenFile {
    pub path: String,
    pub pos: usize,
    pub is_cdrom: bool,
    pub cdrom_data: Option<Vec<u8>>,
}

/// Conventional memory MCB allocation entry (paragraph-aligned).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosMemBlock {
    pub start_seg: u16,
    pub paragraphs: u16,
    pub owner_psp: u16,
}

/// EMS 4.0 handle allocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmsHandle {
    pub pages: Vec<u16>,
    pub name: [u8; 8],
}

/// XMS 3.0 Extended Memory Block (EMB) allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct XmsBlock {
    pub ext_offset: usize,
    pub size_bytes: usize,
    pub lock_count: u8,
}

/// DPMI 0.9 memory block allocation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DpmiMemBlock {
    pub phys_base: u32,
    pub size_bytes: u32,
}

/// Complete serializable HLE MS-DOS Kernel + EMS/XMS/DPMI/MSCDEX state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DosKernelState {
    pub psp_seg: u16,
    pub current_drive: u8, // 0=A:, 1=B:, 2=C:, 3=D:
    pub cwd: String,
    pub dta_seg: u16,
    pub dta_off: u16,
    pub last_exit_code: u8,
    pub terminated: bool,
    pub alloc_strategy: u8,
    pub mem_blocks: Vec<DosMemBlock>,
    /// Emulated `C:\` FAT Virtual File System (uppercase filename -> bytes).
    pub vfs_files: BTreeMap<String, Vec<u8>>,
    pub open_files: BTreeMap<u16, DosOpenFile>,
    pub next_handle: u16,
    pub find_matches: Vec<String>,
    pub find_cursor: usize,

    // EMS 4.0
    pub ems_total_pages: u16,
    pub ems_handles: BTreeMap<u16, EmsHandle>,
    pub ems_next_handle: u16,
    /// Active mapping of the 4×16 KiB physical pages at `$D0000..=$DFFFF` (`Option<ext_page_idx>`).
    pub ems_frame_map: [Option<u16>; 4],
    pub ems_saved_map: [Option<u16>; 4],
    pub ems_next_phys_page: u16,
    /// Per-physical-page allocation bitset preventing live-page aliasing after `AH=45h` free (`DOS-16`).
    #[serde(default)]
    pub ems_page_used: Vec<bool>,

    // XMS 3.0
    pub xms_hma_allocated: bool,
    pub xms_a20_count: u16,
    pub xms_blocks: BTreeMap<u16, XmsBlock>,
    pub xms_next_handle: u16,
    pub ext_alloc_cursor: usize,
    /// Sorted, coalesced free `(offset, len)` ranges inside Extended RAM shared by XMS & DPMI (`DOS-16`).
    #[serde(default)]
    pub ext_free_ranges: Vec<(usize, usize)>,

    // DPMI 0.9
    pub dpmi_active: bool,
    pub dpmi_32bit: bool,
    pub dpmi_ldt_next_idx: u16,
    pub dpmi_mem_blocks: BTreeMap<u32, DpmiMemBlock>,
    pub dpmi_next_mem_handle: u32,
    pub dpmi_pm_vectors: Vec<(u16, u32)>,
    /// 256-bit bitset of PM interrupt vectors explicitly hooked by the DPMI client (`DOS-06`).
    #[serde(default)]
    pub dpmi_pm_hooked: [u64; 4],
    /// Guard flag set during DPMI `AX=0300h` so `set_iret_cf`/`set_iret_zf` never touch IVT `[0000:0004]`.
    #[serde(default)]
    pub in_dpmi_rm_sim: bool,
}

impl Default for DosKernelState {
    fn default() -> Self {
        Self::new()
    }
}

impl DosKernelState {
    pub fn new() -> Self {
        Self {
            psp_seg: DOS_FIRST_PSP_SEG,
            current_drive: 2, // C:
            cwd: String::new(),
            dta_seg: DOS_FIRST_PSP_SEG,
            dta_off: 0x0080,
            last_exit_code: 0,
            terminated: false,
            alloc_strategy: 0,
            mem_blocks: Vec::new(),
            vfs_files: BTreeMap::new(),
            open_files: BTreeMap::new(),
            next_handle: 5, // 0..4 = stdin/stdout/stderr/stdaux/stdprn
            find_matches: Vec::new(),
            find_cursor: 0,
            ems_total_pages: 0,
            ems_handles: BTreeMap::new(),
            ems_next_handle: 1,
            ems_frame_map: [None; 4],
            ems_saved_map: [None; 4],
            ems_next_phys_page: 0,
            ems_page_used: Vec::new(),
            xms_hma_allocated: false,
            xms_a20_count: 0,
            xms_blocks: BTreeMap::new(),
            xms_next_handle: 1,
            ext_alloc_cursor: XMS_DPMI_EXT_BASE,
            ext_free_ranges: Vec::new(),
            dpmi_active: false,
            dpmi_32bit: false,
            dpmi_ldt_next_idx: 8,
            dpmi_mem_blocks: BTreeMap::new(),
            dpmi_next_mem_handle: 1,
            dpmi_pm_vectors: vec![(0, 0); 256],
            dpmi_pm_hooked: [0; 4],
            in_dpmi_rm_sim: false,
        }
    }

    pub fn reset_for_boot(&mut self, ext_ram_bytes: usize) {
        let saved_vfs = self.vfs_files.clone();
        *self = Self::new();
        self.vfs_files = saved_vfs;
        // Reserve up to 1 MiB (64 × 16 KiB pages) at start of ext_ram for EMS 4.0 when available
        let ems_bytes = ext_ram_bytes.min(1024 * 1024);
        self.ems_total_pages = (ems_bytes / EMS_PAGE_BYTES) as u16;
        self.ems_page_used = vec![false; usize::from(self.ems_total_pages)];
        if ext_ram_bytes > XMS_DPMI_EXT_BASE {
            self.ext_alloc_cursor = XMS_DPMI_EXT_BASE;
            self.ext_free_ranges = vec![(XMS_DPMI_EXT_BASE, ext_ram_bytes - XMS_DPMI_EXT_BASE)];
        } else {
            self.ext_alloc_cursor = ems_bytes;
            self.ext_free_ranges.clear();
        }
    }

    #[inline]
    pub fn is_dpmi_pm_vector_hooked(&self, vec: u8) -> bool {
        let word = usize::from(vec >> 6);
        (self.dpmi_pm_hooked[word] & (1u64 << (vec & 63))) != 0
    }

    #[inline]
    pub fn set_dpmi_pm_vector_hooked(&mut self, vec: u8, hooked: bool) {
        let word = usize::from(vec >> 6);
        let bit = 1u64 << (vec & 63);
        if hooked {
            self.dpmi_pm_hooked[word] |= bit;
        } else {
            self.dpmi_pm_hooked[word] &= !bit;
        }
    }

    /// Allocates a 4 KiB-aligned region from Extended RAM free ranges (first-fit, zero leaks).
    pub fn alloc_ext_ram(&mut self, bytes: usize) -> Option<(usize, usize)> {
        let aligned = (bytes.saturating_add(4095)) & !4095;
        if aligned == 0 {
            return Some((XMS_DPMI_EXT_BASE, 0));
        }
        for i in 0..self.ext_free_ranges.len() {
            let (off, len) = self.ext_free_ranges[i];
            if len >= aligned {
                if len == aligned {
                    self.ext_free_ranges.remove(i);
                } else {
                    self.ext_free_ranges[i] = (off + aligned, len - aligned);
                }
                self.ext_alloc_cursor = self.ext_alloc_cursor.max(off + aligned);
                return Some((off, aligned));
            }
        }
        None
    }

    /// Frees a 4 KiB-aligned Extended RAM region back into coalesced free ranges.
    pub fn free_ext_ram(&mut self, offset: usize, aligned_len: usize) {
        if aligned_len == 0 {
            return;
        }
        self.ext_free_ranges.push((offset, aligned_len));
        self.ext_free_ranges.sort_by_key(|&(off, _)| off);
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.ext_free_ranges.len());
        for (off, len) in self.ext_free_ranges.drain(..) {
            if let Some(last) = merged.last_mut() {
                if last.0.saturating_add(last.1) >= off {
                    let end = last.0.saturating_add(last.1).max(off.saturating_add(len));
                    last.1 = end.saturating_sub(last.0);
                    continue;
                }
            }
            merged.push((off, len));
        }
        self.ext_free_ranges = merged;
    }

    pub fn ext_ram_free_bytes(&self) -> usize {
        self.ext_free_ranges.iter().map(|&(_, len)| len).sum()
    }

    pub fn ext_ram_largest_free_bytes(&self) -> usize {
        self.ext_free_ranges
            .iter()
            .map(|&(_, len)| len)
            .max()
            .unwrap_or(0)
    }

    /// Inserts or replaces a file in the emulated `C:\` FAT VFS (normalized uppercase basename).
    pub fn vfs_insert(&mut self, name: &str, bytes: Vec<u8>) {
        let key = normalize_dos_path(name);
        self.vfs_files.insert(key, bytes);
    }

    /// Translates an EMS 4.0 page-frame offset (`0..65536` at `$D0000..=$DFFFF`) to an index in `ext_ram`.
    #[inline]
    pub fn resolve_ems_offset(&self, frame_off: usize) -> Option<usize> {
        let slot = (frame_off >> 14) & 3;
        let phys_page = self.ems_frame_map[slot]?;
        Some(EMS_EXT_POOL_BASE + usize::from(phys_page) * EMS_PAGE_BYTES + (frame_off & 0x3FFF))
    }

    /// Allocates `paragraphs` of conventional RAM below `0xA000`.
    pub fn alloc_conv_mem(&mut self, paragraphs: u16, owner_psp: u16) -> Result<u16, u16> {
        self.mem_blocks.sort_by_key(|b| b.start_seg);
        let mut cur = DOS_FIRST_PSP_SEG;
        let mut largest_free = 0u16;
        for blk in &self.mem_blocks {
            let blk_end = blk.start_seg.saturating_add(blk.paragraphs);
            if blk_end <= cur {
                continue;
            }
            let gap = blk.start_seg.saturating_sub(cur);
            if gap >= paragraphs {
                self.mem_blocks.push(DosMemBlock {
                    start_seg: cur,
                    paragraphs,
                    owner_psp,
                });
                return Ok(cur);
            }
            largest_free = largest_free.max(gap);
            cur = cur.max(blk_end);
        }
        let tail = DOS_CONV_END_PARA.saturating_sub(cur);
        if tail >= paragraphs {
            self.mem_blocks.push(DosMemBlock {
                start_seg: cur,
                paragraphs,
                owner_psp,
            });
            Ok(cur)
        } else {
            Err(largest_free.max(tail))
        }
    }

    pub fn free_conv_mem(&mut self, seg: u16) -> bool {
        let before = self.mem_blocks.len();
        self.mem_blocks.retain(|b| b.start_seg != seg);
        self.mem_blocks.len() != before
    }

    pub fn resize_conv_mem(&mut self, seg: u16, new_paras: u16) -> Result<(), u16> {
        self.mem_blocks.sort_by_key(|b| b.start_seg);
        let Some(pos) = self.mem_blocks.iter().position(|b| b.start_seg == seg) else {
            return Err(0);
        };
        let limit = if pos + 1 < self.mem_blocks.len() {
            self.mem_blocks[pos + 1].start_seg
        } else {
            DOS_CONV_END_PARA
        };
        let max_avail = limit.saturating_sub(seg);
        if new_paras <= max_avail {
            self.mem_blocks[pos].paragraphs = new_paras;
            Ok(())
        } else {
            Err(max_avail)
        }
    }
}

fn normalize_dos_path(raw: &str) -> String {
    resolve_dos_path(raw, "")
}

/// Resolves a DOS path against `cwd` when relative (no leading `\` or `/`), normalizing `.` and `..`.
fn resolve_dos_path(raw: &str, cwd: &str) -> String {
    let trimmed = raw.trim();
    let without_drive = if trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':' {
        &trimmed[2..]
    } else {
        trimmed
    };
    let is_abs = without_drive.starts_with(['\\', '/']);
    let mut parts: Vec<String> = Vec::new();
    if !is_abs && !cwd.is_empty() {
        for seg in cwd.split(['\\', '/']) {
            if !seg.is_empty() {
                parts.push(seg.to_ascii_uppercase());
            }
        }
    }
    for seg in without_drive.split(['\\', '/']) {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            parts.pop();
        } else {
            parts.push(seg.to_ascii_uppercase());
        }
    }
    parts.join("\\")
}

fn path_drive(raw: &str, default_drive: u8) -> u8 {
    let trimmed = raw.trim();
    if trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':' {
        let c = trimmed.as_bytes()[0].to_ascii_uppercase();
        if c.is_ascii_uppercase() {
            return c - b'A';
        }
    }
    default_drive
}

fn read_asciiz(bus: &DosBus, mut addr: u32, max_len: usize) -> String {
    let mut out = String::new();
    for _ in 0..max_len {
        let b = bus.peek8(addr);
        if b == 0 {
            break;
        }
        out.push(b as char);
        addr = addr.wrapping_add(1);
    }
    out
}

/// Loads a standalone `.COM` or **MZ `.EXE`** binary into Conventional RAM, builds its 256-byte
/// PSP, reserves its MCB, patches MZ relocations, and configures CPU registers for execution!
pub fn load_dos_executable(
    cpu: &mut X86State,
    bus: &mut DosBus,
    bytes: &[u8],
    cmd_tail: &str,
) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let env_seg = DOS_ENV_MCB_SEG;
    let env_phys = u32::from(env_seg) << 4;
    let psp_seg = DOS_FIRST_PSP_SEG;
    let psp_phys = u32::from(psp_seg) << 4;

    // Build MS-DOS Environment Block MCB (`PATH=C:\` + `BLASTER=A220 I5 D1 H5 T6` + program path)
    for i in 0..(u32::from(DOS_ENV_MCB_PARAS) * 16) {
        bus.write_conv_ram8(env_phys + i, 0);
    }
    let exec_name = bus
        .storage
        .exec_name
        .as_deref()
        .unwrap_or("APP.COM")
        .to_ascii_uppercase();
    let mut env_buf: Vec<u8> = Vec::with_capacity(128);
    env_buf.extend_from_slice(b"PATH=C:\\\0");
    env_buf.extend_from_slice(b"BLASTER=A220 I5 D1 H5 T6\0");
    env_buf.push(0); // End of environment variables
    env_buf.extend_from_slice(&1u16.to_le_bytes()); // Count of additional strings (DOS 3.0+)
    env_buf.extend_from_slice(b"C:\\");
    env_buf.extend_from_slice(exec_name.as_bytes());
    env_buf.push(0);
    let max_env = usize::from(DOS_ENV_MCB_PARAS) * 16;
    for (i, &b) in env_buf.iter().take(max_env).enumerate() {
        bus.write_conv_ram8(env_phys + i as u32, b);
    }

    // Build 256-byte Program Segment Prefix (PSP)
    for i in 0..256u32 {
        bus.write_conv_ram8(psp_phys + i, 0);
    }
    bus.write_conv_ram8(psp_phys, 0xCD); // INT 20h
    bus.write_conv_ram8(psp_phys + 1, 0x20);
    bus.write_conv_ram16(psp_phys + 2, DOS_CONV_END_PARA);
    bus.write_conv_ram16(psp_phys + 0x2C, env_seg); // Environment block segment!
    bus.write_conv_ram8(psp_phys + 0x50, 0xCD); // INT 21h; RETF
    bus.write_conv_ram8(psp_phys + 0x51, 0x21);
    bus.write_conv_ram8(psp_phys + 0x52, 0xCB);
    let tail_bytes = cmd_tail.as_bytes();
    let tlen = tail_bytes.len().min(126);
    bus.write_conv_ram8(psp_phys + 0x80, tlen as u8);
    for (i, &b) in tail_bytes.iter().take(tlen).enumerate() {
        bus.write_conv_ram8(psp_phys + 0x81 + i as u32, b);
    }
    bus.write_conv_ram8(psp_phys + 0x81 + tlen as u32, 0x0D);

    bus.dos.psp_seg = psp_seg;
    bus.dos.dta_seg = psp_seg;
    bus.dos.dta_off = 0x0080;
    bus.dos.terminated = false;
    bus.dos.mem_blocks.clear();
    bus.dos.mem_blocks.push(DosMemBlock {
        start_seg: env_seg,
        paragraphs: DOS_ENV_MCB_PARAS,
        owner_psp: psp_seg,
    });

    let max_free_paras = DOS_CONV_END_PARA - psp_seg;

    // Check for MZ / ZM `.EXE` header
    if bytes.len() >= 28 && (&bytes[0..2] == b"MZ" || &bytes[0..2] == b"ZM") {
        let last_page_bytes = u16::from_le_bytes([bytes[2], bytes[3]]);
        let pages = u16::from_le_bytes([bytes[4], bytes[5]]);
        let reloc_count = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let header_paras = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        let min_alloc = u16::from_le_bytes([bytes[10], bytes[11]]);
        let max_alloc = u16::from_le_bytes([bytes[12], bytes[13]]);
        let init_ss = u16::from_le_bytes([bytes[14], bytes[15]]);
        let init_sp = u16::from_le_bytes([bytes[16], bytes[17]]);
        let init_ip = u16::from_le_bytes([bytes[20], bytes[21]]);
        let init_cs = u16::from_le_bytes([bytes[22], bytes[23]]);
        let reloc_off = usize::from(u16::from_le_bytes([bytes[24], bytes[25]]));

        let hdr_bytes = header_paras * 16;
        if hdr_bytes > bytes.len() {
            return false;
        }
        let img_end = if pages == 0 {
            bytes.len()
        } else {
            let calc = usize::from(pages) * 512
                - if last_page_bytes == 0 {
                    0
                } else {
                    512 - usize::from(last_page_bytes)
                };
            calc.min(bytes.len())
        };
        let payload = &bytes[hdr_bytes..img_end.max(hdr_bytes)];
        let load_seg = psp_seg + 0x10;
        let load_phys = u32::from(load_seg) << 4;

        for (i, &b) in payload.iter().enumerate() {
            bus.write_conv_ram8(load_phys + i as u32, b);
        }

        // Apply MZ segment relocation table
        for r in 0..reloc_count {
            let pos = reloc_off + r * 4;
            if pos + 4 > bytes.len() {
                break;
            }
            let r_off = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            let r_seg = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            let target_phys =
                ((u32::from(load_seg.wrapping_add(r_seg))) << 4).wrapping_add(u32::from(r_off));
            let orig = bus.peek_conv_ram16(target_phys);
            bus.write_conv_ram16(target_phys, orig.wrapping_add(load_seg));
        }

        let img_paras = payload.len().div_ceil(16) as u16;
        let base_paras = 0x10u16.saturating_add(img_paras);
        let min_total = base_paras.saturating_add(min_alloc);
        if min_total > max_free_paras {
            return false;
        }
        let max_total = if max_alloc == 0xFFFF {
            max_free_paras
        } else {
            base_paras.saturating_add(max_alloc).min(max_free_paras)
        };
        let alloc_paras = max_total.max(min_total);
        bus.dos.mem_blocks.push(DosMemBlock {
            start_seg: psp_seg,
            paragraphs: alloc_paras,
            owner_psp: psp_seg,
        });

        cpu.segs[seg::CS] = SegmentReg::new_real_code(load_seg.wrapping_add(init_cs));
        cpu.segs[seg::SS] = SegmentReg::new_real(load_seg.wrapping_add(init_ss));
        cpu.segs[seg::DS] = SegmentReg::new_real(psp_seg);
        cpu.segs[seg::ES] = SegmentReg::new_real(psp_seg);
        cpu.set_reg16(reg::SP, if init_sp == 0 { 0xFFFE } else { init_sp });
        cpu.set_reg16(reg::AX, 0);
        cpu.eip = u32::from(init_ip);
        cpu.set_flag(eflags::IF, true);
        cpu.mark_smc_all();
        return true;
    }

    // Flat `.COM` executable loaded at `PSP:0100h` (MS-DOS gives `.COM` all free conventional RAM!)
    let max_len = bytes.len().min(65_280);
    for (i, &b) in bytes.iter().take(max_len).enumerate() {
        bus.write_conv_ram8(psp_phys + 0x100 + i as u32, b);
    }
    // Push 0x0000 return address at PSP:FFFE so `RET` jumps to PSP:0000 (`INT 20h`)
    bus.write_conv_ram16(psp_phys + 0xFFFE, 0x0000);
    bus.dos.mem_blocks.push(DosMemBlock {
        start_seg: psp_seg,
        paragraphs: max_free_paras,
        owner_psp: psp_seg,
    });

    cpu.segs[seg::CS] = SegmentReg::new_real_code(psp_seg);
    cpu.segs[seg::DS] = SegmentReg::new_real(psp_seg);
    cpu.segs[seg::ES] = SegmentReg::new_real(psp_seg);
    cpu.segs[seg::SS] = SegmentReg::new_real(psp_seg);
    cpu.set_reg16(reg::SP, 0xFFFE);
    cpu.set_reg16(reg::AX, 0);
    cpu.eip = 0x0100;
    cpu.set_flag(eflags::IF, true);
    cpu.mark_smc_all();
    true
}

// ============================================================================
// INT 20h / INT 21h — Clean-Room MS-DOS 6.22 Kernel Services
// ============================================================================

/// Terminates the active DOS / DPMI program cleanly, exiting Protected Mode (`CR0 &= !PE`,
/// restoring real-mode segments & IVT `IDTR`) so PIT IRQ 0 never triple-faults (`DOS-13`).
fn terminate_dos_program(cpu: &mut X86State, bus: &mut DosBus, exit_code: u8) {
    bus.dos.terminated = true;
    bus.dos.last_exit_code = exit_code;
    if cpu.is_pm() || bus.dos.dpmi_active {
        cpu.cr0 &= !(cr0::PE | cr0::PG);
        cpu.eflags &= !eflags::VM;
        cpu.cpl = 0;
        cpu.idtr.base = 0x0000_0000;
        cpu.idtr.limit = 0x03FF;
        cpu.ldtr = SystemSegReg::empty();
        cpu.tlb.flush_all();
        bus.dos.dpmi_active = false;
        bus.dos.dpmi_32bit = false;
        bus.dos.dpmi_pm_hooked = [0; 4];
    }
    cpu.segs[seg::CS] = SegmentReg::new_real_code(HLE_BIOS_SEG);
    cpu.segs[seg::DS] = SegmentReg::new_real(0);
    cpu.segs[seg::ES] = SegmentReg::new_real(0);
    cpu.segs[seg::SS] = SegmentReg::new_real(0x0050);
    cpu.segs[seg::FS] = SegmentReg::new_real(0);
    cpu.segs[seg::GS] = SegmentReg::new_real(0);
    cpu.set_reg32(reg::ESP, 0x0400);
    cpu.eip = u32::from(stub_off::HALT_IDLE_LOOP);
    cpu.set_flag(eflags::IF, true);
    cpu.mark_smc_all();
}

pub fn handle_int_20(cpu: &mut X86State, bus: &mut DosBus) {
    terminate_dos_program(cpu, bus, 0);
}

pub fn handle_int_21(cpu: &mut X86State, bus: &mut DosBus) {
    let ah = cpu.reg8(reg8::AH);
    let al = cpu.reg8(reg8::AL);
    let is_pm = cpu.is_pm() && !cpu.is_v86();
    let is_pm32 = is_pm && cpu.cs_is_32();
    let ds_dx = if is_pm32 {
        cpu.segs[seg::DS].base.wrapping_add(cpu.reg32(reg::EDX))
    } else {
        cpu.segs[seg::DS]
            .base
            .wrapping_add(u32::from(cpu.reg16(reg::DX)))
    };

    match ah {
        0x00 => terminate_dos_program(cpu, bus, 0),
        0x01 | 0x07 | 0x08 => {
            if let Some(word) = bda_kbd_pop(bus) {
                let ch = (word & 0xFF) as u8;
                cpu.set_reg8(reg8::AL, ch);
                if ah == 0x01 && ch != 0 {
                    bios_teletype_char(bus, ch, 0x07);
                }
            } else if !bus.dos.in_dpmi_rm_sim {
                // Block cleanly via HLT rewind until a keystroke arrives in the BDA ring
                cpu.eip = cpu.eip.wrapping_sub(2);
                cpu.set_flag(eflags::IF, true);
                cpu.halted = true;
            } else {
                cpu.set_reg8(reg8::AL, 0);
            }
        }
        0x02 => {
            let ch = cpu.reg8(reg8::DL);
            bios_teletype_char(bus, ch, 0x07);
            cpu.set_reg8(reg8::AL, ch);
        }
        0x06 => {
            // Direct Console I/O
            let dl = cpu.reg8(reg8::DL);
            if dl == 0xFF {
                if let Some(word) = bda_kbd_pop(bus) {
                    cpu.set_reg8(reg8::AL, (word & 0xFF) as u8);
                    crate::hle_bios::set_iret_zf(cpu, bus, false);
                } else {
                    cpu.set_reg8(reg8::AL, 0);
                    crate::hle_bios::set_iret_zf(cpu, bus, true);
                }
            } else {
                bios_teletype_char(bus, dl, 0x07);
                cpu.set_reg8(reg8::AL, dl);
            }
        }
        0x09 => {
            // Write '$'-terminated string at DS:DX
            let mut ptr = ds_dx;
            for _ in 0..4096 {
                let ch = bus.read8(ptr);
                if ch == b'$' {
                    break;
                }
                bios_teletype_char(bus, ch, 0x07);
                ptr = ptr.wrapping_add(1);
            }
            cpu.set_reg8(reg8::AL, b'$');
        }
        0x0B => {
            // Check STDIN status
            let ready = if bda_kbd_peek(bus).is_none() {
                0x00
            } else {
                0xFF
            };
            cpu.set_reg8(reg8::AL, ready);
        }
        0x0C => {
            bda_kbd_clear(bus);
            cpu.set_reg8(reg8::AL, 0);
        }
        0x0D | 0x2E | 0x54 => {
            // Disk Reset / Set Verify / Get Verify Flag
            if ah == 0x54 {
                cpu.set_reg8(reg8::AL, 0);
            }
            set_iret_cf(cpu, bus, false);
        }
        0x0E => {
            // Select Default Drive
            let drv = cpu.reg8(reg8::DL);
            if drv < 26 {
                bus.dos.current_drive = drv;
            }
            cpu.set_reg8(reg8::AL, 4); // Drives A:, B:, C:, D:
        }
        0x19 => {
            // Get Default Drive
            cpu.set_reg8(reg8::AL, bus.dos.current_drive);
        }
        0x1A => {
            // Set DTA Address
            bus.dos.dta_seg = cpu.segs[seg::DS].selector;
            bus.dos.dta_off = cpu.reg16(reg::DX);
        }
        0x25 => {
            // Set Interrupt Vector (AL=vec, DS:DX/EDX=handler)
            if is_pm {
                let sel = cpu.segs[seg::DS].selector;
                let off = if is_pm32 {
                    cpu.reg32(reg::EDX)
                } else {
                    u32::from(cpu.reg16(reg::DX))
                };
                set_dpmi_pm_vector(cpu, bus, al, sel, off);
            } else {
                write_ivt(bus, al, cpu.segs[seg::DS].selector, cpu.reg16(reg::DX));
            }
        }
        0x2A => {
            // Get System Date
            let rtc = &bus.chipset.cmos;
            cpu.set_reg16(reg::CX, rtc.year);
            cpu.set_reg8(reg8::DH, rtc.month);
            cpu.set_reg8(reg8::DL, rtc.day);
            cpu.set_reg8(reg8::AL, rtc.weekday.saturating_sub(1));
        }
        0x2C => {
            // Get System Time
            let rtc = &bus.chipset.cmos;
            cpu.set_reg8(reg8::CH, rtc.hour);
            cpu.set_reg8(reg8::CL, rtc.minute);
            cpu.set_reg8(reg8::DH, rtc.second);
            cpu.set_reg8(reg8::DL, 0);
        }
        0x2F => {
            // Get DTA Address -> ES:BX
            cpu.segs[seg::ES] = SegmentReg::new_real(bus.dos.dta_seg);
            cpu.set_reg16(reg::BX, bus.dos.dta_off);
        }
        0x30 => {
            // Get DOS Version -> MS-DOS 6.22
            cpu.set_reg8(reg8::AL, 6);
            cpu.set_reg8(reg8::AH, 22);
            cpu.set_reg16(reg::BX, 0xFF00);
            cpu.set_reg16(reg::CX, 0x0000);
        }
        0x33 => {
            if al == 0x06 {
                // True DOS version 6.22
                cpu.set_reg8(reg8::BL, 6);
                cpu.set_reg8(reg8::BH, 22);
                cpu.set_reg16(reg::DX, 0x1000);
            } else if al == 0x00 {
                cpu.set_reg8(reg8::DL, 0);
            }
        }
        0x35 => {
            // Get Interrupt Vector -> ES:BX (RM) or ES:EBX/BX (PM via dpmi_pm_vectors)
            if is_pm {
                let (sel, off) = bus.dos.dpmi_pm_vectors[usize::from(al)];
                load_dpmi_selector_into_seg(cpu, bus, seg::ES, sel);
                if is_pm32 {
                    cpu.set_reg32(reg::EBX, off);
                } else {
                    cpu.set_reg16(reg::BX, off as u16);
                }
            } else {
                let off = bus.peek_conv_ram16(u32::from(al) * 4);
                let seg_v = bus.peek_conv_ram16(u32::from(al) * 4 + 2);
                cpu.segs[seg::ES] = SegmentReg::new_real(seg_v);
                cpu.set_reg16(reg::BX, off);
            }
        }
        0x3B => {
            // Change Directory (supports absolute & relative paths)
            let raw = read_asciiz(bus, ds_dx, 128);
            bus.dos.cwd = resolve_dos_path(&raw, &bus.dos.cwd);
            set_iret_cf(cpu, bus, false);
        }
        0x3C | 0x5B => {
            // Create File (3Ch) / Create New File (5Bh) honoring `bus.dos.cwd`
            let raw = read_asciiz(bus, ds_dx, 128);
            let key = resolve_dos_path(&raw, &bus.dos.cwd);
            if ah == 0x5B && bus.dos.vfs_files.contains_key(&key) {
                cpu.set_reg16(reg::AX, 0x50); // File exists
                set_iret_cf(cpu, bus, true);
                return;
            }
            bus.dos.vfs_files.insert(key.clone(), Vec::new());
            let h = bus.dos.next_handle;
            bus.dos.next_handle = bus.dos.next_handle.wrapping_add(1).max(5);
            bus.dos.open_files.insert(
                h,
                DosOpenFile {
                    path: key,
                    pos: 0,
                    is_cdrom: false,
                    cdrom_data: None,
                },
            );
            cpu.set_reg16(reg::AX, h);
            set_iret_cf(cpu, bus, false);
        }
        0x3D => {
            // Open Existing File (VFS C:\ or CD-ROM D:\ ISO-9660) honoring `bus.dos.cwd`
            let raw = read_asciiz(bus, ds_dx, 128);
            let drv = path_drive(&raw, bus.dos.current_drive);
            let key = resolve_dos_path(&raw, &bus.dos.cwd);
            if drv == 3 {
                if let Some(iso_bytes) = bus.storage.read_cdrom_iso_file(&key) {
                    let h = bus.dos.next_handle;
                    bus.dos.next_handle = bus.dos.next_handle.wrapping_add(1).max(5);
                    bus.dos.open_files.insert(
                        h,
                        DosOpenFile {
                            path: key,
                            pos: 0,
                            is_cdrom: true,
                            cdrom_data: Some(iso_bytes),
                        },
                    );
                    cpu.set_reg16(reg::AX, h);
                    set_iret_cf(cpu, bus, false);
                    return;
                }
            }
            if bus.dos.vfs_files.contains_key(&key) {
                let h = bus.dos.next_handle;
                bus.dos.next_handle = bus.dos.next_handle.wrapping_add(1).max(5);
                bus.dos.open_files.insert(
                    h,
                    DosOpenFile {
                        path: key,
                        pos: 0,
                        is_cdrom: false,
                        cdrom_data: None,
                    },
                );
                cpu.set_reg16(reg::AX, h);
                set_iret_cf(cpu, bus, false);
            } else {
                cpu.set_reg16(reg::AX, 0x02); // File not found
                set_iret_cf(cpu, bus, true);
            }
        }
        0x3E => {
            // Close File Handle
            let h = cpu.reg16(reg::BX);
            if h < 5 || bus.dos.open_files.remove(&h).is_some() {
                set_iret_cf(cpu, bus, false);
            } else {
                cpu.set_reg16(reg::AX, 0x06);
                set_iret_cf(cpu, bus, true);
            }
        }
        0x3F => {
            // Read From File Handle (BX=handle, CX/ECX=count, DS:DX/EDX=buf)
            let h = cpu.reg16(reg::BX);
            let count = if is_pm32 {
                cpu.reg32(reg::ECX) as usize
            } else {
                usize::from(cpu.reg16(reg::CX))
            };
            let Some(of) = bus.dos.open_files.get(&h).cloned() else {
                cpu.set_reg16(reg::AX, 0x06);
                set_iret_cf(cpu, bus, true);
                return;
            };
            let data = if of.is_cdrom {
                of.cdrom_data.as_deref().unwrap_or(&[])
            } else {
                bus.dos
                    .vfs_files
                    .get(&of.path)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
            };
            let avail = data.len().saturating_sub(of.pos).min(count);
            let chunk = data[of.pos..of.pos + avail].to_vec();
            for (i, &b) in chunk.iter().enumerate() {
                bus.write8(ds_dx.wrapping_add(i as u32), b);
            }
            if avail > 0 {
                cpu.mark_smc_range(ds_dx, avail as u32);
            }
            if let Some(entry) = bus.dos.open_files.get_mut(&h) {
                entry.pos += avail;
            }
            if is_pm32 {
                cpu.set_reg32(reg::EAX, avail as u32);
            } else {
                cpu.set_reg16(reg::AX, avail as u16);
            }
            set_iret_cf(cpu, bus, false);
        }
        0x40 => {
            // Write To File Handle (1/2 = stdout/stderr, >=5 = VFS file)
            let h = cpu.reg16(reg::BX);
            let count = if is_pm32 {
                cpu.reg32(reg::ECX) as usize
            } else {
                usize::from(cpu.reg16(reg::CX))
            };
            if h == 1 || h == 2 {
                for i in 0..count {
                    let b = bus.read8(ds_dx.wrapping_add(i as u32));
                    bios_teletype_char(bus, b, 0x07);
                }
                if is_pm32 {
                    cpu.set_reg32(reg::EAX, count as u32);
                } else {
                    cpu.set_reg16(reg::AX, count as u16);
                }
                set_iret_cf(cpu, bus, false);
                return;
            }
            let Some(of) = bus.dos.open_files.get(&h).cloned() else {
                cpu.set_reg16(reg::AX, 0x06);
                set_iret_cf(cpu, bus, true);
                return;
            };
            if of.is_cdrom {
                cpu.set_reg16(reg::AX, 0x05); // Access denied
                set_iret_cf(cpu, bus, true);
                return;
            }
            let mut bytes = Vec::with_capacity(count);
            for i in 0..count {
                bytes.push(bus.read8(ds_dx.wrapping_add(i as u32)));
            }
            let file = bus.dos.vfs_files.entry(of.path.clone()).or_default();
            if count == 0 {
                file.truncate(of.pos);
            } else {
                let end = of.pos + count;
                if end > file.len() {
                    file.resize(end, 0);
                }
                file[of.pos..end].copy_from_slice(&bytes);
            }
            if let Some(entry) = bus.dos.open_files.get_mut(&h) {
                entry.pos += count;
            }
            if is_pm32 {
                cpu.set_reg32(reg::EAX, count as u32);
            } else {
                cpu.set_reg16(reg::AX, count as u16);
            }
            set_iret_cf(cpu, bus, false);
        }
        0x41 => {
            // Delete File honoring `bus.dos.cwd`
            let raw = read_asciiz(bus, ds_dx, 128);
            let key = resolve_dos_path(&raw, &bus.dos.cwd);
            if bus.dos.vfs_files.remove(&key).is_some() {
                set_iret_cf(cpu, bus, false);
            } else {
                cpu.set_reg16(reg::AX, 0x02);
                set_iret_cf(cpu, bus, true);
            }
        }
        0x42 => {
            // Seek File Pointer (AL=0 start, 1 cur, 2 end; CX:DX signed offset)
            let h = cpu.reg16(reg::BX);
            let off =
                ((i32::from(cpu.reg16(reg::CX) as i16)) << 16) | i32::from(cpu.reg16(reg::DX));
            let Some(of) = bus.dos.open_files.get(&h).cloned() else {
                cpu.set_reg16(reg::AX, 0x06);
                set_iret_cf(cpu, bus, true);
                return;
            };
            let len = if of.is_cdrom {
                of.cdrom_data.as_ref().map_or(0, Vec::len)
            } else {
                bus.dos.vfs_files.get(&of.path).map_or(0, Vec::len)
            };
            let base = match al {
                0 => 0i64,
                1 => of.pos as i64,
                2 => len as i64,
                _ => {
                    cpu.set_reg16(reg::AX, 0x01);
                    set_iret_cf(cpu, bus, true);
                    return;
                }
            };
            let new_pos = (base + i64::from(off)).max(0) as usize;
            if let Some(entry) = bus.dos.open_files.get_mut(&h) {
                entry.pos = new_pos;
            }
            cpu.set_reg16(reg::DX, ((new_pos as u32) >> 16) as u16);
            cpu.set_reg16(reg::AX, (new_pos & 0xFFFF) as u16);
            set_iret_cf(cpu, bus, false);
        }
        0x43 => {
            // Get/Set File Attributes honoring `bus.dos.cwd`
            let raw = read_asciiz(bus, ds_dx, 128);
            let key = resolve_dos_path(&raw, &bus.dos.cwd);
            if bus.dos.vfs_files.contains_key(&key) {
                cpu.set_reg16(reg::CX, 0x0020); // Archive
                set_iret_cf(cpu, bus, false);
            } else {
                cpu.set_reg16(reg::AX, 0x02);
                set_iret_cf(cpu, bus, true);
            }
        }
        0x44 => {
            // IOCTL (`AL=00h` Get Device Info: stdin/out = char device 0x80D3, files = 0x0002)
            let h = cpu.reg16(reg::BX);
            if al == 0x00 {
                let info = if h < 5 { 0x80D3 } else { 0x0002 };
                cpu.set_reg16(reg::DX, info);
                set_iret_cf(cpu, bus, false);
            } else {
                set_iret_cf(cpu, bus, false);
            }
        }
        0x47 => {
            // Get Current Directory into DS:SI
            let dst = cpu.segs[seg::DS]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::SI)));
            let cwd = bus.dos.cwd.as_bytes().to_vec();
            for (i, &b) in cwd.iter().take(63).enumerate() {
                bus.write8(dst.wrapping_add(i as u32), b);
            }
            bus.write8(dst.wrapping_add(cwd.len().min(63) as u32), 0);
            set_iret_cf(cpu, bus, false);
        }
        0x48 => {
            // Allocate Memory (BX = paragraphs -> AX = seg)
            let paras = cpu.reg16(reg::BX);
            let psp = bus.dos.psp_seg;
            match bus.dos.alloc_conv_mem(paras, psp) {
                Ok(seg_v) => {
                    cpu.set_reg16(reg::AX, seg_v);
                    set_iret_cf(cpu, bus, false);
                }
                Err(largest) => {
                    cpu.set_reg16(reg::AX, 0x08); // Insufficient memory
                    cpu.set_reg16(reg::BX, largest);
                    set_iret_cf(cpu, bus, true);
                }
            }
        }
        0x49 => {
            // Free Memory Block (ES = seg)
            let seg_v = cpu.segs[seg::ES].selector;
            if bus.dos.free_conv_mem(seg_v) {
                set_iret_cf(cpu, bus, false);
            } else {
                cpu.set_reg16(reg::AX, 0x09);
                set_iret_cf(cpu, bus, true);
            }
        }
        0x4A => {
            // Resize Memory Block (ES = seg, BX = new paragraphs)
            let seg_v = cpu.segs[seg::ES].selector;
            let new_paras = cpu.reg16(reg::BX);
            match bus.dos.resize_conv_mem(seg_v, new_paras) {
                Ok(()) => set_iret_cf(cpu, bus, false),
                Err(max_avail) => {
                    cpu.set_reg16(reg::AX, 0x08);
                    cpu.set_reg16(reg::BX, max_avail);
                    set_iret_cf(cpu, bus, true);
                }
            }
        }
        0x4C => {
            // Terminate Program With Return Code (AL) — exits PM cleanly when in DPMI!
            terminate_dos_program(cpu, bus, al);
        }
        0x4D => {
            cpu.set_reg16(reg::AX, u16::from(bus.dos.last_exit_code));
        }
        0x4E => {
            // FindFirst File honoring `bus.dos.cwd`
            let pat = resolve_dos_path(&read_asciiz(bus, ds_dx, 128), &bus.dos.cwd);
            let matches: Vec<String> = bus
                .dos
                .vfs_files
                .keys()
                .filter(|k| dos_wildcard_match(&pat, k))
                .cloned()
                .collect();
            bus.dos.find_matches = matches;
            bus.dos.find_cursor = 0;
            write_next_find_entry(cpu, bus);
        }
        0x4F => {
            // FindNext File
            write_next_find_entry(cpu, bus);
        }
        0x50 => bus.dos.psp_seg = cpu.reg16(reg::BX),
        0x51 | 0x62 => cpu.set_reg16(reg::BX, bus.dos.psp_seg),
        0x56 => {
            // Rename File (DS:DX old, ES:DI new) honoring `bus.dos.cwd`
            let old_k = resolve_dos_path(&read_asciiz(bus, ds_dx, 128), &bus.dos.cwd);
            let es_di = cpu.segs[seg::ES]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::DI)));
            let new_k = resolve_dos_path(&read_asciiz(bus, es_di, 128), &bus.dos.cwd);
            if let Some(data) = bus.dos.vfs_files.remove(&old_k) {
                bus.dos.vfs_files.insert(new_k, data);
                set_iret_cf(cpu, bus, false);
            } else {
                cpu.set_reg16(reg::AX, 0x02);
                set_iret_cf(cpu, bus, true);
            }
        }
        0x57 => {
            cpu.set_reg16(reg::CX, 0x6000);
            cpu.set_reg16(reg::DX, 0x1CCF);
            set_iret_cf(cpu, bus, false);
        }
        0x58 => {
            if al == 0x00 {
                cpu.set_reg16(reg::AX, u16::from(bus.dos.alloc_strategy));
            } else if al == 0x01 {
                bus.dos.alloc_strategy = cpu.reg8(reg8::BL);
            }
            set_iret_cf(cpu, bus, false);
        }
        _ => {
            // Return CF=1 & Invalid Function (0x01) for unimplemented DOS functions (incl. 4Bh EXEC!)
            cpu.set_reg16(reg::AX, 0x0001);
            set_iret_cf(cpu, bus, true);
        }
    }
}

fn write_next_find_entry(cpu: &mut X86State, bus: &mut DosBus) {
    if bus.dos.find_cursor >= bus.dos.find_matches.len() {
        cpu.set_reg16(reg::AX, 0x12); // No more files
        set_iret_cf(cpu, bus, true);
        return;
    }
    let name = bus.dos.find_matches[bus.dos.find_cursor].clone();
    bus.dos.find_cursor += 1;
    let size = bus.dos.vfs_files.get(&name).map_or(0, Vec::len) as u32;
    let dta = (u32::from(bus.dos.dta_seg) << 4).wrapping_add(u32::from(bus.dos.dta_off));
    bus.write8(dta + 21, 0x20); // Archive attribute
    bus.write16(dta + 22, 0x6000);
    bus.write16(dta + 24, 0x1CCF);
    bus.write32(dta + 26, size);
    let base = name.rsplit('\\').next().unwrap_or(&name);
    for i in 0..13usize {
        let b = base.as_bytes().get(i).copied().unwrap_or(0);
        bus.write8(dta + 30 + i as u32, b);
    }
    set_iret_cf(cpu, bus, false);
}

fn dos_wildcard_match(pattern: &str, text: &str) -> bool {
    if pattern == "*" || pattern == "*.*" || pattern.is_empty() {
        return true;
    }
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

// ============================================================================
// INT 33h — Clean-Room Microsoft Mouse Driver
// ============================================================================

pub fn handle_int_33(cpu: &mut X86State, bus: &mut DosBus) {
    let ax = cpu.reg16(reg::AX);
    let kbd = &mut bus.chipset.kbd;
    match ax {
        0x0000 | 0x0021 => {
            kbd.reset_mouse_driver();
            cpu.set_reg16(reg::AX, 0xFFFF); // Mouse driver installed
            cpu.set_reg16(reg::BX, 0x0003); // 3-button mouse
        }
        0x0001 => kbd.mouse_visible_count = (kbd.mouse_visible_count + 1).min(0),
        0x0002 => kbd.mouse_visible_count = kbd.mouse_visible_count.saturating_sub(1),
        0x0003 => {
            cpu.set_reg16(reg::BX, u16::from(kbd.mouse_buttons));
            cpu.set_reg16(reg::CX, kbd.mouse_x.clamp(0, 65_535) as u16);
            cpu.set_reg16(reg::DX, kbd.mouse_y.clamp(0, 65_535) as u16);
        }
        0x0004 => {
            kbd.mouse_x = i32::from(cpu.reg16(reg::CX)).clamp(kbd.mouse_min_x, kbd.mouse_max_x);
            kbd.mouse_y = i32::from(cpu.reg16(reg::DX)).clamp(kbd.mouse_min_y, kbd.mouse_max_y);
        }
        0x0005 => {
            let b = usize::from(cpu.reg16(reg::BX).min(2));
            let cnt = kbd.mouse_press_count[b];
            kbd.mouse_press_count[b] = 0;
            let (px, py) = kbd.mouse_last_press_pos[b];
            cpu.set_reg16(reg::AX, u16::from(kbd.mouse_buttons));
            cpu.set_reg16(reg::BX, cnt);
            cpu.set_reg16(reg::CX, px.clamp(0, 65_535) as u16);
            cpu.set_reg16(reg::DX, py.clamp(0, 65_535) as u16);
        }
        0x0006 => {
            let b = usize::from(cpu.reg16(reg::BX).min(2));
            let cnt = kbd.mouse_release_count[b];
            kbd.mouse_release_count[b] = 0;
            let (px, py) = kbd.mouse_last_release_pos[b];
            cpu.set_reg16(reg::AX, u16::from(kbd.mouse_buttons));
            cpu.set_reg16(reg::BX, cnt);
            cpu.set_reg16(reg::CX, px.clamp(0, 65_535) as u16);
            cpu.set_reg16(reg::DX, py.clamp(0, 65_535) as u16);
        }
        0x0007 => {
            let lo = i32::from(cpu.reg16(reg::CX));
            let hi = i32::from(cpu.reg16(reg::DX));
            kbd.mouse_min_x = lo.min(hi);
            kbd.mouse_max_x = lo.max(hi);
            kbd.mouse_x = kbd.mouse_x.clamp(kbd.mouse_min_x, kbd.mouse_max_x);
        }
        0x0008 => {
            let lo = i32::from(cpu.reg16(reg::CX));
            let hi = i32::from(cpu.reg16(reg::DX));
            kbd.mouse_min_y = lo.min(hi);
            kbd.mouse_max_y = lo.max(hi);
            kbd.mouse_y = kbd.mouse_y.clamp(kbd.mouse_min_y, kbd.mouse_max_y);
        }
        0x000B => {
            // Read Relative Motion Counters (mickeys) & reset counters
            let mx = kbd
                .mouse_mickeys_x
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            let my = kbd
                .mouse_mickeys_y
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            kbd.mouse_mickeys_x = 0;
            kbd.mouse_mickeys_y = 0;
            cpu.set_reg16(reg::CX, mx as u16);
            cpu.set_reg16(reg::DX, my as u16);
        }
        0x0024 => {
            // Get Software Version & Type (v8.20 PS/2 mouse, IRQ 12)
            cpu.set_reg16(reg::BX, 0x0820);
            cpu.set_reg8(reg8::CH, 0x04); // PS/2
            cpu.set_reg8(reg8::CL, 12);
        }
        _ => {}
    }
}

// ============================================================================
// INT 67h — Clean-Room Expanded Memory Specification (EMS 4.0)
// ============================================================================

pub fn handle_int_67(cpu: &mut X86State, bus: &mut DosBus) {
    let ah = cpu.reg8(reg8::AH);
    match ah {
        0x40 => cpu.set_reg8(reg8::AH, 0x00), // Manager OK
        0x41 => {
            cpu.set_reg16(reg::BX, EMS_PAGE_FRAME_SEG);
            cpu.set_reg8(reg8::AH, 0x00);
        }
        0x42 => {
            let total = usize::from(bus.dos.ems_total_pages);
            if bus.dos.ems_page_used.len() < total {
                bus.dos.ems_page_used.resize(total, false);
            }
            let free = bus.dos.ems_page_used[..total]
                .iter()
                .filter(|&&used| !used)
                .count() as u16;
            cpu.set_reg16(reg::BX, free);
            cpu.set_reg16(reg::DX, bus.dos.ems_total_pages);
            cpu.set_reg8(reg8::AH, 0x00);
        }
        0x43 => {
            let want = usize::from(cpu.reg16(reg::BX));
            let total = usize::from(bus.dos.ems_total_pages);
            if bus.dos.ems_page_used.len() < total {
                bus.dos.ems_page_used.resize(total, false);
            }
            let free = bus.dos.ems_page_used[..total]
                .iter()
                .filter(|&&used| !used)
                .count();
            if want == 0 {
                cpu.set_reg8(reg8::AH, 0x89);
                return;
            }
            if want > free {
                cpu.set_reg8(reg8::AH, 0x87);
                return;
            }
            let mut pages = Vec::with_capacity(want);
            for (idx, used) in bus.dos.ems_page_used[..total].iter_mut().enumerate() {
                if !*used {
                    *used = true;
                    pages.push(idx as u16);
                    if pages.len() == want {
                        break;
                    }
                }
            }
            let h = bus.dos.ems_next_handle;
            bus.dos.ems_next_handle = bus.dos.ems_next_handle.wrapping_add(1).max(1);
            bus.dos.ems_handles.insert(
                h,
                EmsHandle {
                    pages,
                    name: [0; 8],
                },
            );
            cpu.set_reg16(reg::DX, h);
            cpu.set_reg8(reg8::AH, 0x00);
        }
        0x44 => {
            // Map Handle Page (AL=phys 0..3, BX=logical page or 0xFFFF unmap, DX=handle)
            let slot = usize::from(cpu.reg8(reg8::AL));
            let logical = cpu.reg16(reg::BX);
            let handle = cpu.reg16(reg::DX);
            if slot >= 4 {
                cpu.set_reg8(reg8::AH, 0x8B);
                return;
            }
            if logical == 0xFFFF {
                bus.dos.ems_frame_map[slot] = None;
                cpu.mark_smc_range(0x000D_0000 + (slot as u32) * 0x4000, 0x4000);
                cpu.set_reg8(reg8::AH, 0x00);
                return;
            }
            let Some(h) = bus.dos.ems_handles.get(&handle) else {
                cpu.set_reg8(reg8::AH, 0x83);
                return;
            };
            let Some(&phys) = h.pages.get(usize::from(logical)) else {
                cpu.set_reg8(reg8::AH, 0x8A);
                return;
            };
            bus.dos.ems_frame_map[slot] = Some(phys);
            cpu.mark_smc_range(0x000D_0000 + (slot as u32) * 0x4000, 0x4000);
            cpu.set_reg8(reg8::AH, 0x00);
        }
        0x45 => {
            let handle = cpu.reg16(reg::DX);
            if let Some(removed) = bus.dos.ems_handles.remove(&handle) {
                for p in removed.pages {
                    let pi = usize::from(p);
                    if pi < bus.dos.ems_page_used.len() {
                        bus.dos.ems_page_used[pi] = false;
                    }
                    for slot in &mut bus.dos.ems_frame_map {
                        if *slot == Some(p) {
                            *slot = None;
                        }
                    }
                }
                cpu.mark_smc_range(0x000D_0000, 0x10000);
                cpu.set_reg8(reg8::AH, 0x00);
            } else {
                cpu.set_reg8(reg8::AH, 0x83);
            }
        }
        0x46 => {
            cpu.set_reg8(reg8::AL, 0x40); // EMS 4.0
            cpu.set_reg8(reg8::AH, 0x00);
        }
        0x47 => {
            bus.dos.ems_saved_map = bus.dos.ems_frame_map;
            cpu.set_reg8(reg8::AH, 0x00);
        }
        0x48 => {
            bus.dos.ems_frame_map = bus.dos.ems_saved_map;
            cpu.mark_smc_range(0x000D_0000, 0x10000);
            cpu.set_reg8(reg8::AH, 0x00);
        }
        0x4B => {
            cpu.set_reg16(reg::BX, bus.dos.ems_handles.len() as u16);
            cpu.set_reg8(reg8::AH, 0x00);
        }
        0x4C => {
            let handle = cpu.reg16(reg::DX);
            if let Some(h) = bus.dos.ems_handles.get(&handle) {
                cpu.set_reg16(reg::BX, h.pages.len() as u16);
                cpu.set_reg8(reg8::AH, 0x00);
            } else {
                cpu.set_reg8(reg8::AH, 0x83);
            }
        }
        _ => cpu.set_reg8(reg8::AH, 0x00),
    }
}

// ============================================================================
// INT 2Fh — Multiplex: XMS 3.0 (43xxh), DPMI 0.9 (1687h), MSCDEX (15xxh)
// ============================================================================

pub fn handle_int_2f(cpu: &mut X86State, bus: &mut DosBus) {
    let ax = cpu.reg16(reg::AX);

    // XMS 3.0 Detection & Entry Point
    match ax {
        0x4300 => {
            cpu.set_reg8(reg8::AL, 0x80); // XMS driver installed
            return;
        }
        0x4310 => {
            cpu.segs[seg::ES] = SegmentReg::new_real(HLE_BIOS_SEG);
            cpu.set_reg16(reg::BX, stub_off::XMS_ENTRY);
            return;
        }
        // DPMI 0.9 Detection (`INT 2Fh AX=1687h`)
        0x1687 => {
            cpu.set_reg16(reg::AX, 0x0000); // DPMI present
            cpu.set_reg16(reg::BX, 0x0001); // 32-bit programs supported
            cpu.set_reg8(reg8::CL, 0x03); // 80386
            cpu.set_reg16(reg::DX, 0x005A); // DPMI 0.90
            cpu.set_reg16(reg::SI, 0x0000); // 0 paragraphs host private data needed
            cpu.segs[seg::ES] = SegmentReg::new_real(HLE_BIOS_SEG);
            cpu.set_reg16(reg::DI, stub_off::DPMI_SWITCH);
            return;
        }
        0x1686 => {
            // Get CPU mode (`0` = PM, `1` = RM)
            cpu.set_reg16(reg::AX, u16::from(!cpu.is_pm()));
            return;
        }
        _ => {}
    }

    // MSCDEX (`INT 2Fh AH=15h`)
    if (ax >> 8) == 0x15 {
        handle_mscdex(cpu, bus);
    }
}

/// Clean-room XMS 3.0 Far-Call Handler (`HLE_BIOS_SEG:XMS_ENTRY`).
pub fn handle_xms_call(cpu: &mut X86State, bus: &mut DosBus) {
    let ah = cpu.reg8(reg8::AH);
    match ah {
        0x00 => {
            // Get XMS Version (`3.00`, internal `3.00`, HMA present = 1)
            cpu.set_reg16(reg::AX, 0x0300);
            cpu.set_reg16(reg::BX, 0x0300);
            cpu.set_reg16(reg::DX, 0x0001);
        }
        0x01 => {
            if !bus.dos.xms_hma_allocated {
                bus.dos.xms_hma_allocated = true;
                cpu.set_reg16(reg::AX, 1);
            } else {
                cpu.set_reg16(reg::AX, 0);
                cpu.set_reg8(reg8::BL, 0x91);
            }
        }
        0x02 => {
            bus.dos.xms_hma_allocated = false;
            cpu.set_reg16(reg::AX, 1);
        }
        0x03 | 0x05 => {
            // Global / Local Enable A20
            bus.dos.xms_a20_count = bus.dos.xms_a20_count.saturating_add(1);
            if bus.config.profile.has_a20_gate() {
                bus.chipset.a20_enabled = true;
            }
            cpu.set_reg16(reg::AX, 1);
        }
        0x04 | 0x06 => {
            // Global / Local Disable A20
            bus.dos.xms_a20_count = bus.dos.xms_a20_count.saturating_sub(1);
            if bus.dos.xms_a20_count == 0 && bus.config.profile.has_a20_gate() {
                bus.chipset.a20_enabled = false;
            }
            cpu.set_reg16(reg::AX, 1);
        }
        0x07 => {
            cpu.set_reg16(reg::AX, u16::from(bus.chipset.a20_enabled));
            cpu.set_reg8(reg8::BL, 0);
        }
        0x08 | 0x88 => {
            // Query Free Extended Memory (KiB) from free-range allocator
            let largest_kb = bus.dos.ext_ram_largest_free_bytes() / 1024;
            let total_kb = bus.dos.ext_ram_free_bytes() / 1024;
            if ah == 0x88 {
                cpu.set_reg32(reg::EAX, largest_kb as u32);
                cpu.set_reg32(reg::EDX, total_kb as u32);
                cpu.set_reg32(
                    reg::ECX,
                    (0x10_0000 + bus.ext_ram.len()).saturating_sub(1) as u32,
                );
            } else {
                cpu.set_reg16(reg::AX, largest_kb.min(65_535) as u16);
                cpu.set_reg16(reg::DX, total_kb.min(65_535) as u16);
            }
            cpu.set_reg8(reg8::BL, 0);
        }
        0x09 | 0x89 => {
            // Allocate EMB (DX or EDX KiB -> AX=1, DX=handle)
            let kb = if ah == 0x89 {
                cpu.reg32(reg::EDX) as usize
            } else {
                usize::from(cpu.reg16(reg::DX))
            };
            let bytes = kb.saturating_mul(1024);
            if let Some((ext_offset, _aligned)) = bus.dos.alloc_ext_ram(bytes) {
                let h = bus.dos.xms_next_handle;
                bus.dos.xms_next_handle = bus.dos.xms_next_handle.wrapping_add(1).max(1);
                bus.dos.xms_blocks.insert(
                    h,
                    XmsBlock {
                        ext_offset,
                        size_bytes: bytes,
                        lock_count: 0,
                    },
                );
                cpu.set_reg16(reg::AX, 1);
                cpu.set_reg16(reg::DX, h);
            } else {
                cpu.set_reg16(reg::AX, 0);
                cpu.set_reg8(reg8::BL, 0xA0); // Out of memory
            }
        }
        0x0A => {
            let h = cpu.reg16(reg::DX);
            if let Some(blk) = bus.dos.xms_blocks.remove(&h) {
                let aligned = (blk.size_bytes.saturating_add(4095)) & !4095;
                bus.dos.free_ext_ram(blk.ext_offset, aligned);
                cpu.set_reg16(reg::AX, 1);
            } else {
                cpu.set_reg16(reg::AX, 0);
                cpu.set_reg8(reg8::BL, 0xA2);
            }
        }
        0x0B => {
            // Move Extended Memory Block (struct at DS:SI)
            let p = cpu.segs[seg::DS]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::SI)));
            let len = bus.read32(p) as usize;
            let src_h = bus.read16(p + 4);
            let src_off = bus.read32(p + 6);
            let dst_h = bus.read16(p + 10);
            let dst_off = bus.read32(p + 12);

            let resolve = |bus: &DosBus, handle: u16, off: u32| -> Option<u32> {
                if handle == 0 {
                    let s = (off >> 16) & 0xFFFF;
                    let o = off & 0xFFFF;
                    Some((s << 4).wrapping_add(o))
                } else {
                    let blk = bus.dos.xms_blocks.get(&handle)?;
                    Some(0x0010_0000 + (blk.ext_offset as u32) + off)
                }
            };
            let (Some(s_phys), Some(d_phys)) =
                (resolve(bus, src_h, src_off), resolve(bus, dst_h, dst_off))
            else {
                cpu.set_reg16(reg::AX, 0);
                cpu.set_reg8(reg8::BL, 0xA3);
                return;
            };
            let mut tmp = vec![0u8; len];
            for (i, b) in tmp.iter_mut().enumerate() {
                *b = bus.peek_phys_raw8(s_phys.wrapping_add(i as u32));
            }
            for (i, &b) in tmp.iter().enumerate() {
                bus.write_phys_raw8(d_phys.wrapping_add(i as u32), b);
            }
            if len > 0 {
                cpu.mark_smc_range(d_phys, len as u32);
            }
            cpu.set_reg16(reg::AX, 1);
        }
        0x0C => {
            // Lock EMB -> returns 32-bit physical address in DX:BX
            let h = cpu.reg16(reg::DX);
            if let Some(blk) = bus.dos.xms_blocks.get_mut(&h) {
                blk.lock_count = blk.lock_count.saturating_add(1);
                let phys = 0x0010_0000u32 + (blk.ext_offset as u32);
                cpu.set_reg16(reg::AX, 1);
                cpu.set_reg16(reg::DX, (phys >> 16) as u16);
                cpu.set_reg16(reg::BX, (phys & 0xFFFF) as u16);
            } else {
                cpu.set_reg16(reg::AX, 0);
                cpu.set_reg8(reg8::BL, 0xA2);
            }
        }
        0x0D => {
            let h = cpu.reg16(reg::DX);
            if let Some(blk) = bus.dos.xms_blocks.get_mut(&h) {
                blk.lock_count = blk.lock_count.saturating_sub(1);
                cpu.set_reg16(reg::AX, 1);
            } else {
                cpu.set_reg16(reg::AX, 0);
                cpu.set_reg8(reg8::BL, 0xA2);
            }
        }
        0x0E | 0x8E => {
            let h = cpu.reg16(reg::DX);
            if let Some(blk) = bus.dos.xms_blocks.get(&h) {
                cpu.set_reg16(reg::AX, 1);
                cpu.set_reg8(reg8::BH, blk.lock_count);
                cpu.set_reg8(reg8::BL, 64);
                let kb = blk.size_bytes / 1024;
                if ah == 0x8E {
                    cpu.set_reg32(reg::EDX, kb as u32);
                } else {
                    cpu.set_reg16(reg::DX, kb.min(65_535) as u16);
                }
            } else {
                cpu.set_reg16(reg::AX, 0);
                cpu.set_reg8(reg8::BL, 0xA2);
            }
        }
        _ => {
            cpu.set_reg16(reg::AX, 0);
            cpu.set_reg8(reg8::BL, 0x80);
        }
    }
}

// ============================================================================
// MSCDEX 2.23 (`INT 2Fh AX=15xxh`) + Red Book CD-DA Control
// ============================================================================

fn handle_mscdex(cpu: &mut X86State, bus: &mut DosBus) {
    let al = cpu.reg8(reg8::AL);
    let has_cd = bus.storage.cdrom.has_disc();
    match al {
        0x00 => {
            // Installation Check (BX = count, CX = first drive letter 3 = D:)
            cpu.set_reg16(reg::BX, u16::from(has_cd));
            cpu.set_reg16(reg::CX, 3);
        }
        0x0B => {
            // CD-ROM Drive Check (CX = drive 3 = D:)
            if has_cd && cpu.reg16(reg::CX) == 3 {
                cpu.set_reg16(reg::AX, 0xFFFF);
                cpu.set_reg16(reg::BX, 0xADAD);
            } else {
                cpu.set_reg16(reg::AX, 0x0000);
            }
        }
        0x0C => {
            // MSCDEX Version 2.23
            cpu.set_reg16(reg::BX, 0x0217);
        }
        0x0D => {
            // Get CD-ROM Drive Letters -> ES:BX
            if has_cd {
                let dst = cpu.segs[seg::ES]
                    .base
                    .wrapping_add(u32::from(cpu.reg16(reg::BX)));
                bus.write8(dst, 3); // Drive D:
            }
        }
        0x08 => {
            // Absolute Disk Read (CX=drive 3, ES:BX=buf, SI:DI=start LBA, DX=count)
            if !has_cd || cpu.reg16(reg::CX) != 3 {
                cpu.set_reg16(reg::AX, 0x0F);
                set_iret_cf(cpu, bus, true);
                return;
            }
            let start_lba = (u32::from(cpu.reg16(reg::SI)) << 16) | u32::from(cpu.reg16(reg::DI));
            let count = usize::from(cpu.reg16(reg::DX)).min(32);
            let dst = cpu.segs[seg::ES]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::BX)));
            for i in 0..count {
                let mut sec = [0u8; USER_DATA_SIZE];
                if bus
                    .storage
                    .cdrom
                    .read_sector_data(start_lba.wrapping_add(i as u32), &mut sec)
                    .is_err()
                {
                    cpu.set_reg16(reg::AX, 0x15);
                    set_iret_cf(cpu, bus, true);
                    return;
                }
                for (j, &b) in sec.iter().enumerate() {
                    bus.write8(dst.wrapping_add((i * USER_DATA_SIZE + j) as u32), b);
                }
            }
            if count > 0 {
                cpu.mark_smc_range(dst, (count * USER_DATA_SIZE) as u32);
            }
            cpu.set_reg16(reg::AX, 0);
            set_iret_cf(cpu, bus, false);
        }
        0x10 => {
            // Send Device Driver Request (ES:BX = Request Header)
            let req = cpu.segs[seg::ES]
                .base
                .wrapping_add(u32::from(cpu.reg16(reg::BX)));
            let cmd = bus.read8(req + 2);
            match cmd {
                0x03 => {
                    // IOCTL Input (`req+14` = buffer off, `req+16` = buffer seg; `buf[0]` = subfunc)
                    let buf_off = u32::from(bus.read16(req + 14));
                    let buf_seg = u32::from(bus.read16(req + 16));
                    let buf = (buf_seg << 4).wrapping_add(buf_off);
                    let subfunc = bus.read8(buf);
                    let mut status: u16 = 0x0100; // DONE
                    match subfunc {
                        0x06 => {
                            // Device Status
                            let st: u32 = if has_cd { 0x0000_0210 } else { 0x0000_0A11 };
                            bus.write32(buf + 1, st);
                        }
                        0x07 => {
                            // Return Sector Size (mode at +1 -> u16 size at +2)
                            let sz: u16 = if bus.read8(buf + 1) == 1 { 2352 } else { 2048 };
                            bus.write16(buf + 2, sz);
                        }
                        0x08 => {
                            // Return Volume Size (total sectors)
                            let total = bus
                                .storage
                                .cdrom
                                .active_disc()
                                .map(|d| d.total_sectors())
                                .unwrap_or(0);
                            bus.write32(buf + 1, total);
                        }
                        0x0A => {
                            // Audio Disk Info (TOC header: +1=first track, +2=last track, +3..7=lead-out Red Book MSF)
                            let info = bus.storage.cdrom.active_disc().ok().map(|disc| {
                                let toc = disc.toc();
                                (toc.first_track(), toc.last_track(), toc.total_sectors)
                            });
                            if let Some((first, last, total_sectors)) = info {
                                bus.write8(buf + 1, first);
                                bus.write8(buf + 2, last);
                                bus.write32(buf + 3, lba_to_redbook_u32(total_sectors, true));
                            } else {
                                status = 0x8102; // Drive not ready
                            }
                        }
                        0x0B => {
                            // Audio Track Info (in +1=track num -> out +2..6=start Red Book MSF, +6=control byte)
                            let trk_num = bus.read8(buf + 1);
                            let disc_info = bus.storage.cdrom.active_disc().ok().map(|disc| {
                                disc.toc()
                                    .tracks()
                                    .iter()
                                    .find(|t| t.number == trk_num)
                                    .map(|trk| {
                                        let ctrl = if trk.mode == TrackMode::Audio {
                                            0x00
                                        } else {
                                            0x40
                                        };
                                        (trk.index1_lba, ctrl)
                                    })
                            });
                            match disc_info {
                                Some(Some((index1_lba, ctrl))) => {
                                    bus.write32(buf + 2, lba_to_redbook_u32(index1_lba, true));
                                    bus.write8(buf + 6, ctrl);
                                }
                                Some(None) => {
                                    status = 0x810C; // General failure / invalid track
                                }
                                None => {
                                    status = 0x8102;
                                }
                            }
                        }
                        0x0C => {
                            // Audio Q-Channel Info (current playback position)
                            if let Ok(disc) = bus.storage.cdrom.active_disc() {
                                let cur_lba = bus.storage.atapi.cdda_lba;
                                let (ctrl, trk_num, rel_lba) = disc
                                    .track_at_lba(cur_lba)
                                    .map(|t| {
                                        let c = if t.mode == TrackMode::Audio {
                                            0x01
                                        } else {
                                            0x41
                                        };
                                        (c, t.number, cur_lba.saturating_sub(t.index1_lba))
                                    })
                                    .unwrap_or((0x01, disc.toc().first_track(), 0));
                                let (rm, rs, rf) = lba_to_msf(rel_lba, false);
                                let (am, as_, af) = lba_to_msf(cur_lba, true);
                                bus.write8(buf + 1, ctrl);
                                bus.write8(buf + 2, to_bcd(trk_num));
                                bus.write8(buf + 3, 1); // Point/Index = 1
                                bus.write8(buf + 4, rm);
                                bus.write8(buf + 5, rs);
                                bus.write8(buf + 6, rf);
                                bus.write8(buf + 7, 0);
                                bus.write8(buf + 8, am);
                                bus.write8(buf + 9, as_);
                                bus.write8(buf + 10, af);
                            } else {
                                status = 0x8102;
                            }
                        }
                        _ => {
                            status = 0x8103; // Unknown command
                        }
                    }
                    cpu.mark_smc_range(buf, 16);
                    bus.write16(req + 3, status);
                }
                0x84 => {
                    // PLAY AUDIO (addr_mode at +13, start at +14 u32, count at +18 u32)
                    let addr_mode = bus.read8(req + 13);
                    let start_raw = bus.read32(req + 14);
                    let sectors = bus.read32(req + 18);
                    let start_lba = if addr_mode == 1 {
                        // Red Book MSF: [frame, sec, min, 0]
                        let f = start_raw & 0xFF;
                        let s = (start_raw >> 8) & 0xFF;
                        let m = (start_raw >> 16) & 0xFF;
                        ((m * 60 + s) * 75 + f).saturating_sub(150)
                    } else {
                        start_raw
                    };
                    bus.storage
                        .start_cdda(start_lba, start_lba.saturating_add(sectors));
                    bus.write16(req + 3, 0x0100); // DONE
                }
                0x85 => {
                    // STOP AUDIO
                    bus.storage.stop_cdda();
                    bus.write16(req + 3, 0x0100);
                }
                0x88 => {
                    // RESUME AUDIO
                    bus.storage.atapi.cdda_paused = false;
                    bus.write16(req + 3, 0x0100);
                }
                _ => {
                    bus.write16(req + 3, 0x0100);
                }
            }
            set_iret_cf(cpu, bus, false);
        }
        _ => {}
    }
}

#[inline]
fn lba_to_msf(lba: u32, add_pregap: bool) -> (u8, u8, u8) {
    let total = if add_pregap {
        lba.saturating_add(150)
    } else {
        lba
    };
    let f = (total % 75) as u8;
    let s = ((total / 75) % 60) as u8;
    let m = (total / (75 * 60)).min(255) as u8;
    (m, s, f)
}

#[inline]
fn lba_to_redbook_u32(lba: u32, add_pregap: bool) -> u32 {
    let (m, s, f) = lba_to_msf(lba, add_pregap);
    u32::from(f) | (u32::from(s) << 8) | (u32::from(m) << 16)
}

// ============================================================================
// DPMI 0.9 Real->Protected Mode Switch & Protected-Mode INT 31h / Traps
// ============================================================================

/// Writes an 8-byte x86 segment descriptor into physical RAM.
fn write_x86_desc(bus: &mut DosBus, phys: u32, base: u32, limit: u32, access: u8, flags: u8) {
    let lim_lo = (limit & 0xFFFF) as u16;
    let base_lo = (base & 0xFFFF) as u16;
    let base_mid = ((base >> 16) & 0xFF) as u8;
    let gran = ((flags & 0x0F) << 4) | (((limit >> 16) & 0x0F) as u8);
    let base_hi = ((base >> 24) & 0xFF) as u8;
    let mut bytes = [0u8; 8];
    bytes[0..2].copy_from_slice(&lim_lo.to_le_bytes());
    bytes[2..4].copy_from_slice(&base_lo.to_le_bytes());
    bytes[4] = base_mid;
    bytes[5] = access;
    bytes[6] = gran;
    bytes[7] = base_hi;
    for (i, &b) in bytes.iter().enumerate() {
        bus.write_phys_raw8(phys + i as u32, b);
    }
}

/// Writes an 8-byte Protected-Mode IDT Interrupt Gate at `DPMI_IDT_PHYS + vec * 8` (`DOS-06`).
fn write_dpmi_idt_gate(bus: &mut DosBus, vec: u8, sel: u16, off: u32, is_32bit: bool) {
    let p = DPMI_IDT_PHYS + u32::from(vec) * 8;
    let gate_type: u8 = if is_32bit { 0x8E } else { 0x86 };
    let lo = (off & 0xFFFF) as u16;
    let hi = (off >> 16) as u16;
    let gate = [
        (lo & 0xFF) as u8,
        (lo >> 8) as u8,
        (sel & 0xFF) as u8,
        (sel >> 8) as u8,
        0x00,
        gate_type,
        (hi & 0xFF) as u8,
        (hi >> 8) as u8,
    ];
    for (i, &b) in gate.iter().enumerate() {
        bus.write_phys_raw8(p + i as u32, b);
    }
}

/// Sets a Protected-Mode interrupt vector in both `dpmi_pm_vectors` AND `DPMI_IDT_PHYS` (`DOS-06`).
fn set_dpmi_pm_vector(cpu: &mut X86State, bus: &mut DosBus, vec: u8, sel: u16, off: u32) {
    bus.dos.dpmi_pm_vectors[usize::from(vec)] = (sel, off);
    bus.dos.set_dpmi_pm_vector_hooked(vec, true);
    write_dpmi_idt_gate(bus, vec, sel, off, bus.dos.dpmi_32bit);
    cpu.mark_smc_page(DPMI_IDT_PHYS);
}

/// Loads a Protected-Mode selector from GDT/LDT into `cpu.segs[seg_idx]` cleanly.
fn load_dpmi_selector_into_seg(cpu: &mut X86State, bus: &DosBus, seg_idx: usize, sel: u16) {
    let idx = u32::from(sel >> 3);
    if idx == 0 {
        cpu.segs[seg_idx] = SegmentReg {
            selector: 0,
            base: 0,
            limit: 0,
            access: 0,
            gran: 0,
            valid: false,
        };
        return;
    }
    let tbl = if (sel & 4) != 0 {
        DPMI_LDT_PHYS
    } else {
        DPMI_GDT_PHYS
    };
    let p = tbl + idx * 8;
    let lim_lo = u32::from(bus.peek_phys_raw8(p)) | (u32::from(bus.peek_phys_raw8(p + 1)) << 8);
    let base = u32::from(bus.peek_phys_raw8(p + 2))
        | (u32::from(bus.peek_phys_raw8(p + 3)) << 8)
        | (u32::from(bus.peek_phys_raw8(p + 4)) << 16)
        | (u32::from(bus.peek_phys_raw8(p + 7)) << 24);
    let access = bus.peek_phys_raw8(p + 5);
    let gran_byte = bus.peek_phys_raw8(p + 6);
    let lim20 = lim_lo | (u32::from(gran_byte & 0x0F) << 16);
    let limit = if (gran_byte & 0x80) != 0 {
        (lim20 << 12) | 0xFFF
    } else {
        lim20
    };
    cpu.segs[seg_idx] = SegmentReg {
        selector: sel,
        base,
        limit,
        access,
        gran: gran_byte & 0xF0,
        valid: (access & 0x80) != 0,
    };
}

/// Switches CPU cleanly from real mode into 16-bit or 32-bit DPMI 0.9 Protected Mode
/// (`CALL FAR` to `HLE_BIOS_SEG:DPMI_SWITCH`, `AX bit 0 = 1` for 32-bit client).
///
/// Per DPMI 0.9 spec Section 5.2, the switch ALWAYS returns to the caller with a **16-bit**
/// CS descriptor (`0x000C`, `D = 0`, 64 KiB limit); 32-bit clients then allocate/configure a
/// 32-bit CS via `INT 31h 0000h..0009h` and far-jump into 32-bit code (`DOS-13`).
pub fn handle_dpmi_enter_pm(cpu: &mut X86State, bus: &mut DosBus) {
    let is_32bit = (cpu.reg16(reg::AX) & 0x0001) != 0;

    // Pop real-mode FAR return address (IP, CS) off caller's stack
    let sp = cpu.reg16(reg::SP);
    let ss_base = cpu.segs[seg::SS].base;
    let ret_ip = bus.read16(ss_base.wrapping_add(u32::from(sp)));
    let ret_cs = bus.read16(ss_base.wrapping_add(u32::from(sp.wrapping_add(2))));
    cpu.set_reg16(reg::SP, sp.wrapping_add(4));

    let ds_base = cpu.segs[seg::DS].base;
    let ss_orig_base = ss_base;
    let cs_orig_base = u32::from(ret_cs) << 4;
    let psp_base = u32::from(bus.dos.psp_seg) << 4;

    // Enable A20 gate automatically for DPMI clients
    if bus.config.profile.has_a20_gate() {
        bus.chipset.a20_enabled = true;
    }

    // Populate clean GDT at DPMI_GDT_PHYS (0x000E_0000):
    // 0x00: null
    // 0x08: Flat 32-bit code  (base 0, limit 4 GiB)
    // 0x10: Flat 32-bit data  (base 0, limit 4 GiB)
    // 0x18: LDT system desc   (base DPMI_LDT_PHYS, limit 0x0FFF = 512 entries)
    // 0x20: 16-bit stub code  (base 0x000E_1800, limit 0xFFFF, D=0 for 16-bit DPMI IDT stubs)
    write_x86_desc(bus, DPMI_GDT_PHYS, 0, 0, 0, 0);
    write_x86_desc(bus, DPMI_GDT_PHYS + 0x08, 0, 0xF_FFFF, 0x9B, 0x0C);
    write_x86_desc(bus, DPMI_GDT_PHYS + 0x10, 0, 0xF_FFFF, 0x93, 0x0C);
    write_x86_desc(bus, DPMI_GDT_PHYS + 0x18, DPMI_LDT_PHYS, 0x0FFF, 0x82, 0x00);
    write_x86_desc(bus, DPMI_GDT_PHYS + 0x20, 0x000E_1800, 0xFFFF, 0x9B, 0x00);

    // Populate LDT at DPMI_LDT_PHYS (0x000E_2000):
    // 0x0C (idx 1, TI=1, RPL=0): caller CS — ALWAYS 16-bit (`D=0`) per DPMI 0.9 spec!
    // 0x14 (idx 2, TI=1): caller DS (16-bit 64 KiB)
    // 0x1C (idx 3, TI=1): caller SS (16-bit 64 KiB)
    // 0x24 (idx 4, TI=1): PSP ES    (base = psp_base, 64 KiB)
    // 0x2C (idx 5, TI=1): Flat 4 GiB Data selector (base = 0, limit = 4 GiB, 32-bit)
    write_x86_desc(bus, DPMI_LDT_PHYS + 0x08, cs_orig_base, 0xFFFF, 0x9B, 0x00);
    write_x86_desc(bus, DPMI_LDT_PHYS + 0x10, ds_base, 0xFFFF, 0x93, 0x00);
    write_x86_desc(bus, DPMI_LDT_PHYS + 0x18, ss_orig_base, 0xFFFF, 0x93, 0x00);
    write_x86_desc(bus, DPMI_LDT_PHYS + 0x20, psp_base, 0xFFFF, 0x93, 0x00);
    write_x86_desc(bus, DPMI_LDT_PHYS + 0x28, 0, 0xF_FFFF, 0x93, 0x0C);

    // Populate clean 256-entry Protected-Mode IDT at DPMI_IDT_PHYS (0x000E_1000) +
    // PM IRQ EOI/IRET handlers at 0x000E_1800 so hardware IRQs never triple-fault in PM!
    let stub_iret_phys: u32 = 0x000E_1800;
    let stub_master_eoi_phys: u32 = 0x000E_1810;
    let stub_slave_eoi_phys: u32 = 0x000E_1820;
    bus.write_phys_raw8(stub_iret_phys, 0xCF);
    for (i, &b) in [0x50u8, 0xB0, 0x20, 0xE6, 0x20, 0x58, 0xCF]
        .iter()
        .enumerate()
    {
        bus.write_phys_raw8(stub_master_eoi_phys + i as u32, b);
    }
    for (i, &b) in [0x50u8, 0xB0, 0x20, 0xE6, 0xA0, 0xE6, 0x20, 0x58, 0xCF]
        .iter()
        .enumerate()
    {
        bus.write_phys_raw8(stub_slave_eoi_phys + i as u32, b);
    }
    let idt_sel: u16 = if is_32bit { 0x0008 } else { 0x0020 };
    bus.dos.dpmi_pm_hooked = [0; 4];
    for vec in 0..=255u8 {
        let target_phys = if (0x08..=0x0F).contains(&vec) {
            stub_master_eoi_phys
        } else if (0x70..=0x77).contains(&vec) {
            stub_slave_eoi_phys
        } else {
            stub_iret_phys
        };
        let target_off = if is_32bit {
            target_phys
        } else {
            target_phys - 0x000E_1800
        };
        bus.dos.dpmi_pm_vectors[usize::from(vec)] = (idt_sel, target_off);
        write_dpmi_idt_gate(bus, vec, idt_sel, target_off, is_32bit);
    }

    // Load GDTR / IDTR / LDTR and enable CR0.PE
    cpu.gdtr.base = DPMI_GDT_PHYS;
    cpu.gdtr.limit = 0x00FF;
    cpu.idtr.base = DPMI_IDT_PHYS;
    cpu.idtr.limit = 0x07FF;
    cpu.ldtr.selector = 0x0018;
    cpu.ldtr.base = DPMI_LDT_PHYS;
    cpu.ldtr.limit = 0x0FFF;
    cpu.ldtr.access = 0x82;
    cpu.ldtr.valid = true;
    cpu.cr0 |= cr0::PE;
    cpu.cpl = 0;
    cpu.gpr[reg::ESP] &= 0x0000_FFFF;

    // Load PM segment caches (`CS=0x000C` is 16-bit `gran=0x00` per DPMI 0.9!)
    cpu.segs[seg::CS] = SegmentReg {
        selector: 0x000C, // LDT idx 1 (16-bit CS, D=0!)
        base: cs_orig_base,
        limit: 0xFFFF,
        access: 0x9A,
        gran: 0x00,
        valid: true,
    };
    cpu.segs[seg::DS] = SegmentReg {
        selector: 0x0014, // LDT idx 2 (16-bit DS)
        base: ds_base,
        limit: 0xFFFF,
        access: 0x92,
        gran: 0x00,
        valid: true,
    };
    cpu.segs[seg::SS] = SegmentReg {
        selector: 0x001C, // LDT idx 3 (16-bit SS)
        base: ss_orig_base,
        limit: 0xFFFF,
        access: 0x92,
        gran: 0x00,
        valid: true,
    };
    cpu.segs[seg::ES] = SegmentReg {
        selector: 0x0024, // LDT idx 4 (PSP)
        base: psp_base,
        limit: 0xFFFF,
        access: 0x92,
        gran: 0x00,
        valid: true,
    };
    cpu.segs[seg::FS] = SegmentReg {
        selector: 0x002C, // LDT idx 5 (Flat 4 GiB)
        base: 0,
        limit: u32::MAX,
        access: 0x92,
        gran: 0xC0,
        valid: true,
    };
    cpu.segs[seg::GS] = cpu.segs[seg::FS];

    bus.dos.dpmi_active = true;
    bus.dos.dpmi_32bit = is_32bit;
    bus.dos.dpmi_ldt_next_idx = 6;
    cpu.eip = u32::from(ret_ip);
    cpu.set_flag(eflags::CF, false);
    cpu.mark_smc_all();
}

/// Protected-mode software interrupt HLE hook (`X86Bus::on_pm_int`).
///
/// Skips HLE interception when the DPMI client has hooked `vector` via `AX=0205h` / PM `AH=25h`,
/// allowing normal IDT delivery (`DOS-06`).
pub fn handle_pm_int(vector: u8, cpu: &mut X86State, bus: &mut DosBus) -> bool {
    if !bus.dos.dpmi_active || bus.byo_bios.is_some() {
        return false;
    }
    if bus.dos.is_dpmi_pm_vector_hooked(vector) {
        return false;
    }
    match vector {
        0x20 => {
            handle_int_20(cpu, bus);
            true
        }
        0x31 => {
            handle_dpmi_int31(cpu, bus);
            true
        }
        0x10 => {
            handle_int_10(cpu, bus);
            true
        }
        0x21 => {
            handle_int_21(cpu, bus);
            true
        }
        0x33 => {
            handle_int_33(cpu, bus);
            true
        }
        _ => false,
    }
}

/// Protected-mode hypercall trap hook (`X86Bus::on_pm_trap`) for VBE 2.0 PM interface stubs.
pub fn handle_pm_trap(_cs: u16, eip: u32, cpu: &mut X86State, bus: &mut DosBus) -> bool {
    if bus.byo_bios.is_some() {
        return false;
    }
    let phys = cpu.segs[seg::CS].base.wrapping_add(eip);
    let pm_base = 0x000F_0000u32 + u32::from(stub_off::VBE_PM_TABLE);
    if phys == pm_base + 8 {
        // VBE 2.0 PM SetWindow
        bus.video.vbe_regs[crate::video::vbe_reg::BANK] = cpu.reg16(reg::DX) & 0x3F;
        return true;
    }
    if phys == pm_base + 11 {
        // VBE 2.0 PM SetDisplayStart
        bus.video.vbe_regs[crate::video::vbe_reg::X_OFFSET] = cpu.reg16(reg::CX);
        bus.video.vbe_regs[crate::video::vbe_reg::Y_OFFSET] = cpu.reg16(reg::DX);
        return true;
    }
    if phys == pm_base + 14 {
        return true;
    }
    false
}

/// DPMI 0.9 `INT 31h` service dispatcher.
fn handle_dpmi_int31(cpu: &mut X86State, bus: &mut DosBus) {
    let ax = cpu.reg16(reg::AX);
    match ax {
        0x0000 => {
            // Allocate LDT Descriptors (CX = count -> AX = base selector)
            let count = cpu.reg16(reg::CX).max(1);
            let idx = bus.dos.dpmi_ldt_next_idx;
            if u32::from(idx) + u32::from(count) >= 512 {
                cpu.set_flag(eflags::CF, true);
                return;
            }
            for i in 0..count {
                let p = DPMI_LDT_PHYS + u32::from(idx + i) * 8;
                write_x86_desc(bus, p, 0, 0xF_FFFF, 0x92, 0x0C);
            }
            bus.dos.dpmi_ldt_next_idx = idx + count;
            cpu.set_reg16(reg::AX, (idx << 3) | 0x04); // TI=1, RPL=0
            cpu.set_flag(eflags::CF, false);
        }
        0x0001 => {
            // Free LDT Descriptor
            cpu.set_flag(eflags::CF, false);
        }
        0x0002 => {
            // Segment to Descriptor (BX = real-mode seg -> AX = selector)
            let rm_seg = cpu.reg16(reg::BX);
            let idx = bus.dos.dpmi_ldt_next_idx;
            if idx >= 511 {
                cpu.set_flag(eflags::CF, true);
                return;
            }
            let p = DPMI_LDT_PHYS + u32::from(idx) * 8;
            write_x86_desc(bus, p, u32::from(rm_seg) << 4, 0xFFFF, 0x92, 0x00);
            bus.dos.dpmi_ldt_next_idx = idx + 1;
            cpu.set_reg16(reg::AX, (idx << 3) | 0x04);
            cpu.set_flag(eflags::CF, false);
        }
        0x0003 => {
            cpu.set_reg16(reg::AX, 8);
            cpu.set_flag(eflags::CF, false);
        }
        0x0006 => {
            // Get Segment Base Address (BX = sel -> CX:DX = base)
            let idx = u32::from(cpu.reg16(reg::BX) >> 3);
            let tbl = if (cpu.reg16(reg::BX) & 4) != 0 {
                DPMI_LDT_PHYS
            } else {
                DPMI_GDT_PHYS
            };
            let p = tbl + idx * 8;
            let base = u32::from(bus.peek_phys_raw8(p + 2))
                | (u32::from(bus.peek_phys_raw8(p + 3)) << 8)
                | (u32::from(bus.peek_phys_raw8(p + 4)) << 16)
                | (u32::from(bus.peek_phys_raw8(p + 7)) << 24);
            cpu.set_reg16(reg::CX, (base >> 16) as u16);
            cpu.set_reg16(reg::DX, (base & 0xFFFF) as u16);
            cpu.set_flag(eflags::CF, false);
        }
        0x0007 => {
            // Set Segment Base Address (BX = sel, CX:DX = 32-bit base)
            let sel = cpu.reg16(reg::BX);
            let base = (u32::from(cpu.reg16(reg::CX)) << 16) | u32::from(cpu.reg16(reg::DX));
            let idx = u32::from(sel >> 3);
            let tbl = if (sel & 4) != 0 {
                DPMI_LDT_PHYS
            } else {
                DPMI_GDT_PHYS
            };
            let p = tbl + idx * 8;
            bus.write_phys_raw8(p + 2, (base & 0xFF) as u8);
            bus.write_phys_raw8(p + 3, ((base >> 8) & 0xFF) as u8);
            bus.write_phys_raw8(p + 4, ((base >> 16) & 0xFF) as u8);
            bus.write_phys_raw8(p + 7, ((base >> 24) & 0xFF) as u8);
            cpu.set_flag(eflags::CF, false);
        }
        0x0008 => {
            // Set Segment Limit (BX = sel, CX:DX = 32-bit limit)
            let sel = cpu.reg16(reg::BX);
            let lim32 = (u32::from(cpu.reg16(reg::CX)) << 16) | u32::from(cpu.reg16(reg::DX));
            let (lim20, g_bit) = if lim32 > 0x000F_FFFF {
                (lim32 >> 12, 0x80u8)
            } else {
                (lim32, 0x00u8)
            };
            let idx = u32::from(sel >> 3);
            let tbl = if (sel & 4) != 0 {
                DPMI_LDT_PHYS
            } else {
                DPMI_GDT_PHYS
            };
            let p = tbl + idx * 8;
            bus.write_phys_raw8(p, (lim20 & 0xFF) as u8);
            bus.write_phys_raw8(p + 1, ((lim20 >> 8) & 0xFF) as u8);
            let old_gran = bus.peek_phys_raw8(p + 6);
            bus.write_phys_raw8(
                p + 6,
                (old_gran & 0x70) | g_bit | (((lim20 >> 16) & 0x0F) as u8),
            );
            cpu.set_flag(eflags::CF, false);
        }
        0x0009 => {
            // Set Descriptor Access Rights (BX = sel, CL = access, CH = flags)
            let sel = cpu.reg16(reg::BX);
            let idx = u32::from(sel >> 3);
            let tbl = if (sel & 4) != 0 {
                DPMI_LDT_PHYS
            } else {
                DPMI_GDT_PHYS
            };
            let p = tbl + idx * 8;
            bus.write_phys_raw8(p + 5, cpu.reg8(reg8::CL));
            let old_gran = bus.peek_phys_raw8(p + 6);
            bus.write_phys_raw8(p + 6, (old_gran & 0x0F) | (cpu.reg8(reg8::CH) & 0xF0));
            cpu.set_flag(eflags::CF, false);
        }
        0x0100 => {
            // Allocate DOS Memory Block (BX = paras -> AX = real seg, DX = PM sel)
            let paras = cpu.reg16(reg::BX);
            if paras == 0 {
                cpu.set_reg16(reg::AX, 0x0008);
                cpu.set_flag(eflags::CF, true);
                return;
            }
            if bus.dos.dpmi_ldt_next_idx >= 511 {
                cpu.set_reg16(reg::AX, 0x8011); // Descriptor unavailable
                cpu.set_flag(eflags::CF, true);
                return;
            }
            let psp = bus.dos.psp_seg;
            match bus.dos.alloc_conv_mem(paras, psp) {
                Ok(rm_seg) => {
                    let idx = bus.dos.dpmi_ldt_next_idx;
                    bus.dos.dpmi_ldt_next_idx = idx + 1;
                    let p = DPMI_LDT_PHYS + u32::from(idx) * 8;
                    write_x86_desc(
                        bus,
                        p,
                        u32::from(rm_seg) << 4,
                        (u32::from(paras) * 16).saturating_sub(1),
                        0x92,
                        0x00,
                    );
                    cpu.set_reg16(reg::AX, rm_seg);
                    cpu.set_reg16(reg::DX, (idx << 3) | 0x04);
                    cpu.set_flag(eflags::CF, false);
                }
                Err(largest) => {
                    cpu.set_reg16(reg::AX, 0x08);
                    cpu.set_reg16(reg::BX, largest);
                    cpu.set_flag(eflags::CF, true);
                }
            }
        }
        0x0200 => {
            let bl = cpu.reg8(reg8::BL);
            cpu.set_reg16(reg::DX, bus.peek_conv_ram16(u32::from(bl) * 4));
            cpu.set_reg16(reg::CX, bus.peek_conv_ram16(u32::from(bl) * 4 + 2));
            cpu.set_flag(eflags::CF, false);
        }
        0x0201 => {
            let bl = cpu.reg8(reg8::BL);
            write_ivt(bus, bl, cpu.reg16(reg::CX), cpu.reg16(reg::DX));
            cpu.set_flag(eflags::CF, false);
        }
        0x0204 => {
            let (s, o) = bus.dos.dpmi_pm_vectors[usize::from(cpu.reg8(reg8::BL))];
            cpu.set_reg16(reg::CX, s);
            if bus.dos.dpmi_32bit {
                cpu.set_reg32(reg::EDX, o);
            } else {
                cpu.set_reg16(reg::DX, o as u16);
            }
            cpu.set_flag(eflags::CF, false);
        }
        0x0205 => {
            // Set Protected-Mode Interrupt Vector: writes 8-byte IDT gate at DPMI_IDT_PHYS + vec*8!
            let vec = cpu.reg8(reg8::BL);
            let sel = cpu.reg16(reg::CX);
            let off = if bus.dos.dpmi_32bit {
                cpu.reg32(reg::EDX)
            } else {
                u32::from(cpu.reg16(reg::DX))
            };
            set_dpmi_pm_vector(cpu, bus, vec, sel, off);
            cpu.set_flag(eflags::CF, false);
        }
        0x0300 => {
            // Simulate Real-Mode Interrupt (BL = int num, ES:EDI/DI = 50-byte RM call struct)
            let int_num = cpu.reg8(reg8::BL);
            let rm_ptr = cpu.segs[seg::ES].base.wrapping_add(if cpu.cs_is_32() {
                cpu.reg32(reg::EDI)
            } else {
                u32::from(cpu.reg16(reg::DI))
            });
            let mut rm_cpu = X86State::new(cpu.model);
            rm_cpu.set_reg32(reg::EDI, bus.read32(rm_ptr));
            rm_cpu.set_reg32(reg::ESI, bus.read32(rm_ptr + 4));
            rm_cpu.set_reg32(reg::EBP, bus.read32(rm_ptr + 8));
            rm_cpu.set_reg32(reg::EBX, bus.read32(rm_ptr + 16));
            rm_cpu.set_reg32(reg::EDX, bus.read32(rm_ptr + 20));
            rm_cpu.set_reg32(reg::ECX, bus.read32(rm_ptr + 24));
            rm_cpu.set_reg32(reg::EAX, bus.read32(rm_ptr + 28));
            rm_cpu.eflags = u32::from(bus.read16(rm_ptr + 32));
            rm_cpu.segs[seg::ES] = SegmentReg::new_real(bus.read16(rm_ptr + 34));
            rm_cpu.segs[seg::DS] = SegmentReg::new_real(bus.read16(rm_ptr + 36));
            rm_cpu.segs[seg::FS] = SegmentReg::new_real(bus.read16(rm_ptr + 38));
            rm_cpu.segs[seg::GS] = SegmentReg::new_real(bus.read16(rm_ptr + 40));
            let rm_sp = bus.read16(rm_ptr + 46);
            let rm_ss = bus.read16(rm_ptr + 48);
            rm_cpu.set_reg16(reg::SP, rm_sp);
            rm_cpu.segs[seg::SS] = SegmentReg::new_real(rm_ss);

            // Prevent `set_iret_cf`/`set_iret_zf` from ever touching IVT `[0000:0004]`!
            let prev_rm_sim = bus.dos.in_dpmi_rm_sim;
            bus.dos.in_dpmi_rm_sim = true;
            match int_num {
                0x10 => handle_int_10(&mut rm_cpu, bus),
                0x11 => rm_cpu.set_reg16(reg::AX, bus.peek_conv_ram16(0x0410)),
                0x12 => rm_cpu.set_reg16(reg::AX, bus.peek_conv_ram16(0x0413)),
                0x13 => handle_int_13(&mut rm_cpu, bus),
                0x14 => handle_int_14(&mut rm_cpu, bus),
                0x15 => handle_int_15(&mut rm_cpu, bus),
                0x16 => handle_int_16(&mut rm_cpu, bus),
                0x17 => rm_cpu.set_reg8(reg8::AH, 0x90),
                0x1A => handle_int_1a(&mut rm_cpu, bus),
                0x21 => handle_int_21(&mut rm_cpu, bus),
                0x2F => handle_int_2f(&mut rm_cpu, bus),
                0x33 => handle_int_33(&mut rm_cpu, bus),
                0x67 => handle_int_67(&mut rm_cpu, bus),
                _ => {}
            }
            bus.dos.in_dpmi_rm_sim = prev_rm_sim;

            // Propagate any SMC dirty pages written by the simulated RM interrupt onto the real CPU
            if rm_cpu.dirty_overflow {
                cpu.mark_smc_all();
            } else {
                for i in 0..usize::from(rm_cpu.dirty_page_count) {
                    cpu.mark_smc_page(rm_cpu.dirty_pages[i]);
                }
            }

            bus.write32(rm_ptr, rm_cpu.reg32(reg::EDI));
            bus.write32(rm_ptr + 4, rm_cpu.reg32(reg::ESI));
            bus.write32(rm_ptr + 8, rm_cpu.reg32(reg::EBP));
            bus.write32(rm_ptr + 16, rm_cpu.reg32(reg::EBX));
            bus.write32(rm_ptr + 20, rm_cpu.reg32(reg::EDX));
            bus.write32(rm_ptr + 24, rm_cpu.reg32(reg::ECX));
            bus.write32(rm_ptr + 28, rm_cpu.reg32(reg::EAX));
            bus.write16(rm_ptr + 32, (rm_cpu.eflags & 0xFFFF) as u16);
            bus.write16(rm_ptr + 34, rm_cpu.segs[seg::ES].selector);
            bus.write16(rm_ptr + 36, rm_cpu.segs[seg::DS].selector);
            cpu.set_flag(eflags::CF, false);
        }
        0x0400 => {
            // Get DPMI Version (`0.90`, 32-bit, 80386, PIC bases `0x08` / `0x70`)
            cpu.set_reg16(reg::AX, 0x005A);
            cpu.set_reg16(reg::BX, 0x0001);
            cpu.set_reg8(reg8::CL, 0x03);
            cpu.set_reg8(reg8::DH, 0x08);
            cpu.set_reg8(reg8::DL, 0x70);
            cpu.set_flag(eflags::CF, false);
        }
        0x0500 => {
            // Get Free Memory Information (ES:EDI 48-byte buffer) from free-range allocator
            let dst = cpu.segs[seg::ES].base.wrapping_add(if cpu.cs_is_32() {
                cpu.reg32(reg::EDI)
            } else {
                u32::from(cpu.reg16(reg::DI))
            });
            let largest_bytes = bus.dos.ext_ram_largest_free_bytes() as u32;
            let free_bytes = bus.dos.ext_ram_free_bytes() as u32;
            let free_pages = free_bytes / 4096;
            let largest_pages = largest_bytes / 4096;
            bus.write32(dst, largest_bytes);
            bus.write32(dst + 4, largest_pages);
            bus.write32(dst + 8, free_pages);
            bus.write32(dst + 12, (bus.ext_ram.len() / 4096) as u32);
            bus.write32(dst + 16, free_pages);
            bus.write32(dst + 20, free_pages);
            bus.write32(dst + 24, (bus.ext_ram.len() / 4096) as u32);
            bus.write32(dst + 28, free_pages);
            bus.write32(dst + 32, 0);
            cpu.set_flag(eflags::CF, false);
        }
        0x0501 => {
            // Allocate Memory Block (`BX:CX` bytes -> `BX:CX` linear base, `SI:DI` handle)
            let size = (u32::from(cpu.reg16(reg::BX)) << 16) | u32::from(cpu.reg16(reg::CX));
            if size == 0 {
                cpu.set_reg16(reg::AX, 0x8021);
                cpu.set_flag(eflags::CF, true);
                return;
            }
            let Some((ext_off, _aligned)) = bus.dos.alloc_ext_ram(size as usize) else {
                cpu.set_reg16(reg::AX, 0x8013);
                cpu.set_flag(eflags::CF, true);
                return;
            };
            let phys = 0x0010_0000u32 + (ext_off as u32);
            let h = bus.dos.dpmi_next_mem_handle;
            bus.dos.dpmi_next_mem_handle = bus.dos.dpmi_next_mem_handle.wrapping_add(1).max(1);
            bus.dos.dpmi_mem_blocks.insert(
                h,
                DpmiMemBlock {
                    phys_base: phys,
                    size_bytes: size,
                },
            );
            cpu.set_reg16(reg::BX, (phys >> 16) as u16);
            cpu.set_reg16(reg::CX, (phys & 0xFFFF) as u16);
            cpu.set_reg16(reg::SI, (h >> 16) as u16);
            cpu.set_reg16(reg::DI, (h & 0xFFFF) as u16);
            cpu.set_flag(eflags::CF, false);
        }
        0x0502 => {
            let h = (u32::from(cpu.reg16(reg::SI)) << 16) | u32::from(cpu.reg16(reg::DI));
            if let Some(blk) = bus.dos.dpmi_mem_blocks.remove(&h) {
                let ext_off = blk.phys_base.saturating_sub(0x0010_0000) as usize;
                let aligned = ((blk.size_bytes as usize).saturating_add(4095)) & !4095;
                bus.dos.free_ext_ram(ext_off, aligned);
                cpu.set_flag(eflags::CF, false);
            } else {
                cpu.set_reg16(reg::AX, 0x8023); // Invalid handle
                cpu.set_flag(eflags::CF, true);
            }
        }
        0x0600 | 0x0601 => {
            // Lock / Unlock Linear Region -> success
            cpu.set_flag(eflags::CF, false);
        }
        0x0800 => {
            // Physical Address Mapping (`BX:CX` phys base -> `BX:CX` 1:1 linear base, e.g. VBE LFB `0xE000_0000`!)
            cpu.set_flag(eflags::CF, false);
        }
        _ => {
            cpu.set_reg16(reg::AX, 0x8001); // Unsupported DPMI function
            cpu.set_flag(eflags::CF, true);
        }
    }
}
