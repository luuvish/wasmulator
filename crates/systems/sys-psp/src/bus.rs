// SPDX-License-Identifier: MIT
//! PSP Memory Map, 4 KiB Fastmem + Dirty-Page Write-Watch, `GeMemory`, and zero-`dyn` `BusMips`.
//!
//! Address map (all user/uncached/KSEG0/KSEG1 mirrors resolve via `addr & 0x1FFF_FFFF`):
//! - `0x0001_0000..0x0001_4000`: 16 KiB Scratchpad RAM
//! - `0x0400_0000..0x0420_0000`: 2 MiB EDRAM VRAM (mirrored across `0x0400_0000..0x0480_0000`)
//! - `0x0800_0000..0x0A00_0000` (or `0x0C00_0000` in 64 MiB mode): 32/64 MiB Main RAM
//!   (User partition begins at `0x0880_0000`; mirrors at `0x4800_0000`, `0x8800_0000`, `0xA800_0000`)

use wasmulator_cpu_mips_allegrex::{AllegrexState, BusMips, SyscallAction};
use wasmulator_psp_ge::{GeMemory, PspGe};
use wasmulator_runtime_common::{FastmemPageTable, PageKind, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};
use wasmulator_sound_psp::{PspAudioMixer, SasCore};

use crate::hle::{PspHleKernel, SYSCALL_CALLBACK_RET_TRAMPOLINE, SYSCALL_THREAD_EXIT_TRAMPOLINE};
use crate::loader::UmdDisc;
use crate::profile::{PspConfig, PSP_DEFAULT_RAM_MB, PSP_MAX_RAM_MB};

/// Scratchpad base address (`16 KiB`).
pub const SCRATCHPAD_BASE: u32 = 0x0001_0000;
/// Scratchpad size in bytes (`16 KiB`).
pub const SCRATCHPAD_BYTES: usize = 16 * 1024;

/// On-chip EDRAM base address (`2 MiB`).
pub const EDRAM_BASE: u32 = 0x0400_0000;
/// On-chip EDRAM size in bytes (`2 MiB`).
pub const EDRAM_BYTES: usize = 2 * 1024 * 1024;

/// Main RAM base address (`0x0800_0000`).
pub const MAIN_RAM_BASE: u32 = 0x0800_0000;
/// User-space Main RAM base address (`0x0880_0000`, after 8 MiB kernel region).
pub const USER_RAM_BASE: u32 = 0x0880_0000;
/// Default Main RAM capacity (`32 MiB`, PSP-1000).
pub const DEFAULT_MAIN_RAM_BYTES: usize = (PSP_DEFAULT_RAM_MB as usize) * 1024 * 1024;
/// Maximum Main RAM capacity (`64 MiB`, PSP-2000/3000).
pub const MAX_MAIN_RAM_BYTES: usize = (PSP_MAX_RAM_MB as usize) * 1024 * 1024;

/// Kernel trampoline address placed in `$ra` when starting threads (`syscall EXIT; nop`).
pub const THREAD_EXIT_TRAMPOLINE_ADDR: u32 = 0x0800_0100;
/// Kernel trampoline address placed in `$ra` when invoking callbacks (`syscall CB_RET; nop`).
pub const CALLBACK_RET_TRAMPOLINE_ADDR: u32 = 0x0800_0120;

/// Number of 4 KiB pages covering physical `0x0000_0000..0x0C00_0000` (`49,152` pages).
const FASTMEM_VIRTUAL_PAGES: usize = 0x0C00_0000 >> PAGE_SHIFT;

/// Guest PSP memory arrays paired with a 4 KiB [`FastmemPageTable`] and dual write-watch bitsets
/// powering both O(dirty) Adaptive Rewind and O(1) CPU I-cache/block invalidation.
pub struct PspMemory {
    pub main_ram: Vec<u8>,
    pub edram: Vec<u8>,
    pub scratchpad: [u8; SCRATCHPAD_BYTES],
    pub fastmem: FastmemPageTable,
    pub smc_pages: Vec<u64>,
    pub smc_any: bool,
    pub full_icache_dirty: bool,
    pub edram_cpu_read_addr: Option<u32>,
    pub edram_cpu_written: bool,
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u32, u32, bool)>,
}

impl PspMemory {
    /// Allocates PSP Main RAM (`ram_bytes` = 32 or 64 MiB), 2 MiB EDRAM, 16 KiB Scratchpad,
    /// and configures the 4 KiB Fastmem page table.
    pub fn new(ram_bytes: usize) -> Self {
        let clamped = if ram_bytes >= MAX_MAIN_RAM_BYTES {
            MAX_MAIN_RAM_BYTES
        } else {
            DEFAULT_MAIN_RAM_BYTES
        };
        let ram_pages = clamped >> PAGE_SHIFT;
        let mut fastmem = FastmemPageTable::new(FASTMEM_VIRTUAL_PAGES, ram_pages);
        let ram_start_page = (MAIN_RAM_BASE as usize) >> PAGE_SHIFT;
        for p in 0..ram_pages {
            fastmem.map_ram_page(ram_start_page + p, p << PAGE_SHIFT, p);
        }
        let smc_words = ram_pages.div_ceil(64);
        let mut mem = Self {
            main_ram: vec![0u8; clamped],
            edram: vec![0u8; EDRAM_BYTES],
            scratchpad: [0u8; SCRATCHPAD_BYTES],
            fastmem,
            smc_pages: vec![0u64; smc_words],
            smc_any: false,
            full_icache_dirty: false,
            edram_cpu_read_addr: None,
            edram_cpu_written: false,
            track_mem_access: false,
            last_mem_access: None,
        };
        mem.install_kernel_trampolines();
        mem.mark_all_dirty();
        mem
    }

    /// Zeroes RAM/EDRAM/Scratchpad, re-installs kernel trampolines, and marks all pages dirty.
    pub fn reset(&mut self) {
        self.main_ram.fill(0);
        self.edram.fill(0);
        self.scratchpad.fill(0);
        self.edram_cpu_read_addr = None;
        self.edram_cpu_written = false;
        self.last_mem_access = None;
        self.install_kernel_trampolines();
        self.mark_all_dirty();
    }

    /// Installs tiny clean-room kernel exit/callback return trampolines in Kernel RAM.
    pub fn install_kernel_trampolines(&mut self) {
        let exit_insn = 0x0000_000C | ((SYSCALL_THREAD_EXIT_TRAMPOLINE & 0xF_FFFF) << 6);
        self.write32(THREAD_EXIT_TRAMPOLINE_ADDR, exit_insn);
        self.write32(THREAD_EXIT_TRAMPOLINE_ADDR + 4, 0);

        let cb_insn = 0x0000_000C | ((SYSCALL_CALLBACK_RET_TRAMPOLINE & 0xF_FFFF) << 6);
        self.write32(CALLBACK_RET_TRAMPOLINE_ADDR, cb_insn);
        self.write32(CALLBACK_RET_TRAMPOLINE_ADDR + 4, 0);
    }

    #[inline(always)]
    pub fn ram_len(&self) -> usize {
        self.main_ram.len()
    }

    #[inline(always)]
    pub fn mark_main_ram_dirty(&mut self, page_idx: usize) {
        self.fastmem.dirty_bitset_mut().mark_dirty(page_idx);
        let word_idx = page_idx >> 6;
        if let Some(w) = self.smc_pages.get_mut(word_idx) {
            *w |= 1u64 << (page_idx & 63);
            self.smc_any = true;
        }
    }

    pub fn mark_all_dirty(&mut self) {
        self.fastmem.dirty_bitset_mut().mark_all_dirty();
        self.smc_pages.fill(0);
        self.smc_any = false;
        self.full_icache_dirty = true;
    }

    /// Resolves any Main RAM virtual address (`0x08..`, `0x48..`, `0x88..`, `0xA8..`) into its
    /// byte offset inside `main_ram` via the 4 KiB [`FastmemPageTable`].
    #[inline(always)]
    pub fn main_ram_offset(&self, addr: u32) -> Option<(usize, usize)> {
        let phys = (addr & 0x1FFF_FFFF) as usize;
        let page = phys >> PAGE_SHIFT;
        let off = phys & PAGE_MASK;
        match self.fastmem.entry(page).kind {
            PageKind::Ram {
                backing_offset,
                dirty_page_index,
            } => Some((backing_offset + off, dirty_page_index)),
            _ => None,
        }
    }

    // ---- Side-Effect-Free Peek Accessors ----

    #[inline(always)]
    pub fn peek8(&self, addr: u32) -> u8 {
        if let Some((off, _)) = self.main_ram_offset(addr) {
            return self.main_ram[off];
        }
        let phys = addr & 0x1FFF_FFFF;
        if (EDRAM_BASE..EDRAM_BASE + 0x0080_0000).contains(&phys) {
            self.edram[(phys as usize) & (EDRAM_BYTES - 1)]
        } else if (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_BYTES as u32).contains(&phys) {
            self.scratchpad[(phys - SCRATCHPAD_BASE) as usize]
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn peek16(&self, addr: u32) -> u16 {
        let aligned = addr & !1;
        if let Some((off, _)) = self.main_ram_offset(aligned) {
            if off + 2 <= self.main_ram.len() {
                return u16::from_le_bytes([self.main_ram[off], self.main_ram[off + 1]]);
            }
        }
        let lo = u16::from(self.peek8(aligned));
        let hi = u16::from(self.peek8(aligned.wrapping_add(1)));
        lo | (hi << 8)
    }

    #[inline(always)]
    pub fn peek32(&self, addr: u32) -> u32 {
        let aligned = addr & !3;
        if let Some((off, _)) = self.main_ram_offset(aligned) {
            if off + 4 <= self.main_ram.len() {
                return u32::from_le_bytes([
                    self.main_ram[off],
                    self.main_ram[off + 1],
                    self.main_ram[off + 2],
                    self.main_ram[off + 3],
                ]);
            }
        }
        let phys = aligned & 0x1FFF_FFFF;
        if (EDRAM_BASE..EDRAM_BASE + 0x0080_0000).contains(&phys) {
            let off = (phys as usize) & (EDRAM_BYTES - 1);
            if off + 4 <= EDRAM_BYTES {
                return u32::from_le_bytes([
                    self.edram[off],
                    self.edram[off + 1],
                    self.edram[off + 2],
                    self.edram[off + 3],
                ]);
            }
        }
        if (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_BYTES as u32).contains(&phys) {
            let off = (phys - SCRATCHPAD_BASE) as usize;
            if off + 4 <= SCRATCHPAD_BYTES {
                return u32::from_le_bytes([
                    self.scratchpad[off],
                    self.scratchpad[off + 1],
                    self.scratchpad[off + 2],
                    self.scratchpad[off + 3],
                ]);
            }
        }
        let b0 = u32::from(self.peek8(aligned));
        let b1 = u32::from(self.peek8(aligned.wrapping_add(1)));
        let b2 = u32::from(self.peek8(aligned.wrapping_add(2)));
        let b3 = u32::from(self.peek8(aligned.wrapping_add(3)));
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    // ---- Fast Read / Write Methods ----

    #[inline(always)]
    pub fn read8(&self, addr: u32) -> u8 {
        self.peek8(addr)
    }

    #[inline(always)]
    pub fn read16(&self, addr: u32) -> u16 {
        self.peek16(addr)
    }

    #[inline(always)]
    pub fn read32(&self, addr: u32) -> u32 {
        self.peek32(addr)
    }

    #[inline(always)]
    pub fn write8(&mut self, addr: u32, val: u8) {
        if let Some((off, dirty_page)) = self.main_ram_offset(addr) {
            self.main_ram[off] = val;
            self.mark_main_ram_dirty(dirty_page);
            return;
        }
        let phys = addr & 0x1FFF_FFFF;
        if (EDRAM_BASE..EDRAM_BASE + 0x0080_0000).contains(&phys) {
            self.edram[(phys as usize) & (EDRAM_BYTES - 1)] = val;
            self.edram_cpu_written = true;
        } else if (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_BYTES as u32).contains(&phys) {
            self.scratchpad[(phys - SCRATCHPAD_BASE) as usize] = val;
        }
    }

    #[inline(always)]
    pub fn write16(&mut self, addr: u32, val: u16) {
        let aligned = addr & !1;
        let bytes = val.to_le_bytes();
        if let Some((off, dirty_page)) = self.main_ram_offset(aligned) {
            if off + 2 <= self.main_ram.len() {
                self.main_ram[off] = bytes[0];
                self.main_ram[off + 1] = bytes[1];
                self.mark_main_ram_dirty(dirty_page);
                return;
            }
        }
        self.write8(aligned, bytes[0]);
        self.write8(aligned.wrapping_add(1), bytes[1]);
    }

    #[inline(always)]
    pub fn write32(&mut self, addr: u32, val: u32) {
        let aligned = addr & !3;
        let bytes = val.to_le_bytes();
        if let Some((off, dirty_page)) = self.main_ram_offset(aligned) {
            if off + 4 <= self.main_ram.len() {
                self.main_ram[off..off + 4].copy_from_slice(&bytes);
                self.mark_main_ram_dirty(dirty_page);
                return;
            }
        }
        let phys = aligned & 0x1FFF_FFFF;
        if (EDRAM_BASE..EDRAM_BASE + 0x0080_0000).contains(&phys) {
            let off = (phys as usize) & (EDRAM_BYTES - 1);
            if off + 4 <= EDRAM_BYTES {
                self.edram[off..off + 4].copy_from_slice(&bytes);
                self.edram_cpu_written = true;
                return;
            }
        }
        if (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_BYTES as u32).contains(&phys) {
            let off = (phys - SCRATCHPAD_BASE) as usize;
            if off + 4 <= SCRATCHPAD_BYTES {
                self.scratchpad[off..off + 4].copy_from_slice(&bytes);
                return;
            }
        }
        for (i, &b) in bytes.iter().enumerate() {
            self.write8(aligned.wrapping_add(i as u32), b);
        }
    }

    /// Reads `dst.len()` bytes starting at guest address `addr` (fast contiguous slice path).
    pub fn read_bytes(&self, addr: u32, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        if let Some((off, _)) = self.main_ram_offset(addr) {
            if off
                .checked_add(dst.len())
                .is_some_and(|e| e <= self.main_ram.len())
            {
                dst.copy_from_slice(&self.main_ram[off..off + dst.len()]);
                return;
            }
        }
        let phys = addr & 0x1FFF_FFFF;
        if (EDRAM_BASE..EDRAM_BASE + EDRAM_BYTES as u32).contains(&phys) {
            let off = (phys - EDRAM_BASE) as usize;
            if off.checked_add(dst.len()).is_some_and(|e| e <= EDRAM_BYTES) {
                dst.copy_from_slice(&self.edram[off..off + dst.len()]);
                return;
            }
        }
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.peek8(addr.wrapping_add(i as u32));
        }
    }

    /// Writes `src` bytes starting at guest address `addr`, marking all affected RAM pages dirty.
    pub fn write_bytes(&mut self, addr: u32, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        if let Some((off, first_page)) = self.main_ram_offset(addr) {
            if let Some(end) = off.checked_add(src.len()) {
                if end <= self.main_ram.len() {
                    self.main_ram[off..end].copy_from_slice(src);
                    let last_page = (end - 1) >> PAGE_SHIFT;
                    for p in first_page..=last_page {
                        self.mark_main_ram_dirty(p);
                    }
                    return;
                }
            }
        }
        let phys = addr & 0x1FFF_FFFF;
        if (EDRAM_BASE..EDRAM_BASE + EDRAM_BYTES as u32).contains(&phys) {
            let off = (phys - EDRAM_BASE) as usize;
            if off.checked_add(src.len()).is_some_and(|e| e <= EDRAM_BYTES) {
                self.edram[off..off + src.len()].copy_from_slice(src);
                self.edram_cpu_written = true;
                return;
            }
        }
        for (i, &b) in src.iter().enumerate() {
            self.write8(addr.wrapping_add(i as u32), b);
        }
    }

    /// Zero-fills `len` bytes at guest address `addr` (e.g., ELF `.bss`).
    pub fn zero_bytes(&mut self, addr: u32, len: usize) {
        self.fill_bytes(addr, 0, len);
    }

    /// Fills `len` bytes at guest address `addr` with `val`, marking all affected RAM pages dirty.
    pub fn fill_bytes(&mut self, addr: u32, val: u8, len: usize) {
        if len == 0 {
            return;
        }
        if let Some((off, first_page)) = self.main_ram_offset(addr) {
            if let Some(end) = off.checked_add(len) {
                if end <= self.main_ram.len() {
                    self.main_ram[off..end].fill(val);
                    let last_page = (end - 1) >> PAGE_SHIFT;
                    for p in first_page..=last_page {
                        self.mark_main_ram_dirty(p);
                    }
                    return;
                }
            }
        }
        let phys = addr & 0x1FFF_FFFF;
        if (EDRAM_BASE..EDRAM_BASE + 0x0080_0000).contains(&phys) {
            let off = (phys as usize) & (EDRAM_BYTES - 1);
            if let Some(end) = off.checked_add(len) {
                if end <= EDRAM_BYTES {
                    self.edram[off..end].fill(val);
                    self.edram_cpu_written = true;
                    return;
                }
            }
        }
        if (SCRATCHPAD_BASE..SCRATCHPAD_BASE + SCRATCHPAD_BYTES as u32).contains(&phys) {
            let off = (phys - SCRATCHPAD_BASE) as usize;
            if let Some(end) = off.checked_add(len) {
                if end <= SCRATCHPAD_BYTES {
                    self.scratchpad[off..end].fill(val);
                    return;
                }
            }
        }
        for i in 0..len {
            self.write8(addr.wrapping_add(i as u32), val);
        }
    }

    /// Copies `len` bytes from guest `src` to guest `dst` (fast contiguous RAM/EDRAM paths with
    /// overlap safety and full dirty-page / EDRAM write tracking).
    pub fn copy_bytes(&mut self, dst: u32, src: u32, len: usize) {
        if len == 0 {
            return;
        }
        let dst_ram = self.main_ram_offset(dst).and_then(|(off, first_page)| {
            off.checked_add(len)
                .filter(|&e| e <= self.main_ram.len())
                .map(|end| (off, end, first_page))
        });
        let src_ram = self.main_ram_offset(src).and_then(|(off, _)| {
            off.checked_add(len)
                .filter(|&e| e <= self.main_ram.len())
                .map(|end| (off, end))
        });

        let edram_range = |addr: u32| -> Option<(usize, usize)> {
            let phys = addr & 0x1FFF_FFFF;
            if (EDRAM_BASE..EDRAM_BASE + 0x0080_0000).contains(&phys) {
                let off = (phys as usize) & (EDRAM_BYTES - 1);
                off.checked_add(len)
                    .filter(|&e| e <= EDRAM_BYTES)
                    .map(|end| (off, end))
            } else {
                None
            }
        };
        let dst_edram = edram_range(dst);
        let src_edram = edram_range(src);

        match (dst_ram, src_ram, dst_edram, src_edram) {
            (Some((d_off, d_end, first_page)), Some((s_off, s_end)), _, _) => {
                self.main_ram.copy_within(s_off..s_end, d_off);
                let last_page = (d_end - 1) >> PAGE_SHIFT;
                for p in first_page..=last_page {
                    self.mark_main_ram_dirty(p);
                }
            }
            (_, _, Some((d_off, _)), Some((s_off, s_end))) => {
                self.edram.copy_within(s_off..s_end, d_off);
                self.edram_cpu_written = true;
            }
            (Some((d_off, d_end, first_page)), _, _, Some((s_off, s_end))) => {
                self.main_ram[d_off..d_end].copy_from_slice(&self.edram[s_off..s_end]);
                let last_page = (d_end - 1) >> PAGE_SHIFT;
                for p in first_page..=last_page {
                    self.mark_main_ram_dirty(p);
                }
            }
            (_, Some((s_off, s_end)), Some((d_off, d_end)), _) => {
                self.edram[d_off..d_end].copy_from_slice(&self.main_ram[s_off..s_end]);
                self.edram_cpu_written = true;
            }
            _ => {
                // Safe general fallback handling scratchpad, mirrors, or cross-region copies.
                let mut tmp = vec![0u8; len];
                self.read_bytes(src, &mut tmp);
                self.write_bytes(dst, &tmp);
            }
        }
    }

    /// Reads a NUL-terminated UTF-8/ASCII string up to `max_len` bytes from guest RAM.
    pub fn read_cstr(&self, addr: u32, max_len: usize) -> String {
        if addr == 0 || max_len == 0 {
            return String::new();
        }
        let mut bytes = Vec::new();
        for i in 0..max_len {
            let b = self.peek8(addr.wrapping_add(i as u32));
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Writes a NUL-terminated ASCII/UTF-8 string into guest RAM bounded by `max_len` bytes.
    pub fn write_cstr(&mut self, addr: u32, max_len: usize, s: &str) {
        if addr == 0 || max_len == 0 {
            return;
        }
        let raw = s.as_bytes();
        let take = raw.len().min(max_len.saturating_sub(1));
        self.write_bytes(addr, &raw[..take]);
        self.write8(addr.wrapping_add(take as u32), 0);
    }

    /// Reads a NUL-terminated UTF-16LE string up to `max_chars` code units from guest RAM.
    pub fn read_utf16le(&self, addr: u32, max_chars: usize) -> String {
        if addr == 0 || max_chars == 0 {
            return String::new();
        }
        let mut units = Vec::new();
        for i in 0..max_chars {
            let u = self.peek16(addr.wrapping_add((i * 2) as u32));
            if u == 0 {
                break;
            }
            units.push(u);
        }
        String::from_utf16_lossy(&units)
    }

    /// Writes a NUL-terminated UTF-16LE string into guest RAM bounded by `max_chars` code units.
    pub fn write_utf16le(&mut self, addr: u32, max_chars: usize, s: &str) {
        if addr == 0 || max_chars == 0 {
            return;
        }
        let mut written = 0usize;
        for u in s.encode_utf16() {
            if written + 1 >= max_chars {
                break;
            }
            self.write16(addr.wrapping_add((written * 2) as u32), u);
            written += 1;
        }
        self.write16(addr.wrapping_add((written * 2) as u32), 0);
    }

    /// Fastmem dirty page count helper (for telemetry/tests).
    pub fn page_size_bytes() -> usize {
        PAGE_SIZE
    }
}

impl GeMemory for PspMemory {
    #[inline]
    fn read_u8(&self, addr: u32) -> u8 {
        self.peek8(addr)
    }

    #[inline]
    fn write_u8(&mut self, addr: u32, val: u8) {
        self.write8(addr, val);
    }

    #[inline]
    fn read_u16(&self, addr: u32) -> u16 {
        self.peek16(addr)
    }

    #[inline]
    fn read_u32(&self, addr: u32) -> u32 {
        self.peek32(addr)
    }

    #[inline]
    fn write_u16(&mut self, addr: u32, val: u16) {
        self.write16(addr, val);
    }

    #[inline]
    fn write_u32(&mut self, addr: u32, val: u32) {
        self.write32(addr, val);
    }

    #[inline]
    fn read_slice(&self, addr: u32, dst: &mut [u8]) {
        self.read_bytes(addr, dst);
    }

    #[inline]
    fn write_slice(&mut self, addr: u32, src: &[u8]) {
        self.write_bytes(addr, src);
    }
}

/// Complete zero-`dyn` PSP system bus unifying guest memory, GE/GU, audio/SasCore, HLE OS
/// kernel, and optional streaming UMD disc.
pub struct PspBus {
    pub config: PspConfig,
    pub mem: PspMemory,
    pub ge: PspGe,
    pub audio: PspAudioMixer,
    pub sas: SasCore,
    pub hle: PspHleKernel,
    pub umd: Option<UmdDisc>,
    pub font_firmware: Option<Vec<u8>>,
}

impl PspBus {
    pub fn new(config: PspConfig) -> Self {
        let ram_bytes = config.ram_bytes();
        let mut ge = PspGe::new();
        ge.set_internal_scale(config.clamped_3d_scale());
        Self {
            config,
            mem: PspMemory::new(ram_bytes),
            ge,
            audio: PspAudioMixer::new(),
            sas: SasCore::default(),
            hle: PspHleKernel::new(ram_bytes),
            umd: None,
            font_firmware: None,
        }
    }

    /// Resets volatile bus, GE, audio, and HLE state while keeping persistent `ms0:/` VFS,
    /// mounted UMD disc handle, and optional BYO font firmware.
    pub fn reset(&mut self) {
        let ram_bytes = self.config.ram_bytes();
        self.mem.reset();
        self.ge.reset();
        self.ge.set_internal_scale(self.config.clamped_3d_scale());
        self.audio.reset();
        self.sas.reset();
        let default_cwd = if self.umd.is_some() {
            "disc0:/"
        } else {
            "ms0:/"
        };
        self.hle.reset_keep_ms0(ram_bytes, default_cwd);
    }

    #[inline]
    fn record_edram_cpu_read(&mut self, addr: u32) {
        let phys = addr & 0x1FFF_FFFF;
        if (EDRAM_BASE..EDRAM_BASE + 0x0080_0000).contains(&phys) {
            if self.ge.edram_sync_dirty {
                self.ge.flush_sw_to_edram(&mut self.mem);
            }
            self.mem.edram_cpu_read_addr = Some(phys);
            let _ = self.ge.request_edram_cpu_readback(phys);
        }
    }

    /// Hardware register read fallback (`0x1C00_0000..0x1FFF_FFFF` / `0xBC00_0000..`).
    #[inline]
    fn read_hw_mmio32(&self, phys: u32) -> u32 {
        match phys {
            // System microsecond timer low (`0xBC60_0000`)
            0x1C60_0000 => self.hle.threads.system_time_us as u32,
            // GE EDRAM size register (`0xBD40_0008`)
            0x1D40_0008 => EDRAM_BYTES as u32,
            _ => 0,
        }
    }
}

impl BusMips for PspBus {
    #[inline(always)]
    fn read8(&mut self, addr: u32) -> u8 {
        if self.mem.track_mem_access {
            let v = self.mem.peek8(addr);
            self.mem.last_mem_access = Some((addr, u32::from(v), false));
            return v;
        }
        if let Some((off, _)) = self.mem.main_ram_offset(addr) {
            return self.mem.main_ram[off];
        }
        self.record_edram_cpu_read(addr);
        self.mem.peek8(addr)
    }

    #[inline(always)]
    fn read16(&mut self, addr: u32) -> u16 {
        let aligned = addr & !1;
        if self.mem.track_mem_access {
            let v = self.mem.peek16(aligned);
            self.mem.last_mem_access = Some((aligned, u32::from(v), false));
            return v;
        }
        if let Some((off, _)) = self.mem.main_ram_offset(aligned) {
            if off + 2 <= self.mem.main_ram.len() {
                return u16::from_le_bytes([self.mem.main_ram[off], self.mem.main_ram[off + 1]]);
            }
        }
        self.record_edram_cpu_read(aligned);
        self.mem.peek16(aligned)
    }

    #[inline(always)]
    fn read32(&mut self, addr: u32) -> u32 {
        let aligned = addr & !3;
        if self.mem.track_mem_access {
            let v = self.peek32(aligned);
            self.mem.last_mem_access = Some((aligned, v, false));
            return v;
        }
        if let Some((off, _)) = self.mem.main_ram_offset(aligned) {
            if off + 4 <= self.mem.main_ram.len() {
                return u32::from_le_bytes([
                    self.mem.main_ram[off],
                    self.mem.main_ram[off + 1],
                    self.mem.main_ram[off + 2],
                    self.mem.main_ram[off + 3],
                ]);
            }
        }
        let phys = aligned & 0x1FFF_FFFF;
        if phys >= 0x1C00_0000 {
            return self.read_hw_mmio32(phys);
        }
        self.record_edram_cpu_read(aligned);
        self.mem.peek32(aligned)
    }

    #[inline(always)]
    fn write8(&mut self, addr: u32, val: u8) {
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((addr, u32::from(val), true));
        }
        self.mem.write8(addr, val);
    }

    #[inline(always)]
    fn write16(&mut self, addr: u32, val: u16) {
        let aligned = addr & !1;
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((aligned, u32::from(val), true));
        }
        self.mem.write16(aligned, val);
    }

    #[inline(always)]
    fn write32(&mut self, addr: u32, val: u32) {
        let aligned = addr & !3;
        if self.mem.track_mem_access {
            self.mem.last_mem_access = Some((aligned, val, true));
        }
        self.mem.write32(aligned, val);
    }

    #[inline(always)]
    fn peek32(&self, addr: u32) -> u32 {
        let aligned = addr & !3;
        let phys = aligned & 0x1FFF_FFFF;
        if phys >= 0x1C00_0000 {
            return self.read_hw_mmio32(phys);
        }
        self.mem.peek32(aligned)
    }

    #[inline]
    fn on_syscall(&mut self, code: u32, cpu: &mut AllegrexState) -> SyscallAction {
        let has_byo_font = self.font_firmware.is_some();
        self.hle.dispatch_syscall(
            code,
            cpu,
            &mut self.mem,
            &mut self.ge,
            &mut self.audio,
            &mut self.sas,
            self.umd.as_mut(),
            has_byo_font,
            &self.config,
        )
    }

    #[inline]
    fn on_break(&mut self, _code: u32, cpu: &mut AllegrexState) -> SyscallAction {
        cpu.halted = true;
        self.hle.should_yield = true;
        SyscallAction::Halt
    }

    #[inline]
    fn on_cache_op(&mut self, op: u8, addr: u32) {
        // I-cache invalidate ops (`0x00..=0x13` low bits 0..1 == 0)
        if (op & 3) == 0 {
            if let Some((_, page)) = self.mem.main_ram_offset(addr) {
                self.mem.mark_main_ram_dirty(page);
            } else {
                self.mem.full_icache_dirty = true;
            }
        }
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.hle.should_yield
    }
}
