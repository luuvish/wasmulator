// SPDX-License-Identifier: MIT
//! Unified SNK Neo Geo (AES / MVS) 68000 & Z80A system bus:
//! - 24-bit Motorola 68000 bus ([`BusM68k`]): fixed 1 MiB P-ROM + banked 1 MiB P-ROM (`$2FFFF0`),
//!   128 KiB BIOS ROM (`$C00000..$C1FFFF`) with `$000000..$00007F` vector overlay (`$3A0003`/`$3A0013`),
//!   64 KiB Work RAM (`$100000..$10FFFF`) with 4 KiB [`DirtyPageBitset`] tracking, 2 KiB AES Memory
//!   Card (`$800000..$800FFF` odd bytes), 64 KiB MVS Backup NVRAM (`$D00000..$D0FFFF`), hardware
//!   watchdog (`$300001`), `μPD4990A` calendar RTC, P1/P2/Coin/DIP/System I/O, LSPC2 video registers,
//!   dual-bank Palette RAM, and 68k↔Z80 sound command latch (`$320000`).
//! - 16-bit Zilog Z80A sound sub-bus ([`BusZ80`]): 32 KiB fixed M-ROM + 4 programmable M-ROM bank
//!   windows (`$8000` 16K, `$C000` 8K, `$E000` 4K, `$F000` 2K via `IN` ports `$0B..$08`), 2 KiB
//!   Sound RAM (`$F800..$FFFF`), YM2610 ports `$04..$07`, NMI enable/disable `$08`/`$18`, and
//!   command/reply latches `$00`/`$0C`.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use wasmulator_core_api::{BlockStorage, CheatEntry, CheatKind, CheatWidth, CoreError};
use wasmulator_cpu_m68k::BusM68k;
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime::{
    DirtyPageBitset, NEOGEO_CHEAT_REGION_M68K_WRAM, NEOGEO_CHEAT_REGION_Z80_RAM,
};

use crate::audio::NeoGeoAudio;
use crate::hle_bios::{
    build_clean_room_hle_bios, build_clean_room_sfix_rom, build_clean_room_sm1_rom,
};
use crate::input::NeoGeoInput;
use crate::lspc2::Lspc2;
use crate::profile::{
    NeoGeoBiosMode, NeoGeoConfig, NEOGEO_BIOS_BYTES, NEOGEO_LINES_PER_FRAME,
    NEOGEO_M68K_CYCLES_PER_LINE, NEOGEO_MEMCARD_BYTES, NEOGEO_NVRAM_BYTES, NEOGEO_WRAM_BYTES,
    NEOGEO_Z80_RAM_BYTES,
};
use crate::rtc::Upd4990aRtc;
use crate::storage::NeoGeoCartridge;

/// Hardware watchdog timeout in 68000 cycles (~8 frames = `8 * 264 * 768 = 1,622,016` cycles ≈ 135 ms).
pub const NEOGEO_WATCHDOG_TIMEOUT_CYCLES: u32 =
    8 * (NEOGEO_LINES_PER_FRAME as u32) * NEOGEO_M68K_CYCLES_PER_LINE;

/// Default power-on Z80 M-ROM bank indices (`[16K@$8000, 8K@$C000, 4K@$E000, 2K@$F000]`)
/// mapping `$0000..$F7FF` contiguously across the first 62 KiB of M-ROM.
pub const DEFAULT_Z80_BANKS: [u8; 4] = [0x02, 0x06, 0x0E, 0x1E];

/// Complete SNK Neo Geo system bus holding RAM, LSPC2, YM2610 audio, RTC, inputs, persistence,
/// BIOS images, and mounted streaming cartridge.
pub struct NeoGeoBus {
    pub config: NeoGeoConfig,
    /// `64 KiB` 68000 Work RAM (`$100000..$10FFFF`).
    pub wram: Vec<u8>,
    /// 4 KiB Dirty-Page bitset tracking `wram` (`16` pages = 1 `u64` word) for stride-1 Rewind.
    pub dirty_pages: DirtyPageBitset,
    /// `2 KiB` Z80A Sound RAM (`$F800..$FFFF`).
    pub z80_ram: Vec<u8>,
    /// `2 KiB` AES Memory Card (`$800000..$800FFF` odd bytes).
    pub memcard: Vec<u8>,
    pub memcard_storage: Option<Box<dyn BlockStorage>>,
    pub memcard_dirty: bool,
    /// True when an AES/MVS Memory Card is inserted (`REG_STATUS_B` bits `4..5 = 00`).
    pub memcard_inserted: bool,
    /// `64 KiB` MVS Backup NVRAM (`$D00000..$D0FFFF`, mapped on MVS mode only).
    pub nvram: Vec<u8>,
    pub nvram_storage: Option<Box<dyn BlockStorage>>,
    pub nvram_dirty: bool,

    /// Clean-room 128 KiB HLE System BIOS (rebuilt when machine mode or region changes).
    pub hle_bios: Vec<u8>,
    /// Optional local BYO 128 KiB `neogeo-bios` ROM (`None` when not mounted).
    pub byo_bios: Option<Vec<u8>>,
    /// Clean-room 128 KiB 8×8 SFIX ASCII font ROM.
    pub bios_sfix: Vec<u8>,
    /// Clean-room 256 B Z80 `SM1` handshake ROM mapped while `use_bios_fix || m_rom.is_empty()`.
    pub bios_sm1: Vec<u8>,

    /// Mounted cartridge (resident P/S/M + zero-copy `BlockStorage` LRU C/V).
    pub cart: NeoGeoCartridge,
    /// Whether an explicit cartridge (or built-in smoke ROM) has been loaded.
    pub cart_mounted: bool,

    /// LSPC2 sprite/Fix/palette/timer video engine.
    pub lspc2: Lspc2,
    /// YM2610 OPNB + 48 kHz Sinc DRC audio engine.
    pub audio: NeoGeoAudio,
    /// 2P Arcade Stick, Coin/Service/Test, and MVS DIP switch state.
    pub input: NeoGeoInput,
    /// Deterministic `μPD4990A` calendar RTC.
    pub rtc: Upd4990aRtc,

    // ---- Hardware Control Latches ----
    /// `true` = `$000000..$00007F` reads BIOS vectors (`$3A0003`); `false` = Cart P-ROM (`$3A0013`).
    pub use_bios_vectors: bool,
    /// Active 1 MiB P-ROM bank selected via `$2FFFF0` for `$200000..$2FFFFF`.
    pub p_bank: u8,
    /// AES Memory Card dual write-unlock latches (`$3A0005`/`$3A0015` and `$3A0017`/`$3A0007`).
    pub memcard_unlock1: bool,
    pub memcard_unlock2: bool,
    /// AES Memory Card register select (`$3A0009`/`$3A0019`) & bank byte.
    pub memcard_reg_select: bool,
    pub memcard_bank: u8,
    /// MVS Backup NVRAM write enable (`$3A001D` unlock / `$3A000D` lock).
    pub sram_write_enable: bool,

    // ---- 68k ↔ Z80 Communication & Z80 Bank Windows ----
    /// 68k → Z80 command latch (written by 68k `$320000`, read by Z80 port `$00`).
    pub sound_cmd: u8,
    /// Z80 → 68k reply latch (written by Z80 port `$0C`, read by 68k `$320000`).
    pub sound_reply: u8,
    /// Z80 NMI gate (`true` after Z80 `OUT ($08)`, `false` after `OUT ($18)`).
    pub z80_nmi_enable: bool,
    /// Pending NMI edge raised by 68k `$320000` write, consumed by [`crate::NeoGeoMachine`].
    pub z80_nmi_pending: bool,
    /// Four programmable M-ROM bank registers: `[16K@$8000, 8K@$C000, 4K@$E000, 2K@$F000]`.
    pub z80_banks: [u8; 4],
    /// Transient scheduler flag: breaks current 68k sub-line slice immediately on `$320000` write,
    /// LSPC2 timer arming, or `REG_CRTFIX` Z80 ROM switch.
    pub m68k_slice_break: bool,
    /// Transient countdown (in 6 MHz pixels) keeping tight 68k↔Z80 sub-slice sync right after a
    /// `$320000` sound command write until Z80 replies or the window elapses.
    pub z80_handshake_pixels: u16,
    /// Transient flag set when `REG_CRTFIX` switches Z80 from board `SM1` to cartridge `M1`.
    pub z80_reset_pending: bool,
    /// Transient flag set when Z80 toggles NMI enable while an NMI is already pending.
    pub z80_nmi_sync_requested: bool,

    // ---- Hardware Watchdog ----
    /// Elapsed 68000 cycles since the last `$300001` watchdog kick.
    pub watchdog_cycles: u32,
    /// Set to `true` when `watchdog_cycles >= NEOGEO_WATCHDOG_TIMEOUT_CYCLES`.
    pub watchdog_reset_pending: bool,
    /// Telemetry counters for watchdog kicks and resets.
    pub watchdog_kicks: u64,
    pub watchdog_resets: u32,

    // ---- Debugger Memory Breakpoint Tracking (Zero Cost When Disabled) ----
    pub track_mem_access: bool,
    pub step_mem_accesses: Vec<(u8, u32, u32, bool)>,
}

impl NeoGeoBus {
    pub fn new(config: NeoGeoConfig) -> Self {
        let hle_bios = build_clean_room_hle_bios(config.machine_mode, config.region);
        let bios_sfix = build_clean_room_sfix_rom();
        let bios_sm1 = build_clean_room_sm1_rom();
        let mut dirty_pages = DirtyPageBitset::for_byte_len(NEOGEO_WRAM_BYTES);
        dirty_pages.mark_all_dirty();

        Self {
            config,
            wram: vec![0u8; NEOGEO_WRAM_BYTES],
            dirty_pages,
            z80_ram: vec![0u8; NEOGEO_Z80_RAM_BYTES],
            memcard: vec![0u8; NEOGEO_MEMCARD_BYTES],
            memcard_storage: None,
            memcard_dirty: false,
            memcard_inserted: true,
            nvram: vec![0u8; NEOGEO_NVRAM_BYTES],
            nvram_storage: None,
            nvram_dirty: false,
            hle_bios,
            byo_bios: None,
            bios_sfix,
            bios_sm1,
            cart: NeoGeoCartridge::empty(),
            cart_mounted: false,
            lspc2: Lspc2::new(config.sprite_limit),
            audio: NeoGeoAudio::new(config.machine_mode),
            input: NeoGeoInput::new(),
            rtc: Upd4990aRtc::new(),
            use_bios_vectors: true,
            p_bank: 0,
            memcard_unlock1: false,
            memcard_unlock2: false,
            memcard_reg_select: false,
            memcard_bank: 0,
            sram_write_enable: false,
            sound_cmd: 0,
            sound_reply: 0,
            z80_nmi_enable: false,
            z80_nmi_pending: false,
            z80_banks: DEFAULT_Z80_BANKS,
            m68k_slice_break: false,
            z80_handshake_pixels: 0,
            z80_reset_pending: false,
            z80_nmi_sync_requested: false,
            watchdog_cycles: 0,
            watchdog_reset_pending: false,
            watchdog_kicks: 0,
            watchdog_resets: 0,
            track_mem_access: false,
            step_mem_accesses: Vec::new(),
        }
    }

    /// Rebuilds the clean-room HLE BIOS image whenever machine mode or region changes.
    pub fn rebuild_hle_bios(&mut self) {
        self.hle_bios = build_clean_room_hle_bios(self.config.machine_mode, self.config.region);
    }

    /// Returns `true` when the active BIOS source is the user-mounted BYO `neogeo-bios`.
    #[inline]
    pub fn using_byo_bios(&self) -> bool {
        self.byo_bios.is_some() && !matches!(self.config.bios_mode, NeoGeoBiosMode::Hle)
    }

    /// Returns the currently active 128 KiB BIOS ROM slice (BYO `neogeo-bios` or Clean-Room HLE).
    #[inline]
    pub fn active_bios(&self) -> &[u8] {
        if let Some(byo) = self.byo_bios.as_deref() {
            if !matches!(self.config.bios_mode, NeoGeoBiosMode::Hle) {
                return byo;
            }
        }
        &self.hle_bios
    }

    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.wram.fill(0);
            self.z80_ram.fill(0);
            self.rtc.reset();
            self.watchdog_kicks = 0;
            self.watchdog_resets = 0;
        }
        self.dirty_pages.mark_all_dirty();
        self.lspc2.reset(hard);
        self.audio.reset();
        self.input.reset();
        self.cart.clear_lru_caches();

        self.use_bios_vectors = true;
        self.p_bank = 0;
        self.memcard_unlock1 = false;
        self.memcard_unlock2 = false;
        self.memcard_reg_select = false;
        self.memcard_bank = 0;
        self.sram_write_enable = false;
        self.sound_cmd = 0;
        self.sound_reply = 0;
        self.z80_nmi_enable = false;
        self.z80_nmi_pending = false;
        self.z80_banks = DEFAULT_Z80_BANKS;
        self.m68k_slice_break = false;
        self.z80_handshake_pixels = 0;
        self.z80_reset_pending = false;
        self.z80_nmi_sync_requested = false;
        self.watchdog_cycles = 0;
        self.watchdog_reset_pending = false;
        self.step_mem_accesses.clear();
    }

    /// Advances the hardware watchdog and deterministic RTC by `m68k_cycles`.
    #[inline]
    pub fn tick_m68k_peripherals(&mut self, m68k_cycles: u32) {
        self.rtc.tick_m68k_cycles(m68k_cycles);
        self.watchdog_cycles = self.watchdog_cycles.saturating_add(m68k_cycles);
        if self.watchdog_cycles >= NEOGEO_WATCHDOG_TIMEOUT_CYCLES {
            self.watchdog_cycles = 0;
            self.watchdog_reset_pending = true;
        }
    }

    /// Steps the YM2610 audio chip by `ym_cycles` using zero-`dyn` V-ROM LRU readers.
    #[inline]
    pub fn step_audio(&mut self, ym_cycles: u32) {
        if ym_cycles == 0 {
            return;
        }
        let (mut rom_a, mut rom_b) = self.cart.vrom_readers();
        self.audio
            .step_cycles_with_rom(ym_cycles, &mut rom_a, &mut rom_b);
    }

    // ---- Persistent Storage (AES Memory Card & MVS Backup NVRAM) ----

    pub fn mount_memcard_storage(
        &mut self,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let len = (storage.len() as usize).min(NEOGEO_MEMCARD_BYTES);
        self.memcard.fill(0);
        if len > 0 {
            storage.read_exact_at(0, &mut self.memcard[..len])?;
        }
        self.memcard_storage = Some(storage);
        self.memcard_dirty = false;
        self.memcard_inserted = true;
        Ok(())
    }

    pub fn mount_nvram_storage(
        &mut self,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let len = (storage.len() as usize).min(NEOGEO_NVRAM_BYTES);
        self.nvram.fill(0);
        if len > 0 {
            storage.read_exact_at(0, &mut self.nvram[..len])?;
        }
        self.nvram_storage = Some(storage);
        self.nvram_dirty = false;
        Ok(())
    }

    pub fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        if self.memcard_dirty {
            if let Some(store) = self.memcard_storage.as_mut() {
                if store.is_writable() {
                    let cap = (store.len() as usize).min(NEOGEO_MEMCARD_BYTES);
                    if cap > 0 {
                        store.write_at(0, &self.memcard[..cap])?;
                        store.flush()?;
                    }
                }
            }
            self.memcard_dirty = false;
        }
        if self.nvram_dirty {
            if let Some(store) = self.nvram_storage.as_mut() {
                if store.is_writable() {
                    let cap = (store.len() as usize).min(NEOGEO_NVRAM_BYTES);
                    if cap > 0 {
                        store.write_at(0, &self.nvram[..cap])?;
                        store.flush()?;
                    }
                }
            }
            self.nvram_dirty = false;
        }
        Ok(())
    }

    #[inline]
    pub const fn persistent_dirty(&self) -> bool {
        self.memcard_dirty || self.nvram_dirty
    }

    // ---- System Control Latches (`$3A0000..$3BFFFF`) ----

    #[inline]
    fn write_system_latch(&mut self, addr: u32) {
        match addr & 0x1F {
            0x00 | 0x01 => self.lspc2.shadow_mode = false,
            0x10 | 0x11 => self.lspc2.shadow_mode = true,
            0x02 | 0x03 => self.use_bios_vectors = true,
            0x12 | 0x13 => self.use_bios_vectors = false,
            0x04 | 0x05 => self.memcard_unlock1 = true,
            0x14 | 0x15 => self.memcard_unlock1 = false,
            0x06 | 0x07 => self.memcard_unlock2 = false,
            0x16 | 0x17 => self.memcard_unlock2 = true,
            0x08 | 0x09 => self.memcard_reg_select = true,
            0x18 | 0x19 => self.memcard_reg_select = false,
            0x0A | 0x0B => self.lspc2.use_bios_fix = true,
            0x1A | 0x1B => {
                let was_bios = self.lspc2.use_bios_fix;
                self.lspc2.use_bios_fix = false;
                if was_bios && !self.cart.m_rom.is_empty() {
                    // Switching Z80 from board SM1 to cart M1 boots cart M1 cleanly at $0000.
                    self.z80_reset_pending = true;
                    self.m68k_slice_break = true;
                }
            }
            0x0C | 0x0D => self.sram_write_enable = false,
            0x1C | 0x1D => self.sram_write_enable = true,
            0x0E | 0x0F => self.lspc2.palette_bank = 1,
            0x1E | 0x1F => self.lspc2.palette_bank = 0,
            _ => {}
        }
    }

    /// Computes logical P-ROM byte offset for banked `$200000..$2FFFFF` reads.
    #[inline]
    fn banked_prom_offset(&self, addr: u32) -> usize {
        let local = (addr & 0x000F_FFFF) as usize;
        let len = self.cart.p_rom.len();
        if len <= 0x10_0000 {
            local
        } else {
            let extra = len - 0x10_0000;
            let num_banks = extra.div_ceil(0x10_0000);
            let bank_off = (usize::from(self.p_bank) % num_banks) * 0x10_0000;
            let bank_span = (extra - bank_off).min(0x10_0000);
            0x10_0000 + bank_off + (local % bank_span)
        }
    }

    // ---- RAM Cheat Application (68k Big-Endian WRAM + Z80 Sound RAM) ----

    pub fn apply_ram_cheat_entry(&mut self, entry: &CheatEntry) {
        if !entry.enabled {
            return;
        }
        let CheatKind::RamWrite {
            region_id,
            addr,
            value,
            width,
            compare,
        } = entry.kind
        else {
            return;
        };

        match region_id {
            NEOGEO_CHEAT_REGION_M68K_WRAM => {
                let off = (addr as usize) & (NEOGEO_WRAM_BYTES - 1);
                let cur = match width {
                    CheatWidth::U8 => u32::from(self.wram[off]),
                    CheatWidth::U16 => {
                        if off + 2 > NEOGEO_WRAM_BYTES {
                            return;
                        }
                        u32::from(u16::from_be_bytes([self.wram[off], self.wram[off + 1]]))
                    }
                    CheatWidth::U32 => {
                        if off + 4 > NEOGEO_WRAM_BYTES {
                            return;
                        }
                        u32::from_be_bytes([
                            self.wram[off],
                            self.wram[off + 1],
                            self.wram[off + 2],
                            self.wram[off + 3],
                        ])
                    }
                };
                if compare.is_some_and(|c| c != cur) {
                    return;
                }
                match width {
                    CheatWidth::U8 => {
                        self.wram[off] = value as u8;
                        self.dirty_pages.mark_addr_dirty(off as u32);
                    }
                    CheatWidth::U16 => {
                        let b = (value as u16).to_be_bytes();
                        self.wram[off] = b[0];
                        self.wram[off + 1] = b[1];
                        self.dirty_pages.mark_addr_dirty(off as u32);
                        self.dirty_pages.mark_addr_dirty((off + 1) as u32);
                    }
                    CheatWidth::U32 => {
                        let b = value.to_be_bytes();
                        self.wram[off..off + 4].copy_from_slice(&b);
                        self.dirty_pages.mark_addr_dirty(off as u32);
                        self.dirty_pages.mark_addr_dirty((off + 3) as u32);
                    }
                }
            }
            NEOGEO_CHEAT_REGION_Z80_RAM => {
                let off = (addr as usize) & (NEOGEO_Z80_RAM_BYTES - 1);
                let cur = u32::from(self.z80_ram[off]);
                if compare.is_some_and(|c| c != cur) {
                    return;
                }
                self.z80_ram[off] = value as u8;
            }
            _ => {}
        }
    }

    // ---- Z80 Sub-Bus Helpers ----

    /// Returns `true` when the board's clean-room Z80 `SM1` ROM is active (`REG_BRDFIX` or no M1).
    #[inline]
    pub fn using_bios_sm1(&self) -> bool {
        self.lspc2.use_bios_fix || self.cart.m_rom.is_empty()
    }

    #[inline]
    pub fn z80_read_mem(&self, addr: u16) -> u8 {
        if addr >= 0xF800 {
            return self.z80_ram[usize::from(addr & 0x07FF)];
        }
        if self.using_bios_sm1() {
            return self.bios_sm1[usize::from(addr) % self.bios_sm1.len()];
        }
        match addr {
            0x0000..=0x7FFF => self.cart.read_m8(usize::from(addr)),
            0x8000..=0xBFFF => {
                let off = usize::from(self.z80_banks[0]) * 0x4000 + usize::from(addr - 0x8000);
                self.cart.read_m8(off)
            }
            0xC000..=0xDFFF => {
                let off = usize::from(self.z80_banks[1]) * 0x2000 + usize::from(addr - 0xC000);
                self.cart.read_m8(off)
            }
            0xE000..=0xEFFF => {
                let off = usize::from(self.z80_banks[2]) * 0x1000 + usize::from(addr - 0xE000);
                self.cart.read_m8(off)
            }
            0xF000..=0xF7FF => {
                let off = usize::from(self.z80_banks[3]) * 0x0800 + usize::from(addr - 0xF000);
                self.cart.read_m8(off)
            }
            0xF800..=0xFFFF => self.z80_ram[usize::from(addr & 0x07FF)],
        }
    }

    #[inline]
    pub fn z80_write_mem(&mut self, addr: u16, val: u8) {
        if addr >= 0xF800 {
            self.z80_ram[usize::from(addr & 0x07FF)] = val;
        }
    }
}

impl BusM68k for NeoGeoBus {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let val = self.peek8(a);
        if self.track_mem_access {
            self.step_mem_accesses.push((0, a, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFE;
        let val = match a {
            0x00_0000..=0x00_007F => {
                if self.use_bios_vectors {
                    let bios = self.active_bios();
                    let off = (a as usize) & (NEOGEO_BIOS_BYTES - 1);
                    u16::from_be_bytes([bios[off], bios[(off + 1) & (NEOGEO_BIOS_BYTES - 1)]])
                } else {
                    self.cart.read_p16(a as usize)
                }
            }
            0x00_0080..=0x0F_FFFF => self.cart.read_p16(a as usize),
            0x10_0000..=0x1F_FFFF => {
                let off = (a as usize) & (NEOGEO_WRAM_BYTES - 1);
                u16::from_be_bytes([
                    self.wram[off],
                    self.wram[(off + 1) & (NEOGEO_WRAM_BYTES - 1)],
                ])
            }
            0x20_0000..=0x2F_FFFF => {
                let off = self.banked_prom_offset(a);
                self.cart.read_p16(off)
            }
            0x3C_0000..=0x3D_FFFF => self.lspc2.read_reg16(a),
            0x40_0000..=0x7F_FFFF => self.lspc2.read_palette_word(((a & 0x1FFF) >> 1) as usize),
            0x80_0000..=0xBF_FFFF => {
                if self.memcard_inserted {
                    let idx = ((a >> 1) as usize) & (NEOGEO_MEMCARD_BYTES - 1);
                    0xFF00 | u16::from(self.memcard[idx])
                } else {
                    0xFFFF
                }
            }
            0xC0_0000..=0xCF_FFFF => {
                let bios = self.active_bios();
                let off = (a as usize) & (NEOGEO_BIOS_BYTES - 1);
                u16::from_be_bytes([bios[off], bios[(off + 1) & (NEOGEO_BIOS_BYTES - 1)]])
            }
            0xD0_0000..=0xDF_FFFF => {
                if self.config.machine_mode.is_mvs() {
                    let off = (a as usize) & (NEOGEO_NVRAM_BYTES - 1);
                    u16::from_be_bytes([
                        self.nvram[off],
                        self.nvram[(off + 1) & (NEOGEO_NVRAM_BYTES - 1)],
                    ])
                } else {
                    0xFFFF
                }
            }
            _ => {
                let hi = self.peek8(a);
                let lo = self.peek8(a.wrapping_add(1));
                u16::from_be_bytes([hi, lo])
            }
        };
        if self.track_mem_access {
            self.step_mem_accesses.push((0, a, u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        if self.track_mem_access {
            self.step_mem_accesses.push((0, a, u32::from(val), true));
        }
        match a {
            0x10_0000..=0x1F_FFFF => {
                let off = (a as usize) & (NEOGEO_WRAM_BYTES - 1);
                self.wram[off] = val;
                self.dirty_pages.mark_addr_dirty(off as u32);
            }
            0x20_0000..=0x2F_FFFF => {
                // Standard PROGBK1 carts latch `p_bank` on any write across `$200000..$2FFFFF`.
                self.p_bank = val;
            }
            0x30_0000..=0x31_FFFF => {
                // Watchdog kick ($300001)
                self.watchdog_cycles = 0;
                self.watchdog_kicks = self.watchdog_kicks.saturating_add(1);
            }
            0x32_0000..=0x33_FFFF => {
                if (a & 1) == 0 {
                    // 68k -> Z80 NMI command latch ($320000)
                    self.sound_cmd = val;
                    self.z80_nmi_pending = true;
                    self.m68k_slice_break = true;
                    self.z80_handshake_pixels = 96;
                }
            }
            0x38_0000..=0x39_FFFF => {
                if (a & 1) == 1 {
                    match a & 0xFF {
                        0x01 => self.input.poutput = val,
                        0x51 => self.rtc.write_ctrl(val),
                        _ => {}
                    }
                }
            }
            0x3A_0000..=0x3B_FFFF => {
                // 74HC259 system latch is gated by `/LDS` (odd byte or word writes only).
                if (a & 1) == 1 {
                    self.write_system_latch(a);
                }
            }
            0x3C_0000..=0x3D_FFFF => {
                // Byte write to LSPC2 register replicates byte across word (hardware behavior).
                let reg = a & 0x0E;
                let w = u16::from_be_bytes([val, val]);
                self.lspc2.write_reg16(reg, w);
                if reg == 0x06 || reg == 0x0A {
                    self.m68k_slice_break = true;
                }
            }
            0x40_0000..=0x7F_FFFF => {
                let word_idx = ((a & 0x1FFF) >> 1) as usize;
                let cur = self.lspc2.read_palette_word(word_idx);
                let next = if (a & 1) == 0 {
                    (u16::from(val) << 8) | (cur & 0x00FF)
                } else {
                    (cur & 0xFF00) | u16::from(val)
                };
                self.lspc2.write_palette_word(word_idx, next);
            }
            0x80_0000..=0xBF_FFFF => {
                if self.memcard_inserted
                    && (a & 1) == 1
                    && self.memcard_unlock1
                    && self.memcard_unlock2
                {
                    if self.memcard_reg_select {
                        self.memcard_bank = val;
                    } else {
                        let idx = ((a >> 1) as usize) & (NEOGEO_MEMCARD_BYTES - 1);
                        if self.memcard[idx] != val {
                            self.memcard[idx] = val;
                            self.memcard_dirty = true;
                        }
                    }
                }
            }
            0xD0_0000..=0xDF_FFFF
                if self.config.machine_mode.is_mvs() && self.sram_write_enable =>
            {
                let off = (a as usize) & (NEOGEO_NVRAM_BYTES - 1);
                if self.nvram[off] != val {
                    self.nvram[off] = val;
                    self.nvram_dirty = true;
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x00FF_FFFE;
        if self.track_mem_access {
            self.step_mem_accesses.push((0, a, u32::from(val), true));
        }
        match a {
            0x10_0000..=0x1F_FFFF => {
                let off = (a as usize) & (NEOGEO_WRAM_BYTES - 1);
                let [hi, lo] = val.to_be_bytes();
                self.wram[off] = hi;
                self.wram[(off + 1) & (NEOGEO_WRAM_BYTES - 1)] = lo;
                self.dirty_pages.mark_addr_dirty(off as u32);
            }
            0x20_0000..=0x2F_FFFF => {
                self.p_bank = (val & 0xFF) as u8;
            }
            0x30_0000..=0x31_FFFF => {
                self.watchdog_cycles = 0;
                self.watchdog_kicks = self.watchdog_kicks.saturating_add(1);
            }
            0x32_0000..=0x33_FFFF => {
                self.sound_cmd = (val >> 8) as u8;
                self.z80_nmi_pending = true;
                self.m68k_slice_break = true;
                self.z80_handshake_pixels = 96;
            }
            0x38_0000..=0x39_FFFF => match (a | 1) & 0xFF {
                0x01 => self.input.poutput = (val & 0xFF) as u8,
                0x51 => self.rtc.write_ctrl((val & 0xFF) as u8),
                _ => {}
            },
            0x3A_0000..=0x3B_FFFF => {
                self.write_system_latch(a | 1);
            }
            0x3C_0000..=0x3D_FFFF => {
                let reg = a & 0x0E;
                self.lspc2.write_reg16(reg, val);
                if reg == 0x06 || reg == 0x0A {
                    self.m68k_slice_break = true;
                }
            }
            0x40_0000..=0x7F_FFFF => {
                self.lspc2
                    .write_palette_word(((a & 0x1FFF) >> 1) as usize, val);
            }
            0x80_0000..=0xBF_FFFF => {
                if self.memcard_inserted && self.memcard_unlock1 && self.memcard_unlock2 {
                    let lo = (val & 0xFF) as u8;
                    if self.memcard_reg_select {
                        self.memcard_bank = lo;
                    } else {
                        let idx = ((a >> 1) as usize) & (NEOGEO_MEMCARD_BYTES - 1);
                        if self.memcard[idx] != lo {
                            self.memcard[idx] = lo;
                            self.memcard_dirty = true;
                        }
                    }
                }
            }
            0xD0_0000..=0xDF_FFFF
                if self.config.machine_mode.is_mvs() && self.sram_write_enable =>
            {
                let off = (a as usize) & (NEOGEO_NVRAM_BYTES - 1);
                let [hi, lo] = val.to_be_bytes();
                let next_off = (off + 1) & (NEOGEO_NVRAM_BYTES - 1);
                if self.nvram[off] != hi || self.nvram[next_off] != lo {
                    self.nvram[off] = hi;
                    self.nvram[next_off] = lo;
                    self.nvram_dirty = true;
                }
            }
            _ => {}
        }
    }

    fn peek8(&self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        match a {
            0x00_0000..=0x00_007F => {
                if self.use_bios_vectors {
                    let bios = self.active_bios();
                    bios[(a as usize) & (NEOGEO_BIOS_BYTES - 1)]
                } else {
                    self.cart.read_p8(a as usize)
                }
            }
            0x00_0080..=0x0F_FFFF => self.cart.read_p8(a as usize),
            0x10_0000..=0x1F_FFFF => self.wram[(a as usize) & (NEOGEO_WRAM_BYTES - 1)],
            0x20_0000..=0x2F_FFFF => {
                let off = self.banked_prom_offset(a);
                self.cart.read_p8(off)
            }
            0x30_0000..=0x31_FFFF => {
                if (a & 1) == 0 {
                    self.input.read_p1cnt()
                } else if (a & 0x81) == 0x81 {
                    self.input.read_systype(self.config.machine_mode)
                } else {
                    self.input
                        .read_dipsw(self.config.machine_mode, self.config.dip_switches)
                }
            }
            0x32_0000..=0x33_FFFF => {
                if (a & 1) == 0 {
                    self.sound_reply
                } else {
                    self.input
                        .read_status_a(self.config.machine_mode, self.rtc.status_a_bits())
                }
            }
            0x34_0000..=0x35_FFFF => {
                if (a & 1) == 0 {
                    self.input.read_p2cnt()
                } else {
                    0xFF
                }
            }
            0x38_0000..=0x39_FFFF => {
                if (a & 1) == 0 {
                    self.input
                        .read_status_b(self.config.machine_mode, self.memcard_inserted)
                } else {
                    0xFF
                }
            }
            0x3C_0000..=0x3D_FFFF => {
                let w = self.lspc2.read_reg16(a & !1);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x40_0000..=0x7F_FFFF => {
                let w = self.lspc2.read_palette_word(((a & 0x1FFF) >> 1) as usize);
                if (a & 1) == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            0x80_0000..=0xBF_FFFF => {
                if (a & 1) == 0 || !self.memcard_inserted {
                    0xFF
                } else {
                    self.memcard[((a >> 1) as usize) & (NEOGEO_MEMCARD_BYTES - 1)]
                }
            }
            0xC0_0000..=0xCF_FFFF => {
                let bios = self.active_bios();
                bios[(a as usize) & (NEOGEO_BIOS_BYTES - 1)]
            }
            0xD0_0000..=0xDF_FFFF if self.config.machine_mode.is_mvs() => {
                self.nvram[(a as usize) & (NEOGEO_NVRAM_BYTES - 1)]
            }
            _ => 0xFF,
        }
    }

    #[inline]
    fn irq_level(&self) -> u8 {
        self.lspc2.irq_level()
    }
}

/// Zero-cost monomorphized Z80A sound bus view over [`NeoGeoBus`].
pub struct Z80BusView<'a> {
    pub bus: &'a mut NeoGeoBus,
}

impl BusZ80 for Z80BusView<'_> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        let val = self.bus.z80_read_mem(addr);
        if self.bus.track_mem_access {
            self.bus
                .step_mem_accesses
                .push((1, u32::from(addr), u32::from(val), false));
        }
        val
    }

    #[inline]
    fn write_mem(&mut self, addr: u16, val: u8) {
        if self.bus.track_mem_access {
            self.bus
                .step_mem_accesses
                .push((1, u32::from(addr), u32::from(val), true));
        }
        self.bus.z80_write_mem(addr, val);
    }

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        self.bus.z80_read_mem(addr)
    }

    #[inline]
    fn read_io(&mut self, port: u16) -> u8 {
        let bank = (port >> 8) as u8;
        // NEO-D0 decodes Z80 I/O via `port & 0x0C` (bits 3..2):
        // 0x00 = cmd latch + NMI ack, 0x04 = YM2610, 0x08 = M-ROM bank windows, 0x0C = returns 0x00.
        match port & 0x0C {
            0x00 => {
                self.bus.z80_nmi_pending = false;
                self.bus.sound_cmd
            }
            0x04 => self.bus.audio.read_port((port & 0x03) as u8),
            0x08 => {
                match port & 0x03 {
                    0 => self.bus.z80_banks[3] = bank, // $F000..$F7FF (2 KiB)
                    1 => self.bus.z80_banks[2] = bank, // $E000..$EFFF (4 KiB)
                    2 => self.bus.z80_banks[1] = bank, // $C000..$DFFF (8 KiB)
                    _ => self.bus.z80_banks[0] = bank, // $8000..$BFFF (16 KiB)
                }
                0x00
            }
            _ => 0x00,
        }
    }

    #[inline]
    fn write_io(&mut self, port: u16, val: u8) {
        // NEO-D0 decodes Z80 I/O writes via `port & 0x0C`:
        // 0x00 = clear cmd & NMI latch, 0x04 = YM2610, 0x08 = NMI enable !(port & 0x10), 0x0C = reply.
        match port & 0x0C {
            0x00 => {
                self.bus.sound_cmd = 0x00;
                self.bus.z80_nmi_pending = false;
            }
            0x04 => self.bus.audio.write_port((port & 0x03) as u8, val),
            0x08 => {
                let enable = (port & 0x10) == 0;
                self.bus.z80_nmi_enable = enable;
                if enable && self.bus.z80_nmi_pending {
                    self.bus.z80_nmi_sync_requested = true;
                }
            }
            _ => {
                self.bus.sound_reply = val;
                self.bus.z80_handshake_pixels = 0;
            }
        }
    }
}

/// Side-effect-free Z80 memory peek adapter used by [`crate::debug`].
pub struct Z80PeekBus<'a> {
    pub bus: &'a NeoGeoBus,
}

impl BusZ80 for Z80PeekBus<'_> {
    #[inline]
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.bus.z80_read_mem(addr)
    }

    #[inline]
    fn write_mem(&mut self, _addr: u16, _val: u8) {}

    #[inline]
    fn peek_mem(&self, addr: u16) -> u8 {
        self.bus.z80_read_mem(addr)
    }

    #[inline]
    fn read_io(&mut self, _port: u16) -> u8 {
        0xFF
    }

    #[inline]
    fn write_io(&mut self, _port: u16, _val: u8) {}
}
