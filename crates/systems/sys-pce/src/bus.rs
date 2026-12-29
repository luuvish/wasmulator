// SPDX-License-Identifier: MIT
//! PC Engine / TurboGrafx-16, SuperGrafx & CD-ROM² 21-bit Physical Bus (`PceBus`):
//! - Implements `wasmulator_cpu_huc6280::BusHuC6280` with zero `dyn` in hot loops
//! - 8-slot 8 KiB Fastmem MMU page cache driven by `on_mpr_changed` + `DirtyPageBitset`
//!   write-watch bits for O(dirty) Rewind (stride 1 HuCard/SGX, adaptive stride 4 Arcade Card)
//! - Hardware I/O bank `$FF` dispatch (VDC1/VDC2, SGX VPC, VCE, PSG, Joypad/Multitap, CD-ROM²/ADPCM/Arcade)
//! - Copy-on-Write ROM cheat overlay without mutating backing HuCard/System Card ROM bytes.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{CheatEntry, CheatKind, CheatTable};
use wasmulator_cpu_huc6280::{BusHuC6280, HARDWARE_BANK};
use wasmulator_runtime_common::{DirtyPageBitset, PAGE_SHIFT};

use crate::cdrom::{CdRomUnit, ARCADE_DRAM_BYTES};
use crate::hle_bios::{build_hle_bios_rom, HLE_BIOS_ROM_BYTES};
use crate::hucard::{HuCard, HUCARD_BANK_BYTES};
use crate::input::JoypadIo;
use crate::profile::{PceConfig, PceEffectiveMode};
use crate::psg::Psg;
use crate::vce::Vce;
use crate::vdc::Vdc;
use crate::vpc::Vpc;

/// Standard PC Engine Work RAM size (`8 KiB`, mirrored `$F8..=$FB`).
pub const PCE_WRAM_BYTES: usize = 8 * 1024;
/// SuperGrafx Work RAM size (`32 KiB`, linear `$F8..=$FB`).
pub const SGX_WRAM_BYTES: usize = 32 * 1024;

/// Fastmem bank descriptor cached per 8 KiB MMU slot (`0..=7`) on every `on_mpr_changed`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MmuSlotKind {
    #[default]
    OpenBus,
    HuCardRom {
        rom_offset: usize,
    },
    SysCardRom {
        rom_offset: usize,
    },
    HleBiosRom,
    Wram {
        wram_offset: usize,
    },
    CdRam {
        cd_offset: usize,
    },
    SuperCdRam {
        scd_offset: usize,
    },
    Bram,
    HardwareIo,
    SlowHuCard,
    ArcadeWindow {
        port: u8,
    },
}

/// Active Copy-on-Write ROM patch entry (non-destructive overlay applied cleanly on ROM reads).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RomCheatPatch {
    pub addr: u32,
    pub value: u8,
    pub compare: Option<u8>,
}

/// Serializable core RAM & bus metadata snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PceBusMetaSaveState {
    pub mode: PceEffectiveMode,
    pub mpr_banks: [u8; 8],
    pub io_buffer: u8,
}

/// Complete PC Engine / SuperGrafx / CD-ROM² physical bus implementing [`BusHuC6280`].
pub struct PceBus {
    /// Active configuration & resolved hardware mode.
    pub config: PceConfig,
    pub mode: PceEffectiveMode,

    /// 32 KiB Work RAM buffer (first 8 KiB mirrored across `$F8..=$FB` on PCE; full 32 KiB on SGX).
    pub wram: [u8; SGX_WRAM_BYTES],
    /// Mounted HuCard ROM + mapper (Slot 0).
    pub hucard: Option<HuCard>,
    /// Optional local BYO System Card ROM (`pce-syscard`, 8 KiB..1 MiB).
    pub syscard_rom: Option<Vec<u8>>,
    /// Clean-room 8 KiB HLE CD-ROM² System Card boot ROM (zero proprietary bytes).
    pub hle_bios_rom: [u8; HLE_BIOS_ROM_BYTES],

    /// Primary HuC6270 VDC (`VDC1`, `$0000..=$0003`).
    pub vdc1: Vdc,
    /// Secondary HuC6270 VDC (`VDC2`, SuperGrafx `$0010..=$0013`).
    pub vdc2: Vdc,
    /// SuperGrafx HuC6202 Video Priority Controller (`$0008..=$000F`).
    pub vpc: Vpc,
    /// HuC6260 Video Color Encoder (`$0400..=$07FF`).
    pub vce: Vce,
    /// HuC6280 6-channel stereo wavetable PSG (`$0800..=$0BFF`).
    pub psg: Psg,
    /// 4P Multitap / 2-btn & 6-btn Joypad I/O (`$1000..=$13FF`).
    pub joypad: JoypadIo,
    /// CD-ROM² / Super CD-ROM² / Arcade Card unit (`$1800..=$1AFF`).
    pub cdrom: CdRomUnit,

    /// Cached 8-slot Fastmem MMU page table (`slot 0..8 -> bank + mapping`).
    pub mpr_banks: [u8; 8],
    pub mmu_slots: [MmuSlotKind; 8],
    /// 4 KiB dirty-page bitset for O(dirty) Rewind (`MAIN_RAM` = Arcade DRAM or WRAM).
    pub dirty_pages: DirtyPageBitset,
    /// Active Copy-on-Write ROM cheat overlays.
    pub rom_cheats: Vec<RomCheatPatch>,
    /// Last I/O data bus byte (returned by write-only bank `$FF` ports like PSG).
    pub io_buffer: u8,
    /// Elapsed master cycles accumulated inside CPU step callbacks (used to tick VDC DMA).
    pub pending_dma_master_cycles: u32,
}

impl Default for PceBus {
    fn default() -> Self {
        Self::new(PceConfig::default())
    }
}

impl PceBus {
    pub fn new(config: PceConfig) -> Self {
        let mode = config.profile.resolve(false, false, false);
        let mut bus = Self {
            config,
            mode,
            wram: [0u8; SGX_WRAM_BYTES],
            hucard: None,
            syscard_rom: None,
            hle_bios_rom: build_hle_bios_rom(),
            vdc1: Vdc::new(),
            vdc2: Vdc::new(),
            vpc: Vpc::new(),
            vce: Vce::new(),
            psg: Psg::new(),
            joypad: JoypadIo::new(),
            cdrom: CdRomUnit::new(),
            mpr_banks: [0u8; 8],
            mmu_slots: [MmuSlotKind::OpenBus; 8],
            dirty_pages: DirtyPageBitset::for_byte_len(SGX_WRAM_BYTES),
            rom_cheats: Vec::new(),
            io_buffer: 0,
            pending_dma_master_cycles: 0,
        };
        bus.apply_options();
        bus.rebuild_mmu_table();
        bus
    }

    /// Resolves effective hardware mode from `config.profile` and mounted media.
    #[inline]
    pub fn resolve_mode(&self) -> PceEffectiveMode {
        let has_hucard = self.hucard.is_some();
        let is_sgx_rom = self.hucard.as_ref().is_some_and(|h| h.is_sgx_hint);
        let has_cd = self.cdrom.has_disc();
        self.config.profile.resolve(has_hucard, is_sgx_rom, has_cd)
    }

    /// Returns `true` when clean-room HLE System Card BIOS is active (no HuCard & no BYO System Card
    /// and CD-ROM² hardware or disc is active).
    #[inline]
    pub fn hle_bios_active(&self) -> bool {
        self.hucard.is_none()
            && self.syscard_rom.is_none()
            && (self.mode.has_cdrom() || self.cdrom.has_disc())
    }

    /// Returns `true` when CD-ROM² hardware registers/RAM should respond.
    #[inline]
    pub fn cdrom_attached(&self) -> bool {
        self.mode.has_cdrom() || self.cdrom.has_disc() || self.syscard_rom.is_some()
    }

    /// Synchronizes video/controller runtime options into VCE, VDC1/VDC2, and JoypadIo.
    pub fn apply_options(&mut self) {
        self.vce.set_color_space(self.config.video.color_space);
        self.vdc1.sprite_limit = self.config.video.sprite_limit;
        self.vdc2.sprite_limit = self.config.video.sprite_limit;
        self.joypad.config = self.config.pad;
    }

    /// Resets bus state and resizes dirty-page bitset for the resolved hardware mode.
    pub fn reset(&mut self, hard: bool) {
        self.mode = self.resolve_mode();
        let arcade = self.mode.has_arcade_card();
        if hard {
            self.wram.fill(0);
        }
        if let Some(hc) = self.hucard.as_mut() {
            hc.reset(hard);
        }
        self.vdc1.reset();
        self.vdc2.reset();
        self.vpc.reset();
        self.vce.reset();
        self.psg.reset();
        self.joypad.reset();
        self.cdrom.reset(hard, arcade);
        self.apply_options();
        self.io_buffer = 0;
        self.pending_dma_master_cycles = 0;

        let tracked_bytes = if arcade {
            ARCADE_DRAM_BYTES
        } else {
            SGX_WRAM_BYTES
        };
        self.dirty_pages = DirtyPageBitset::for_byte_len(tracked_bytes);
        self.dirty_pages.mark_all_dirty();
        self.rebuild_mmu_table();
    }

    /// Classifies an 8 KiB physical bank (`0x00..=0xFF`) for Fastmem MMU caching.
    #[inline]
    pub fn classify_bank(&self, bank: u8) -> MmuSlotKind {
        match bank {
            0x00..=0x7F => {
                // Super CD-ROM² 192 KiB RAM at banks $68..=$7F when enabled (and no HuCard overrides).
                if bank >= 0x68 && self.mode.has_super_cd_ram() && self.hucard.is_none() {
                    return MmuSlotKind::SuperCdRam {
                        scd_offset: usize::from(bank - 0x68) * HUCARD_BANK_BYTES,
                    };
                }
                // Arcade Card direct data port windows at banks $40..=$43.
                if (0x40..=0x43).contains(&bank)
                    && self.mode.has_arcade_card()
                    && self.hucard.is_none()
                {
                    return MmuSlotKind::ArcadeWindow { port: bank - 0x40 };
                }
                // Mounted HuCard ROM / Mapper.
                if let Some(hc) = self.hucard.as_ref() {
                    if let Some(off) = hc.map_rom_bank_offset(bank) {
                        return MmuSlotKind::HuCardRom { rom_offset: off };
                    }
                    return MmuSlotKind::SlowHuCard;
                }
                // Mounted BYO System Card (`pce-syscard`).
                if let Some(sys) = self.syscard_rom.as_ref() {
                    let banks = (sys.len() / HUCARD_BANK_BYTES).max(1);
                    if usize::from(bank) < banks || bank < 0x40 {
                        let mapped = usize::from(bank) % banks;
                        return MmuSlotKind::SysCardRom {
                            rom_offset: mapped * HUCARD_BANK_BYTES,
                        };
                    }
                }
                // Clean-Room HLE System Card boot stub (bank $00..=$3F mirrored to 8 KiB stub).
                if self.hle_bios_active() && bank < 0x40 {
                    return MmuSlotKind::HleBiosRom;
                }
                MmuSlotKind::OpenBus
            }
            0x80..=0x87 => {
                if self.cdrom_attached() {
                    MmuSlotKind::CdRam {
                        cd_offset: usize::from(bank - 0x80) * HUCARD_BANK_BYTES,
                    }
                } else {
                    MmuSlotKind::OpenBus
                }
            }
            0xF7 => {
                if self.cdrom_attached() {
                    MmuSlotKind::Bram
                } else {
                    MmuSlotKind::OpenBus
                }
            }
            0xF8..=0xFB => {
                let wram_bank = if self.mode.is_supergrafx() {
                    usize::from(bank - 0xF8)
                } else {
                    0
                };
                MmuSlotKind::Wram {
                    wram_offset: wram_bank * HUCARD_BANK_BYTES,
                }
            }
            HARDWARE_BANK => MmuSlotKind::HardwareIo,
            _ => MmuSlotKind::OpenBus,
        }
    }

    /// Rebuilds all 8 Fastmem MMU page table slots (called after reset, bank switch, or load_state).
    pub fn rebuild_mmu_table(&mut self) {
        for slot in 0..8usize {
            self.mmu_slots[slot] = self.classify_bank(self.mpr_banks[slot]);
        }
    }

    /// Applies any active Copy-on-Write ROM cheat matching physical address `phys_addr` (or 16-bit logical alias).
    #[inline]
    fn apply_rom_cheats(&self, phys_addr: u32, raw_byte: u8) -> u8 {
        if self.rom_cheats.is_empty() {
            return raw_byte;
        }
        let mut out = raw_byte;
        for patch in &self.rom_cheats {
            if patch.addr == phys_addr && patch.compare.is_none_or(|c| c == out) {
                out = patch.value;
            }
        }
        out
    }

    /// Syncs ROM compare-and-replace cheats from a [`CheatTable`] into the non-destructive CoW overlay.
    pub fn sync_rom_cheats(&mut self, table: &CheatTable) {
        self.rom_cheats.clear();
        for entry in table.entries() {
            if !entry.enabled {
                continue;
            }
            if let CheatKind::RomCompareReplace {
                addr,
                value,
                compare,
            } = entry.kind
            {
                self.rom_cheats.push(RomCheatPatch {
                    addr,
                    value,
                    compare,
                });
            }
        }
    }

    /// Marks the dirty page corresponding to a WRAM write (active in non-Arcade mode).
    #[inline(always)]
    pub(crate) fn mark_wram_dirty(&mut self, wram_offset: usize) {
        if !self.mode.has_arcade_card() {
            self.dirty_pages.mark_dirty(wram_offset >> PAGE_SHIFT);
        }
    }

    /// Marks the dirty page corresponding to an Arcade Card 2 MiB DRAM write.
    #[inline(always)]
    fn mark_arcade_dirty(&mut self, dram_offset: usize) {
        if self.mode.has_arcade_card() {
            self.dirty_pages.mark_dirty(dram_offset >> PAGE_SHIFT);
        }
    }

    /// Reads from hardware I/O bank `$FF` (`offset` in `0x0000..=0x1FFF`).
    fn read_hw_io(&mut self, offset: u16) -> u8 {
        match offset & 0x1C00 {
            0x0000 => {
                if self.mode.is_supergrafx() {
                    match offset & 0x0018 {
                        0x0000 => self.vdc1.read(offset),
                        0x0008 => self.vpc.read(offset),
                        0x0010 => self.vdc2.read(offset),
                        _ => 0xFF,
                    }
                } else {
                    self.vdc1.read(offset)
                }
            }
            0x0400 => self.vce.read(offset),
            0x0800 => self.io_buffer,
            0x1000 => {
                let v = self.joypad.read(self.cdrom_attached());
                self.io_buffer = v;
                v
            }
            0x1800 => {
                if !self.cdrom_attached() {
                    return 0xFF;
                }
                if (offset & 0x0200) != 0 {
                    // `$1A00..=$1BFF`: Arcade Card registers.
                    if self.mode.has_arcade_card() {
                        self.cdrom
                            .arcade
                            .read_reg((offset & 0xFF) as u8, &self.cdrom.arcade_dram)
                    } else {
                        0xFF
                    }
                } else {
                    // `$1800..=$19FF`: CD-ROM² SCSI / ADPCM / Fader / Super CD signature.
                    self.cdrom
                        .read_io((offset & 0xFF) as u8, self.mode.has_super_cd_ram())
                }
            }
            _ => 0xFF,
        }
    }

    /// Side-effect-free peek of hardware I/O bank `$FF`.
    fn peek_hw_io(&self, offset: u16) -> u8 {
        match offset & 0x1C00 {
            0x0000 => {
                if self.mode.is_supergrafx() {
                    match offset & 0x0018 {
                        0x0000 => self.vdc1.peek(offset),
                        0x0008 => self.vpc.read(offset),
                        0x0010 => self.vdc2.peek(offset),
                        _ => 0xFF,
                    }
                } else {
                    self.vdc1.peek(offset)
                }
            }
            0x0400 => self.vce.peek(offset),
            0x0800 => self.io_buffer,
            0x1000 => self.joypad.read(self.cdrom_attached()),
            0x1800 => {
                if !self.cdrom_attached() {
                    return 0xFF;
                }
                if (offset & 0x0200) != 0 {
                    if self.mode.has_arcade_card() {
                        self.cdrom
                            .arcade
                            .peek_reg((offset & 0xFF) as u8, &self.cdrom.arcade_dram)
                    } else {
                        0xFF
                    }
                } else {
                    self.cdrom
                        .peek_io((offset & 0xFF) as u8, self.mode.has_super_cd_ram())
                }
            }
            _ => 0xFF,
        }
    }

    /// Writes to hardware I/O bank `$FF` (`offset` in `0x0000..=0x1FFF`).
    fn write_hw_io(&mut self, offset: u16, val: u8) {
        self.io_buffer = val;
        match offset & 0x1C00 {
            0x0000 => {
                if self.mode.is_supergrafx() {
                    match offset & 0x0018 {
                        0x0000 => self.vdc1.write(offset, val),
                        0x0008 => self.vpc.write(offset, val),
                        0x0010 => self.vdc2.write(offset, val),
                        _ => {}
                    }
                } else {
                    self.vdc1.write(offset, val);
                }
            }
            0x0400 => self.vce.write(offset, val),
            0x0800 => self.psg.write(offset, val),
            0x1000 => self.joypad.write(val),
            0x1800 => {
                if !self.cdrom_attached() {
                    return;
                }
                if (offset & 0x0200) != 0 {
                    if self.mode.has_arcade_card() {
                        if let Some(dram_addr) = self.cdrom.arcade.write_reg(
                            (offset & 0xFF) as u8,
                            val,
                            &mut self.cdrom.arcade_dram,
                        ) {
                            self.mark_arcade_dirty(dram_addr);
                        }
                    }
                } else {
                    self.cdrom.write_io((offset & 0xFF) as u8, val);
                }
            }
            _ => {}
        }
    }

    /// Reads directly from a 21-bit physical address (used by `BusHuC6280::read` and `DebugInspector`).
    #[inline]
    pub fn read_phys(&mut self, phys_addr: u32) -> u8 {
        let phys = phys_addr & 0x1F_FFFF;
        let bank = (phys >> 13) as u8;
        let off = (phys & 0x1FFF) as usize;

        match bank {
            0x00..=0x7F => {
                if bank >= 0x68 && self.mode.has_super_cd_ram() && self.hucard.is_none() {
                    let idx = usize::from(bank - 0x68) * HUCARD_BANK_BYTES + off;
                    return self.cdrom.super_cd_ram[idx];
                }
                if (0x40..=0x43).contains(&bank)
                    && self.mode.has_arcade_card()
                    && self.hucard.is_none()
                {
                    return self
                        .cdrom
                        .arcade
                        .read_port_data(usize::from(bank - 0x40), &self.cdrom.arcade_dram);
                }
                if let Some(hc) = self.hucard.as_ref() {
                    let raw = hc.read(phys);
                    return self.apply_rom_cheats(phys, raw);
                }
                if let Some(sys) = self.syscard_rom.as_ref() {
                    let banks = (sys.len() / HUCARD_BANK_BYTES).max(1);
                    if usize::from(bank) < banks || bank < 0x40 {
                        let mapped = usize::from(bank) % banks;
                        let raw = sys[mapped * HUCARD_BANK_BYTES + off];
                        return self.apply_rom_cheats(phys, raw);
                    }
                }
                if self.hle_bios_active() && bank < 0x40 {
                    return self.hle_bios_rom[off];
                }
                0xFF
            }
            0x80..=0x87 => {
                if self.cdrom_attached() {
                    self.cdrom.cd_ram[usize::from(bank - 0x80) * HUCARD_BANK_BYTES + off]
                } else {
                    0xFF
                }
            }
            0xF7 => {
                if self.cdrom_attached() {
                    self.cdrom.read_bram(off)
                } else {
                    0xFF
                }
            }
            0xF8..=0xFB => {
                let wram_off = if self.mode.is_supergrafx() {
                    usize::from(bank - 0xF8) * HUCARD_BANK_BYTES + off
                } else {
                    off
                };
                self.wram[wram_off]
            }
            HARDWARE_BANK => self.read_hw_io(off as u16),
            _ => 0xFF,
        }
    }

    /// Writes directly to a 21-bit physical address.
    #[inline]
    pub fn write_phys(&mut self, phys_addr: u32, val: u8) {
        let phys = phys_addr & 0x1F_FFFF;
        let bank = (phys >> 13) as u8;
        let off = (phys & 0x1FFF) as usize;

        match bank {
            0x00..=0x7F => {
                if bank >= 0x68 && self.mode.has_super_cd_ram() && self.hucard.is_none() {
                    let idx = usize::from(bank - 0x68) * HUCARD_BANK_BYTES + off;
                    self.cdrom.super_cd_ram[idx] = val;
                    return;
                }
                if (0x40..=0x43).contains(&bank)
                    && self.mode.has_arcade_card()
                    && self.hucard.is_none()
                {
                    if let Some(dram_addr) = self.cdrom.arcade.write_port_data(
                        usize::from(bank - 0x40),
                        val,
                        &mut self.cdrom.arcade_dram,
                    ) {
                        self.mark_arcade_dirty(dram_addr);
                    }
                    return;
                }
                if let Some(hc) = self.hucard.as_mut() {
                    if hc.write(phys, val) {
                        self.rebuild_mmu_table();
                    }
                }
            }
            0x80..=0x87 => {
                if self.cdrom_attached() {
                    let idx = usize::from(bank - 0x80) * HUCARD_BANK_BYTES + off;
                    self.cdrom.cd_ram[idx] = val;
                }
            }
            0xF7 => {
                if self.cdrom_attached() {
                    self.cdrom.write_bram(off, val);
                }
            }
            0xF8..=0xFB => {
                let wram_off = if self.mode.is_supergrafx() {
                    usize::from(bank - 0xF8) * HUCARD_BANK_BYTES + off
                } else {
                    off
                };
                self.wram[wram_off] = val;
                self.mark_wram_dirty(wram_off);
            }
            HARDWARE_BANK => self.write_hw_io(off as u16, val),
            _ => {}
        }
    }

    /// Side-effect-free peek of a 21-bit physical address.
    #[inline]
    pub fn peek_phys(&self, phys_addr: u32) -> u8 {
        let phys = phys_addr & 0x1F_FFFF;
        let bank = (phys >> 13) as u8;
        let off = (phys & 0x1FFF) as usize;

        match bank {
            0x00..=0x7F => {
                if bank >= 0x68 && self.mode.has_super_cd_ram() && self.hucard.is_none() {
                    let idx = usize::from(bank - 0x68) * HUCARD_BANK_BYTES + off;
                    return self.cdrom.super_cd_ram[idx];
                }
                if (0x40..=0x43).contains(&bank)
                    && self.mode.has_arcade_card()
                    && self.hucard.is_none()
                {
                    let port = usize::from(bank - 0x40);
                    let addr = self.cdrom.arcade.ports[port].effective_addr();
                    return self.cdrom.arcade_dram.get(addr).copied().unwrap_or(0xFF);
                }
                if let Some(hc) = self.hucard.as_ref() {
                    return self.apply_rom_cheats(phys, hc.read(phys));
                }
                if let Some(sys) = self.syscard_rom.as_ref() {
                    let banks = (sys.len() / HUCARD_BANK_BYTES).max(1);
                    if usize::from(bank) < banks || bank < 0x40 {
                        let mapped = usize::from(bank) % banks;
                        return self.apply_rom_cheats(phys, sys[mapped * HUCARD_BANK_BYTES + off]);
                    }
                }
                if self.hle_bios_active() && bank < 0x40 {
                    return self.hle_bios_rom[off];
                }
                0xFF
            }
            0x80..=0x87 => {
                if self.cdrom_attached() {
                    self.cdrom.cd_ram[usize::from(bank - 0x80) * HUCARD_BANK_BYTES + off]
                } else {
                    0xFF
                }
            }
            0xF7 => {
                if self.cdrom_attached() {
                    self.cdrom.read_bram(off)
                } else {
                    0xFF
                }
            }
            0xF8..=0xFB => {
                let wram_off = if self.mode.is_supergrafx() {
                    usize::from(bank - 0xF8) * HUCARD_BANK_BYTES + off
                } else {
                    off
                };
                self.wram[wram_off]
            }
            HARDWARE_BANK => self.peek_hw_io(off as u16),
            _ => 0xFF,
        }
    }

    pub fn save_meta(&self) -> PceBusMetaSaveState {
        PceBusMetaSaveState {
            mode: self.mode,
            mpr_banks: self.mpr_banks,
            io_buffer: self.io_buffer,
        }
    }

    pub fn load_meta(&mut self, st: &PceBusMetaSaveState) {
        self.mode = st.mode;
        self.mpr_banks = st.mpr_banks;
        self.io_buffer = st.io_buffer;
        self.cdrom
            .set_arcade_card_enabled(self.mode.has_arcade_card());
        self.rebuild_mmu_table();
    }

    /// Applies an active [`CheatEntry`] RAM write targeting PCE logical/physical/Arcade memory.
    pub fn apply_ram_cheat_entry(&mut self, entry: &CheatEntry) {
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

        let bytes = width.byte_len();
        let mut cur = [0u8; 4];
        for (i, slot) in cur[..bytes].iter_mut().enumerate() {
            *slot = self.read_cheat_byte(region_id, addr.wrapping_add(i as u32));
        }
        let current_val = match bytes {
            1 => u32::from(cur[0]),
            2 => u32::from(u16::from_le_bytes([cur[0], cur[1]])),
            _ => u32::from_le_bytes(cur),
        };
        if let Some(cmp) = compare {
            if current_val != cmp {
                return;
            }
        }
        let val_bytes = value.to_le_bytes();
        for (i, &b) in val_bytes[..bytes].iter().enumerate() {
            self.write_cheat_byte(region_id, addr.wrapping_add(i as u32), b);
        }
    }

    /// Resolves a cheat byte read matching `crates/runtime-common/src/cheat.rs` conventions:
    /// - `region_id == 2`: 2 MiB Arcade Card DRAM (`0x00_0000..=0x1F_FFFF`)
    /// - `region_id == 0`:
    ///   - `0x0000..0x2000` or `0x2000..0x4000`: Work RAM (`0x0000..0x1FFF`)
    ///   - `0x1F_0000..0x1F_8000`: 21-bit physical WRAM (`$F8..=$FB`)
    ///   - `0x1E_E000..0x1F_0000`: 21-bit physical BRAM (`$F7`)
    ///   - `0x0D_0000..0x10_0000`: 21-bit physical Super CD RAM (`$68..=$7F`)
    ///   - `0x10_0000..0x11_0000`: 21-bit physical CD RAM (`$80..=$87`)
    fn read_cheat_byte(&self, region_id: u8, addr: u32) -> u8 {
        if region_id == 2 {
            return self
                .cdrom
                .arcade_dram
                .get(addr as usize)
                .copied()
                .unwrap_or(0);
        }
        if region_id == 1 {
            return self.cdrom.bram[(addr as usize) & 0x07FF];
        }
        if addr < 0x2000 {
            self.wram[addr as usize]
        } else if (0x2000..0x4000).contains(&addr) {
            self.wram[(addr - 0x2000) as usize]
        } else if (0x1F_0000..0x1F_8000).contains(&addr) {
            let off = (addr - 0x1F_0000) as usize;
            let idx = if self.mode.is_supergrafx() {
                off
            } else {
                off & 0x1FFF
            };
            self.wram[idx]
        } else if (0x1E_E000..0x1F_0000).contains(&addr) {
            self.cdrom.bram[((addr - 0x1E_E000) as usize) & 0x07FF]
        } else if (0x0D_0000..0x10_0000).contains(&addr) {
            self.cdrom.super_cd_ram[(addr - 0x0D_0000) as usize]
        } else if (0x10_0000..0x11_0000).contains(&addr) {
            self.cdrom.cd_ram[(addr - 0x10_0000) as usize]
        } else {
            self.peek_phys(addr)
        }
    }

    fn write_cheat_byte(&mut self, region_id: u8, addr: u32, val: u8) {
        if region_id == 2 {
            let off = addr as usize;
            if let Some(slot) = self.cdrom.arcade_dram.get_mut(off) {
                *slot = val;
                self.mark_arcade_dirty(off);
            }
            return;
        }
        if region_id == 1 {
            let idx = (addr as usize) & 0x07FF;
            self.cdrom.bram[idx] = val;
            self.cdrom.bram_dirty = true;
            return;
        }
        if addr < 0x2000 {
            let off = addr as usize;
            self.wram[off] = val;
            self.mark_wram_dirty(off);
        } else if (0x2000..0x4000).contains(&addr) {
            let off = (addr - 0x2000) as usize;
            self.wram[off] = val;
            self.mark_wram_dirty(off);
        } else if (0x1F_0000..0x1F_8000).contains(&addr) {
            let off = (addr - 0x1F_0000) as usize;
            let idx = if self.mode.is_supergrafx() {
                off
            } else {
                off & 0x1FFF
            };
            self.wram[idx] = val;
            self.mark_wram_dirty(idx);
        } else if (0x1E_E000..0x1F_0000).contains(&addr) {
            let idx = ((addr - 0x1E_E000) as usize) & 0x07FF;
            self.cdrom.bram[idx] = val;
            self.cdrom.bram_dirty = true;
        } else if (0x0D_0000..0x10_0000).contains(&addr) {
            self.cdrom.super_cd_ram[(addr - 0x0D_0000) as usize] = val;
        } else if (0x10_0000..0x11_0000).contains(&addr) {
            self.cdrom.cd_ram[(addr - 0x10_0000) as usize] = val;
        } else {
            self.write_phys(addr, val);
        }
    }
}

impl BusHuC6280 for PceBus {
    #[inline]
    fn read(&mut self, phys_addr: u32) -> u8 {
        self.read_phys(phys_addr)
    }

    #[inline]
    fn write(&mut self, phys_addr: u32, val: u8) {
        self.write_phys(phys_addr, val);
    }

    #[inline]
    fn peek(&self, phys_addr: u32) -> u8 {
        self.peek_phys(phys_addr)
    }

    /// Direct VDC I/O port write (`ST0`=`$0000`, `ST1`=`$0002`, `ST2`=`$0003`),
    /// routing through the SuperGrafx HuC6202 VPC `$000E` selector when SGX is active.
    #[inline]
    fn write_vdc(&mut self, port: u16, val: u8) {
        if self.mode.is_supergrafx() && self.vpc.st_targets_vdc2() {
            self.vdc2.write(port, val);
        } else {
            self.vdc1.write(port, val);
        }
    }

    #[inline]
    fn irq1_line(&self) -> bool {
        if self.mode.is_supergrafx() {
            self.vdc1.irq_line() || self.vdc2.irq_line()
        } else {
            self.vdc1.irq_line()
        }
    }

    #[inline]
    fn irq2_line(&self) -> bool {
        self.cdrom_attached() && self.cdrom.irq2_line()
    }

    #[inline]
    fn on_mpr_changed(&mut self, slot: u8, bank: u8) {
        let idx = usize::from(slot & 0x07);
        self.mpr_banks[idx] = bank;
        self.mmu_slots[idx] = self.classify_bank(bank);
    }

    #[inline]
    fn on_cycles(&mut self, _cpu_cycles: u32, master_cycles: u32) {
        self.pending_dma_master_cycles =
            self.pending_dma_master_cycles.saturating_add(master_cycles);
    }
}

/// Checks if a byte slice looks like a PC Engine System Card ROM (`8 KiB..=1 MiB`, 8 KiB-aligned
/// with optional 512-byte copier header) and returns normalized bytes.
pub fn normalize_syscard_bytes(raw: &[u8]) -> Result<Vec<u8>, wasmulator_core_api::CoreError> {
    let stripped = if raw.len() > 512 && raw.len() % HUCARD_BANK_BYTES == 512 {
        &raw[512..]
    } else {
        raw
    };
    if stripped.len() < HUCARD_BANK_BYTES
        || stripped.len() > 1024 * 1024
        || stripped.len() % HUCARD_BANK_BYTES != 0
    {
        return Err(wasmulator_core_api::CoreError::InvalidState(format!(
            "invalid PCE System Card size ({} bytes; expected 8 KiB..=1 MiB 8 KiB-aligned, optional 512B header)",
            raw.len()
        )));
    }
    Ok(stripped.to_vec())
}

/// Checks whether a ROM image is a raw `.cue` text descriptor (for defensive slot mounting).
pub fn looks_like_cue_text(bytes: &[u8]) -> bool {
    let sample = &bytes[..bytes.len().min(512)];
    if let Ok(s) = core::str::from_utf8(sample) {
        let upper = s.to_ascii_uppercase();
        upper.contains("TRACK ") && upper.contains("FILE ")
    } else {
        false
    }
}
