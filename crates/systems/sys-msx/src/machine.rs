// SPDX-License-Identifier: MIT
//! Complete MSX / MSX2 / MSX2+ system engine (`MsxMachine`) implementing
//! [`wasmulator_core_api::Machine`].
//!
//! - Supports all 5 hardware profiles (`Msx1`, `Msx2`, `Msx2Plus`, `KoreanMsx2`, `KoreanMsx2Plus`),
//!   NTSC (60 Hz) and PAL (50 Hz) timing, expansion sound chips (OPLL, Y8950, OPL4, SCC/SCC+),
//!   WD2793 / TC8566AF floppy drives, and `.cas` cassette deck (realtime FSK + BIOS fast-load).
//! - Implements all 15 SaveState sections specified in `docs/systems/msx.md` with strict schema
//!   version `1` and 100% split-run / Rewind determinism.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, Machine, PixelFormat, ResetKind,
    SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_z80::{flags, BusZ80, CpuZ80, CPU_Z80_STATE_BYTES};
use wasmulator_fdc_disk::{Tc8566BusLayout, Wd2793BusLayout};
use wasmulator_runtime_common::sha256;

use crate::audio::{
    MsxAudioMixer, Opl4SectionState, OpllSectionState, PsgSectionState, SccSectionState,
    Y8950SectionState,
};
use crate::bus::{FdcSectionState, MsxBus, MsxSchedulerState};
use crate::cassette::CassetteSaveState;
use crate::megarom::{is_msx_audio_bios_rom, Cartridge, MapperKind};
use crate::ppi::Ppi8255;
use crate::profile::{
    firmware_ids, media_slots, MsxConfig, MsxFdcKind, MsxProfile, MsxRegion, MSX_DESCRIPTOR,
};
use crate::rtc::RtcRp5c01;
use crate::slots::{SlotDevice, SlotsMapperState};
use crate::vdp::VdpCoreState;

/// Current SaveState schema version for `SystemId::Msx`.
pub const MSX_SCHEMA_VERSION: u16 = 1;

/// Detected MSX Floppy Disk Controller silicon & interface wiring from a Disk BIOS ROM image.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DetectedDiskFdc {
    /// Western Digital WD2793 memory-mapped at `$7FF8..=$7FFF` (Philips / Sony / Sharp / Sanyo).
    Wd2793Standard,
    /// Western Digital WD2793 memory-mapped at `$7FB8..=$7FBF` (National / SVI-738).
    Wd2793National,
    /// Western Digital WD1793/WD2793 Z80 I/O-mapped at `$D0..=$D4` (Microsol CDX-2 / Gradiente / DDX).
    Wd2793MicrosolIo,
    /// Toshiba TC8566AF (uPD765A-compatible) memory-mapped at `$7FF2..=$7FF5` (Panasonic MSX2+/turboR).
    Tc8566Msx7FF2,
}

/// Inspects Z80 address/port operand patterns inside an MSX Disk BIOS ROM image to automatically
/// identify its Floppy Disk Controller silicon and bus wiring.
///
/// Returns `None` if no recognized FDC register interface is referenced (for example, a pure
/// 64 KiB MSX-DOS 2 kernel ROM cartridge with no built-in FDC hardware driver, or a minimal
/// synthetic test stub).
pub fn detect_disk_rom_fdc(rom: &[u8]) -> Option<DetectedDiskFdc> {
    let count_u16 = |val: u16| -> usize {
        let le = val.to_le_bytes();
        rom.windows(2).filter(|w| *w == le).count()
    };
    let count_io = |port: u8| -> usize {
        rom.windows(2)
            .filter(|w| (w[0] == 0xDB || w[0] == 0xD3) && w[1] == port)
            .count()
    };

    // Toshiba TC8566AF ($7FF2 = DOR, $7FF4 = MSR, $7FF5 = Data FIFO)
    let tc_7ff2 = count_u16(0x7FF2);
    let tc_7ff4 = count_u16(0x7FF4);
    let tc_7ff5 = count_u16(0x7FF5);
    let tc_score = if tc_7ff4 > 0 && tc_7ff5 > 0 {
        tc_7ff2 + tc_7ff4 + tc_7ff5
    } else {
        0
    };

    // Standard WD2793 ($7FF8 = Cmd/Stat, $7FFC = Side, $7FFD = Drive/Motor, $7FFF = !DRQ/!INTRQ)
    let wd_7ff8 = count_u16(0x7FF8);
    let wd_ctrl = count_u16(0x7FFC) + count_u16(0x7FFD) + count_u16(0x7FFF);
    let std_score = if wd_7ff8 > 0 && wd_ctrl > 0 {
        wd_7ff8 + wd_ctrl
    } else {
        0
    };

    // National WD2793 ($7FB8 = Cmd/Stat, $7FBC = Control & !INTRQ/!DRQ)
    let nat_7fb8 = count_u16(0x7FB8);
    let nat_7fbc = count_u16(0x7FBC);
    let nat_score = if nat_7fb8 > 0 && nat_7fbc > 0 {
        nat_7fb8 + nat_7fbc
    } else {
        0
    };

    // Microsol CDX-2 / Gradiente / DDX-30 I/O-mapped WD1793/WD2793 (ports $D0..=$D4)
    let io_d0 = count_io(0xD0);
    let io_d4 = count_io(0xD4);
    let mic_score = if io_d0 > 0 && io_d4 > 0 {
        io_d0 + io_d4
    } else {
        0
    };

    let candidates = [
        (tc_score, DetectedDiskFdc::Tc8566Msx7FF2),
        (std_score, DetectedDiskFdc::Wd2793Standard),
        (nat_score, DetectedDiskFdc::Wd2793National),
        (mic_score, DetectedDiskFdc::Wd2793MicrosolIo),
    ];
    candidates
        .into_iter()
        .filter(|(score, _)| *score > 0)
        .max_by_key(|(score, _)| *score)
        .map(|(_, kind)| kind)
}

/// Retained firmware ROMs so profile/region switches preserve mounted BIOS/extension ROMs cleanly.
#[derive(Clone, Debug, Default)]
struct FirmwareBank {
    main_bios: Option<Vec<u8>>,
    cbios_main: Option<Vec<u8>>,
    prefer_byo_main: bool,
    cbios_logo: Option<Vec<u8>>,
    sub_bios: Option<Vec<u8>>,
    cbios_sub: Option<Vec<u8>>,
    prefer_byo_sub: bool,
    disk_bios: Option<Vec<u8>>,
    disk_fdc: Option<DetectedDiskFdc>,
    fmpac_bios: Option<Vec<u8>>,
    kanji_rom: Option<Vec<u8>>,
    hangul_rom: Option<Vec<u8>>,
    opl4_wavebank: Option<Vec<u8>>,
}

/// Serializable `"CASSETTE"` SaveState section combining tape transport state and fast-load mode.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct CassetteSectionState {
    tape: CassetteSaveState,
    fast_load: bool,
    fast_load_active: bool,
}

/// Complete MSX / MSX2 / MSX2+ system engine implementing [`Machine`] and [`DebugInspector`].
pub struct MsxMachine {
    pub(crate) config: MsxConfig,
    pub(crate) cpu: CpuZ80,
    pub(crate) bus: MsxBus,
    firmware: FirmwareBank,
    /// Optional host storage handles for Game Master 2 battery-backed 8 KiB SRAM (Cart A / B).
    cart_sram_storage: [Option<Box<dyn BlockStorage>>; 2],
    floppy_fingerprints: [[u8; 32]; 2],
    cassette_fast_load: bool,
    pub(crate) frame_number: u64,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for MsxMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl MsxMachine {
    /// Creates a new MSX2+ (NTSC) machine with default configuration.
    pub fn new() -> Self {
        Self::with_config(MsxConfig::default())
    }

    /// Creates a new MSX machine with explicit profile, region, RAM, audio, and FDC configuration.
    pub fn with_config(config: MsxConfig) -> Self {
        let mut machine = Self {
            config,
            cpu: CpuZ80::new(),
            bus: MsxBus::new(config),
            firmware: FirmwareBank::default(),
            cart_sram_storage: [None, None],
            floppy_fingerprints: [[0u8; 32]; 2],
            cassette_fast_load: true,
            frame_number: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    /// Returns the active machine configuration.
    #[inline]
    pub const fn config(&self) -> MsxConfig {
        self.config
    }

    /// Direct immutable access to the Z80 CPU (useful for tests & native hosts).
    #[inline]
    pub const fn cpu(&self) -> &CpuZ80 {
        &self.cpu
    }

    /// Direct mutable access to the Z80 CPU (useful for tests & debug harnesses).
    #[inline]
    pub fn cpu_mut(&mut self) -> &mut CpuZ80 {
        &mut self.cpu
    }

    /// Direct immutable access to the MSX system bus.
    #[inline]
    pub const fn bus(&self) -> &MsxBus {
        &self.bus
    }

    /// Direct mutable access to the MSX system bus.
    #[inline]
    pub fn bus_mut(&mut self) -> &mut MsxBus {
        &mut self.bus
    }

    /// Reconfigures the active MSX profile and video region while preserving mounted firmware,
    /// cartridges, floppies, cassette tape, and OPL4 wavebank.
    pub fn set_profile_and_region(&mut self, profile: MsxProfile, region: MsxRegion) {
        let mut next_cfg = MsxConfig::for_profile(profile);
        next_cfg.region = region;
        next_cfg.enable_msx_audio = self.config.enable_msx_audio;
        next_cfg.enable_moonsound = self.config.enable_moonsound;
        next_cfg.fdc_kind = self.config.fdc_kind;
        if self.firmware.fmpac_bios.is_some() {
            next_cfg.enable_fmpac = true;
        }
        if self.firmware.disk_bios.is_some()
            || self.bus.fdc.is_disk_mounted(0)
            || self.bus.fdc.is_disk_mounted(1)
        {
            next_cfg.enable_fdc = true;
        }
        if self.firmware.opl4_wavebank.is_some() {
            next_cfg.enable_moonsound = true;
        }

        // Detach mounted media to carry them across the bus rebuild seamlessly.
        let cart_a = self.bus.slots.take_cartridge_a();
        let cart_b = self.bus.slots.take_cartridge_b();
        let floppy_a = self.bus.fdc.eject_disk(0);
        let floppy_b = self.bus.fdc.eject_disk(1);
        let cassette = core::mem::take(&mut self.bus.cassette);
        let mouse_port = self.bus.joysticks.explicit_mouse_port;

        self.config = next_cfg;
        self.bus = MsxBus::new(next_cfg);
        self.bus.joysticks.explicit_mouse_port = mouse_port;
        self.bus.cassette = cassette;

        self.apply_all_firmware();

        if let Some(c) = cart_a {
            self.bus.slots.mount_cartridge_a(c);
        }
        if let Some(c) = cart_b {
            self.bus.slots.mount_cartridge_b(c);
        }
        if let Some(d0) = floppy_a {
            let _ = self.bus.fdc.mount_disk(0, d0);
            self.bus.fdc_enabled = true;
        }
        if let Some(d1) = floppy_b {
            let _ = self.bus.fdc.mount_disk(1, d1);
            self.bus.fdc_enabled = true;
        }

        self.reset(ResetKind::Hard);
    }

    /// Returns `true` when a real BYO Main BIOS is active instead of open C-BIOS.
    #[inline]
    fn using_byo_main(&self) -> bool {
        self.firmware.prefer_byo_main && self.firmware.main_bios.is_some()
    }

    /// Returns `true` when a real BYO Sub BIOS is active instead of open C-BIOS Sub.
    #[inline]
    fn using_byo_sub(&self) -> bool {
        self.firmware.prefer_byo_sub && self.firmware.sub_bios.is_some()
    }

    /// Applies the detected FDC controller & bus layout to `self.bus` and `self.config`.
    fn apply_detected_fdc(&mut self, detected: DetectedDiskFdc) {
        match detected {
            DetectedDiskFdc::Wd2793Standard => {
                self.bus.set_wd2793_layout(Wd2793BusLayout::Standard7FF8);
                self.config.fdc_kind = MsxFdcKind::Wd2793;
            }
            DetectedDiskFdc::Wd2793National => {
                self.bus.set_wd2793_layout(Wd2793BusLayout::National7FB8);
                self.config.fdc_kind = MsxFdcKind::Wd2793;
            }
            DetectedDiskFdc::Wd2793MicrosolIo => {
                self.bus.set_wd2793_layout(Wd2793BusLayout::MicrosolIoD0);
                self.config.fdc_kind = MsxFdcKind::Wd2793;
            }
            DetectedDiskFdc::Tc8566Msx7FF2 => {
                self.bus.set_tc8566_layout(Tc8566BusLayout::Msx7FF2);
                self.config.fdc_kind = MsxFdcKind::Tc8566;
            }
        }
    }

    /// Re-mounts all cached firmware blobs into `self.bus` according to the active `MsxProfile`.
    fn apply_all_firmware(&mut self) {
        if self.using_byo_main() {
            if let Some(rom) = self.firmware.main_bios.as_ref() {
                self.bus.slots.mount_main_bios(rom.clone());
            }
            // Never expose C-BIOS Logo ROM at Slot 0 Page 2 when a real BYO Main BIOS is active.
            self.bus.slots.clear_cbios_logo();
        } else {
            if let Some(rom) = self.firmware.cbios_main.as_ref() {
                self.bus.slots.mount_main_bios(rom.clone());
            }
            if let Some(logo) = self.firmware.cbios_logo.as_ref() {
                self.bus.slots.mount_cbios_logo(logo.clone());
            }
        }
        if self.config.profile != MsxProfile::Msx1 {
            let sub_rom = if self.using_byo_sub() {
                self.firmware.sub_bios.as_ref()
            } else {
                self.firmware
                    .cbios_sub
                    .as_ref()
                    .or(self.firmware.sub_bios.as_ref())
            };
            if let Some(rom) = sub_rom {
                self.bus.slots.mount_sub_bios(rom.clone());
            }
        }
        if let Some(disk) = self.firmware.disk_bios.as_ref() {
            self.bus.slots.mount_disk_bios(disk.clone());
            self.bus.fdc_enabled = true;
            if let Some(detected) = self.firmware.disk_fdc {
                self.apply_detected_fdc(detected);
            }
        }
        if let Some(fmpac) = self.firmware.fmpac_bios.as_ref() {
            self.bus.slots.mount_fmpac_bios(fmpac.clone());
            self.bus.audio.set_opll_enabled(true);
            self.config.enable_fmpac = true;
            self.bus.config.enable_fmpac = true;
        }
        if let Some(kanji) = self.firmware.kanji_rom.as_ref() {
            self.bus.slots.mount_kanji_rom(kanji.clone());
        }
        if let Some(hangul) = self.firmware.hangul_rom.as_ref() {
            self.bus.slots.mount_hangul_rom(hangul.clone());
        }
        if let Some(wb) = self.firmware.opl4_wavebank.as_ref() {
            self.bus.audio.load_opl4_wavebank(wb);
            self.bus.audio.set_opl4_enabled(true);
            self.config.enable_moonsound = true;
            self.bus.config.enable_moonsound = true;
        }
    }

    /// Unmounts and clears a firmware slot (`"main"`, `"sub"`, `"disk"`, `"cbios_main"`,
    /// `"cbios_logo"`, `"cbios_sub"`, `"fmpac"`, `"kanji"`, `"hangul"`, `"opl4_wavebank"`).
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::MAIN => {
                self.firmware.main_bios = None;
                self.firmware.prefer_byo_main = false;
                self.bus.slots.clear_main_bios();
                if let Some(cbios) = self.firmware.cbios_main.clone() {
                    self.bus.slots.mount_main_bios(cbios);
                }
                if let Some(logo) = self.firmware.cbios_logo.clone() {
                    self.bus.slots.mount_cbios_logo(logo);
                }
                Ok(())
            }
            firmware_ids::CBIOS_MAIN => {
                self.firmware.cbios_main = None;
                if !self.using_byo_main() {
                    self.bus.slots.clear_main_bios();
                    if let Some(main) = self.firmware.main_bios.clone() {
                        self.firmware.prefer_byo_main = true;
                        self.bus.slots.mount_main_bios(main);
                        self.bus.slots.clear_cbios_logo();
                    }
                }
                Ok(())
            }
            firmware_ids::CBIOS_LOGO => {
                self.firmware.cbios_logo = None;
                self.bus.slots.clear_cbios_logo();
                Ok(())
            }
            firmware_ids::SUB => {
                self.firmware.sub_bios = None;
                self.firmware.prefer_byo_sub = false;
                if self.config.profile != MsxProfile::Msx1 {
                    self.bus.slots.clear_sub_bios();
                    if let Some(cbios_sub) = self.firmware.cbios_sub.clone() {
                        self.bus.slots.mount_sub_bios(cbios_sub);
                    }
                }
                Ok(())
            }
            firmware_ids::CBIOS_SUB => {
                self.firmware.cbios_sub = None;
                if self.config.profile != MsxProfile::Msx1 && !self.using_byo_sub() {
                    self.bus.slots.clear_sub_bios();
                    if let Some(sub) = self.firmware.sub_bios.clone() {
                        self.firmware.prefer_byo_sub = true;
                        self.bus.slots.mount_sub_bios(sub);
                    }
                }
                Ok(())
            }
            firmware_ids::DISK => {
                self.firmware.disk_bios = None;
                self.firmware.disk_fdc = None;
                self.bus.slots.clear_disk_bios();
                self.bus.set_wd2793_layout(Wd2793BusLayout::Standard7FF8);
                self.config.fdc_kind = MsxFdcKind::Wd2793;
                if !self.bus.fdc.is_disk_mounted(0) && !self.bus.fdc.is_disk_mounted(1) {
                    self.bus.fdc_enabled = self.config.profile.has_memory_mapper();
                    self.config.enable_fdc = self.bus.fdc_enabled;
                }
                Ok(())
            }
            firmware_ids::FMPAC => {
                self.firmware.fmpac_bios = None;
                self.bus.slots.clear_fmpac_bios();
                let internal = self.config.profile.has_internal_opll();
                self.bus.audio.set_opll_enabled(internal);
                self.config.enable_fmpac = internal;
                self.bus.config.enable_fmpac = internal;
                Ok(())
            }
            firmware_ids::KANJI => {
                self.firmware.kanji_rom = None;
                self.bus.slots.clear_kanji_rom();
                Ok(())
            }
            firmware_ids::HANGUL => {
                self.firmware.hangul_rom = None;
                self.bus.slots.clear_hangul_rom();
                Ok(())
            }
            firmware_ids::OPL4_WAVEBANK => {
                self.firmware.opl4_wavebank = None;
                self.bus.audio.load_opl4_wavebank(&[]);
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown MSX firmware slot '{other}'"
            ))),
        }
    }

    /// Convenience helper to load a raw cartridge ROM directly into Slot A (`0`) or Slot B (`1`).
    pub fn load_rom_bytes(
        &mut self,
        slot_id: u8,
        bytes: Vec<u8>,
        mapper_override: Option<MapperKind>,
    ) -> Result<(), CoreError> {
        let auto_enable_y8950 = is_msx_audio_bios_rom(&bytes);
        let mut cart = match mapper_override {
            Some(m) => Cartridge::from_bytes_with_mapper(bytes, m)?,
            None => Cartridge::from_bytes_auto(bytes)?,
        };
        let slot_idx = match slot_id {
            media_slots::CART_A => 0,
            media_slots::CART_B => 1,
            other => return Err(CoreError::InvalidSlot(other)),
        };
        if cart.has_battery_sram() {
            if let Some(store) = self.cart_sram_storage[slot_idx].as_mut() {
                if let Ok(existing) = store.read_all() {
                    if !existing.is_empty() {
                        cart.load_sram(&existing);
                    }
                }
            }
        }
        if slot_idx == 0 {
            self.bus.slots.mount_cartridge_a(cart);
        } else {
            self.bus.slots.mount_cartridge_b(cart);
        }
        if auto_enable_y8950 {
            self.config.enable_msx_audio = true;
            self.bus.config.enable_msx_audio = true;
            self.bus.audio.set_y8950_enabled(true);
        }
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Attaches a writable [`BlockStorage`] for Game Master 2 battery-backed 8 KiB SRAM in Cart A (`0`) or B (`1`).
    pub fn attach_cart_sram_storage(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let idx = match slot_id {
            media_slots::CART_A => 0,
            media_slots::CART_B => 1,
            other => return Err(CoreError::InvalidSlot(other)),
        };
        if let Ok(existing) = storage.read_all() {
            if !existing.is_empty() {
                let cart = if idx == 0 {
                    self.bus.slots.cartridge_a_mut()
                } else {
                    self.bus.slots.cartridge_b_mut()
                };
                if let Some(c) = cart {
                    c.load_sram(&existing);
                }
            }
        }
        self.cart_sram_storage[idx] = Some(storage);
        Ok(())
    }

    /// Enables or disables MSX BIOS cassette fast-load traps (`$00E1 TAPION` / `$00E4 TAPIN` / `$00E7 TAPIOF`).
    #[inline]
    pub fn set_cassette_fast_load(&mut self, enabled: bool) {
        self.cassette_fast_load = enabled;
    }

    #[inline]
    pub const fn cassette_fast_load(&self) -> bool {
        self.cassette_fast_load
    }

    /// Explicitly routes MSX Mouse protocol to Port A (`Some(0)`), Port B (`Some(1)`), or automatic (`None`).
    #[inline]
    pub fn set_mouse_port(&mut self, port: Option<u8>) {
        self.bus.joysticks.explicit_mouse_port = port.filter(|&p| p < 2);
    }

    /// Switches FDC silicon (`WD2793` or `TC8566`) while preserving mounted floppy images.
    #[inline]
    pub fn set_fdc_kind(&mut self, kind: MsxFdcKind) {
        self.bus.set_fdc_kind(kind);
        self.config.fdc_kind = kind;
    }

    /// Enables or disables optional MSX expansion audio hardware (`MSX-AUDIO` Y8950 and
    /// `MoonSound` OPL4).
    ///
    /// MoonSound OPL4 operates in OPL3 FM-only + 512 KiB writable PCM SRAM mode whenever
    /// `moonsound` is enabled, even without an external `opl4_wavebank` ROM loaded.
    pub fn set_expansion_audio(&mut self, msx_audio: bool, moonsound: bool) {
        self.config.enable_msx_audio = msx_audio;
        self.config.enable_moonsound = moonsound;
        self.bus.config.enable_msx_audio = msx_audio;
        self.bus.config.enable_moonsound = moonsound;
        self.bus.audio.set_y8950_enabled(msx_audio);
        self.bus.audio.set_opl4_enabled(moonsound);
    }

    /// Returns `true` if an OPL4 PCM wavebank is loaded.
    #[inline]
    pub fn opl4_wavebank_loaded(&self) -> bool {
        self.bus.audio.opl4_wavebank_loaded()
    }

    // ---- Cassette Transport Controls (shared by Web WASM & CLI) ----

    pub fn cassette_rewind(&mut self) {
        self.bus.cassette.rewind();
    }

    pub fn cassette_fast_forward(&mut self) {
        self.bus.cassette.fast_forward_block();
    }

    pub fn cassette_seek(&mut self, block_index: usize) -> bool {
        self.bus.cassette.seek_block(block_index)
    }

    /// Serializes cassette deck status using the exact JSON keys expected by `apps/web`:
    /// `loaded`, `name`, `blockIndex`, `blockCount`, `byteOffset`, `byteLength`, `motorOn`.
    pub fn cassette_status_json(&self) -> String {
        let cas = &self.bus.cassette;
        let loaded = cas.is_loaded();
        let name_json = cas
            .blocks()
            .get(cas.current_block_index())
            .and_then(|b| b.filename.as_deref())
            .or_else(|| cas.blocks().iter().find_map(|b| b.filename.as_deref()))
            .map_or_else(
                || String::from("null"),
                |n| {
                    let escaped: String = n
                        .chars()
                        .filter(|&c| c != '"' && c != '\\' && !c.is_control())
                        .collect();
                    format!("\"{escaped}\"")
                },
            );
        format!(
            "{{\"loaded\":{},\"name\":{},\"blockIndex\":{},\"blockCount\":{},\"byteOffset\":{},\"byteLength\":{},\"motorOn\":{}}}",
            loaded,
            name_json,
            cas.current_block_index(),
            cas.block_count(),
            cas.position_bytes(),
            cas.total_bytes(),
            cas.motor_on()
        )
    }

    /// Exports raw bytes for a writable media slot (`.dsk` for Floppy A/B, GM2 SRAM for Cart A/B).
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::CART_A => self
                .bus
                .slots
                .cartridge_a()
                .and_then(|c| c.sram())
                .map_or_else(Vec::new, |s| s.to_vec()),
            media_slots::CART_B => self
                .bus
                .slots
                .cartridge_b()
                .and_then(|c| c.sram())
                .map_or_else(Vec::new, |s| s.to_vec()),
            media_slots::FLOPPY_A => self.bus.export_floppy_image(0).unwrap_or_default(),
            media_slots::FLOPPY_B => self.bus.export_floppy_image(1).unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    // ---- Internal CPU Execution & Video Presentation Helpers ----

    /// Handles clean-room MSX Main BIOS cassette fast-load entry points (`TAPION`, `TAPIN`, `TAPIOF`)
    /// when enabled and a `.cas` image is mounted.
    #[cold]
    fn try_cassette_bios_hook(&mut self) -> Option<u32> {
        let pc = self.cpu.pc;
        if self.bus.slots.active_slot_for_page(0) != (0, 0) {
            return None;
        }
        // Only intercept standard MSX BIOS jump-table vectors (`JP nn` = 0xC3) or clean-room `RET` stubs (0xC9).
        let op = self.bus.peek_mem(pc);
        if op != 0xC3 && op != 0xC9 {
            return None;
        }

        match pc {
            0x00E1 => {
                // TAPION: turn motor on in fast-load mode, seek/consume next 8-byte .cas header. C=0 on OK, C=1 on EOF.
                self.bus.cassette_fast_load_active = true;
                self.bus.pending_cas_cycles = 0;
                self.bus.cassette.set_motor(true);
                let ok = self.bus.cassette.bios_read_header();
                self.cpu.set_flag(flags::C, !ok);
            }
            0x00E4 => {
                // TAPIN: read next payload byte into A. C=0 on OK, C=1 on end-of-block / EOF.
                self.bus.cassette_fast_load_active = true;
                self.bus.pending_cas_cycles = 0;
                if let Some(byte) = self.bus.cassette.bios_read_byte() {
                    self.cpu.a = byte;
                    self.cpu.set_flag(flags::C, false);
                } else {
                    self.cpu.set_flag(flags::C, true);
                }
            }
            0x00E7 => {
                // TAPIOF: turn motor off, return success (C=0).
                self.bus.cassette_fast_load_active = false;
                self.bus.pending_cas_cycles = 0;
                self.bus.cassette.set_motor(false);
                self.cpu.set_flag(flags::C, false);
            }
            _ => return None,
        }

        // Execute Z80 RET from stack (10 T-states).
        let lo = self.bus.read_mem(self.cpu.sp);
        self.cpu.sp = self.cpu.sp.wrapping_add(1);
        let hi = self.bus.read_mem(self.cpu.sp);
        self.cpu.sp = self.cpu.sp.wrapping_add(1);
        self.cpu.pc = u16::from_le_bytes([lo, hi]);
        self.cpu.cycles = self.cpu.cycles.wrapping_add(10);
        self.bus.advance_after_instruction(10);
        self.cpu.set_int_line(self.bus.irq_cached);
        Some(10)
    }

    /// Executes one Z80 instruction (or cassette BIOS fast-load trap) and advances bus catch-up.
    #[inline(always)]
    fn step_one_cpu_instruction(&mut self) -> u32 {
        if self.cassette_fast_load
            && self.bus.cassette.is_loaded()
            && matches!(self.cpu.pc, 0x00E1 | 0x00E4 | 0x00E7)
        {
            if let Some(t) = self.try_cassette_bios_hook() {
                return t;
            }
        }
        let t = u32::from(self.cpu.step(&mut self.bus));
        self.bus.advance_after_instruction(t);
        self.cpu.set_int_line(self.bus.irq_cached);
        t
    }

    /// Copies the active VDP framebuffer (`width × height × 4`) to `ctx.video` with zero allocations.
    fn present_frame(&self, ctx: &mut FrameContext<'_>) {
        if !ctx.present_video {
            return;
        }
        let (w, h) = self.bus.vdp.output_dimensions();
        let field = self.bus.vdp.interlace_field();
        if let Some(mut surface) = ctx.video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            let src = self.bus.vdp.active_framebuffer();
            let row_bytes = usize::from(w) * 4;
            if surface.stride_bytes as usize == row_bytes && surface.pixels.len() >= src.len() {
                surface.pixels[..src.len()].copy_from_slice(src);
            } else {
                for y in 0..usize::from(h) {
                    if let Some(dst_row) = surface.row_mut(y as u16) {
                        let start = y * row_bytes;
                        let copy_len = dst_row.len().min(row_bytes);
                        dst_row[..copy_len].copy_from_slice(&src[start..start + copy_len]);
                    }
                }
            }
        }
        ctx.video.present(0, w, h, PixelFormat::Rgba8888, field);
    }

    fn has_dirty_persistent_storage(&self) -> bool {
        let fdc_dirty = self.bus.fdc_enabled && self.bus.fdc.is_dirty();
        let cart_a_dirty = self
            .bus
            .slots
            .cartridge_a()
            .is_some_and(|c| c.has_battery_sram() && c.is_sram_dirty());
        let cart_b_dirty = self
            .bus
            .slots
            .cartridge_b()
            .is_some_and(|c| c.has_battery_sram() && c.is_sram_dirty());
        fdc_dirty || cart_a_dirty || cart_b_dirty
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let pc = u32::from(self.cpu.pc);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled && bp.cpu_id == 0 && bp.kind == BreakpointKind::Execute && bp.addr == pc
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, addr: u16, is_write: bool) -> Option<u32> {
        let a = u32::from(addr);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == 0
                    && bp.addr == a
                    && match bp.kind {
                        BreakpointKind::Read => !is_write,
                        BreakpointKind::Write => is_write,
                        BreakpointKind::ReadWrite => true,
                        BreakpointKind::Execute => false,
                    }
            })
            .map(|bp| bp.id)
    }
}

impl Machine for MsxMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &MSX_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
            self.cpu.power_on();
        } else {
            self.cpu.reset();
        }
        self.cpu.set_int_line(false);
        self.cpu.set_nmi_line(false);
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.set_input_frame(ctx.input);
        self.bus.vdp.clear_frame_complete();

        let mut cycles_executed = 0u64;
        let mut instructions_executed = 0u64;
        let cycle_guard = u64::from(self.config.region.cycles_per_frame()) * 2;

        while !self.bus.vdp.frame_complete() && cycles_executed < cycle_guard {
            let t = self.step_one_cpu_instruction();
            cycles_executed += u64::from(t);
            instructions_executed += 1;
        }

        // Catch up any trailing cycles at exact frame boundary.
        self.bus.catch_up_all();
        self.cpu.set_int_line(self.bus.irq_cached);

        // Deterministic RP5C01 RTC advancement (60 fps NTSC / 50 fps PAL).
        if self.config.profile.has_rtc() {
            self.bus.rtc.advance_frame(self.config.region);
        }

        // Present VDP framebuffer and flush 16-tap+ SIMD Sinc DRC 48 kHz stereo audio.
        self.present_frame(ctx);
        let audio_frames = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        Ok(FrameStats {
            cycles_executed,
            instructions_executed,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty: self.has_dirty_persistent_storage(),
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.set_input_frame(ctx.input);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;
        let mut frame_completed = false;

        while cycles < max_cycles {
            self.bus.last_mem_access = None;
            let t = self.step_one_cpu_instruction();
            cycles = cycles.saturating_add(t);
            instrs = instrs.saturating_add(1);

            if self.bus.vdp.frame_complete() {
                self.bus.vdp.clear_frame_complete();
                self.bus.catch_up_all();
                if self.config.profile.has_rtc() {
                    self.bus.rtc.advance_frame(self.config.region);
                }
                self.present_frame(ctx);
                let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
                self.frame_number = self.frame_number.wrapping_add(1);
                frame_completed = true;
            }

            if has_mem_bp {
                if let Some((addr, _, is_write)) = self.bus.last_mem_access {
                    if let Some(id) = self.check_mem_breakpoint(addr, is_write) {
                        hit_bp = Some(id);
                        break;
                    }
                }
            }
            if let Some(id) = self.check_exec_breakpoint() {
                hit_bp = Some(id);
                break;
            }
        }

        self.bus.track_mem_access = false;
        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: instrs,
            frame_completed,
            hit_breakpoint: hit_bp,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.set_input_frame(ctx.input);

        // Emit pre-execution Z80 trace record if a DebugProbe is attached.
        if let Some(p) = probe {
            let snap = self.cpu.trace_snapshot(&self.bus);
            let mut regs = [0u32; 16];
            regs[0] = u32::from(snap.af);
            regs[1] = u32::from(snap.bc);
            regs[2] = u32::from(snap.de);
            regs[3] = u32::from(snap.hl);
            regs[4] = u32::from(snap.ix);
            regs[5] = u32::from(snap.iy);
            regs[6] = u32::from(snap.sp);
            regs[7] = u32::from(self.cpu.af_);
            regs[8] = u32::from(self.cpu.bc_);
            regs[9] = u32::from(self.cpu.de_);
            regs[10] = u32::from(self.cpu.hl_);
            regs[11] = u32::from(snap.i);
            regs[12] = u32::from(snap.r);
            regs[13] = u32::from(snap.wz);
            regs[14] = u32::from(snap.im.as_u8());
            regs[15] =
                u32::from(snap.iff1) | (u32::from(snap.iff2) << 1) | (u32::from(snap.halted) << 2);
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: u32::from(snap.pc),
                opcode: u32::from(snap.bytes[0]),
                regs,
                flags: u32::from(self.cpu.f),
            };
            p.on_cpu_trace(&rec);
        }

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.last_mem_access = None;

        let cycles = self.step_one_cpu_instruction();
        self.bus.track_mem_access = false;

        let mut frame_completed = false;
        if self.bus.vdp.frame_complete() {
            self.bus.vdp.clear_frame_complete();
            self.bus.catch_up_all();
            if self.config.profile.has_rtc() {
                self.bus.rtc.advance_frame(self.config.region);
            }
            self.present_frame(ctx);
            let _ = self.bus.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
            self.frame_number = self.frame_number.wrapping_add(1);
            frame_completed = true;
        }

        let hit_bp = if let Some((addr, _, is_write)) = self.bus.last_mem_access {
            self.check_mem_breakpoint(addr, is_write)
                .or_else(|| self.check_exec_breakpoint())
        } else {
            self.check_exec_breakpoint()
        };

        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: 1,
            frame_completed,
            hit_breakpoint: hit_bp,
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART_A => {
                let bytes = storage.read_all()?;
                self.load_rom_bytes(media_slots::CART_A, bytes, None)
            }
            media_slots::CART_B => {
                let bytes = storage.read_all()?;
                self.load_rom_bytes(media_slots::CART_B, bytes, None)
            }
            media_slots::FLOPPY_A | media_slots::FLOPPY_B => {
                let drive = usize::from(slot_id - media_slots::FLOPPY_A);
                let mut sample = [0u8; 4096];
                let n = storage.read_at(0, &mut sample)?;
                let fp = sha256(&sample[..n]);
                self.bus
                    .fdc
                    .mount_disk(drive, storage)
                    .map_err(|e| CoreError::InvalidMedia(e.to_string()))?;
                self.bus.fdc_enabled = true;
                self.config.enable_fdc = true;
                self.floppy_fingerprints[drive] = fp;
                Ok(())
            }
            media_slots::CASSETTE => {
                let bytes = storage.read_all()?;
                self.bus.cassette.load_cas_bytes(bytes)?;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::CART_A => {
                self.flush_persistent_storage()?;
                self.bus.slots.eject_cartridge_a();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::CART_B => {
                self.flush_persistent_storage()?;
                self.bus.slots.eject_cartridge_b();
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::FLOPPY_A | media_slots::FLOPPY_B => {
                let drive = usize::from(slot_id - media_slots::FLOPPY_A);
                let _ = self.bus.fdc.flush_drive(drive);
                let _ = self.bus.fdc.eject_disk(drive);
                self.floppy_fingerprints[drive] = [0u8; 32];
                Ok(())
            }
            media_slots::CASSETTE => {
                self.bus.cassette.eject();
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        if data.is_empty() {
            return Err(CoreError::InvalidMedia(format!(
                "firmware image for '{slot_id}' is empty"
            )));
        }
        match slot_id {
            firmware_ids::MAIN => {
                self.firmware.main_bios = Some(data.clone());
                self.firmware.prefer_byo_main = true;
                self.bus.slots.mount_main_bios(data);
                // Clear any C-BIOS Logo ROM from Slot 0 Page 2 so real Main BIOS boots cleanly.
                self.bus.slots.clear_cbios_logo();
                Ok(())
            }
            firmware_ids::CBIOS_MAIN => {
                self.firmware.cbios_main = Some(data.clone());
                if self.firmware.main_bios.is_none() {
                    self.firmware.prefer_byo_main = false;
                    self.bus.slots.mount_main_bios(data);
                    if let Some(logo) = self.firmware.cbios_logo.clone() {
                        self.bus.slots.mount_cbios_logo(logo);
                    }
                }
                Ok(())
            }
            firmware_ids::CBIOS_LOGO => {
                self.firmware.cbios_logo = Some(data.clone());
                if !self.using_byo_main() {
                    self.bus.slots.mount_cbios_logo(data);
                }
                Ok(())
            }
            firmware_ids::SUB => {
                self.firmware.sub_bios = Some(data.clone());
                self.firmware.prefer_byo_sub = true;
                if self.config.profile != MsxProfile::Msx1 {
                    self.bus.slots.mount_sub_bios(data);
                }
                Ok(())
            }
            firmware_ids::CBIOS_SUB => {
                self.firmware.cbios_sub = Some(data.clone());
                if self.firmware.sub_bios.is_none() {
                    self.firmware.prefer_byo_sub = false;
                    if self.config.profile != MsxProfile::Msx1 {
                        self.bus.slots.mount_sub_bios(data);
                    }
                }
                Ok(())
            }
            firmware_ids::DISK => {
                if data.len() > crate::slots::MSX_PAGE_SIZE {
                    return Err(CoreError::InvalidMedia(format!(
                        "Disk BIOS slot expects a 16 KiB MSX Disk BIOS ROM (got {} KiB; 64 KiB MSX-DOS 2 kernel/turboR ROMs cannot be loaded into the 16 KiB 'disk' BIOS slot — load a 16 KiB Disk.rom instead)",
                        data.len() / 1024
                    )));
                }
                let detected = detect_disk_rom_fdc(&data);
                self.firmware.disk_bios = Some(data.clone());
                self.firmware.disk_fdc = detected;
                self.bus.slots.mount_disk_bios(data);
                self.bus.fdc_enabled = true;
                self.config.enable_fdc = true;
                if let Some(fdc) = detected {
                    self.apply_detected_fdc(fdc);
                }
                Ok(())
            }
            firmware_ids::FMPAC => {
                self.firmware.fmpac_bios = Some(data.clone());
                self.bus.slots.mount_fmpac_bios(data);
                self.bus.audio.set_opll_enabled(true);
                self.config.enable_fmpac = true;
                self.bus.config.enable_fmpac = true;
                Ok(())
            }
            firmware_ids::KANJI => {
                self.firmware.kanji_rom = Some(data.clone());
                self.bus.slots.mount_kanji_rom(data);
                Ok(())
            }
            firmware_ids::HANGUL => {
                self.firmware.hangul_rom = Some(data.clone());
                self.bus.slots.mount_hangul_rom(data);
                Ok(())
            }
            firmware_ids::OPL4_WAVEBANK => {
                self.bus.audio.load_opl4_wavebank(&data);
                self.bus.audio.set_opl4_enabled(true);
                self.config.enable_moonsound = true;
                self.bus.config.enable_moonsound = true;
                self.firmware.opl4_wavebank = Some(data);
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown MSX firmware slot '{other}'"
            ))),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // All 15 mandatory MSX SaveState sections per docs/systems/msx.md (schema version 1):
        // CPU_Z80, VDP, VRAM, SLOTS_MAPPER, RAM, PSG, SCC, OPLL, Y8950, OPL4, PPI, RTC, FDC,
        // CASSETTE, SCHEDULER
        let cpu_bytes = self.cpu.to_bytes();
        writer.write_section_bytes("CPU_Z80", 1, &cpu_bytes)?;

        let vdp_core = self.bus.vdp.save_core_state();
        writer.write_section_serde("VDP", 1, &vdp_core)?;
        writer.write_section_bytes("VRAM", 1, self.bus.vdp.vram())?;

        let slots_mapper = self.bus.slots.save_mapper_state();
        writer.write_section_serde("SLOTS_MAPPER", 1, &slots_mapper)?;
        writer.write_section_bytes("RAM", 1, self.bus.slots.ram())?;

        let psg_sec = self.bus.audio.save_psg_section();
        writer.write_section_serde("PSG", 1, &psg_sec)?;

        let scc_sec = MsxAudioMixer::save_scc_section(&self.bus.slots);
        writer.write_section_serde("SCC", 1, &scc_sec)?;

        let opll_sec = self.bus.audio.save_opll_section();
        writer.write_section_serde("OPLL", 1, &opll_sec)?;

        let y8950_sec = self.bus.audio.save_y8950_section();
        writer.write_section_serde("Y8950", 1, &y8950_sec)?;

        let opl4_sec = self.bus.audio.save_opl4_section();
        writer.write_section_serde("OPL4", 1, &opl4_sec)?;

        writer.write_section_serde("PPI", 1, &self.bus.ppi)?;
        writer.write_section_serde("RTC", 1, &self.bus.rtc)?;

        let fdc_sec = self.bus.save_fdc_section();
        writer.write_section_serde("FDC", 1, &fdc_sec)?;

        let cas_sec = CassetteSectionState {
            tape: self.bus.cassette.save_state(),
            fast_load: self.cassette_fast_load,
            fast_load_active: self.bus.cassette_fast_load_active,
        };
        writer.write_section_serde("CASSETTE", 1, &cas_sec)?;

        let sched_sec = self.bus.save_scheduler_section(self.frame_number);
        writer.write_section_serde("SCHEDULER", 1, &sched_sec)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Msx, MSX_SCHEMA_VERSION)?;

        // 1. CPU_Z80
        let (cpu_ver, cpu_bytes) = reader.read_section_bytes("CPU_Z80")?;
        if cpu_ver != 1 || cpu_bytes.len() != CPU_Z80_STATE_BYTES {
            return Err(CoreError::InvalidState(String::from(
                "invalid CPU_Z80 savestate section",
            )));
        }
        let cpu_arr: [u8; CPU_Z80_STATE_BYTES] = cpu_bytes.try_into().unwrap();
        self.cpu = CpuZ80::from_bytes(&cpu_arr);

        // 2 & 3. VDP + VRAM
        let vdp_core: VdpCoreState = reader.read_section_exact_version("VDP", 1)?;
        let (vram_ver, vram_bytes) = reader.read_section_bytes("VRAM")?;
        if vram_ver != 1 {
            return Err(CoreError::InvalidState(String::from(
                "invalid VRAM savestate section version",
            )));
        }
        self.bus.vdp.load_core_state(vdp_core, vram_bytes)?;

        // 4 & 5. SLOTS_MAPPER + RAM
        let slots_mapper: SlotsMapperState =
            reader.read_section_exact_version("SLOTS_MAPPER", 1)?;
        let (ram_ver, ram_bytes) = reader.read_section_bytes("RAM")?;
        if ram_ver != 1 {
            return Err(CoreError::InvalidState(String::from(
                "invalid RAM savestate section version",
            )));
        }
        self.bus.slots.load_mapper_state(slots_mapper, ram_bytes)?;

        // 6..10. Audio sections (PSG, SCC, OPLL, Y8950, OPL4)
        let psg_sec: PsgSectionState = reader.read_section_exact_version("PSG", 1)?;
        self.bus.audio.load_psg_section(psg_sec);

        let scc_sec: SccSectionState = reader.read_section_exact_version("SCC", 1)?;
        MsxAudioMixer::load_scc_section(&mut self.bus.slots, scc_sec);

        let opll_sec: OpllSectionState = reader.read_section_exact_version("OPLL", 1)?;
        self.bus.audio.load_opll_section(opll_sec);

        let y8950_sec: Y8950SectionState = reader.read_section_exact_version("Y8950", 1)?;
        self.bus.audio.load_y8950_section(y8950_sec);

        let opl4_sec: Opl4SectionState = reader.read_section_exact_version("OPL4", 1)?;
        self.bus.audio.load_opl4_section(opl4_sec);

        // 11..14. PPI, RTC, FDC, CASSETTE
        let ppi: Ppi8255 = reader.read_section_exact_version("PPI", 1)?;
        self.bus.ppi = ppi;

        let rtc: RtcRp5c01 = reader.read_section_exact_version("RTC", 1)?;
        self.bus.rtc = rtc;

        let fdc_sec: FdcSectionState = reader.read_section_exact_version("FDC", 1)?;
        self.bus.load_fdc_section(fdc_sec)?;

        let cas_sec: CassetteSectionState = reader.read_section_exact_version("CASSETTE", 1)?;
        self.bus.cassette.load_state(cas_sec.tape);
        self.cassette_fast_load = cas_sec.fast_load;
        self.bus.cassette_fast_load_active = cas_sec.fast_load_active;

        // 15. SCHEDULER
        let sched_sec: MsxSchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;
        self.config = sched_sec.config;
        self.frame_number = sched_sec.frame_number;
        self.bus.restore_scheduler_section(&sched_sec);
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.slots.take_dirty_pages(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        // Apply active frame-level RAM cheats with zero CPU/bus hot-loop overhead.
        for entry in cheats.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                let byte_len = width.byte_len();
                let val_bytes = value.to_le_bytes();
                let cmp_bytes = compare.map(u32::to_le_bytes);

                for i in 0..byte_len {
                    let target = addr.wrapping_add(i as u32) as usize;
                    match region_id {
                        0 => {
                            // Region 0 = Main RAM
                            if target < self.bus.slots.ram_len() {
                                if let Some(cb) = cmp_bytes {
                                    if self.bus.slots.ram()[target] != cb[i] {
                                        continue;
                                    }
                                }
                                self.bus.slots.ram_mut()[target] = val_bytes[i];
                                self.bus.slots.mark_ram_dirty(target);
                            }
                        }
                        1 => {
                            // Region 1 = Active Z80 64 KiB slot space (RAM pages only)
                            let a16 = target as u16;
                            if let Some(cb) = cmp_bytes {
                                if self.bus.peek_mem(a16) != cb[i] {
                                    continue;
                                }
                            }
                            let page = (a16 >> 14) as usize;
                            let (pri, sub) = self.bus.slots.active_slot_for_page(page);
                            if matches!(
                                self.bus.slots.device(pri as u8, sub as u8),
                                Some(SlotDevice::PlainRam | SlotDevice::MemoryMapper)
                            ) {
                                self.bus.slots.write(a16, val_bytes[i]);
                            }
                        }
                        2 if target < self.bus.vdp.vram().len() => {
                            // Region 2 = VRAM
                            if let Some(cb) = cmp_bytes {
                                if self.bus.vdp.vram()[target] != cb[i] {
                                    continue;
                                }
                            }
                            self.bus.vdp.vram_mut()[target] = val_bytes[i];
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        // 1. Flush writable Floppy A & B drives.
        if self.bus.fdc_enabled && self.bus.fdc.is_dirty() {
            self.bus.catch_up_fdc();
            self.bus
                .fdc
                .flush()
                .map_err(|e| CoreError::InvalidState(e.to_string()))?;
        }

        // 2. Flush dirty Game Master 2 battery-backed SRAM for Cart A & B.
        for idx in 0..2usize {
            let dirty_sram: Option<Vec<u8>> = {
                let cart = if idx == 0 {
                    self.bus.slots.cartridge_a()
                } else {
                    self.bus.slots.cartridge_b()
                };
                cart.and_then(|c| {
                    if c.has_battery_sram() && c.is_sram_dirty() {
                        c.sram().map(|s| s.to_vec())
                    } else {
                        None
                    }
                })
            };

            if let Some(bytes) = dirty_sram {
                if let Some(store) = self.cart_sram_storage[idx].as_mut() {
                    let mut written = 0usize;
                    while written < bytes.len() {
                        let n = store.write_at(written as u64, &bytes[written..])?;
                        if n == 0 {
                            break;
                        }
                        written += n;
                    }
                    store.flush()?;
                }
                let cart = if idx == 0 {
                    self.bus.slots.cartridge_a_mut()
                } else {
                    self.bus.slots.cartridge_b_mut()
                };
                if let Some(c) = cart {
                    c.clear_sram_dirty();
                }
            }
        }
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        if let Some(c) = self.bus.slots.cartridge_a() {
            return c.fingerprint();
        }
        if let Some(c) = self.bus.slots.cartridge_b() {
            return c.fingerprint();
        }
        if self.floppy_fingerprints[0] != [0u8; 32] {
            return self.floppy_fingerprints[0];
        }
        if self.floppy_fingerprints[1] != [0u8; 32] {
            return self.floppy_fingerprints[1];
        }
        if self.bus.cassette.is_loaded() {
            return self.bus.cassette.fingerprint();
        }
        [0u8; 32]
    }
}
