// SPDX-License-Identifier: MIT
//! Synchronous file-backed `BlockStorage`, cheat spec parsing, and `MachineFactory`.

use std::any::Any;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use wasmulator_core_api::{
    BlockStorage, CheatEntry, Machine, MemoryBlockStorage, ResetKind, StorageError, SystemId,
};
use wasmulator_msx::megarom::MapperKind;
use wasmulator_msx::profile::media_slots as msx_media_slots;
use wasmulator_msx::{MsxConfig, MsxMachine, MsxProfile, MsxRegion};
use wasmulator_nes::{NesConfig, NesMachine, NesRegion};
use wasmulator_runtime_common::{CheatEngine, LruBlockCache, DEFAULT_WASM_CACHE_BLOCKS};
use wasmulator_snes::profile::{
    firmware_ids as snes_firmware_ids, media_slots as snes_media_slots,
};
use wasmulator_snes::{
    compute_snes_checksum, SnesConfig, SnesDeinterlaceMode, SnesMachine, SnesRegion,
    SnesVideoOptions, FIRMWARE_ALIAS_DSP_LLE,
};

use crate::error::CliError;

/// Canonical comma-separated list of valid MSX MegaROM mapper slugs for CLI/manifest errors.
pub const MSX_MAPPER_SLUGS: &str = "plain, konami, konamiscc, konamisccplus, ascii8, ascii16, rtype, crossblaim, linear, superloderunner, gamemaster2, msxdos2";

/// Parses an MSX `--mapper <slug>` override using [`MapperKind::from_slug`].
pub fn parse_msx_mapper(raw: &str) -> Result<MapperKind, CliError> {
    MapperKind::from_slug(raw).ok_or_else(|| {
        CliError::InvalidArgument(format!(
            "unknown MSX mapper '{raw}' (expected one of: {MSX_MAPPER_SLUGS})"
        ))
    })
}

/// CLI-local [`Machine`] supertrait enabling safe downcasting to concrete system engines
/// (such as [`MsxMachine`] or [`SnesMachine`]) without modifying `wasmulator-core-api`.
pub trait CliMachine: Machine + Any {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: Machine + Any> CliMachine for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Threshold matching `docs/architecture/03-storage-and-savestate.md`:
/// media `<= 64 MiB` loads directly into RAM; `> 64 MiB` streams via `FileBlockStorage` + 64 KiB LRU.
pub const SMALL_MEDIA_RAM_THRESHOLD: u64 = 64 * 1024 * 1024;

/// Synchronous random-access [`BlockStorage`] backed by `std::fs::File`.
pub struct FileBlockStorage {
    file: File,
    len: u64,
    writable: bool,
    dirty: bool,
}

impl FileBlockStorage {
    pub fn open_read_only(path: &Path) -> Result<Self, CliError> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            writable: false,
            dirty: false,
        })
    }

    pub fn open_read_write(path: &Path) -> Result<Self, CliError> {
        let file = fs::OpenOptions::new().read(true).write(true).open(path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            writable: true,
            dirty: false,
        })
    }
}

impl BlockStorage for FileBlockStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn is_writable(&self) -> bool {
        self.writable
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.len,
            });
        }
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        let avail = (self.len - offset) as usize;
        let to_read = out.len().min(avail);
        let n = self
            .file
            .read(&mut out[..to_read])
            .map_err(|e| StorageError::Io(e.to_string()))?;
        Ok(n)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        if !self.writable {
            return Err(StorageError::ReadOnly);
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.len,
            })?;
        if end > self.len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.len,
            });
        }
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        let n = self
            .file
            .write(data)
            .map_err(|e| StorageError::Io(e.to_string()))?;
        if n > 0 {
            self.dirty = true;
        }
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.file
            .flush()
            .map_err(|e| StorageError::Io(e.to_string()))?;
        self.dirty = false;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Growable file-backed [`BlockStorage`] for persistent cartridge Battery SRAM (`.srm`/`.sav`).
///
/// Opens an existing save file immediately so its contents load into SRAM, or defers creating a
/// new save file until the first dirty `write_at` flush so read-only runs leave no 0-byte stubs.
pub struct GrowableFileBlockStorage {
    path: PathBuf,
    file: Option<File>,
    len: u64,
    dirty: bool,
}

impl GrowableFileBlockStorage {
    pub fn open_or_create(path: &Path) -> Result<Self, CliError> {
        if path.exists() {
            let file = fs::OpenOptions::new().read(true).write(true).open(path)?;
            let len = file.metadata()?.len();
            Ok(Self {
                path: path.to_path_buf(),
                file: Some(file),
                len,
                dirty: false,
            })
        } else {
            Ok(Self {
                path: path.to_path_buf(),
                file: None,
                len: 0,
                dirty: false,
            })
        }
    }

    fn ensure_open(&mut self) -> Result<&mut File, StorageError> {
        if self.file.is_none() {
            if let Some(parent) = self.path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| StorageError::Io(e.to_string()))?;
                }
            }
            let file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&self.path)
                .map_err(|e| StorageError::Io(e.to_string()))?;
            self.len = file
                .metadata()
                .map_err(|e| StorageError::Io(e.to_string()))?
                .len();
            self.file = Some(file);
        }
        Ok(self.file.as_mut().unwrap())
    }
}

impl BlockStorage for GrowableFileBlockStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.len,
            });
        }
        let avail = (self.len - offset) as usize;
        let to_read = out.len().min(avail);
        if to_read == 0 {
            return Ok(0);
        }
        let Some(file) = self.file.as_mut() else {
            return Ok(0);
        };
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        file.read(&mut out[..to_read])
            .map_err(|e| StorageError::Io(e.to_string()))
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.len,
            })?;
        let file = self.ensure_open()?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| StorageError::Io(e.to_string()))?;
        let n = file
            .write(data)
            .map_err(|e| StorageError::Io(e.to_string()))?;
        if n > 0 {
            self.len = self
                .len
                .max(offset + n as u64)
                .max(end.min(offset + n as u64));
            self.dirty = true;
        }
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        if let Some(file) = self.file.as_mut() {
            file.flush().map_err(|e| StorageError::Io(e.to_string()))?;
        }
        self.dirty = false;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Growable in-memory writable [`BlockStorage`] for non-mutating test-suite runs.
pub struct GrowableMemoryBlockStorage {
    data: Vec<u8>,
    dirty: bool,
}

impl GrowableMemoryBlockStorage {
    pub fn new(initial: Vec<u8>) -> Self {
        Self {
            data: initial,
            dirty: false,
        }
    }
}

impl BlockStorage for GrowableMemoryBlockStorage {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let total = self.data.len() as u64;
        if offset > total {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: total,
            });
        }
        let start = offset as usize;
        let to_read = out.len().min(self.data.len() - start);
        out[..to_read].copy_from_slice(&self.data[start..start + to_read]);
        Ok(to_read)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let start = usize::try_from(offset).map_err(|_| StorageError::OutOfBounds {
            offset,
            len: data.len(),
            capacity: self.data.len() as u64,
        })?;
        let end = start
            .checked_add(data.len())
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.data.len() as u64,
            })?;
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[start..end].copy_from_slice(data);
        if !data.is_empty() {
            self.dirty = true;
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.dirty = false;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Opens a media path as a `Box<dyn BlockStorage>`, using RAM for `<= 64 MiB` and a
/// 64 KiB `LruBlockCache<FileBlockStorage>` for larger media (NDS/PSP).
pub fn open_media_storage(path: &Path) -> Result<Box<dyn BlockStorage>, CliError> {
    let meta = fs::metadata(path)?;
    if meta.len() <= SMALL_MEDIA_RAM_THRESHOLD {
        let bytes = fs::read(path)?;
        Ok(Box::new(MemoryBlockStorage::new_read_only(bytes)))
    } else {
        let file_storage = FileBlockStorage::open_read_only(path)?;
        Ok(Box::new(LruBlockCache::new(
            file_storage,
            DEFAULT_WASM_CACHE_BLOCKS * 4,
        )))
    }
}

/// Opens a media path with appropriate read/write permissions for a media slot.
///
/// - When `slot_writable && writable_file_backing`, opens `FileBlockStorage::open_read_write`
///   so writes flush back to disk via `Machine::flush_persistent_storage()`. If the OS denies
///   write access (e.g. a read-only file), falls back cleanly to a read-only RAM/file view.
/// - When `slot_writable && !writable_file_backing` (e.g. declarative `test-suite` runs), opens
///   an in-memory writable copy so shared test fixtures are never mutated on disk.
/// - When `!slot_writable`, opens read-only via [`open_media_storage`].
pub fn open_media_storage_for_slot(
    path: &Path,
    slot_writable: bool,
    writable_file_backing: bool,
) -> Result<Box<dyn BlockStorage>, CliError> {
    if !slot_writable {
        return open_media_storage(path);
    }
    if writable_file_backing {
        match FileBlockStorage::open_read_write(path) {
            Ok(fbs) => Ok(Box::new(fbs)),
            Err(CliError::Io(err)) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                open_media_storage(path)
            }
            Err(err) => Err(err),
        }
    } else {
        let meta = fs::metadata(path)?;
        if meta.len() <= SMALL_MEDIA_RAM_THRESHOLD {
            let bytes = fs::read(path)?;
            Ok(Box::new(MemoryBlockStorage::new_writable(bytes)))
        } else {
            open_media_storage(path)
        }
    }
}

/// Opens a growable save storage for Battery SRAM slots (e.g. SNES slot 1 `.srm`/`.sav`).
pub fn open_growable_save_storage(
    path: &Path,
    writable_file_backing: bool,
) -> Result<Box<dyn BlockStorage>, CliError> {
    if writable_file_backing {
        match GrowableFileBlockStorage::open_or_create(path) {
            Ok(store) => Ok(Box::new(store)),
            Err(CliError::Io(err)) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                open_media_storage(path)
            }
            Err(err) => Err(err),
        }
    } else {
        let initial = if path.exists() {
            fs::read(path)?
        } else {
            Vec::new()
        };
        Ok(Box::new(GrowableMemoryBlockStorage::new(initial)))
    }
}

/// Resolves the target media slot ID for `--media <path>` on `system`.
///
/// - On MSX: `.dsk` -> Floppy A (slot 2), `.cas` -> Cassette (slot 4), else Cartridge A (slot 0).
/// - On SNES: `.srm`/`.sav` -> Battery SRAM (slot 1), else Cartridge (slot 0).
pub fn resolve_primary_media_slot(system: SystemId, path: &Path) -> u8 {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        match system {
            SystemId::Msx => {
                if ext.eq_ignore_ascii_case("dsk") {
                    return msx_media_slots::FLOPPY_A;
                }
                if ext.eq_ignore_ascii_case("cas") {
                    return msx_media_slots::CASSETTE;
                }
            }
            SystemId::Snes
                if ext.eq_ignore_ascii_case("srm") || ext.eq_ignore_ascii_case("sav") =>
            {
                return snes_media_slots::BATTERY_SRAM;
            }
            _ => {}
        }
    }
    0
}

/// Normalizes firmware slot names for `system` (MSX BIOS aliases and SNES uPD77C25 DSP aliases).
pub fn normalize_firmware_slot_id(system: SystemId, raw_slot: &str, path: &Path) -> String {
    let lowered = raw_slot.trim().to_ascii_lowercase();
    match system {
        SystemId::Msx => {
            if lowered == "bios" {
                let is_cbios = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .is_some_and(|name| name.to_ascii_lowercase().contains("cbios"));
                if is_cbios {
                    String::from("cbios_main")
                } else {
                    String::from("main")
                }
            } else {
                lowered
            }
        }
        SystemId::Snes => match lowered.as_str() {
            "dsp1" | "snes-dsp1" => String::from(snes_firmware_ids::DSP1),
            "dsp1b" | "snes-dsp1b" => String::from(snes_firmware_ids::DSP1B),
            "dsp2" | "snes-dsp2" => String::from(snes_firmware_ids::DSP2),
            "dsp3" | "snes-dsp3" => String::from(snes_firmware_ids::DSP3),
            "dsp4" | "snes-dsp4" => String::from(snes_firmware_ids::DSP4),
            "dsp-lle" | "dsp_lle" | "snes-dsp-lle" => String::from(FIRMWARE_ALIAS_DSP_LLE),
            s if s == "bios" || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("dsp1b") {
                    String::from(snes_firmware_ids::DSP1B)
                } else if fname.contains("dsp1") {
                    String::from(snes_firmware_ids::DSP1)
                } else if fname.contains("dsp2") {
                    String::from(snes_firmware_ids::DSP2)
                } else if fname.contains("dsp3") {
                    String::from(snes_firmware_ids::DSP3)
                } else if fname.contains("dsp4") {
                    String::from(snes_firmware_ids::DSP4)
                } else {
                    String::from(FIRMWARE_ALIAS_DSP_LLE)
                }
            }
            _ => lowered,
        },
        _ => raw_slot.to_string(),
    }
}

/// Configuration passed into [`MachineFactory::create`] and [`mount_launch_assets`].
#[derive(Clone, Debug)]
pub struct MachineLaunchConfig {
    pub system: SystemId,
    pub media_path: Option<PathBuf>,
    pub extra_media_slots: Vec<(u8, PathBuf)>,
    pub bios_slots: Vec<(String, PathBuf)>,
    pub profile: Option<String>,
    pub region: Option<String>,
    /// Optional MSX Cartridge Slot A MegaROM mapper override (`MapperKind::from_slug`).
    pub mapper: Option<String>,
    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    pub msx_audio: bool,
    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    pub moonsound: bool,
    /// Enable SNES Pseudo-HiRes horizontal blending (SNES only).
    pub snes_pseudo_hires: bool,
    /// SNES deinterlace mode (`weave` or `bob`; defaults to `weave`).
    pub snes_deinterlace: Option<String>,
    /// SNES Mouse port (`-1` = auto, `0` = Port 1, `1` = Port 2).
    pub snes_mouse_port: Option<i8>,
    /// When `true` (default for CLI `run`/`bench`/`debug`/`tui`), writable media slots like
    /// MSX `.dsk` and SNES `.srm` flush back to disk. Set to `false` in `test-suite` runs so
    /// shared test fixtures are never mutated on disk.
    pub writable_file_backing: bool,
}

impl MachineLaunchConfig {
    /// Convenience constructor for single-media launches with default writable file backing.
    pub fn new(system: SystemId, media_path: Option<PathBuf>) -> Self {
        Self {
            system,
            media_path,
            extra_media_slots: Vec::new(),
            bios_slots: Vec::new(),
            profile: None,
            region: None,
            mapper: None,
            msx_audio: false,
            moonsound: false,
            snes_pseudo_hires: false,
            snes_deinterlace: None,
            snes_mouse_port: None,
            writable_file_backing: true,
        }
    }

    /// Returns a human-readable primary media label (for benchmark/TUI titles).
    pub fn media_display_label(&self) -> String {
        if let Some(p) = &self.media_path {
            return p.display().to_string();
        }
        if let Some((_, p)) = self.extra_media_slots.first() {
            return p.display().to_string();
        }
        if let Some((_, p)) = self.bios_slots.first() {
            return p.display().to_string();
        }
        format!("{}-bios", self.system)
    }
}

/// Abstract factory for instantiating system engines (`Box<dyn CliMachine>`).
pub trait MachineFactory {
    fn create(&self, config: &MachineLaunchConfig) -> Result<Box<dyn CliMachine>, CliError>;
}

/// Default production machine factory wiring implemented Phase 1–3 engines (NES, MSX, SNES).
#[derive(Copy, Clone, Debug, Default)]
pub struct DefaultMachineFactory;

impl MachineFactory for DefaultMachineFactory {
    fn create(&self, config: &MachineLaunchConfig) -> Result<Box<dyn CliMachine>, CliError> {
        if config.system != SystemId::Msx {
            if let Some(raw_mapper) = config.mapper.as_deref() {
                return Err(CliError::InvalidArgument(format!(
                    "--mapper '{raw_mapper}' is only supported for '--system msx'"
                )));
            }
        }

        match config.system {
            SystemId::Nes => {
                let region = match config.region.as_deref() {
                    Some(r) if r.eq_ignore_ascii_case("pal") => NesRegion::Pal,
                    _ => NesRegion::Ntsc,
                };
                Ok(Box::new(NesMachine::with_config(NesConfig {
                    region,
                    overscan_crop: false,
                })))
            }
            SystemId::Msx => {
                let profile = match config.profile.as_deref() {
                    Some(raw) => MsxProfile::from_slug(raw).ok_or_else(|| {
                        CliError::InvalidArgument(format!(
                            "unknown MSX profile '{raw}' (expected one of: msx1, msx2, msx2plus, korean-msx2, korean-msx2plus)"
                        ))
                    })?,
                    None => MsxProfile::Msx2Plus,
                };
                let region = match config.region.as_deref() {
                    Some(raw) => MsxRegion::from_slug(raw).ok_or_else(|| {
                        CliError::InvalidArgument(format!(
                            "unknown MSX region '{raw}' (expected one of: ntsc, pal)"
                        ))
                    })?,
                    None => MsxRegion::Ntsc,
                };
                if let Some(raw_mapper) = config.mapper.as_deref() {
                    let _ = parse_msx_mapper(raw_mapper)?;
                }
                let mut msx_cfg = MsxConfig::for_profile(profile).with_region(region);
                if config.msx_audio {
                    msx_cfg.enable_msx_audio = true;
                }
                if config.moonsound {
                    msx_cfg.enable_moonsound = true;
                }
                Ok(Box::new(MsxMachine::with_config(msx_cfg)))
            }
            SystemId::Snes => {
                let mut snes_cfg = SnesConfig::default();
                if let Some(raw_region) = config.region.as_deref() {
                    let region = SnesRegion::from_slug(raw_region).ok_or_else(|| {
                        CliError::InvalidArgument(format!(
                            "unknown SNES region '{raw_region}' (expected one of: ntsc, pal)"
                        ))
                    })?;
                    snes_cfg = snes_cfg.with_region(region);
                }
                let deinterlace = match config.snes_deinterlace.as_deref() {
                    Some(raw) => SnesDeinterlaceMode::from_slug(raw).ok_or_else(|| {
                        CliError::InvalidArgument(format!(
                            "unknown SNES deinterlace mode '{raw}' (expected one of: weave, bob)"
                        ))
                    })?,
                    None => SnesDeinterlaceMode::Weave,
                };
                snes_cfg = snes_cfg.with_video(SnesVideoOptions {
                    pseudo_hires_blend: config.snes_pseudo_hires,
                    deinterlace,
                });
                let mouse_port = match config.snes_mouse_port {
                    None | Some(-1) => None,
                    Some(0) => Some(0),
                    Some(1) => Some(1),
                    Some(other) => {
                        return Err(CliError::InvalidArgument(format!(
                            "invalid SNES mouse port '{other}' (expected -1, 0, or 1)"
                        )));
                    }
                };
                snes_cfg = snes_cfg.with_mouse_port(mouse_port);
                Ok(Box::new(SnesMachine::with_config(snes_cfg)))
            }
            other => Err(CliError::UnsupportedSystem(format!(
                "system '{other}' is scheduled for a future phase"
            ))),
        }
    }
}

/// Mounts firmware slots and primary/secondary media slots onto a newly created [`CliMachine`].
pub fn mount_launch_assets(
    machine: &mut dyn CliMachine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    let msx_mapper_override = match config.mapper.as_deref() {
        Some(raw) => {
            if config.system != SystemId::Msx {
                return Err(CliError::InvalidArgument(format!(
                    "--mapper '{raw}' is only supported for '--system msx'"
                )));
            }
            Some(parse_msx_mapper(raw)?)
        }
        None => None,
    };

    // 1. Mount all firmware / BIOS slots first so system slots and expansions are ready.
    for (raw_slot_id, path) in &config.bios_slots {
        let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
        let data = fs::read(path)?;
        machine.mount_firmware(&slot_id, data)?;
    }

    // 2. Collect primary + secondary media slot bindings and reject duplicate slot assignments.
    let mut media_bindings: Vec<(u8, &Path)> = Vec::new();
    if let Some(primary_path) = &config.media_path {
        let slot_id = resolve_primary_media_slot(config.system, primary_path);
        media_bindings.push((slot_id, primary_path.as_path()));
    }
    for (slot_id, path) in &config.extra_media_slots {
        if media_bindings.iter().any(|&(s, _)| s == *slot_id) {
            return Err(CliError::InvalidArgument(format!(
                "media slot {slot_id} specified multiple times (conflict with '{}')",
                path.display()
            )));
        }
        media_bindings.push((*slot_id, path.as_path()));
    }
    // Mount lower slot IDs first so Cartridge (slot 0) initializes before Battery SRAM (slot 1).
    media_bindings.sort_by_key(|&(slot_id, _)| slot_id);

    // 3. Mount each media slot with read-only or writable backing per SystemDescriptor,
    //    applying MSX `--mapper` override to Cartridge Slot A when specified.
    let desc = machine.descriptor();
    for &(slot_id, path) in &media_bindings {
        if config.system == SystemId::Msx && slot_id == msx_media_slots::CART_A {
            if let Some(mapper) = msx_mapper_override {
                let bytes = fs::read(path)?;
                let msx = machine
                    .as_any_mut()
                    .downcast_mut::<MsxMachine>()
                    .ok_or_else(|| {
                        CliError::InvalidArgument(String::from(
                            "--mapper override requires an MsxMachine instance",
                        ))
                    })?;
                msx.load_rom_bytes(msx_media_slots::CART_A, bytes, Some(mapper))?;
                continue;
            }
        }
        if config.system == SystemId::Snes && slot_id == snes_media_slots::BATTERY_SRAM {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        let slot_writable = desc
            .media_slots
            .iter()
            .find(|s| s.slot_id == slot_id)
            .is_some_and(|s| s.writable);
        let storage =
            open_media_storage_for_slot(path, slot_writable, config.writable_file_backing)?;
        machine.mount_media(slot_id, storage)?;
    }

    // 4. Validate that every required media slot for this system was provided.
    for slot in desc.media_slots {
        if slot.required && !media_bindings.iter().any(|&(s, _)| s == slot.slot_id) {
            return Err(CliError::InvalidArgument(format!(
                "missing required media for '{}' slot {} ('{}'); pass --media <path>",
                desc.id, slot.slot_id, slot.name
            )));
        }
    }

    // 5. On MSX, perform a clean hard reset after all firmware + multi-slot media are mounted
    //    so BIOS-only, floppy-only, and tape-only sessions start cleanly from cycle 0.
    if config.system == SystemId::Msx {
        machine.reset(ResetKind::Hard);
    }

    Ok(())
}

/// Normalizes and adds a single CLI/TUI cheat code into `engine`.
///
/// For `SystemId::Snes`, accepts:
/// - Raw RAM freeze (`0010:8:AB`, `0010:AB`, `7E0010:AB`, `01:0010:16:1234`)
/// - Pro Action Replay (`AAAAAAVV` e.g. `7E0DBE63`, `7Exxxx:vv` e.g. `7E0DBE:63`, or 6-hex
///   shorthand `AAAAVV` implying WRAM bank `$7E`, e.g. `0DBE63` -> `7E0DBE63`)
/// - SNES Game Genie (`XXXX-XXXX` via `SnesGameGenieDecoder`, e.g. `3C6D-4DDD`)
pub fn add_cli_cheat(
    engine: &mut CheatEngine,
    system: SystemId,
    name: impl Into<String>,
    raw: &str,
) -> Result<u32, CliError> {
    let trimmed = raw.trim();
    if system == SystemId::Snes
        && !trimmed.contains(':')
        && !trimmed.contains('-')
        && trimmed.len() == 6
        && trimmed.chars().all(|c| c.is_ascii_hexdigit())
    {
        // Shorthand 6-hex SNES Pro Action Replay (`AAAAVV`) defaults to WRAM bank `$7E`.
        let expanded = format!("7E{trimmed}");
        let kind = CheatEngine::decode_for_system(system, &expanded)?;
        let id = engine.table_mut().add(CheatEntry {
            id: 0,
            name: name.into(),
            raw_code: trimmed.to_string(),
            enabled: true,
            kind,
        });
        return Ok(id);
    }
    Ok(engine.parse_and_add(system, name, trimmed)?)
}

/// Parses `--cheats` arguments (comma/semicolon-separated specs, or `@path` cheat files)
/// into a populated [`CheatEngine`].
pub fn parse_cheat_specs(system: SystemId, specs: &[String]) -> Result<CheatEngine, CliError> {
    let mut engine = CheatEngine::new();
    let mut idx = 1usize;

    let mut raw_entries = Vec::new();
    for spec in specs {
        let trimmed = spec.trim();
        if let Some(file_path) = trimmed.strip_prefix('@') {
            let content = fs::read_to_string(file_path)?;
            for line in content.lines() {
                let line = line.split('#').next().unwrap_or("").trim();
                if !line.is_empty() {
                    raw_entries.push(line.to_string());
                }
            }
        } else {
            for part in trimmed.split([',', ';']) {
                let part = part.trim();
                if !part.is_empty() {
                    raw_entries.push(part.to_string());
                }
            }
        }
    }

    for entry in raw_entries {
        add_cli_cheat(&mut engine, system, format!("CLI Cheat #{idx}"), &entry)?;
        idx += 1;
    }
    Ok(engine)
}

/// Builds a clean-room 32 KiB LoROM synthetic SNES smoke ROM used as a fallback by
/// `wasmulator bench --system snes` when no external `--media` ROM path is supplied.
///
/// Exercises real 65C816 native mode, General DMA VRAM/CGRAM uploads, PPU Mode 0 BG1 tilemap
/// rendering, VBlank NMI scrolling (`BG1HOFS`), and `WAI`-synchronized frame pacing.
pub fn build_snes_bench_smoke_rom() -> Vec<u8> {
    let mut rom = vec![0xEAu8; 0x8000];
    let hdr = 0x7FC0usize;

    // 21-byte internal title
    let title = b"WASMULATOR BENCH SMOKE";
    rom[hdr..hdr + 21].copy_from_slice(&title[..21]);
    rom[hdr + 0x15] = 0x30; // FastLoROM
    rom[hdr + 0x16] = 0x00; // ROM only
    rom[hdr + 0x17] = 0x05; // 32 KiB
    rom[hdr + 0x18] = 0x00; // No SRAM
    rom[hdr + 0x19] = 0x01; // North America (NTSC)
    rom[hdr + 0x1A] = 0x00;
    rom[hdr + 0x1B] = 0x00;

    // Reset vector -> $8000, NMI -> $8100, IRQ -> $8140
    for off in [0x2A, 0x3A] {
        rom[hdr + off..hdr + off + 2].copy_from_slice(&0x8100u16.to_le_bytes());
    }
    for off in [0x2E, 0x3E] {
        rom[hdr + off..hdr + off + 2].copy_from_slice(&0x8140u16.to_le_bytes());
    }
    rom[hdr + 0x3C..hdr + 0x3E].copy_from_slice(&0x8000u16.to_le_bytes());

    // Checkerboard 2bpp tile (16 bytes) at $00:9000 (ROM offset 0x1000)
    let tile: [u8; 16] = [
        0xF0, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F,
        0xF0,
    ];
    rom[0x1000..0x1010].copy_from_slice(&tile);

    // 4-color BGR555 palette at $00:9020 (ROM offset 0x1020)
    let palette: [u8; 8] = [
        0x00, 0x04, // Color 0: dark blue
        0x1F, 0x00, // Color 1: red
        0xE0, 0x03, // Color 2: green
        0xFF, 0x7F, // Color 3: white
    ];
    rom[0x1020..0x1028].copy_from_slice(&palette);

    // Reset routine at $00:8000 (ROM offset 0x0000)
    #[rustfmt::skip]
    let reset_code: &[u8] = &[
        0x78, 0x18, 0xFB, 0xE2, 0x30, // SEI; CLC; XCE; SEP #$30 (8-bit A/X/Y native)
        0xA9, 0x01, 0x8D, 0x0D, 0x42, // MEMSEL = FastROM
        0xA9, 0x80, 0x8D, 0x00, 0x21, // INIDISP = forced blank
        0xA9, 0x00, 0x8D, 0x05, 0x21, // BGMODE = 0
        0xA9, 0x04, 0x8D, 0x07, 0x21, // BG1SC = $04 (map @$0400)
        0xA9, 0x00, 0x8D, 0x0B, 0x21, // BG12NBA = $00 (chr @$0000)
        0xA9, 0x01, 0x8D, 0x2C, 0x21, // TM = BG1
        // GDMA ch0: 16B tile from $00:9000 -> VRAM $0000
        0xA9, 0x80, 0x8D, 0x15, 0x21, // VMAIN = $80
        0x9C, 0x16, 0x21, 0x9C, 0x17, 0x21, // VMADD = $0000
        0xA9, 0x01, 0x8D, 0x00, 0x43, // DMAP0 = mode 1
        0xA9, 0x18, 0x8D, 0x01, 0x43, // BBAD0 = $18 ($2118)
        0xA9, 0x00, 0x8D, 0x02, 0x43, // A1T0L = $00
        0xA9, 0x90, 0x8D, 0x03, 0x43, // A1T0H = $90
        0x9C, 0x04, 0x43,             // A1B0  = $00
        0xA9, 0x10, 0x8D, 0x05, 0x43, // DAS0L = 16
        0x9C, 0x06, 0x43,             // DAS0H = 0
        0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN = ch0
        // GDMA ch0: 8B palette from $00:9020 -> CGRAM $00
        0x9C, 0x21, 0x21,             // CGADD = 0
        0x9C, 0x00, 0x43,             // DMAP0 = mode 0
        0xA9, 0x22, 0x8D, 0x01, 0x43, // BBAD0 = $22 ($2122)
        0xA9, 0x20, 0x8D, 0x02, 0x43, // A1T0L = $20
        0xA9, 0x90, 0x8D, 0x03, 0x43, // A1T0H = $90
        0x9C, 0x04, 0x43,             // A1B0  = $00
        0xA9, 0x08, 0x8D, 0x05, 0x43, // DAS0L = 8
        0x9C, 0x06, 0x43,             // DAS0H = 0
        0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN = ch0
        // Unblank screen & enable VBlank NMI + Auto-Joypad
        0xA9, 0x0F, 0x8D, 0x00, 0x21, // INIDISP = $0F
        0xA9, 0x81, 0x8D, 0x00, 0x42, // NMITIMEN = NMI | Auto-Joypad
        0xCB,                         // WAI
        0x80, 0xFD,                   // BRA -3
    ];
    rom[0x0000..reset_code.len()].copy_from_slice(reset_code);

    // NMI handler at $00:8100 (ROM offset 0x0100): ack RDNMI, scroll BG1HOFS by frame counter
    #[rustfmt::skip]
    let nmi_code: &[u8] = &[
        0xAD, 0x10, 0x42, // LDA RDNMI
        0xE6, 0x00,       // INC $00
        0xA5, 0x00,       // LDA $00
        0x8D, 0x0D, 0x21, // STA BG1HOFS (lo)
        0x9C, 0x0D, 0x21, // STZ BG1HOFS (hi)
        0x40,             // RTI
    ];
    rom[0x0100..0x0100 + nmi_code.len()].copy_from_slice(nmi_code);

    // IRQ handler at $00:8140 (ROM offset 0x0140): RTI
    rom[0x0140] = 0x40;

    // Finalize valid SNES checksum & complement
    rom[hdr + 0x1C] = 0xFF;
    rom[hdr + 0x1D] = 0xFF;
    rom[hdr + 0x1E] = 0x00;
    rom[hdr + 0x1F] = 0x00;
    let sum = compute_snes_checksum(&rom);
    let comp = !sum;
    rom[hdr + 0x1C..hdr + 0x1E].copy_from_slice(&comp.to_le_bytes());
    rom[hdr + 0x1E..hdr + 0x20].copy_from_slice(&sum.to_le_bytes());
    rom
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::CheatKind;

    #[test]
    fn parse_cheat_specs_supports_raw_and_game_genie() {
        let engine =
            parse_cheat_specs(SystemId::Nes, &[String::from("075A:8:09,GOSSIP;0010:FF")]).unwrap();
        assert_eq!(engine.table().entries().len(), 3);
        assert!(matches!(
            engine.table().entries()[0].kind,
            CheatKind::RamWrite {
                addr: 0x075A,
                value: 0x09,
                ..
            }
        ));
        assert!(matches!(
            engine.table().entries()[1].kind,
            CheatKind::RomCompareReplace {
                addr: 0xD1DD,
                value: 0x14,
                ..
            }
        ));
    }

    #[test]
    fn parse_cheat_specs_supports_snes_raw_par_and_game_genie() {
        let engine = parse_cheat_specs(
            SystemId::Snes,
            &[String::from(
                "0010:8:77,0DBE63,7E0DBE:63,7E1234AB,3C6D-4DDD",
            )],
        )
        .unwrap();
        let entries = engine.table().entries();
        assert_eq!(entries.len(), 5);
        assert!(matches!(
            entries[0].kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0010,
                value: 0x77,
                ..
            }
        ));
        // 6-hex PAR shorthand `0DBE63` expands to `$7E:0DBE = $63`
        assert!(matches!(
            entries[1].kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x7E_0DBE,
                value: 0x63,
                ..
            }
        ));
        // `7E0DBE:63`
        assert!(matches!(
            entries[2].kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x7E_0DBE,
                value: 0x63,
                ..
            }
        ));
        // 8-hex PAR `7E1234AB`
        assert!(matches!(
            entries[3].kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x7E_1234,
                value: 0xAB,
                ..
            }
        ));
        // SNES Game Genie `3C6D-4DDD` -> `$80:8000 = 0xEA`
        assert!(matches!(
            entries[4].kind,
            CheatKind::RomCompareReplace {
                addr: 0x80_8000,
                value: 0xEA,
                compare: None,
            }
        ));
    }

    #[test]
    fn file_block_storage_read_write_flush_and_bounds() {
        let tmp =
            std::env::temp_dir().join(format!("wasmulator-fbs-test-{}.bin", std::process::id()));
        fs::write(&tmp, [1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        let mut ro = FileBlockStorage::open_read_only(&tmp).unwrap();
        assert_eq!(ro.len(), 8);
        assert!(!ro.is_writable());
        let mut buf = [0u8; 4];
        assert_eq!(ro.read_at(2, &mut buf).unwrap(), 4);
        assert_eq!(buf, [3, 4, 5, 6]);
        assert_eq!(ro.write_at(0, &[9]), Err(StorageError::ReadOnly));

        let mut rw = FileBlockStorage::open_read_write(&tmp).unwrap();
        assert!(rw.is_writable());
        assert_eq!(rw.write_at(4, &[0xAA, 0xBB]).unwrap(), 2);
        assert!(rw.is_dirty());
        rw.flush().unwrap();
        assert!(!rw.is_dirty());
        let mut verify = [0u8; 2];
        rw.read_exact_at(4, &mut verify).unwrap();
        assert_eq!(verify, [0xAA, 0xBB]);
        assert!(matches!(
            rw.read_exact_at(7, &mut verify),
            Err(StorageError::OutOfBounds { .. })
        ));

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn growable_file_block_storage_creates_lazily_and_persists() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator-growable-srm-{}.srm",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp);

        let mut store = GrowableFileBlockStorage::open_or_create(&tmp).unwrap();
        assert_eq!(store.len(), 0);
        assert!(store.read_all().unwrap().is_empty());
        assert!(!tmp.exists(), "lazy create must not create empty file yet");

        store.write_at(0, &[0x11, 0x22, 0x33, 0x44]).unwrap();
        assert!(store.is_dirty());
        assert_eq!(store.len(), 4);
        store.flush().unwrap();
        assert!(!store.is_dirty());
        assert_eq!(fs::read(&tmp).unwrap(), vec![0x11, 0x22, 0x33, 0x44]);

        let mut reopened = GrowableFileBlockStorage::open_or_create(&tmp).unwrap();
        assert_eq!(reopened.read_all().unwrap(), vec![0x11, 0x22, 0x33, 0x44]);
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn snes_factory_options_and_validation() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Snes, None);
        cfg.region = Some(String::from("pal"));
        cfg.snes_pseudo_hires = true;
        cfg.snes_deinterlace = Some(String::from("bob"));
        cfg.snes_mouse_port = Some(1);
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Snes);
        let snes = machine.as_any().downcast_ref::<SnesMachine>().unwrap();
        assert_eq!(snes.config().region, SnesRegion::Pal);
        assert!(!snes.config().auto_region);
        assert!(snes.config().video.pseudo_hires_blend);
        assert_eq!(snes.config().video.deinterlace, SnesDeinterlaceMode::Bob);
        assert_eq!(snes.config().mouse_port, Some(1));

        // `-1` maps to automatic mouse port (`None`)
        let mut auto_cfg = MachineLaunchConfig::new(SystemId::Snes, None);
        auto_cfg.snes_mouse_port = Some(-1);
        let auto_m = factory.create(&auto_cfg).unwrap();
        let auto_snes = auto_m.as_any().downcast_ref::<SnesMachine>().unwrap();
        assert!(auto_snes.config().auto_region);
        assert_eq!(auto_snes.config().mouse_port, None);

        // Invalid region, deinterlace, and mouse port rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Snes, None);
        bad.region = Some(String::from("secam"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.region = None;
        bad.snes_deinterlace = Some(String::from("blend"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.snes_deinterlace = None;
        bad.snes_mouse_port = Some(2);
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Smoke ROM loads cleanly into SnesMachine
        let mut smoke = SnesMachine::new();
        smoke.load_rom_bytes(&build_snes_bench_smoke_rom()).unwrap();
    }

    #[test]
    fn msx_factory_profiles_regions_and_extension_routing() {
        let factory = DefaultMachineFactory;
        for profile in ["msx1", "msx2", "msx2plus", "korean-msx2", "korean-msx2plus"] {
            for region in ["ntsc", "pal"] {
                let mut cfg = MachineLaunchConfig::new(SystemId::Msx, None);
                cfg.profile = Some(profile.to_string());
                cfg.region = Some(region.to_string());
                let machine = factory.create(&cfg).unwrap();
                assert_eq!(machine.descriptor().id, SystemId::Msx);
            }
        }

        // Unknown MSX profile and region return crisp InvalidArgument errors.
        let mut bad = MachineLaunchConfig::new(SystemId::Msx, None);
        bad.profile = Some(String::from("msx99"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.profile = Some(String::from("msx2"));
        bad.region = Some(String::from("secam"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // MSX primary `--media` extension routing
        assert_eq!(
            resolve_primary_media_slot(SystemId::Msx, Path::new("disk.dsk")),
            msx_media_slots::FLOPPY_A
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Msx, Path::new("TAPE.CAS")),
            msx_media_slots::CASSETTE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Msx, Path::new("game.rom")),
            msx_media_slots::CART_A
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Msx, Path::new("game.mx2")),
            msx_media_slots::CART_A
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("game.sfc")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("game.smc")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("game.fig")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("GAME.FIG")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("game.swc")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("GAME.SWC")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("save.srm")),
            snes_media_slots::BATTERY_SRAM
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Nes, Path::new("disk.dsk")),
            0
        );
    }

    #[test]
    fn msx_factory_mapper_override_and_expansion_audio_flags() {
        let factory = DefaultMachineFactory;

        // Valid mapper slugs parse cleanly; invalid slug lists valid slugs.
        assert_eq!(parse_msx_mapper("plain").unwrap(), MapperKind::Plain);
        assert_eq!(
            parse_msx_mapper("konamiscc").unwrap(),
            MapperKind::KonamiScc
        );
        assert_eq!(parse_msx_mapper("ASCII8").unwrap(), MapperKind::Ascii8);
        assert_eq!(parse_msx_mapper("gm2").unwrap(), MapperKind::GameMaster2);
        let err = parse_msx_mapper("not-a-mapper").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("plain"));
        assert!(msg.contains("ascii8"));
        assert!(msg.contains("gamemaster2"));

        // `--msx-audio` and `--moonsound` wire directly into MsxConfig and MsxAudioMixer.
        let mut cfg = MachineLaunchConfig::new(SystemId::Msx, None);
        cfg.msx_audio = true;
        cfg.moonsound = true;
        let machine = factory.create(&cfg).unwrap();
        let msx = machine.as_any().downcast_ref::<MsxMachine>().unwrap();
        assert!(msx.config().enable_msx_audio);
        assert!(msx.config().enable_moonsound);
        assert!(msx.bus().audio.y8950_enabled());
        assert!(msx.bus().audio.opl4_enabled());

        // Default flags leave both expansion audio chips disabled.
        let default_cfg = MachineLaunchConfig::new(SystemId::Msx, None);
        let default_machine = factory.create(&default_cfg).unwrap();
        let default_msx = default_machine
            .as_any()
            .downcast_ref::<MsxMachine>()
            .unwrap();
        assert!(!default_msx.config().enable_msx_audio);
        assert!(!default_msx.config().enable_moonsound);

        // `--mapper` overrides MegaROM auto-detection via `MsxMachine::load_rom_bytes`.
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator-mapper-override-{}.rom",
            std::process::id()
        ));
        let mut rom = vec![0u8; 64 * 1024];
        rom[0] = b'A';
        rom[1] = b'B';
        fs::write(&tmp, &rom).unwrap();

        let mut ov_cfg = MachineLaunchConfig::new(SystemId::Msx, Some(tmp.clone()));
        ov_cfg.mapper = Some(String::from("ascii8"));
        let mut ov_machine = factory.create(&ov_cfg).unwrap();
        mount_launch_assets(&mut *ov_machine, &ov_cfg).unwrap();
        let ov_msx = ov_machine.as_any().downcast_ref::<MsxMachine>().unwrap();
        assert_eq!(
            ov_msx.bus().slots.cartridge_a().unwrap().mapper(),
            MapperKind::Ascii8
        );

        // Invalid mapper slug rejected cleanly.
        let mut bad_mapper = MachineLaunchConfig::new(SystemId::Msx, Some(tmp.clone()));
        bad_mapper.mapper = Some(String::from("bogus"));
        assert!(matches!(
            factory.create(&bad_mapper),
            Err(CliError::InvalidArgument(_))
        ));

        // `--mapper` on non-MSX rejected cleanly.
        let mut nes_mapper = MachineLaunchConfig::new(SystemId::Nes, None);
        nes_mapper.mapper = Some(String::from("ascii8"));
        assert!(matches!(
            factory.create(&nes_mapper),
            Err(CliError::InvalidArgument(_))
        ));

        let _ = fs::remove_file(&tmp);
    }
}
