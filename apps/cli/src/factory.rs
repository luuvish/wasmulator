// SPDX-License-Identifier: MIT
//! Synchronous file-backed `BlockStorage`, cheat spec parsing, and `MachineFactory`.

use std::any::Any;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use wasmulator_core_api::{
    BlockStorage, Machine, MemoryBlockStorage, ResetKind, StorageError, SystemId,
};
use wasmulator_msx::megarom::MapperKind;
use wasmulator_msx::profile::media_slots as msx_media_slots;
use wasmulator_msx::{MsxConfig, MsxMachine, MsxProfile, MsxRegion};
use wasmulator_nes::{NesConfig, NesMachine, NesRegion};
use wasmulator_runtime_common::{CheatEngine, LruBlockCache, DEFAULT_WASM_CACHE_BLOCKS};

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
/// (such as [`MsxMachine`] for `--mapper` override, profile inspection, and cassette transport)
/// without modifying `wasmulator-core-api`.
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

/// Resolves the target media slot ID for `--media <path>` on `system`.
///
/// On MSX, `.dsk` routes cleanly to Floppy A (slot 2), `.cas` routes to Cassette (slot 4),
/// and cartridge images (`.rom`, `.mx1`, `.mx2`, or fallback) route to Cartridge A (slot 0).
pub fn resolve_primary_media_slot(system: SystemId, path: &Path) -> u8 {
    if system == SystemId::Msx {
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if ext.eq_ignore_ascii_case("dsk") {
                return msx_media_slots::FLOPPY_A;
            }
            if ext.eq_ignore_ascii_case("cas") {
                return msx_media_slots::CASSETTE;
            }
        }
    }
    0
}

/// Normalizes firmware slot names for `system` (e.g. bare `--bios <path>` -> `cbios_main` / `main` on MSX).
fn normalize_firmware_slot_id(system: SystemId, raw_slot: &str, path: &Path) -> String {
    if system != SystemId::Msx {
        return raw_slot.to_string();
    }
    let lowered = raw_slot.trim().to_ascii_lowercase();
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
    /// When `true` (default for CLI `run`/`bench`/`debug`/`tui`), writable media slots like
    /// MSX `.dsk` open via `FileBlockStorage::open_read_write`. Set to `false` in `test-suite`
    /// runs so shared test fixtures are never mutated on disk.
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

/// Default production machine factory wiring implemented Phase 1+ engines.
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
        engine.parse_and_add(system, format!("CLI Cheat #{idx}"), &entry)?;
        idx += 1;
    }
    Ok(engine)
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
