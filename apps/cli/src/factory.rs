// SPDX-License-Identifier: MIT
//! Synchronous file-backed `BlockStorage`, cheat spec parsing, and `MachineFactory`.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use wasmulator_core_api::{BlockStorage, Machine, MemoryBlockStorage, StorageError, SystemId};
use wasmulator_nes::{NesConfig, NesMachine, NesRegion};
use wasmulator_runtime_common::{CheatEngine, LruBlockCache, DEFAULT_WASM_CACHE_BLOCKS};

use crate::error::CliError;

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

/// Configuration passed into [`MachineFactory::create`].
#[derive(Clone, Debug)]
pub struct MachineLaunchConfig {
    pub system: SystemId,
    pub media_path: PathBuf,
    pub bios_slots: Vec<(String, PathBuf)>,
    pub region: Option<String>,
}

/// Abstract factory for instantiating system engines (`Box<dyn Machine>`).
pub trait MachineFactory {
    fn create(&self, config: &MachineLaunchConfig) -> Result<Box<dyn Machine>, CliError>;
}

/// Default production machine factory wiring implemented Phase 1+ engines.
#[derive(Copy, Clone, Debug, Default)]
pub struct DefaultMachineFactory;

impl MachineFactory for DefaultMachineFactory {
    fn create(&self, config: &MachineLaunchConfig) -> Result<Box<dyn Machine>, CliError> {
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
            other => Err(CliError::UnsupportedSystem(format!(
                "system '{other}' is scheduled for a future phase"
            ))),
        }
    }
}

/// Mounts primary media + optional firmware slots onto a newly created [`Machine`].
pub fn mount_launch_assets(
    machine: &mut dyn Machine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    for (slot_id, path) in &config.bios_slots {
        let data = fs::read(path)?;
        machine.mount_firmware(slot_id, data)?;
    }
    let storage = open_media_storage(&config.media_path)?;
    machine.mount_media(0, storage)?;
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
}
