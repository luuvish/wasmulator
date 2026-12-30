// SPDX-License-Identifier: MIT
//! Clean-room shared optical CD-ROM / GD-ROM / CHD v4-v5 / ISO9660 / XA-ADPCM drive crate
//! (`wasmulator-cdrom-drive`), reusable across PS1, PC Engine CD-ROM², and Dreamcast GD-ROM.
//!
//! Designed with `#![cfg_attr(not(feature = "std"), no_std)]` (`extern crate alloc`),
//! `#![forbid(unsafe_code)]`, 100% MIT / Apache-2.0 / Zlib pure-Rust codecs, and synchronous
//! [`wasmulator_core_api::BlockStorage`] backing.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod cdi;
pub mod chd;
pub mod cue;
pub mod error;
pub mod flac;
pub mod hash;
pub mod iso9660;
pub mod lzma;
pub mod msf;
pub mod sector;
pub mod xa_adpcm;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, StorageError};

pub use cdi::{
    is_cdi_storage, parse_cdi_header, CdiHeader, CdiImage, CdiVersion, CDI_TRACK_START_MARK,
    CDI_V2_VERSION, CDI_V35_VERSION, CDI_V3_VERSION,
};
pub use chd::{
    format_chd_codec, is_chd_storage, parse_chd_header, ChdCodec, ChdHeader, ChdImage,
    ChdMetadataEntry, ChdVersion, CHD_CD_TRACK_PADDING, CHD_MAGIC, CHD_V4_HEADER_LEN,
    CHD_V5_HEADER_LEN, DEFAULT_CHD_CACHE_HUNKS,
};
pub use cue::{
    detect_raw_track_mode, parse_cue, parse_gdi, parse_m3u, CueCdImage, CueFile, CueFileType,
    CueSheet, CueTrack, DiscToc, GdiSheet, GdiTrack, M3uPlaylist, RawCdImage, TrackDescriptor,
    TrackMode,
};
pub use error::CdError;
pub use flac::{decode_flac_frames_stereo_i16, decode_flac_pcm_bytes};
pub use iso9660::{
    read_boot_executable, strip_iso_version, DirectoryRecord, Iso9660Fs, PrimaryVolumeDescriptor,
    PsxExeHeader, SystemCnf, ISO9660_PVD_LBA, ISO9660_STANDARD_ID, PSX_EXE_HEADER_SIZE,
    PSX_EXE_MAGIC,
};
pub use lzma::{decode_lzma_raw, decode_lzma_raw_into, decode_lzma_with_props, LzmaProps};
pub use msf::{
    bcd_to_u8, u8_to_bcd, Msf, MsfError, FRAMES_PER_MINUTE, FRAMES_PER_SECOND,
    MODE2_FORM2_DATA_SIZE, MODE2_RAW_SIZE, PREGAP_SECTORS, RAW_SECTOR_SIZE,
    RAW_SECTOR_WITH_SUB_SIZE, SECONDS_PER_MINUTE, SUBCHANNEL_SIZE, USER_DATA_SIZE,
};
pub use sector::{
    build_mode1_sector, build_mode2_form1_sector, build_mode2_form2_sector, chd_restore_ecc,
    classify_sector, ecc_generate, ecc_verify, edc_compute, extract_form2_data_2324,
    extract_user_data_2048, has_sync, parse_header, parse_xa_subheader, synthesize_pregap_sector,
    synthesize_sector_from_2048, synthesize_sector_from_2324, synthesize_sector_from_2336,
    xa_submode, SectorHeader, SectorMode, XaSubheader, CD_SYNC_PATTERN,
};
pub use xa_adpcm::{
    decode_cdda_sector, decode_cdda_sector_stereo, read_cdda_sector_stereo, XaAdpcmDecoder,
    XaChannelState, XaFormat, XaZigZagResampler, CDDA_STEREO_SAMPLES_PER_SECTOR, XA_FILTER_NEG,
    XA_FILTER_POS, XA_SAMPLES_PER_UNIT, XA_SOUND_GROUPS_PER_SECTOR, XA_SOUND_GROUP_BYTES,
};

/// Unified synchronous optical disc reader trait implemented by raw `.iso`/`.bin`, `.cue`/`.gdi`,
/// and `.chd` v4/v5 containers.
pub trait CdImage: Send {
    /// Reads a full raw 2352-byte sector at disc `lba`.
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError>;

    /// Reads 2048 bytes of user data from a Mode 1 or Mode 2 Form 1 sector at disc `lba`.
    fn read_sector_data(
        &mut self,
        lba: u32,
        out: &mut [u8; USER_DATA_SIZE],
    ) -> Result<(), CdError> {
        let mut raw = [0u8; RAW_SECTOR_SIZE];
        self.read_sector_2352(lba, &mut raw)?;
        let mode = self
            .track_at_lba(lba)
            .map(|t| t.mode)
            .unwrap_or(TrackMode::Mode2_2352);
        sector::extract_user_data_2048(&raw, mode, out).map_err(|err| match err {
            CdError::NotDataSector { .. } => CdError::NotDataSector { lba },
            other => other,
        })
    }

    /// Reads the 96-byte P-W subchannel for disc `lba` (zero-filled if not stored in image).
    fn read_sector_subchannel(
        &mut self,
        _lba: u32,
        out: &mut [u8; SUBCHANNEL_SIZE],
    ) -> Result<(), CdError> {
        out.fill(0);
        Ok(())
    }

    /// Returns the disc Table of Contents.
    fn toc(&self) -> &DiscToc;

    /// Returns the track containing `lba`, if any.
    #[inline]
    fn track_at_lba(&self, lba: u32) -> Option<&TrackDescriptor> {
        self.toc().track_at_lba(lba)
    }

    /// Returns total addressable sectors on the disc (lead-out LBA).
    #[inline]
    fn total_sectors(&self) -> u32 {
        self.toc().total_sectors
    }

    /// Returns a deterministic 32-byte SHA-256 disc fingerprint for SaveState/Movie identity.
    fn disc_fingerprint(&self) -> [u8; 32];
}

/// Wrapper implementing [`BlockStorage`] for a boxed trait object `Box<dyn BlockStorage>`.
pub struct BoxedBlockStorage(pub Box<dyn BlockStorage>);

impl BoxedBlockStorage {
    #[inline]
    pub fn new(inner: Box<dyn BlockStorage>) -> Self {
        Self(inner)
    }

    #[inline]
    pub fn into_inner(self) -> Box<dyn BlockStorage> {
        self.0
    }
}

impl From<Box<dyn BlockStorage>> for BoxedBlockStorage {
    #[inline]
    fn from(inner: Box<dyn BlockStorage>) -> Self {
        Self(inner)
    }
}

impl BlockStorage for BoxedBlockStorage {
    #[inline]
    fn len(&self) -> u64 {
        self.0.len()
    }

    #[inline]
    fn is_writable(&self) -> bool {
        self.0.is_writable()
    }

    #[inline]
    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        self.0.read_at(offset, out)
    }

    #[inline]
    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        self.0.write_at(offset, data)
    }

    #[inline]
    fn flush(&mut self) -> Result<(), StorageError> {
        self.0.flush()
    }

    #[inline]
    fn is_dirty(&self) -> bool {
        self.0.is_dirty()
    }
}

/// Auto-detected optical disc wrapper implementing [`CdImage`] over boxed [`BlockStorage`].
pub enum OpenedDisc {
    Raw(RawCdImage<BoxedBlockStorage>),
    Cue(CueCdImage),
    Chd(Box<ChdImage<BoxedBlockStorage>>),
    Cdi(Box<CdiImage<BoxedBlockStorage>>),
}

impl OpenedDisc {
    /// Opens a single-file optical disc image, automatically detecting CHD v4/v5, DiscJuggler
    /// `.cdi` v2/v3/v3.5, or raw `.bin`/`.iso`.
    pub fn open_auto(mut storage: Box<dyn BlockStorage>) -> Result<Self, CdError> {
        if is_chd_storage(storage.as_mut()) {
            Ok(Self::Chd(Box::new(ChdImage::open(BoxedBlockStorage(
                storage,
            ))?)))
        } else if is_cdi_storage(storage.as_mut()) {
            Ok(Self::Cdi(Box::new(CdiImage::open(BoxedBlockStorage(
                storage,
            ))?)))
        } else {
            Ok(Self::Raw(RawCdImage::open_auto(BoxedBlockStorage(
                storage,
            ))?))
        }
    }

    /// Opens a `.cue` sheet paired with its backing files.
    pub fn open_cue(cue_text: &str, files: Vec<Box<dyn BlockStorage>>) -> Result<Self, CdError> {
        Ok(Self::Cue(CueCdImage::open_cue_str(cue_text, files)?))
    }

    /// Opens a Dreamcast `.gdi` sheet paired with its per-track files.
    pub fn open_gdi(gdi_text: &str, files: Vec<Box<dyn BlockStorage>>) -> Result<Self, CdError> {
        Ok(Self::Cue(CueCdImage::open_gdi_str(gdi_text, files)?))
    }
}

impl CdImage for OpenedDisc {
    #[inline]
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        match self {
            Self::Raw(img) => img.read_sector_2352(lba, out),
            Self::Cue(img) => img.read_sector_2352(lba, out),
            Self::Chd(img) => img.read_sector_2352(lba, out),
            Self::Cdi(img) => img.read_sector_2352(lba, out),
        }
    }

    #[inline]
    fn read_sector_subchannel(
        &mut self,
        lba: u32,
        out: &mut [u8; SUBCHANNEL_SIZE],
    ) -> Result<(), CdError> {
        match self {
            Self::Raw(img) => img.read_sector_subchannel(lba, out),
            Self::Cue(img) => img.read_sector_subchannel(lba, out),
            Self::Chd(img) => img.read_sector_subchannel(lba, out),
            Self::Cdi(img) => img.read_sector_subchannel(lba, out),
        }
    }

    #[inline]
    fn toc(&self) -> &DiscToc {
        match self {
            Self::Raw(img) => img.toc(),
            Self::Cue(img) => img.toc(),
            Self::Chd(img) => img.toc(),
            Self::Cdi(img) => img.toc(),
        }
    }

    #[inline]
    fn disc_fingerprint(&self) -> [u8; 32] {
        match self {
            Self::Raw(img) => img.disc_fingerprint(),
            Self::Cue(img) => img.disc_fingerprint(),
            Self::Chd(img) => img.disc_fingerprint(),
            Self::Cdi(img) => img.disc_fingerprint(),
        }
    }
}

// ============================================================================
// Multi-Disc Optical Tray Abstraction (Lid-Open/Close & Hot-Swap)
// ============================================================================

/// Physical lid/tray state of an optical drive.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LidState {
    /// Lid is closed and no disc is inserted.
    #[default]
    ClosedEmpty,
    /// Lid is closed with a mounted disc ready to spin/read.
    ClosedWithDisc,
    /// Lid is open (reads return [`CdError::LidOpen`] and hardware shell-open latch is set).
    Open,
}

/// Deterministic SaveState snapshot of [`DiscTray`] metadata (does not embed disc bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraySnapshot {
    pub lid_state: LidState,
    pub active_slot: Option<usize>,
    pub disc_count: usize,
    pub shell_open_latched: bool,
    pub swap_counter: u32,
    pub active_fingerprint: Option<[u8; 32]>,
}

/// Multi-disc optical drive tray managing lid-open/close transitions, shell-open hardware
/// latching, and `.m3u` / runtime disc hot-swaps.
pub struct DiscTray {
    discs: Vec<Box<dyn CdImage>>,
    active_slot: Option<usize>,
    lid_state: LidState,
    shell_open_latched: bool,
    swap_counter: u32,
}

impl Default for DiscTray {
    fn default() -> Self {
        Self::new()
    }
}

impl DiscTray {
    /// Creates an empty closed disc tray.
    pub fn new() -> Self {
        Self {
            discs: Vec::new(),
            active_slot: None,
            lid_state: LidState::ClosedEmpty,
            shell_open_latched: false,
            swap_counter: 0,
        }
    }

    /// Creates a closed tray with one disc mounted in slot `0`.
    pub fn with_disc(disc: Box<dyn CdImage>) -> Self {
        Self {
            discs: alloc::vec![disc],
            active_slot: Some(0),
            lid_state: LidState::ClosedWithDisc,
            shell_open_latched: false,
            swap_counter: 0,
        }
    }

    /// Creates a tray pre-loaded with a multi-disc set (e.g. from `.m3u`), selecting slot `0`.
    pub fn with_discs(discs: Vec<Box<dyn CdImage>>) -> Self {
        if discs.is_empty() {
            Self::new()
        } else {
            Self {
                discs,
                active_slot: Some(0),
                lid_state: LidState::ClosedWithDisc,
                shell_open_latched: false,
                swap_counter: 0,
            }
        }
    }

    /// Appends a disc to the tray's disc pool and returns its slot index.
    ///
    /// If no disc was previously mounted and the lid is closed, selects the newly added disc.
    pub fn add_disc(&mut self, disc: Box<dyn CdImage>) -> usize {
        let slot = self.discs.len();
        self.discs.push(disc);
        if self.active_slot.is_none() {
            self.active_slot = Some(slot);
            if self.lid_state == LidState::ClosedEmpty {
                self.lid_state = LidState::ClosedWithDisc;
            }
        }
        slot
    }

    /// Replaces the disc in `slot`, returning the previous disc.
    pub fn replace_disc(
        &mut self,
        slot: usize,
        disc: Box<dyn CdImage>,
    ) -> Result<Box<dyn CdImage>, CdError> {
        let count = self.discs.len();
        let entry = self
            .discs
            .get_mut(slot)
            .ok_or(CdError::InvalidSlot { slot, count })?;
        let old = core::mem::replace(entry, disc);
        if self.active_slot == Some(slot) {
            self.shell_open_latched = true;
            self.swap_counter = self.swap_counter.wrapping_add(1);
        }
        Ok(old)
    }

    /// Opens the drive lid, latching the hardware shell-open flag.
    pub fn open_lid(&mut self) {
        self.lid_state = LidState::Open;
        self.shell_open_latched = true;
    }

    /// Closes the drive lid; if an active disc slot is selected, transitions to `ClosedWithDisc`.
    pub fn close_lid(&mut self) {
        if self.active_slot.is_some() {
            self.lid_state = LidState::ClosedWithDisc;
        } else {
            self.lid_state = LidState::ClosedEmpty;
        }
    }

    /// Ejects the active disc selection (sets `active_slot = None` and opens lid).
    pub fn eject(&mut self) {
        self.open_lid();
        self.active_slot = None;
    }

    /// Selects disc `slot` while the lid is open (returns [`CdError::InvalidFormat`] if closed).
    pub fn select_disc_while_open(&mut self, slot: usize) -> Result<(), CdError> {
        if self.lid_state != LidState::Open {
            return Err(CdError::InvalidFormat(String::from(
                "lid must be open before calling select_disc_while_open",
            )));
        }
        if slot >= self.discs.len() {
            return Err(CdError::InvalidSlot {
                slot,
                count: self.discs.len(),
            });
        }
        self.active_slot = Some(slot);
        self.swap_counter = self.swap_counter.wrapping_add(1);
        Ok(())
    }

    /// Performs a complete hot-swap transition (`open_lid -> select(slot) -> close_lid`),
    /// leaving `shell_open_latched = true` so the guest CD-ROM controller observes the lid cycle.
    pub fn hot_swap(&mut self, slot: usize) -> Result<(), CdError> {
        if slot >= self.discs.len() {
            return Err(CdError::InvalidSlot {
                slot,
                count: self.discs.len(),
            });
        }
        self.open_lid();
        self.active_slot = Some(slot);
        self.swap_counter = self.swap_counter.wrapping_add(1);
        self.close_lid();
        Ok(())
    }

    /// Appends a new disc and immediately hot-swaps to it, returning its new slot index.
    pub fn mount_hot_swap(&mut self, disc: Box<dyn CdImage>) -> usize {
        let slot = self.discs.len();
        self.discs.push(disc);
        self.open_lid();
        self.active_slot = Some(slot);
        self.swap_counter = self.swap_counter.wrapping_add(1);
        self.close_lid();
        slot
    }

    /// Returns `true` if the shell-open latch is currently set (or lid is currently open).
    #[inline]
    pub const fn is_shell_open_latched(&self) -> bool {
        self.shell_open_latched || matches!(self.lid_state, LidState::Open)
    }

    /// Acknowledges and clears the hardware shell-open latch when the lid is closed
    /// (matches PSX `Getstat` bit 4 semantics: remains `true` while lid is physically open,
    /// returns `true` once after closing and then clears).
    pub fn acknowledge_shell_open(&mut self) -> bool {
        let was_open = self.is_shell_open_latched();
        if self.lid_state != LidState::Open {
            self.shell_open_latched = false;
        }
        was_open
    }

    #[inline]
    pub const fn lid_state(&self) -> LidState {
        self.lid_state
    }

    #[inline]
    pub const fn is_lid_open(&self) -> bool {
        matches!(self.lid_state, LidState::Open)
    }

    #[inline]
    pub const fn has_disc(&self) -> bool {
        matches!(self.lid_state, LidState::ClosedWithDisc) && self.active_slot.is_some()
    }

    #[inline]
    pub const fn active_slot(&self) -> Option<usize> {
        self.active_slot
    }

    #[inline]
    pub fn disc_count(&self) -> usize {
        self.discs.len()
    }

    #[inline]
    pub const fn swap_counter(&self) -> u32 {
        self.swap_counter
    }

    /// Returns an immutable reference to the currently selected disc (only when lid is closed).
    pub fn active_disc(&self) -> Result<&dyn CdImage, CdError> {
        if self.lid_state == LidState::Open {
            return Err(CdError::LidOpen);
        }
        let slot = self.active_slot.ok_or(CdError::NoDisc)?;
        self.discs
            .get(slot)
            .map(|b| b.as_ref())
            .ok_or(CdError::NoDisc)
    }

    /// Returns a mutable reference to the currently selected disc (only when lid is closed).
    pub fn active_disc_mut(&mut self) -> Result<&mut (dyn CdImage + 'static), CdError> {
        if self.lid_state == LidState::Open {
            return Err(CdError::LidOpen);
        }
        let slot = self.active_slot.ok_or(CdError::NoDisc)?;
        self.discs
            .get_mut(slot)
            .map(|b| b.as_mut())
            .ok_or(CdError::NoDisc)
    }

    /// Reads a raw 2352-byte sector from the active disc (enforcing lid/presence state).
    pub fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        self.active_disc_mut()?.read_sector_2352(lba, out)
    }

    /// Reads 2048 bytes of user data from the active disc (enforcing lid/presence state).
    pub fn read_sector_data(
        &mut self,
        lba: u32,
        out: &mut [u8; USER_DATA_SIZE],
    ) -> Result<(), CdError> {
        self.active_disc_mut()?.read_sector_data(lba, out)
    }

    /// Reads 96 bytes of subchannel data from the active disc (enforcing lid/presence state).
    pub fn read_sector_subchannel(
        &mut self,
        lba: u32,
        out: &mut [u8; SUBCHANNEL_SIZE],
    ) -> Result<(), CdError> {
        self.active_disc_mut()?.read_sector_subchannel(lba, out)
    }

    /// Captures a deterministic SaveState snapshot of tray state and active disc identity.
    pub fn save_snapshot(&self) -> TraySnapshot {
        let active_fingerprint = self
            .active_slot
            .and_then(|s| self.discs.get(s))
            .map(|d| d.disc_fingerprint());
        TraySnapshot {
            lid_state: self.lid_state,
            active_slot: self.active_slot,
            disc_count: self.discs.len(),
            shell_open_latched: self.shell_open_latched,
            swap_counter: self.swap_counter,
            active_fingerprint,
        }
    }

    /// Restores tray lid/slot/latch state from a [`TraySnapshot`] against currently loaded discs.
    pub fn restore_snapshot(&mut self, snap: &TraySnapshot) -> Result<(), CdError> {
        if let Some(slot) = snap.active_slot {
            if slot >= self.discs.len() {
                return Err(CdError::InvalidSlot {
                    slot,
                    count: self.discs.len(),
                });
            }
        }
        self.active_slot = snap.active_slot;
        self.lid_state = snap.lid_state;
        self.shell_open_latched = snap.shell_open_latched;
        self.swap_counter = snap.swap_counter;
        Ok(())
    }
}
