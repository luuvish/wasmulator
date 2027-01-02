// SPDX-License-Identifier: MIT
//! Optical track sheets (`.cue`, `.gdi`, `.m3u`), Table of Contents, and raw `.iso`/`.bin` images.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::BlockStorage;

use crate::error::CdError;
use crate::hash::Sha256;
use crate::msf::{
    Msf, MODE2_FORM2_DATA_SIZE, MODE2_RAW_SIZE, RAW_SECTOR_SIZE, RAW_SECTOR_WITH_SUB_SIZE,
    SUBCHANNEL_SIZE, USER_DATA_SIZE,
};
use crate::sector::{
    self, has_sync, synthesize_pregap_sector, synthesize_sector_from_2048,
    synthesize_sector_from_2324, synthesize_sector_from_2336,
};
use crate::CdImage;

/// Track data/audio encoding mode for CD-ROM and GD-ROM tracks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrackMode {
    /// Red Book CD-DA audio (2352 bytes/sector, 16-bit stereo PCM @ 44.1 kHz).
    Audio,
    /// Yellow Book Mode 1 cooked user data (2048 bytes/sector).
    Mode1_2048,
    /// Yellow Book Mode 1 raw sector (2352 bytes/sector).
    Mode1_2352,
    /// CD-ROM XA Mode 2 Form 1 cooked user data (2048 bytes/sector).
    Mode2_2048,
    /// CD-ROM XA Mode 2 Form 2 payload only (2324 bytes/sector).
    Mode2_2324,
    /// CD-ROM XA Mode 2 headerless sector (2336 bytes/sector).
    Mode2_2336,
    /// CD-ROM XA Mode 2 raw sector (2352 bytes/sector).
    Mode2_2352,
}

impl TrackMode {
    /// Byte size of one sector in this track mode (excluding any external subchannel).
    #[inline]
    pub const fn sector_size(self) -> usize {
        match self {
            Self::Audio | Self::Mode1_2352 | Self::Mode2_2352 => RAW_SECTOR_SIZE,
            Self::Mode1_2048 | Self::Mode2_2048 => USER_DATA_SIZE,
            Self::Mode2_2324 => MODE2_FORM2_DATA_SIZE,
            Self::Mode2_2336 => MODE2_RAW_SIZE,
        }
    }

    /// Returns `true` if this is a Red Book audio track.
    #[inline]
    pub const fn is_audio(self) -> bool {
        matches!(self, Self::Audio)
    }

    /// Returns `true` if this is a data track.
    #[inline]
    pub const fn is_data(self) -> bool {
        !self.is_audio()
    }

    /// Default Q-subchannel control nibble (`0x00` for audio, `0x04` for data).
    #[inline]
    pub const fn default_control(self) -> u8 {
        if self.is_audio() {
            0x00
        } else {
            0x04
        }
    }

    /// Parses a `.cue` `TRACK` mode token (e.g. `AUDIO`, `MODE1/2048`, `MODE2/2352`).
    pub fn parse_cue_mode(token: &str) -> Result<Self, CdError> {
        match token.to_ascii_uppercase().as_str() {
            "AUDIO" => Ok(Self::Audio),
            "MODE1/2048" => Ok(Self::Mode1_2048),
            "MODE1/2352" => Ok(Self::Mode1_2352),
            "MODE2/2048" => Ok(Self::Mode2_2048),
            "MODE2/2324" => Ok(Self::Mode2_2324),
            "MODE2/2336" => Ok(Self::Mode2_2336),
            "MODE2/2352" => Ok(Self::Mode2_2352),
            other => Err(CdError::InvalidFormat(format!(
                "unsupported CUE track mode: {other}"
            ))),
        }
    }
}

fn default_track_session() -> u8 {
    1
}

/// Resolved physical and logical layout of one track in a [`DiscToc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackDescriptor {
    /// Track number (`1..=99`).
    pub number: u8,
    /// 1-based optical session number (`1` for single-session / low-density, `2+` for multi-session
    /// MIL-CD or GD-ROM high-density).
    #[serde(default = "default_track_session")]
    pub session: u8,
    /// Sector encoding mode.
    pub mode: TrackMode,
    /// First disc LBA belonging to this track (`INDEX 00` if present, else `INDEX 01`).
    pub start_lba: u32,
    /// Nominal TOC start LBA (`INDEX 01`).
    pub index1_lba: u32,
    /// Exclusive end disc LBA for this track (including any postgap).
    pub end_lba: u32,
    /// Virtual synthesized pregap length in sectors (NOT stored in backing file).
    pub virtual_pregap: u32,
    /// In-file pregap length in sectors (stored in backing file before `INDEX 01`).
    pub file_pregap: u32,
    /// Number of sectors backed by storage (before any trailing virtual postgap).
    pub backed_sectors: u32,
    /// Index of the backing file/storage stream (`0` for single-file / CHD / ISO).
    pub file_index: usize,
    /// Byte offset inside backing file `file_index` for sector `start_lba + virtual_pregap`.
    pub file_byte_offset: u64,
    /// Additional subchannel bytes stored per sector in backing storage (`0` or `96`).
    pub subchannel_size: usize,
    /// Byte stride per sector in backing storage (`mode.sector_size() + subchannel_size` or CHD unit).
    pub sector_stride: usize,
    /// When `true` on an `Audio` track, swap each 16-bit PCM sample from big-endian to little-endian.
    pub swap_audio_bytes: bool,
    /// Q-subchannel control nibble (bit 2 = data, bit 0 = pre-emphasis, bit 1 = DCP, bit 3 = 4ch).
    pub control: u8,
}

impl TrackDescriptor {
    /// Absolute MSF of `INDEX 01` (used for TOC responses such as PSX `GetTD`).
    #[inline]
    pub const fn index1_msf(&self) -> Msf {
        Msf::from_lba(self.index1_lba)
    }

    /// Length of this track in disc sectors (`end_lba - start_lba`).
    #[inline]
    pub const fn length_sectors(&self) -> u32 {
        self.end_lba.saturating_sub(self.start_lba)
    }
}

/// Complete Table of Contents for a CD-ROM or GD-ROM disc.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscToc {
    /// Ordered list of tracks (sorted by ascending track number / `start_lba`).
    pub tracks: Vec<TrackDescriptor>,
    /// Total addressable sectors on the disc (lead-out LBA).
    pub total_sectors: u32,
}

impl DiscToc {
    /// Creates a single-track TOC covering `0..total_sectors`.
    pub fn single_track(mode: TrackMode, total_sectors: u32, subchannel_size: usize) -> Self {
        let sector_stride = mode.sector_size() + subchannel_size;
        let track = TrackDescriptor {
            number: 1,
            session: 1,
            mode,
            start_lba: 0,
            index1_lba: 0,
            end_lba: total_sectors,
            virtual_pregap: 0,
            file_pregap: 0,
            backed_sectors: total_sectors,
            file_index: 0,
            file_byte_offset: 0,
            subchannel_size,
            sector_stride,
            swap_audio_bytes: false,
            control: mode.default_control(),
        };
        Self {
            tracks: vec![track],
            total_sectors,
        }
    }

    /// Slice of all tracks on the disc.
    #[inline]
    pub fn tracks(&self) -> &[TrackDescriptor] {
        &self.tracks
    }

    /// First track number (typically `1`).
    #[inline]
    pub fn first_track(&self) -> u8 {
        self.tracks.first().map(|t| t.number).unwrap_or(1)
    }

    /// Last track number.
    #[inline]
    pub fn last_track(&self) -> u8 {
        self.tracks.last().map(|t| t.number).unwrap_or(0)
    }

    /// Looks up a track by 1-based track number.
    pub fn track(&self, number: u8) -> Option<&TrackDescriptor> {
        self.tracks.iter().find(|t| t.number == number)
    }

    /// Finds the track containing disc `lba` (`start_lba <= lba < end_lba`).
    pub fn track_at_lba(&self, lba: u32) -> Option<&TrackDescriptor> {
        let idx = self.tracks.partition_point(|t| t.start_lba <= lba);
        if idx == 0 {
            return None;
        }
        let candidate = &self.tracks[idx - 1];
        if lba < candidate.end_lba {
            Some(candidate)
        } else {
            None
        }
    }

    /// Lead-out LBA (equal to `total_sectors`).
    #[inline]
    pub const fn lead_out_lba(&self) -> u32 {
        self.total_sectors
    }

    /// Lead-out absolute MSF (`Msf::from_lba(total_sectors)`).
    #[inline]
    pub const fn lead_out_msf(&self) -> Msf {
        Msf::from_lba(self.total_sectors)
    }

    /// Total number of optical sessions present in this TOC (`1` if single-session, `>= 2` for
    /// multi-session MIL-CD or GD-ROM high-density discs).
    pub fn session_count(&self) -> u8 {
        self.tracks
            .iter()
            .map(|t| t.session.max(1))
            .max()
            .unwrap_or(1)
    }

    /// Returns the first track belonging to 1-based `session`, if present.
    pub fn first_track_of_session(&self, session: u8) -> Option<&TrackDescriptor> {
        self.tracks.iter().find(|t| t.session == session)
    }
}

// ============================================================================
// .cue Sheet Parser
// ============================================================================

/// Backing file type declared by a `.cue` `FILE` directive.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CueFileType {
    Binary,
    Motorola,
    Wave,
    Other,
}

/// Parsed track entry inside a [`CueFile`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueTrack {
    pub number: u8,
    pub mode: TrackMode,
    /// Optional virtual `PREGAP` length in sectors (not present in file).
    pub pregap: Option<u32>,
    /// Optional virtual `POSTGAP` length in sectors (not present in file).
    pub postgap: Option<u32>,
    /// Parsed `INDEX nn MM:SS:FF` entries as `(index_num, file_relative_lba)`.
    pub indices: Vec<(u8, u32)>,
    /// Additional Q-subchannel control flags (`FLAGS PRE`, `DCP`, `4CH`).
    pub flags: u8,
}

impl CueTrack {
    /// Returns the file-relative sector offset of `INDEX 00`, if declared.
    pub fn index00(&self) -> Option<u32> {
        self.indices.iter().find(|(n, _)| *n == 0).map(|(_, l)| *l)
    }

    /// Returns the file-relative sector offset of `INDEX 01`, if declared.
    pub fn index01(&self) -> Option<u32> {
        self.indices.iter().find(|(n, _)| *n == 1).map(|(_, l)| *l)
    }
}

/// Parsed `FILE` section inside a [`CueSheet`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueFile {
    pub filename: String,
    pub file_type: CueFileType,
    pub tracks: Vec<CueTrack>,
}

/// Parsed `.cue` sheet (independent of backing file lengths).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueSheet {
    pub files: Vec<CueFile>,
}

/// Tokenizes a single `.cue` or `.gdi` line, respecting double-quoted strings.
fn tokenize_sheet_line(line: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_ascii_whitespace() {
            chars.next();
            continue;
        }
        if ch == '"' {
            chars.next();
            let mut s = String::new();
            for c in chars.by_ref() {
                if c == '"' {
                    break;
                }
                s.push(c);
            }
            tokens.push(s);
        } else {
            let mut s = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_ascii_whitespace() {
                    break;
                }
                s.push(c);
                chars.next();
            }
            tokens.push(s);
        }
    }
    tokens
}

/// Parses a clean-room `.cue` sheet string into a [`CueSheet`].
pub fn parse_cue(text: &str) -> Result<CueSheet, CdError> {
    let cleaned = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut files: Vec<CueFile> = Vec::new();

    for (line_idx, raw_line) in cleaned.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let tokens = tokenize_sheet_line(line);
        if tokens.is_empty() {
            continue;
        }
        let cmd = tokens[0].to_ascii_uppercase();
        match cmd.as_str() {
            "REM" | "CATALOG" | "ISRC" | "TITLE" | "PERFORMER" | "SONGWRITER" | "CDTEXTFILE" => {
                // Metadata/comment lines are ignored cleanly.
            }
            "FILE" => {
                if tokens.len() < 3 {
                    return Err(CdError::InvalidFormat(format!(
                        "CUE line {line_no}: malformed FILE directive"
                    )));
                }
                let filename = tokens[1].clone();
                let file_type = match tokens[2].to_ascii_uppercase().as_str() {
                    "BINARY" => CueFileType::Binary,
                    "MOTOROLA" => CueFileType::Motorola,
                    "WAVE" => CueFileType::Wave,
                    _ => CueFileType::Other,
                };
                files.push(CueFile {
                    filename,
                    file_type,
                    tracks: Vec::new(),
                });
            }
            "TRACK" => {
                let current_file = files.last_mut().ok_or_else(|| {
                    CdError::InvalidFormat(format!("CUE line {line_no}: TRACK before FILE"))
                })?;
                if tokens.len() < 3 {
                    return Err(CdError::InvalidFormat(format!(
                        "CUE line {line_no}: malformed TRACK directive"
                    )));
                }
                let number: u8 = tokens[1].parse().map_err(|_| {
                    CdError::InvalidFormat(format!(
                        "CUE line {line_no}: invalid track number '{}'",
                        tokens[1]
                    ))
                })?;
                if number == 0 || number > 99 {
                    return Err(CdError::InvalidTrack(number));
                }
                let mode = TrackMode::parse_cue_mode(&tokens[2])?;
                current_file.tracks.push(CueTrack {
                    number,
                    mode,
                    pregap: None,
                    postgap: None,
                    indices: Vec::new(),
                    flags: mode.default_control(),
                });
            }
            "INDEX" => {
                let track = files
                    .last_mut()
                    .and_then(|f| f.tracks.last_mut())
                    .ok_or_else(|| {
                        CdError::InvalidFormat(format!("CUE line {line_no}: INDEX before TRACK"))
                    })?;
                if tokens.len() < 3 {
                    return Err(CdError::InvalidFormat(format!(
                        "CUE line {line_no}: malformed INDEX directive"
                    )));
                }
                let idx_num: u8 = tokens[1].parse().map_err(|_| {
                    CdError::InvalidFormat(format!(
                        "CUE line {line_no}: invalid INDEX number '{}'",
                        tokens[1]
                    ))
                })?;
                let msf = Msf::parse_str(&tokens[2]).map_err(|_| {
                    CdError::InvalidFormat(format!(
                        "CUE line {line_no}: invalid INDEX MSF '{}'",
                        tokens[2]
                    ))
                })?;
                track.indices.push((idx_num, msf.to_relative_lba()));
            }
            "PREGAP" => {
                let track = files
                    .last_mut()
                    .and_then(|f| f.tracks.last_mut())
                    .ok_or_else(|| {
                        CdError::InvalidFormat(format!("CUE line {line_no}: PREGAP before TRACK"))
                    })?;
                if tokens.len() < 2 {
                    return Err(CdError::InvalidFormat(format!(
                        "CUE line {line_no}: malformed PREGAP directive"
                    )));
                }
                let msf = Msf::parse_str(&tokens[1]).map_err(|_| {
                    CdError::InvalidFormat(format!(
                        "CUE line {line_no}: invalid PREGAP MSF '{}'",
                        tokens[1]
                    ))
                })?;
                track.pregap = Some(msf.to_relative_lba());
            }
            "POSTGAP" => {
                let track = files
                    .last_mut()
                    .and_then(|f| f.tracks.last_mut())
                    .ok_or_else(|| {
                        CdError::InvalidFormat(format!("CUE line {line_no}: POSTGAP before TRACK"))
                    })?;
                if tokens.len() < 2 {
                    return Err(CdError::InvalidFormat(format!(
                        "CUE line {line_no}: malformed POSTGAP directive"
                    )));
                }
                let msf = Msf::parse_str(&tokens[1]).map_err(|_| {
                    CdError::InvalidFormat(format!(
                        "CUE line {line_no}: invalid POSTGAP MSF '{}'",
                        tokens[1]
                    ))
                })?;
                track.postgap = Some(msf.to_relative_lba());
            }
            "FLAGS" => {
                if let Some(track) = files.last_mut().and_then(|f| f.tracks.last_mut()) {
                    for flag in &tokens[1..] {
                        match flag.to_ascii_uppercase().as_str() {
                            "PRE" => track.flags |= 0x01,
                            "DCP" => track.flags |= 0x02,
                            "4CH" => track.flags |= 0x08,
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                // Unknown extension directives are skipped gracefully.
            }
        }
    }

    let total_tracks: usize = files.iter().map(|f| f.tracks.len()).sum();
    if files.is_empty() || total_tracks == 0 {
        return Err(CdError::InvalidFormat(String::from(
            "CUE sheet contains no tracks",
        )));
    }

    Ok(CueSheet { files })
}

impl CueSheet {
    /// Returns the ordered list of referenced backing filenames.
    pub fn filenames(&self) -> Vec<&str> {
        self.files.iter().map(|f| f.filename.as_str()).collect()
    }

    /// Resolves this `.cue` sheet against the byte lengths of its backing files
    /// (with optional per-file initial header offsets, e.g. `44` for WAV files).
    pub fn resolve_toc_with_offsets(
        &self,
        file_lengths: &[u64],
        file_data_offsets: &[u64],
    ) -> Result<DiscToc, CdError> {
        if file_lengths.len() != self.files.len() || file_data_offsets.len() != self.files.len() {
            return Err(CdError::InvalidFormat(format!(
                "CUE file count mismatch: sheet lists {} files, got {}",
                self.files.len(),
                file_lengths.len()
            )));
        }

        let mut tracks_out = Vec::new();
        let mut disc_lba = 0u32;

        for (file_idx, cue_file) in self.files.iter().enumerate() {
            let file_len = file_lengths[file_idx];
            let base_offset = file_data_offsets[file_idx];
            if base_offset > file_len {
                return Err(CdError::InvalidFormat(format!(
                    "CUE backing file '{}' smaller than header offset",
                    cue_file.filename
                )));
            }
            let payload_len = file_len - base_offset;
            let swap_audio = cue_file.file_type == CueFileType::Motorola;

            let n = cue_file.tracks.len();
            // Compute each track's file-relative start sector (INDEX 00 if present, else INDEX 01).
            let mut track_file_starts: Vec<u32> = Vec::with_capacity(n);
            let mut track_index1_file: Vec<u32> = Vec::with_capacity(n);
            for t in &cue_file.tracks {
                let idx1 = t.index01().ok_or_else(|| {
                    CdError::InvalidFormat(format!(
                        "CUE track {:02} missing required INDEX 01",
                        t.number
                    ))
                })?;
                let start = t.index00().unwrap_or(idx1);
                if start > idx1 {
                    return Err(CdError::InvalidFormat(format!(
                        "CUE track {:02} has INDEX 00 after INDEX 01",
                        t.number
                    )));
                }
                track_file_starts.push(start);
                track_index1_file.push(idx1);
            }

            let mut running_byte_offset = base_offset;
            for i in 0..n {
                let t = &cue_file.tracks[i];
                let sector_size = t.mode.sector_size();
                let start_file_sec = track_file_starts[i];
                let idx1_file_sec = track_index1_file[i];
                let file_pregap = idx1_file_sec - start_file_sec;
                let virtual_pregap = t.pregap.unwrap_or(0);
                let postgap = t.postgap.unwrap_or(0);

                if i == 0 && start_file_sec > 0 {
                    running_byte_offset = base_offset
                        .checked_add(start_file_sec as u64 * sector_size as u64)
                        .ok_or_else(|| {
                            CdError::InvalidFormat(String::from("CUE byte offset overflow"))
                        })?;
                }

                let backed_sectors = if i + 1 < n {
                    let next_start = track_file_starts[i + 1];
                    if next_start < start_file_sec {
                        return Err(CdError::InvalidFormat(format!(
                            "CUE track {:02} index precedes track {:02}",
                            cue_file.tracks[i + 1].number,
                            t.number
                        )));
                    }
                    next_start - start_file_sec
                } else {
                    let remaining_bytes =
                        (base_offset + payload_len).saturating_sub(running_byte_offset);
                    (remaining_bytes / sector_size as u64) as u32
                };

                let start_lba = disc_lba;
                let index1_lba = start_lba
                    .saturating_add(virtual_pregap)
                    .saturating_add(file_pregap);
                let end_lba = start_lba
                    .saturating_add(virtual_pregap)
                    .saturating_add(backed_sectors)
                    .saturating_add(postgap);

                tracks_out.push(TrackDescriptor {
                    number: t.number,
                    session: 1,
                    mode: t.mode,
                    start_lba,
                    index1_lba,
                    end_lba,
                    virtual_pregap,
                    file_pregap,
                    backed_sectors,
                    file_index: file_idx,
                    file_byte_offset: running_byte_offset,
                    subchannel_size: 0,
                    sector_stride: sector_size,
                    swap_audio_bytes: swap_audio && t.mode.is_audio(),
                    control: t.flags,
                });

                running_byte_offset =
                    running_byte_offset.saturating_add(backed_sectors as u64 * sector_size as u64);
                disc_lba = end_lba;
            }
        }

        Ok(DiscToc {
            tracks: tracks_out,
            total_sectors: disc_lba,
        })
    }

    /// Resolves this `.cue` sheet against raw backing file byte lengths (offset 0 per file).
    pub fn resolve_toc(&self, file_lengths: &[u64]) -> Result<DiscToc, CdError> {
        let offsets = vec![0u64; file_lengths.len()];
        self.resolve_toc_with_offsets(file_lengths, &offsets)
    }
}

// ============================================================================
// .gdi Parser (Dreamcast GD-ROM Reuse)
// ============================================================================

/// Single track entry parsed from a Dreamcast `.gdi` sheet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdiTrack {
    pub number: u8,
    pub start_lba: u32,
    pub control: u8,
    pub sector_size: usize,
    pub filename: String,
    pub file_offset: u64,
}

/// Parsed Dreamcast `.gdi` multi-track sheet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdiSheet {
    pub tracks: Vec<GdiTrack>,
}

/// Parses a Dreamcast `.gdi` track table.
pub fn parse_gdi(text: &str) -> Result<GdiSheet, CdError> {
    let cleaned = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut non_empty = cleaned.lines().map(str::trim).filter(|l| !l.is_empty());

    let count_line = non_empty
        .next()
        .ok_or_else(|| CdError::InvalidFormat(String::from("empty GDI sheet")))?;
    let declared_count: usize = count_line
        .parse()
        .map_err(|_| CdError::InvalidFormat(format!("invalid GDI track count: '{count_line}'")))?;
    if declared_count == 0 || declared_count > 99 {
        return Err(CdError::InvalidFormat(format!(
            "invalid GDI track count: {declared_count}"
        )));
    }

    let mut tracks = Vec::with_capacity(declared_count);
    for line in non_empty {
        let tokens = tokenize_sheet_line(line);
        if tokens.len() < 6 {
            return Err(CdError::InvalidFormat(format!(
                "malformed GDI track line: '{line}'"
            )));
        }
        let number: u8 = tokens[0].parse().map_err(|_| {
            CdError::InvalidFormat(format!("invalid GDI track number '{}'", tokens[0]))
        })?;
        let start_lba: u32 = tokens[1].parse().map_err(|_| {
            CdError::InvalidFormat(format!("invalid GDI start LBA '{}'", tokens[1]))
        })?;
        let control: u8 = tokens[2]
            .parse()
            .map_err(|_| CdError::InvalidFormat(format!("invalid GDI control '{}'", tokens[2])))?;
        let sector_size: usize = tokens[3].parse().map_err(|_| {
            CdError::InvalidFormat(format!("invalid GDI sector size '{}'", tokens[3]))
        })?;
        let filename = tokens[4].clone();
        let file_offset: u64 = tokens[5]
            .parse()
            .map_err(|_| CdError::InvalidFormat(format!("invalid GDI offset '{}'", tokens[5])))?;

        if sector_size != 2048 && sector_size != 2336 && sector_size != 2352 {
            return Err(CdError::InvalidFormat(format!(
                "unsupported GDI sector size {sector_size}"
            )));
        }
        tracks.push(GdiTrack {
            number,
            start_lba,
            control,
            sector_size,
            filename,
            file_offset,
        });
    }

    if tracks.len() != declared_count {
        return Err(CdError::InvalidFormat(format!(
            "GDI declared {declared_count} tracks, found {}",
            tracks.len()
        )));
    }

    Ok(GdiSheet { tracks })
}

impl GdiSheet {
    /// Returns the ordered filenames referenced by each GDI track.
    pub fn filenames(&self) -> Vec<&str> {
        self.tracks.iter().map(|t| t.filename.as_str()).collect()
    }

    /// Resolves this `.gdi` sheet into a [`DiscToc`] using one backing length per track.
    pub fn resolve_toc(&self, file_lengths: &[u64]) -> Result<DiscToc, CdError> {
        if file_lengths.len() != self.tracks.len() {
            return Err(CdError::InvalidFormat(format!(
                "GDI file count mismatch: sheet lists {} tracks, got {}",
                self.tracks.len(),
                file_lengths.len()
            )));
        }

        let mut tracks_out = Vec::with_capacity(self.tracks.len());
        let mut max_end_lba = 0u32;

        for (idx, t) in self.tracks.iter().enumerate() {
            let file_len = file_lengths[idx];
            if t.file_offset > file_len {
                return Err(CdError::InvalidFormat(format!(
                    "GDI track {:02} file offset exceeds file length",
                    t.number
                )));
            }
            let avail = file_len - t.file_offset;
            let backed_sectors = (avail / t.sector_size as u64) as u32;
            let is_data = (t.control & 0x04) != 0;
            let mode = match (is_data, t.sector_size) {
                (false, 2352) => TrackMode::Audio,
                (true, 2048) => TrackMode::Mode1_2048,
                (true, 2336) => TrackMode::Mode2_2336,
                (true, 2352) => TrackMode::Mode1_2352,
                _ => {
                    return Err(CdError::InvalidFormat(format!(
                        "unsupported GDI track {:02} control={} size={}",
                        t.number, t.control, t.sector_size
                    )));
                }
            };
            let end_lba = t.start_lba.saturating_add(backed_sectors);
            if end_lba > max_end_lba {
                max_end_lba = end_lba;
            }
            tracks_out.push(TrackDescriptor {
                number: t.number,
                session: if t.start_lba >= 45_000 { 2 } else { 1 },
                mode,
                start_lba: t.start_lba,
                index1_lba: t.start_lba,
                end_lba,
                virtual_pregap: 0,
                file_pregap: 0,
                backed_sectors,
                file_index: idx,
                file_byte_offset: t.file_offset,
                subchannel_size: 0,
                sector_stride: t.sector_size,
                swap_audio_bytes: false,
                control: t.control,
            });
        }

        tracks_out.sort_by_key(|t| t.start_lba);
        Ok(DiscToc {
            tracks: tracks_out,
            total_sectors: max_end_lba,
        })
    }
}

// ============================================================================
// .m3u Multi-Disc Playlist Parser
// ============================================================================

/// Parsed `.m3u` multi-disc playlist.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct M3uPlaylist {
    /// Ordered disc entry paths/identifiers.
    pub entries: Vec<String>,
}

/// Parses an `.m3u` multi-disc playlist, ignoring blank lines and `#` comments.
pub fn parse_m3u(text: &str) -> M3uPlaylist {
    let cleaned = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let entries = cleaned
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(ToString::to_string)
        .collect();
    M3uPlaylist { entries }
}

// ============================================================================
// Raw .iso / .bin Auto-Detection & Image Readers
// ============================================================================

/// Detects WAV `"data"` chunk byte offset if `storage` starts with a RIFF WAVE header.
fn detect_wav_data_offset(storage: &mut dyn BlockStorage) -> u64 {
    let len = storage.len();
    if len < 44 {
        return 0;
    }
    let mut header = [0u8; 12];
    if storage.read_exact_at(0, &mut header).is_err() {
        return 0;
    }
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return 0;
    }
    let mut pos = 12u64;
    let mut chunk_hdr = [0u8; 8];
    while pos + 8 <= len {
        if storage.read_exact_at(pos, &mut chunk_hdr).is_err() {
            break;
        }
        let chunk_len =
            u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]) as u64;
        if &chunk_hdr[0..4] == b"data" {
            return pos + 8;
        }
        pos = pos
            .saturating_add(8)
            .saturating_add(chunk_len + (chunk_len & 1));
    }
    0
}

/// Auto-detects `(TrackMode, subchannel_size)` for a raw `.iso`, `.bin`, or `.img` [`BlockStorage`].
pub fn detect_raw_track_mode(
    storage: &mut dyn BlockStorage,
) -> Result<(TrackMode, usize), CdError> {
    let len = storage.len();
    if len < USER_DATA_SIZE as u64 {
        return Err(CdError::InvalidFormat(format!(
            "raw disc image too small ({len} bytes)"
        )));
    }

    // 1. Check 2352-byte raw sync pattern at LBA 0 or LBA 16.
    let mut raw_probe = [0u8; RAW_SECTOR_SIZE];
    if len >= RAW_SECTOR_SIZE as u64
        && storage.read_exact_at(0, &mut raw_probe).is_ok()
        && has_sync(&raw_probe)
    {
        // Distinguish 2352 vs 2448 (+96 subchannel) by checking sector 1 sync offset.
        if len >= (RAW_SECTOR_WITH_SUB_SIZE * 2) as u64
            && len.is_multiple_of(RAW_SECTOR_WITH_SUB_SIZE as u64)
        {
            let mut next_sync = [0u8; 12];
            if storage
                .read_exact_at(RAW_SECTOR_WITH_SUB_SIZE as u64, &mut next_sync)
                .is_ok()
                && next_sync == sector::CD_SYNC_PATTERN
            {
                let mode = if raw_probe[15] == 1 {
                    TrackMode::Mode1_2352
                } else {
                    TrackMode::Mode2_2352
                };
                return Ok((mode, SUBCHANNEL_SIZE));
            }
        }
        let mode = if raw_probe[15] == 1 {
            TrackMode::Mode1_2352
        } else {
            TrackMode::Mode2_2352
        };
        return Ok((mode, 0));
    }

    // Check LBA 16 for 2352-byte raw sync (some images have zeroed LBA 0..15).
    let lba16_raw_off = 16u64 * RAW_SECTOR_SIZE as u64;
    if len >= lba16_raw_off + RAW_SECTOR_SIZE as u64
        && storage.read_exact_at(lba16_raw_off, &mut raw_probe).is_ok()
        && has_sync(&raw_probe)
    {
        let mode = if raw_probe[15] == 1 {
            TrackMode::Mode1_2352
        } else {
            TrackMode::Mode2_2352
        };
        return Ok((mode, 0));
    }

    // 2. Check ISO9660 Primary Volume Descriptor ("\x01CD001") at LBA 16 for cooked 2048-byte `.iso`.
    let lba16_iso_off = 16u64 * USER_DATA_SIZE as u64;
    if len >= lba16_iso_off + 6 {
        let mut pvd_sig = [0u8; 6];
        if storage.read_exact_at(lba16_iso_off, &mut pvd_sig).is_ok() && &pvd_sig == b"\x01CD001" {
            return Ok((TrackMode::Mode1_2048, 0));
        }
    }

    // 3. Check 2336-byte headerless Mode 2 ISO9660 PVD at LBA 16 (+8 subheader).
    let lba16_m2_off = 16u64 * MODE2_RAW_SIZE as u64 + 8;
    if len.is_multiple_of(MODE2_RAW_SIZE as u64) && len >= lba16_m2_off + 6 {
        let mut pvd_sig = [0u8; 6];
        if storage.read_exact_at(lba16_m2_off, &mut pvd_sig).is_ok() && &pvd_sig == b"\x01CD001" {
            return Ok((TrackMode::Mode2_2336, 0));
        }
    }

    // 4. Probe Mega-CD / Sega CD cooked 2048-byte boot-sector header ("SEGADISCSYSTEM" /
    //    "SEGABOOTDISC") at byte 0 BEFORE falling back to `% 2352` length divisibility, so
    //    non-ISO9660 Mega-CD `.iso` images sized to a multiple of `lcm(2352, 2048) = 301,056`
    //    bytes are not misdetected as `Mode2_2352`.
    if len.is_multiple_of(USER_DATA_SIZE as u64) && len >= 16 {
        let mut hdr = [0u8; 16];
        if storage.read_exact_at(0, &mut hdr).is_ok()
            && (hdr.starts_with(b"SEGADISCSYSTEM")
                || hdr.starts_with(b"SEGABOOTDISC")
                || hdr.starts_with(b"SEGADATADISC")
                || hdr.starts_with(b"SEGADISC"))
        {
            return Ok((TrackMode::Mode1_2048, 0));
        }
    }

    // 5. Fallback to exact file-length divisibility.
    if len.is_multiple_of(RAW_SECTOR_SIZE as u64) {
        Ok((TrackMode::Mode2_2352, 0))
    } else if len.is_multiple_of(USER_DATA_SIZE as u64) {
        Ok((TrackMode::Mode1_2048, 0))
    } else if len.is_multiple_of(MODE2_RAW_SIZE as u64) {
        Ok((TrackMode::Mode2_2336, 0))
    } else if len.is_multiple_of(RAW_SECTOR_WITH_SUB_SIZE as u64) {
        Ok((TrackMode::Mode2_2352, SUBCHANNEL_SIZE))
    } else {
        Err(CdError::InvalidFormat(format!(
            "cannot detect sector geometry for raw image of length {len}"
        )))
    }
}

/// Helper that reads one raw 2352-byte sector from `storage` according to `track` at disc `lba`.
pub(crate) fn read_track_sector_from_storage(
    storage: &mut dyn BlockStorage,
    track: &TrackDescriptor,
    lba: u32,
    out: &mut [u8; RAW_SECTOR_SIZE],
) -> Result<(), CdError> {
    let rel = lba.saturating_sub(track.start_lba);
    if rel < track.virtual_pregap {
        synthesize_pregap_sector(lba, track.mode, out);
        return Ok(());
    }
    let backed_idx = rel - track.virtual_pregap;
    if backed_idx >= track.backed_sectors {
        // Virtual postgap.
        synthesize_pregap_sector(lba, track.mode, out);
        return Ok(());
    }

    let offset = track
        .file_byte_offset
        .checked_add(backed_idx as u64 * track.sector_stride as u64)
        .ok_or_else(|| CdError::InvalidFormat(String::from("sector file offset overflow")))?;

    match track.mode {
        TrackMode::Audio => {
            storage.read_exact_at(offset, out)?;
            if track.swap_audio_bytes {
                for pair in out.chunks_exact_mut(2) {
                    pair.swap(0, 1);
                }
            }
        }
        TrackMode::Mode1_2352 | TrackMode::Mode2_2352 => {
            storage.read_exact_at(offset, out)?;
        }
        TrackMode::Mode1_2048 | TrackMode::Mode2_2048 => {
            let mut data = [0u8; USER_DATA_SIZE];
            storage.read_exact_at(offset, &mut data)?;
            synthesize_sector_from_2048(lba, &data, track.mode, out);
        }
        TrackMode::Mode2_2336 => {
            let mut data = [0u8; MODE2_RAW_SIZE];
            storage.read_exact_at(offset, &mut data)?;
            synthesize_sector_from_2336(lba, &data, out);
        }
        TrackMode::Mode2_2324 => {
            let mut data = [0u8; MODE2_FORM2_DATA_SIZE];
            storage.read_exact_at(offset, &mut data)?;
            synthesize_sector_from_2324(lba, &data, out);
        }
    }
    Ok(())
}

/// Computes a deterministic 32-byte SHA-256 fingerprint over TOC + boot sectors (0, 16, 17).
pub(crate) fn compute_disc_fingerprint<I: CdImage + ?Sized>(
    disc: &mut I,
    extra_tag: &[u8],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"WASMULATOR-CD-FP-V1");
    hasher.update(extra_tag);
    let toc = disc.toc().clone();
    hasher.update(&toc.total_sectors.to_le_bytes());
    hasher.update(&(toc.tracks.len() as u32).to_le_bytes());
    for t in &toc.tracks {
        hasher.update(&[t.number, t.control, t.mode as u8]);
        hasher.update(&t.start_lba.to_le_bytes());
        hasher.update(&t.index1_lba.to_le_bytes());
        hasher.update(&t.end_lba.to_le_bytes());
    }
    let mut sec = [0u8; RAW_SECTOR_SIZE];
    for probe_lba in [0u32, 16, 17] {
        if probe_lba < toc.total_sectors && disc.read_sector_2352(probe_lba, &mut sec).is_ok() {
            hasher.update(&probe_lba.to_le_bytes());
            hasher.update(&sec);
        }
    }
    hasher.finalize()
}

/// Single-file raw `.iso` / `.bin` disc image backed by a synchronous [`BlockStorage`].
pub struct RawCdImage<S: BlockStorage> {
    storage: S,
    toc: DiscToc,
    fingerprint: [u8; 32],
}

impl<S: BlockStorage> RawCdImage<S> {
    /// Opens a raw `.iso` or `.bin` image, auto-detecting sector size and track mode.
    pub fn open_auto(mut storage: S) -> Result<Self, CdError> {
        let (mode, subchannel_size) = detect_raw_track_mode(&mut storage)?;
        Self::open_with_mode(storage, mode, subchannel_size)
    }

    /// Opens a raw image with an explicit [`TrackMode`] and external subchannel size (`0` or `96`).
    pub fn open_with_mode(
        storage: S,
        mode: TrackMode,
        subchannel_size: usize,
    ) -> Result<Self, CdError> {
        let stride = mode.sector_size() + subchannel_size;
        let total_sectors = (storage.len() / stride as u64) as u32;
        if total_sectors == 0 {
            return Err(CdError::InvalidFormat(String::from(
                "raw disc image has zero complete sectors",
            )));
        }
        let toc = DiscToc::single_track(mode, total_sectors, subchannel_size);
        let mut img = Self {
            storage,
            toc,
            fingerprint: [0u8; 32],
        };
        img.fingerprint = compute_disc_fingerprint(&mut img, b"RAW");
        Ok(img)
    }

    /// Returns a reference to the underlying storage.
    #[inline]
    pub fn storage(&self) -> &S {
        &self.storage
    }

    /// Consumes this image and returns its underlying storage.
    #[inline]
    pub fn into_inner(self) -> S {
        self.storage
    }
}

impl<S: BlockStorage> CdImage for RawCdImage<S> {
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        if lba >= self.toc.total_sectors {
            return Err(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            });
        }
        let track = self
            .toc
            .track_at_lba(lba)
            .ok_or(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            })?
            .clone();
        read_track_sector_from_storage(&mut self.storage, &track, lba, out)
    }

    fn read_sector_subchannel(
        &mut self,
        lba: u32,
        out: &mut [u8; SUBCHANNEL_SIZE],
    ) -> Result<(), CdError> {
        let track = self
            .toc
            .track_at_lba(lba)
            .ok_or(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            })?
            .clone();
        if track.subchannel_size == SUBCHANNEL_SIZE {
            let rel = lba - track.start_lba;
            if rel >= track.virtual_pregap && (rel - track.virtual_pregap) < track.backed_sectors {
                let backed_idx = rel - track.virtual_pregap;
                let off = track.file_byte_offset
                    + backed_idx as u64 * track.sector_stride as u64
                    + track.mode.sector_size() as u64;
                self.storage.read_exact_at(off, out)?;
                return Ok(());
            }
        }
        out.fill(0);
        Ok(())
    }

    #[inline]
    fn toc(&self) -> &DiscToc {
        &self.toc
    }

    #[inline]
    fn disc_fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
}

/// Multi-track / multi-file `.cue` or `.gdi` disc image backed by synchronous [`BlockStorage`]s.
pub struct CueCdImage {
    files: Vec<Box<dyn BlockStorage>>,
    toc: DiscToc,
    fingerprint: [u8; 32],
}

impl CueCdImage {
    /// Opens a parsed `.cue` sheet paired with its backing files in sheet `FILE` order.
    pub fn open_cue(
        sheet: &CueSheet,
        mut files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<Self, CdError> {
        let lengths: Vec<u64> = files.iter().map(|f| f.len()).collect();
        let offsets: Vec<u64> = sheet
            .files
            .iter()
            .zip(files.iter_mut())
            .map(|(cf, storage)| {
                if cf.file_type == CueFileType::Wave {
                    detect_wav_data_offset(storage.as_mut())
                } else {
                    0
                }
            })
            .collect();
        let toc = sheet.resolve_toc_with_offsets(&lengths, &offsets)?;
        let mut img = Self {
            files,
            toc,
            fingerprint: [0u8; 32],
        };
        img.fingerprint = compute_disc_fingerprint(&mut img, b"CUE");
        Ok(img)
    }

    /// Parses `.cue` text and opens the image with the supplied backing files.
    pub fn open_cue_str(
        cue_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<Self, CdError> {
        let sheet = parse_cue(cue_text)?;
        Self::open_cue(&sheet, files)
    }

    /// Opens a parsed Dreamcast `.gdi` sheet paired with its per-track backing files.
    pub fn open_gdi(sheet: &GdiSheet, files: Vec<Box<dyn BlockStorage>>) -> Result<Self, CdError> {
        let lengths: Vec<u64> = files.iter().map(|f| f.len()).collect();
        let toc = sheet.resolve_toc(&lengths)?;
        let mut img = Self {
            files,
            toc,
            fingerprint: [0u8; 32],
        };
        img.fingerprint = compute_disc_fingerprint(&mut img, b"GDI");
        Ok(img)
    }

    /// Parses `.gdi` text and opens the image with the supplied per-track backing files.
    pub fn open_gdi_str(
        gdi_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<Self, CdError> {
        let sheet = parse_gdi(gdi_text)?;
        Self::open_gdi(&sheet, files)
    }
}

impl CdImage for CueCdImage {
    fn read_sector_2352(
        &mut self,
        lba: u32,
        out: &mut [u8; RAW_SECTOR_SIZE],
    ) -> Result<(), CdError> {
        if lba >= self.toc.total_sectors {
            return Err(CdError::OutOfBounds {
                lba,
                total_sectors: self.toc.total_sectors,
            });
        }
        let Some(track) = self.toc.track_at_lba(lba).cloned() else {
            // Unbacked gap (e.g. Dreamcast GD-ROM area between low-density and LBA 45000).
            out.fill(0);
            return Ok(());
        };
        let storage = self
            .files
            .get_mut(track.file_index)
            .ok_or_else(|| CdError::InvalidFormat(String::from("track file index out of range")))?;
        read_track_sector_from_storage(storage.as_mut(), &track, lba, out)
    }

    #[inline]
    fn toc(&self) -> &DiscToc {
        &self.toc
    }

    #[inline]
    fn disc_fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
}
