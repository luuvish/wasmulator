// SPDX-License-Identifier: MIT
//! Deterministic `WMOV` binary RLE input movie container and bidirectional JSONL converter.

use std::fmt;

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InputFrame, SystemId, INPUT_FRAME_BYTES};

/// 4-byte movie container magic (`0x57, 0x4D, 0x4F, 0x56`).
pub const WMOV_MAGIC: [u8; 4] = *b"WMOV";
/// Current `WMOV` binary container version.
pub const WMOV_FORMAT_VERSION: u16 = 1;
/// Exact fixed `WMOV` binary header size in bytes.
pub const WMOV_HEADER_LEN: usize = 120;
/// Flag bit 0: container embeds an initial `.wstate` snapshot before the RLE stream.
pub const WMOV_FLAG_HAS_INITIAL_STATE: u16 = 1 << 0;
/// Flag bit 1: active cheats were enabled during recording (`cheat_table_hash` populated).
pub const WMOV_FLAG_HAS_CHEATS: u16 = 1 << 1;

/// Errors produced when encoding, decoding, or converting `.wmov` / `.wmov.jsonl` files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MovieError {
    InvalidMagic,
    UnsupportedVersion(u16),
    UnknownSystemId(u16),
    TruncatedData,
    FrameCountMismatch { header: u64, decoded: u64 },
    InvalidRunLength,
    JsonlError(String),
    InvalidHex(String),
}

impl fmt::Display for MovieError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid WMOV movie magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported WMOV version {v}"),
            Self::UnknownSystemId(id) => write!(f, "unknown system id {id} in WMOV"),
            Self::TruncatedData => f.write_str("truncated WMOV binary stream"),
            Self::FrameCountMismatch { header, decoded } => {
                write!(
                    f,
                    "WMOV frame count mismatch: header={header}, decoded={decoded}"
                )
            }
            Self::InvalidRunLength => f.write_str("WMOV contains zero-length RLE run"),
            Self::JsonlError(msg) => write!(f, "WMOV JSONL parse error: {msg}"),
            Self::InvalidHex(msg) => write!(f, "WMOV hex decode error: {msg}"),
        }
    }
}

impl std::error::Error for MovieError {}

/// Parsed 120-byte `WMOV` binary header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WmovHeader {
    pub version: u16,
    pub flags: u16,
    pub system_id: SystemId,
    pub media_fingerprint: [u8; 32],
    pub firmware_fingerprint: [u8; 32],
    pub cheat_table_hash: [u8; 32],
    pub total_frames: u64,
    pub initial_state_len: u32,
}

impl WmovHeader {
    pub fn new(system_id: SystemId, media_fingerprint: [u8; 32]) -> Self {
        Self {
            version: WMOV_FORMAT_VERSION,
            flags: 0,
            system_id,
            media_fingerprint,
            firmware_fingerprint: [0u8; 32],
            cheat_table_hash: [0u8; 32],
            total_frames: 0,
            initial_state_len: 0,
        }
    }

    pub fn to_bytes(&self) -> [u8; WMOV_HEADER_LEN] {
        let mut out = [0u8; WMOV_HEADER_LEN];
        out[0..4].copy_from_slice(&WMOV_MAGIC);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..10].copy_from_slice(&(self.system_id as u16).to_le_bytes());
        out[10..12].copy_from_slice(&0u16.to_le_bytes());
        out[12..44].copy_from_slice(&self.media_fingerprint);
        out[44..76].copy_from_slice(&self.firmware_fingerprint);
        out[76..108].copy_from_slice(&self.cheat_table_hash);
        out[108..116].copy_from_slice(&self.total_frames.to_le_bytes());
        out[116..120].copy_from_slice(&self.initial_state_len.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, MovieError> {
        if raw.len() < WMOV_HEADER_LEN {
            return Err(MovieError::TruncatedData);
        }
        if raw[0..4] != WMOV_MAGIC {
            return Err(MovieError::InvalidMagic);
        }
        let version = u16::from_le_bytes([raw[4], raw[5]]);
        if version != WMOV_FORMAT_VERSION {
            return Err(MovieError::UnsupportedVersion(version));
        }
        let flags = u16::from_le_bytes([raw[6], raw[7]]);
        let raw_sys = u16::from_le_bytes([raw[8], raw[9]]);
        let system_id = SystemId::from_u16(raw_sys).ok_or(MovieError::UnknownSystemId(raw_sys))?;
        let mut media_fingerprint = [0u8; 32];
        let mut firmware_fingerprint = [0u8; 32];
        let mut cheat_table_hash = [0u8; 32];
        media_fingerprint.copy_from_slice(&raw[12..44]);
        firmware_fingerprint.copy_from_slice(&raw[44..76]);
        cheat_table_hash.copy_from_slice(&raw[76..108]);
        let total_frames = u64::from_le_bytes(raw[108..116].try_into().unwrap());
        let initial_state_len = u32::from_le_bytes(raw[116..120].try_into().unwrap());
        Ok(Self {
            version,
            flags,
            system_id,
            media_fingerprint,
            firmware_fingerprint,
            cheat_table_hash,
            total_frames,
            initial_state_len,
        })
    }
}

/// Consecutive run of `count` identical [`InputFrame`]s inside a [`WmovMovie`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WmovRun {
    pub count: u32,
    pub input: InputFrame,
}

/// Deterministic input movie supporting RLE binary encoding/decoding and JSONL interop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WmovMovie {
    pub header: WmovHeader,
    pub initial_state: Option<Vec<u8>>,
    pub runs: Vec<WmovRun>,
}

impl WmovMovie {
    pub fn new(system_id: SystemId, media_fingerprint: [u8; 32]) -> Self {
        Self {
            header: WmovHeader::new(system_id, media_fingerprint),
            initial_state: None,
            runs: Vec::new(),
        }
    }

    /// Attaches an initial `.wstate` snapshot to start playback from mid-game instead of cold reset.
    pub fn set_initial_state(&mut self, wstate_bytes: Vec<u8>) {
        self.header.initial_state_len = wstate_bytes.len() as u32;
        if wstate_bytes.is_empty() {
            self.header.flags &= !WMOV_FLAG_HAS_INITIAL_STATE;
            self.initial_state = None;
        } else {
            self.header.flags |= WMOV_FLAG_HAS_INITIAL_STATE;
            self.initial_state = Some(wstate_bytes);
        }
    }

    /// Sets the active cheat table SHA-256 fingerprint in the header.
    pub fn set_cheat_hash(&mut self, hash: [u8; 32]) {
        self.header.cheat_table_hash = hash;
        if hash == [0u8; 32] {
            self.header.flags &= !WMOV_FLAG_HAS_CHEATS;
        } else {
            self.header.flags |= WMOV_FLAG_HAS_CHEATS;
        }
    }

    /// Appends one frame's [`InputFrame`], coalescing consecutive identical frames into RLE runs.
    pub fn push_frame(&mut self, input: InputFrame) {
        self.push_run(1, input);
    }

    /// Appends `count` consecutive frames of `input`.
    pub fn push_run(&mut self, count: u32, input: InputFrame) {
        if count == 0 {
            return;
        }
        if let Some(last) = self.runs.last_mut() {
            if last.input == input {
                if let Some(sum) = last.count.checked_add(count) {
                    last.count = sum;
                    self.header.total_frames += count as u64;
                    return;
                }
            }
        }
        self.runs.push(WmovRun { count, input });
        self.header.total_frames += count as u64;
    }

    #[inline]
    pub const fn total_frames(&self) -> u64 {
        self.header.total_frames
    }

    /// Returns the [`InputFrame`] at 0-based `frame_index`, or `None` if past the end.
    pub fn frame_at(&self, frame_index: u64) -> Option<InputFrame> {
        let mut cursor = 0u64;
        for run in &self.runs {
            let end = cursor + run.count as u64;
            if frame_index < end {
                return Some(run.input);
            }
            cursor = end;
        }
        None
    }

    /// Encodes the movie into the compact `WMOV` binary format (120-byte header + optional initial
    /// `.wstate` + 64-byte delta-mask RLE runs).
    pub fn encode(&self) -> Result<Vec<u8>, MovieError> {
        let mut header = self.header;
        let init_slice = self.initial_state.as_deref().unwrap_or(&[]);
        header.initial_state_len =
            u32::try_from(init_slice.len()).map_err(|_| MovieError::TruncatedData)?;
        if !init_slice.is_empty() {
            header.flags |= WMOV_FLAG_HAS_INITIAL_STATE;
        } else {
            header.flags &= !WMOV_FLAG_HAS_INITIAL_STATE;
        }
        header.total_frames = self.runs.iter().map(|r| r.count as u64).sum();

        let mut out = Vec::with_capacity(WMOV_HEADER_LEN + init_slice.len() + self.runs.len() * 16);
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(init_slice);

        let mut prev_bytes = [0u8; INPUT_FRAME_BYTES];
        for run in &self.runs {
            if run.count == 0 {
                return Err(MovieError::InvalidRunLength);
            }
            let curr_bytes = run.input.to_bytes();
            let mut mask = 0u64;
            for i in 0..INPUT_FRAME_BYTES {
                if curr_bytes[i] != prev_bytes[i] {
                    mask |= 1u64 << i;
                }
            }
            out.extend_from_slice(&run.count.to_le_bytes());
            out.extend_from_slice(&mask.to_le_bytes());
            let mut m = mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                out.push(curr_bytes[idx]);
                m &= m - 1;
            }
            prev_bytes = curr_bytes;
        }

        Ok(out)
    }

    /// Decodes a `WMOV` binary container.
    pub fn decode(bytes: &[u8]) -> Result<Self, MovieError> {
        let header = WmovHeader::from_bytes(bytes)?;
        let init_len = header.initial_state_len as usize;
        let stream_start = WMOV_HEADER_LEN
            .checked_add(init_len)
            .ok_or(MovieError::TruncatedData)?;
        if stream_start > bytes.len() {
            return Err(MovieError::TruncatedData);
        }

        let initial_state = if init_len > 0 {
            Some(bytes[WMOV_HEADER_LEN..stream_start].to_vec())
        } else {
            None
        };

        let mut cursor = stream_start;
        let mut prev_bytes = [0u8; INPUT_FRAME_BYTES];
        let mut runs = Vec::new();
        let mut decoded_frames = 0u64;

        while cursor < bytes.len() {
            if cursor + 12 > bytes.len() {
                return Err(MovieError::TruncatedData);
            }
            let count = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
            let mask = u64::from_le_bytes(bytes[cursor + 4..cursor + 12].try_into().unwrap());
            cursor += 12;
            if count == 0 {
                return Err(MovieError::InvalidRunLength);
            }
            let changed_bytes = mask.count_ones() as usize;
            if cursor + changed_bytes > bytes.len() {
                return Err(MovieError::TruncatedData);
            }
            let mut curr_bytes = prev_bytes;
            let mut m = mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                curr_bytes[idx] = bytes[cursor];
                cursor += 1;
                m &= m - 1;
            }
            runs.push(WmovRun {
                count,
                input: InputFrame::from_bytes(&curr_bytes),
            });
            decoded_frames = decoded_frames.saturating_add(count as u64);
            prev_bytes = curr_bytes;
        }

        if decoded_frames != header.total_frames {
            return Err(MovieError::FrameCountMismatch {
                header: header.total_frames,
                decoded: decoded_frames,
            });
        }

        Ok(Self {
            header,
            initial_state,
            runs,
        })
    }
}

/// Stateful O(1)-per-frame playback cursor for a [`WmovMovie`].
#[derive(Clone, Debug)]
pub struct WmovPlayer {
    movie: WmovMovie,
    run_idx: usize,
    run_offset: u32,
    current_frame: u64,
}

impl WmovPlayer {
    pub fn new(movie: WmovMovie) -> Self {
        Self {
            movie,
            run_idx: 0,
            run_offset: 0,
            current_frame: 0,
        }
    }

    pub fn reset(&mut self) {
        self.run_idx = 0;
        self.run_offset = 0;
        self.current_frame = 0;
    }

    #[inline]
    pub const fn current_frame(&self) -> u64 {
        self.current_frame
    }

    #[inline]
    pub const fn total_frames(&self) -> u64 {
        self.movie.header.total_frames
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.current_frame >= self.movie.header.total_frames
    }

    #[inline]
    pub fn movie(&self) -> &WmovMovie {
        &self.movie
    }

    /// Returns the next frame's [`InputFrame`] and advances the cursor, or `None` when finished.
    pub fn next_frame(&mut self) -> Option<InputFrame> {
        let run = *self.movie.runs.get(self.run_idx)?;
        let input = run.input;
        self.run_offset += 1;
        self.current_frame += 1;
        if self.run_offset >= run.count {
            self.run_idx += 1;
            self.run_offset = 0;
        }
        Some(input)
    }
}

#[derive(Serialize, Deserialize)]
struct JsonlHeaderLine {
    #[serde(rename = "type")]
    kind: String,
    version: u16,
    system: String,
    media_fingerprint: String,
    firmware_fingerprint: String,
    cheat_table_hash: String,
    total_frames: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    initial_state_hex: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct JsonlRunLine {
    frame: u64,
    #[serde(default = "default_repeat")]
    repeat: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pad0: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pad1: u32,
    #[serde(default, skip_serializing_if = "is_zero_axes")]
    pad0_axes: [i16; 4],
    #[serde(default, skip_serializing_if = "is_zero_axes")]
    pad1_axes: [i16; 4],
    #[serde(default, skip_serializing_if = "is_zero_i16")]
    pointer_x: i16,
    #[serde(default, skip_serializing_if = "is_zero_i16")]
    pointer_y: i16,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pointer_buttons: u8,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    pointer_flags: u8,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    mic_level: u8,
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    mic_flags: u8,
    #[serde(default, skip_serializing_if = "is_zero_matrix")]
    keyboard_matrix: [u8; 16],
    #[serde(default, skip_serializing_if = "is_zero_u8")]
    keyboard_layout: u8,
    #[serde(default, skip_serializing_if = "is_zero_u16")]
    system_flags: u16,
}

fn default_repeat() -> u32 {
    1
}
fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}
fn is_zero_u16(v: &u16) -> bool {
    *v == 0
}
fn is_zero_i16(v: &i16) -> bool {
    *v == 0
}
fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}
fn is_zero_axes(v: &[i16; 4]) -> bool {
    *v == [0; 4]
}
fn is_zero_matrix(v: &[u8; 16]) -> bool {
    *v == [0; 16]
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn hex_to_bytes(hex: &str) -> Result<Vec<u8>, MovieError> {
    let hex = hex.trim();
    if !hex.len().is_multiple_of(2) {
        return Err(MovieError::InvalidHex(String::from("odd hex length")));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let raw = hex.as_bytes();
    for pair in raw.chunks_exact(2) {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_to_32(hex: &str) -> Result<[u8; 32], MovieError> {
    let v = hex_to_bytes(hex)?;
    v.try_into()
        .map_err(|_| MovieError::InvalidHex(String::from("expected 64-char SHA-256 hex")))
}

fn hex_nibble(b: u8) -> Result<u8, MovieError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(MovieError::InvalidHex(format!(
            "invalid hex byte 0x{b:02x}"
        ))),
    }
}

/// Exports a [`WmovMovie`] into human-editable frame-indexed JSON Lines (`.wmov.jsonl`).
pub fn export_jsonl(movie: &WmovMovie) -> Result<String, MovieError> {
    let mut out = String::new();
    let hdr = JsonlHeaderLine {
        kind: String::from("header"),
        version: movie.header.version,
        system: movie.header.system_id.as_str().to_string(),
        media_fingerprint: bytes_to_hex(&movie.header.media_fingerprint),
        firmware_fingerprint: bytes_to_hex(&movie.header.firmware_fingerprint),
        cheat_table_hash: bytes_to_hex(&movie.header.cheat_table_hash),
        total_frames: movie.header.total_frames,
        initial_state_hex: movie.initial_state.as_deref().map(bytes_to_hex),
    };
    out.push_str(&serde_json::to_string(&hdr).map_err(|e| MovieError::JsonlError(e.to_string()))?);
    out.push('\n');

    let mut frame = 0u64;
    for run in &movie.runs {
        let line = JsonlRunLine {
            frame,
            repeat: run.count,
            pad0: run.input.pad0_buttons,
            pad1: run.input.pad1_buttons,
            pad0_axes: run.input.pad0_axes,
            pad1_axes: run.input.pad1_axes,
            pointer_x: run.input.pointer_x,
            pointer_y: run.input.pointer_y,
            pointer_buttons: run.input.pointer_buttons,
            pointer_flags: run.input.pointer_flags,
            mic_level: run.input.mic_level,
            mic_flags: run.input.mic_flags,
            keyboard_matrix: run.input.keyboard_matrix,
            keyboard_layout: run.input.keyboard_layout,
            system_flags: run.input.system_flags,
        };
        out.push_str(
            &serde_json::to_string(&line).map_err(|e| MovieError::JsonlError(e.to_string()))?,
        );
        out.push('\n');
        frame += run.count as u64;
    }

    Ok(out)
}

/// Imports a human-editable `.wmov.jsonl` document back into a binary-ready [`WmovMovie`].
pub fn import_jsonl(text: &str) -> Result<WmovMovie, MovieError> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let first = lines
        .next()
        .ok_or_else(|| MovieError::JsonlError(String::from("missing header line")))?;
    let hdr: JsonlHeaderLine =
        serde_json::from_str(first).map_err(|e| MovieError::JsonlError(e.to_string()))?;
    if hdr.kind != "header" {
        return Err(MovieError::JsonlError(String::from(
            "first line must have type='header'",
        )));
    }
    if hdr.version != WMOV_FORMAT_VERSION {
        return Err(MovieError::UnsupportedVersion(hdr.version));
    }
    let system_id = SystemId::from_slug(&hdr.system)
        .ok_or_else(|| MovieError::JsonlError(format!("unknown system '{}'", hdr.system)))?;

    let mut movie = WmovMovie::new(system_id, hex_to_32(&hdr.media_fingerprint)?);
    movie.header.firmware_fingerprint = hex_to_32(&hdr.firmware_fingerprint)?;
    movie.set_cheat_hash(hex_to_32(&hdr.cheat_table_hash)?);
    if let Some(hex_state) = hdr.initial_state_hex {
        movie.set_initial_state(hex_to_bytes(&hex_state)?);
    }

    let mut expected_frame = 0u64;
    for raw_line in lines {
        let row: JsonlRunLine =
            serde_json::from_str(raw_line).map_err(|e| MovieError::JsonlError(e.to_string()))?;
        if row.repeat == 0 {
            return Err(MovieError::InvalidRunLength);
        }
        if row.frame < expected_frame {
            return Err(MovieError::JsonlError(format!(
                "overlapping frame {} (expected >= {})",
                row.frame, expected_frame
            )));
        }
        if row.frame > expected_frame {
            // Fill explicit gaps with neutral input frames for ergonomic hand-authored scripts.
            let mut gap = row.frame - expected_frame;
            while gap > 0 {
                let chunk = gap.min(u32::MAX as u64) as u32;
                movie.push_run(chunk, InputFrame::neutral());
                gap -= chunk as u64;
            }
            expected_frame = row.frame;
        }
        let mut input = InputFrame::neutral();
        input.pad0_buttons = row.pad0;
        input.pad1_buttons = row.pad1;
        input.pad0_axes = row.pad0_axes;
        input.pad1_axes = row.pad1_axes;
        input.pointer_x = row.pointer_x;
        input.pointer_y = row.pointer_y;
        input.pointer_buttons = row.pointer_buttons;
        input.pointer_flags = row.pointer_flags;
        input.mic_level = row.mic_level;
        input.mic_flags = row.mic_flags;
        input.keyboard_matrix = row.keyboard_matrix;
        input.keyboard_layout = row.keyboard_layout;
        input.system_flags = row.system_flags;

        movie.push_run(row.repeat, input);
        expected_frame += row.repeat as u64;
    }

    if hdr.total_frames > movie.total_frames() {
        let mut pad = hdr.total_frames - movie.total_frames();
        while pad > 0 {
            let chunk = pad.min(u32::MAX as u64) as u32;
            movie.push_run(chunk, InputFrame::neutral());
            pad -= chunk as u64;
        }
    }

    Ok(movie)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::button_bits;

    #[test]
    fn wmov_binary_and_jsonl_round_trip() {
        let mut movie = WmovMovie::new(SystemId::Nes, [0x12u8; 32]);
        movie.set_initial_state(vec![0x57, 0x4D, 0x4C, 0x54]);
        movie.set_cheat_hash([0x34u8; 32]);

        movie.push_run(60, InputFrame::neutral());
        let mut jump = InputFrame::neutral();
        jump.pad0_buttons = button_bits::A | button_bits::RIGHT;
        movie.push_run(15, jump);
        let mut p2 = InputFrame::neutral();
        p2.pad1_buttons = button_bits::START;
        p2.pointer_x = -12;
        p2.pointer_y = 44;
        movie.push_frame(p2);

        let bin = movie.encode().unwrap();
        let decoded = WmovMovie::decode(&bin).unwrap();
        assert_eq!(decoded, movie);

        let jsonl = export_jsonl(&movie).unwrap();
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.encode().unwrap(), bin);

        let mut player = WmovPlayer::new(decoded);
        assert_eq!(player.total_frames(), 76);
        for i in 0..76 {
            let f = player.next_frame().unwrap();
            if i < 60 {
                assert_eq!(f, InputFrame::neutral());
            } else if i < 75 {
                assert_eq!(f, jump);
            } else {
                assert_eq!(f, p2);
            }
        }
        assert!(player.is_finished());
        assert!(player.next_frame().is_none());
    }
}
