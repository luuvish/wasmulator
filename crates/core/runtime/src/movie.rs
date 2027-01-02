// SPDX-License-Identifier: MIT
//! Deterministic `WMOV` binary RLE input movie container and bidirectional JSONL converter.

use std::fmt;

use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use wasmulator_core_api::{InputFrame, SystemId, INPUT_FRAME_BYTES, INPUT_FRAME_V1_BYTES};

/// 4-byte movie container magic (`0x57, 0x4D, 0x4F, 0x56`).
pub const WMOV_MAGIC: [u8; 4] = *b"WMOV";
/// Legacy `WMOV` v1 binary container version (64-byte 2P `InputFrame` entries).
pub const WMOV_FORMAT_VERSION_V1: u16 = 1;
/// Current `WMOV` binary container version (128-byte 4P `InputFrame` entries).
pub const WMOV_FORMAT_VERSION: u16 = 2;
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
        if version != WMOV_FORMAT_VERSION_V1 && version != WMOV_FORMAT_VERSION {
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

    /// Encodes the movie into the compact `WMOV` v2 binary format (120-byte header with
    /// `version = 2` + optional initial `.wstate` + 128-byte delta-mask RLE runs:
    /// `[count: u32 LE][mask: u128 LE][changed bytes in ascending bit index 0..128]`).
    pub fn encode(&self) -> Result<Vec<u8>, MovieError> {
        let mut header = self.header;
        header.version = WMOV_FORMAT_VERSION;
        let init_slice = self.initial_state.as_deref().unwrap_or(&[]);
        header.initial_state_len =
            u32::try_from(init_slice.len()).map_err(|_| MovieError::TruncatedData)?;
        if !init_slice.is_empty() {
            header.flags |= WMOV_FLAG_HAS_INITIAL_STATE;
        } else {
            header.flags &= !WMOV_FLAG_HAS_INITIAL_STATE;
        }
        header.total_frames = self.runs.iter().map(|r| r.count as u64).sum();

        let mut out = Vec::with_capacity(WMOV_HEADER_LEN + init_slice.len() + self.runs.len() * 24);
        out.extend_from_slice(&header.to_bytes());
        out.extend_from_slice(init_slice);

        let mut prev_bytes = [0u8; INPUT_FRAME_BYTES];
        for run in &self.runs {
            if run.count == 0 {
                return Err(MovieError::InvalidRunLength);
            }
            let curr_bytes = run.input.to_bytes();
            let mut mask = 0u128;
            for i in 0..INPUT_FRAME_BYTES {
                if curr_bytes[i] != prev_bytes[i] {
                    mask |= 1u128 << i;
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

    /// Alias for [`Self::encode`]: emits a `WMOV` v2 binary container with 128-byte frames.
    #[inline]
    pub fn to_bytes(&self) -> Result<Vec<u8>, MovieError> {
        self.encode()
    }

    /// Decodes a `WMOV` binary container, supporting both legacy v1 (`version == 1`, 64-byte
    /// frames upgraded via [`InputFrame::from_v1_bytes`]) and v2 (`version == 2`, 128-byte frames).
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
        let mut runs = Vec::new();
        let mut decoded_frames = 0u64;

        match header.version {
            WMOV_FORMAT_VERSION_V1 => {
                let mut prev_bytes = [0u8; INPUT_FRAME_V1_BYTES];
                while cursor < bytes.len() {
                    if cursor + 12 > bytes.len() {
                        return Err(MovieError::TruncatedData);
                    }
                    let count = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
                    let mask =
                        u64::from_le_bytes(bytes[cursor + 4..cursor + 12].try_into().unwrap());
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
                        input: InputFrame::from_v1_bytes(&curr_bytes),
                    });
                    decoded_frames = decoded_frames.saturating_add(count as u64);
                    prev_bytes = curr_bytes;
                }
            }
            WMOV_FORMAT_VERSION => {
                let mut prev_bytes = [0u8; INPUT_FRAME_BYTES];
                while cursor < bytes.len() {
                    if cursor + 20 > bytes.len() {
                        return Err(MovieError::TruncatedData);
                    }
                    let count = u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
                    let mask =
                        u128::from_le_bytes(bytes[cursor + 4..cursor + 20].try_into().unwrap());
                    cursor += 20;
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
            }
            other => return Err(MovieError::UnsupportedVersion(other)),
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

    /// Alias for [`Self::decode`]: decodes both `WMOV` v1 (64B) and v2 (128B) containers.
    #[inline]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MovieError> {
        Self::decode(bytes)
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

mod serde_axes_v1_or_v2 {
    use super::*;

    pub fn serialize<S>(axes: &[i16; 6], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        axes.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[i16; 6], D::Error>
    where
        D: Deserializer<'de>,
    {
        struct AxesVisitor;

        impl<'de> Visitor<'de> for AxesVisitor {
            type Value = [i16; 6];

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an array of 4 or 6 signed 16-bit axis values")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut out = [0i16; 6];
                let mut count = 0usize;
                while let Some(v) = seq.next_element::<i16>()? {
                    if count >= 6 {
                        return Err(de::Error::invalid_length(count + 1, &self));
                    }
                    out[count] = v;
                    count += 1;
                }
                if count != 4 && count != 6 {
                    return Err(de::Error::invalid_length(count, &self));
                }
                Ok(out)
            }
        }

        deserializer.deserialize_seq(AxesVisitor)
    }
}

#[derive(Serialize, Deserialize)]
struct JsonlRunLine {
    frame: u64,
    #[serde(default = "default_repeat")]
    repeat: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32", alias = "pad0_buttons")]
    pad0: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32", alias = "pad1_buttons")]
    pad1: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32", alias = "pad2_buttons")]
    pad2: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32", alias = "pad3_buttons")]
    pad3: u32,
    #[serde(
        default,
        skip_serializing_if = "is_zero_axes",
        with = "serde_axes_v1_or_v2"
    )]
    pad0_axes: [i16; 6],
    #[serde(
        default,
        skip_serializing_if = "is_zero_axes",
        with = "serde_axes_v1_or_v2"
    )]
    pad1_axes: [i16; 6],
    #[serde(
        default,
        skip_serializing_if = "is_zero_axes",
        with = "serde_axes_v1_or_v2"
    )]
    pad2_axes: [i16; 6],
    #[serde(
        default,
        skip_serializing_if = "is_zero_axes",
        with = "serde_axes_v1_or_v2"
    )]
    pad3_axes: [i16; 6],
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
fn is_zero_axes(v: &[i16; 6]) -> bool {
    *v == [0; 6]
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
        version: WMOV_FORMAT_VERSION,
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
            pad0: run.input.pad_buttons[0],
            pad1: run.input.pad_buttons[1],
            pad2: run.input.pad_buttons[2],
            pad3: run.input.pad_buttons[3],
            pad0_axes: run.input.pad_axes[0],
            pad1_axes: run.input.pad_axes[1],
            pad2_axes: run.input.pad_axes[2],
            pad3_axes: run.input.pad_axes[3],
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
    if hdr.version != WMOV_FORMAT_VERSION_V1 && hdr.version != WMOV_FORMAT_VERSION {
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
        input.pad_buttons = [row.pad0, row.pad1, row.pad2, row.pad3];
        input.pad_axes = [row.pad0_axes, row.pad1_axes, row.pad2_axes, row.pad3_axes];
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
    use wasmulator_core_api::{button_bits, KeyboardLayout};

    #[test]
    fn wmov_binary_and_jsonl_round_trip() {
        let mut movie = WmovMovie::new(SystemId::Nes, [0x12u8; 32]);
        movie.set_initial_state(vec![0x57, 0x4D, 0x4C, 0x54]);
        movie.set_cheat_hash([0x34u8; 32]);

        movie.push_run(60, InputFrame::neutral());
        let mut jump = InputFrame::neutral();
        jump.pad_buttons[0] = button_bits::A | button_bits::RIGHT | button_bits::L2;
        jump.pad_axes[0] = [1000, -2000, 3000, -4000, 12000, 24000];
        movie.push_run(15, jump);
        let mut p4 = InputFrame::neutral();
        p4.pad_buttons[1] = button_bits::START;
        p4.pad_buttons[2] = button_bits::C_UP | button_bits::Z;
        p4.pad_buttons[3] = button_bits::MODE | button_bits::R3;
        p4.pad_axes[3] = [-500, 500, 100, -100, 32767, -32768];
        p4.pointer_x = -12;
        p4.pointer_y = 44;
        movie.push_frame(p4);

        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);

        let jsonl = export_jsonl(&movie).unwrap();
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        let mut player = WmovPlayer::new(decoded);
        assert_eq!(player.total_frames(), 76);
        for i in 0..76 {
            let f = player.next_frame().unwrap();
            if i < 60 {
                assert_eq!(f, InputFrame::neutral());
            } else if i < 75 {
                assert_eq!(f, jump);
            } else {
                assert_eq!(f, p4);
            }
        }
        assert!(player.is_finished());
        assert!(player.next_frame().is_none());
    }

    #[test]
    fn wmov_v1_binary_and_jsonl_backward_compat() {
        // Construct a genuine WMOV v1 (version = 1, 64B InputFrame, 12B RLE header) binary blob.
        let mut v1_hdr = WmovHeader::new(SystemId::Nds, [0xABu8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 5;

        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::A | button_bits::START).to_le_bytes());
        f1[4..8].copy_from_slice(&button_bits::B.to_le_bytes());
        f1[8..10].copy_from_slice(&(-512i16).to_le_bytes());
        f1[16..18].copy_from_slice(&1024i16.to_le_bytes());
        f1[24..26].copy_from_slice(&128i16.to_le_bytes());
        f1[26..28].copy_from_slice(&96i16.to_le_bytes());
        f1[28] = 1;
        f1[29] = 5;
        f1[30] = 200;
        f1[31] = 1;
        f1[32 + 2] = 0x80;
        f1[48] = 2;
        f1[50..52].copy_from_slice(&0x0042u16.to_le_bytes());

        let mut bin = Vec::new();
        bin.extend_from_slice(&v1_hdr.to_bytes());
        // Run 0: 2 neutral v1 frames (mask = 0)
        bin.extend_from_slice(&2u32.to_le_bytes());
        bin.extend_from_slice(&0u64.to_le_bytes());
        // Run 1: 3 frames of f1
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        bin.extend_from_slice(&3u32.to_le_bytes());
        bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                bin.push(b);
            }
        }

        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded.header.version, WMOV_FORMAT_VERSION_V1);
        assert_eq!(decoded.total_frames(), 5);
        assert_eq!(decoded.frame_at(0), Some(InputFrame::neutral()));
        let expected_f1 = InputFrame::from_v1_bytes(&f1);
        assert_eq!(decoded.frame_at(2), Some(expected_f1));
        assert_eq!(decoded.frame_at(4), Some(expected_f1));
        assert_eq!(expected_f1.pad_buttons[2], 0);
        assert_eq!(expected_f1.pad_buttons[3], 0);
        assert_eq!(expected_f1.pad_axes[0], [-512, 0, 0, 0, 0, 0]);
        assert_eq!(expected_f1.pad_axes[1], [1024, 0, 0, 0, 0, 0]);

        // Re-encoding emits WMOV v2 with identical upgraded frames.
        let v2_bin = decoded.to_bytes().unwrap();
        assert_eq!(
            u16::from_le_bytes([v2_bin[4], v2_bin[5]]),
            WMOV_FORMAT_VERSION
        );
        let decoded_v2 = WmovMovie::from_bytes(&v2_bin).unwrap();
        assert_eq!(decoded_v2.header.version, WMOV_FORMAT_VERSION);
        assert_eq!(decoded_v2.runs, decoded.runs);

        // JSONL v1 compatibility: version=1, `pad0`/`pad1`, `pad0_buttons`/`pad2_buttons` aliases,
        // and 4-element axes zero-padded to 6 elements alongside 6-element axes.
        let jsonl = concat!(
            r#"{"type":"header","version":1,"system":"snes","media_fingerprint":"0000000000000000000000000000000000000000000000000000000000000000","firmware_fingerprint":"0000000000000000000000000000000000000000000000000000000000000000","cheat_table_hash":"0000000000000000000000000000000000000000000000000000000000000000","total_frames":4}"#,
            "\n",
            r#"{"frame":0,"repeat":2,"pad0":16,"pad1":32,"pad0_axes":[10,-20,30,-40]}"#,
            "\n",
            r#"{"frame":2,"repeat":2,"pad0_buttons":2048,"pad2_buttons":8388608,"pad3_buttons":16777216,"pad2_axes":[1,2,3,4,5,6]}"#,
            "\n"
        );
        let imported = import_jsonl(jsonl).unwrap();
        assert_eq!(imported.total_frames(), 4);
        let r0 = imported.frame_at(0).unwrap();
        assert_eq!(r0.pad_buttons, [16, 32, 0, 0]);
        assert_eq!(r0.pad_axes[0], [10, -20, 30, -40, 0, 0]);
        let r2 = imported.frame_at(2).unwrap();
        assert_eq!(r2.pad_buttons, [2048, 0, button_bits::Z, button_bits::MODE]);
        assert_eq!(r2.pad_axes[2], [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_gb() {
        let mut movie = WmovMovie::new(SystemId::Gb, [0x7Au8; 32]);
        movie.push_run(10, InputFrame::neutral());
        let mut press = InputFrame::neutral();
        press.set_button(
            0,
            button_bits::A | button_bits::START | button_bits::RIGHT,
            true,
        );
        movie.push_run(5, press);

        // WMOV v2 binary wire format stores SystemId::Gb == 7 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 7);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Gb);

        // JSONL export/import uses canonical slug `"gb"`.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"gb""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);

        // Legacy WMOV v1 (64B) container with SystemId::Gb = 7 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Gb, [0x7Bu8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::B | button_bits::SELECT).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Gb);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // SystemId::Psx = 8, SystemId::Md = 11, SystemId::Sms = 12, SystemId::X68k = 13,
        // SystemId::Pc98 = 14, SystemId::N64 = 15, SystemId::Dc = 16, SystemId::Saturn = 17,
        // SystemId::NeoGeo = 18, SystemId::Cps = 19, SystemId::Ws = 20, SystemId::Ngp = 21,
        // SystemId::Vb = 22, and SystemId::Sega32x = 30 are active in WMOV headers.
        for (raw_id, expected) in [
            (8u16, SystemId::Psx),
            (11u16, SystemId::Md),
            (12u16, SystemId::Sms),
            (13u16, SystemId::X68k),
            (14u16, SystemId::Pc98),
            (15u16, SystemId::N64),
            (16u16, SystemId::Dc),
            (17u16, SystemId::Saturn),
            (18u16, SystemId::NeoGeo),
            (19u16, SystemId::Cps),
            (20u16, SystemId::Ws),
            (21u16, SystemId::Ngp),
            (22u16, SystemId::Vb),
            (30u16, SystemId::Sega32x),
        ] {
            let mut active_bin = bin.clone();
            active_bin[8..10].copy_from_slice(&raw_id.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&active_bin).unwrap().system_id,
                expected
            );
        }

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_pce() {
        let mut movie = WmovMovie::new(SystemId::Pce, [0x9Au8; 32]);
        movie.push_run(12, InputFrame::neutral());

        // 4P Multitap + 6-button Avenue Pad 6 inputs across all 4 ports.
        let mut multitap = InputFrame::neutral();
        multitap.set_button(
            0,
            button_bits::UP | button_bits::A | button_bits::B | button_bits::START,
            true,
        );
        multitap.set_button(
            1,
            button_bits::RIGHT | button_bits::X | button_bits::Y | button_bits::L | button_bits::R,
            true,
        );
        multitap.set_button(2, button_bits::LEFT | button_bits::SELECT, true);
        multitap.set_button(3, button_bits::DOWN | button_bits::A, true);
        movie.push_run(8, multitap);

        // WMOV v2 binary wire format stores SystemId::Pce == 9 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 9);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Pce);
        assert_eq!(decoded.frame_at(12), Some(multitap));

        // JSONL export/import uses canonical slug `"pce"` and re-encodes identically.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"pce""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        // Legacy WMOV v1 (64B) container with SystemId::Pce = 9 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Pce, [0x9Bu8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 4;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::A | button_bits::START).to_le_bytes());
        f1[4..8].copy_from_slice(&(button_bits::B | button_bits::SELECT).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&4u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Pce);
        assert_eq!(decoded_v1.total_frames(), 4);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));
        assert_eq!(decoded_v1.frame_at(0).unwrap().pad_buttons[2], 0);
        assert_eq!(decoded_v1.frame_at(0).unwrap().pad_buttons[3], 0);

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_x68k() {
        let mut movie = WmovMovie::new(SystemId::X68k, [0x68u8; 32]);
        movie.push_run(10, InputFrame::neutral());

        // Exercise X68000 JIS keyboard matrix + 2P Atari/6-button joypads + relative Bus Mouse.
        let mut x68k_in = InputFrame::neutral();
        x68k_in.set_button(0, button_bits::UP | button_bits::A | button_bits::B, true);
        x68k_in.set_button(
            1,
            button_bits::RIGHT | button_bits::X | button_bits::Y | button_bits::START,
            true,
        );
        x68k_in.keyboard_layout = 1; // JIS
        x68k_in.keyboard_matrix[2] = 0x18;
        x68k_in.pointer_x = -14;
        x68k_in.pointer_y = 22;
        x68k_in.pointer_buttons = 0x03;
        movie.push_run(6, x68k_in);

        // WMOV v2 stores SystemId::X68k == 13 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 13);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::X68k);
        assert_eq!(decoded.frame_at(10), Some(x68k_in));

        // JSONL export/import uses canonical slug `"x68k"` and re-encodes identically.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"x68k""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        // Legacy WMOV v1 (64B) container with SystemId::X68k = 13 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::X68k, [0x69u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::A | button_bits::B).to_le_bytes());
        f1[24..26].copy_from_slice(&(-8i16).to_le_bytes());
        f1[26..28].copy_from_slice(&12i16.to_le_bytes());
        f1[28] = 0x01;
        f1[32 + 1] = 0x40;
        f1[48] = 1; // JIS layout
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::X68k);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_n64() {
        let mut movie = WmovMovie::new(SystemId::N64, [0x64u8; 32]);
        movie.push_run(10, InputFrame::neutral());

        // Exercise 4P N64 inputs (A/B/Z/L/R/Start + C-buttons + octagonal analog sticks).
        let mut n64_in = InputFrame::neutral();
        n64_in.set_button(
            0,
            button_bits::A | button_bits::Z | button_bits::C_UP | button_bits::START,
            true,
        );
        n64_in.set_axis(0, 0, 23_170);
        n64_in.set_axis(0, 1, -23_170);
        n64_in.set_button(
            1,
            button_bits::B | button_bits::C_RIGHT | button_bits::L,
            true,
        );
        n64_in.set_axis(1, 0, -32_768);
        n64_in.set_button(2, button_bits::C_DOWN | button_bits::R, true);
        n64_in.set_axis(2, 1, 32_767);
        n64_in.set_button(3, button_bits::C_LEFT | button_bits::UP, true);
        n64_in.set_axis(3, 0, 16_384);
        movie.push_run(12, n64_in);

        // WMOV v2 stores SystemId::N64 == 15 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 15);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::N64);
        assert_eq!(decoded.frame_at(10), Some(n64_in));

        // JSONL export/import uses canonical slug `"n64"` and re-encodes identically.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"n64""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        // Legacy WMOV v1 (64B) container with SystemId::N64 = 15 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::N64, [0x65u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 4;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::A | button_bits::Z).to_le_bytes());
        f1[8..10].copy_from_slice(&12_000i16.to_le_bytes());
        f1[10..12].copy_from_slice(&(-12_000i16).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&4u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::N64);
        assert_eq!(decoded_v1.total_frames(), 4);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_dc() {
        let mut movie = WmovMovie::new(SystemId::Dc, [0xDCu8; 32]);
        movie.push_run(8, InputFrame::neutral());

        // Exercise 4P Dreamcast Maple inputs (D-Pad + A/B/X/Y/Start + LX/LY + Analog LT/RT triggers).
        let mut dc_in = InputFrame::neutral();
        dc_in.set_button(
            0,
            button_bits::A | button_bits::X | button_bits::START,
            true,
        );
        dc_in.set_axis(0, 0, 20_000); // LX
        dc_in.set_axis(0, 1, -18_000); // LY
        dc_in.set_axis(0, 4, 24_576); // Analog LT trigger
        dc_in.set_axis(0, 5, 32_767); // Analog RT trigger
        dc_in.set_button(
            1,
            button_bits::B | button_bits::Y | button_bits::RIGHT,
            true,
        );
        dc_in.set_axis(1, 4, 16_384);
        dc_in.set_button(2, button_bits::UP | button_bits::A, true);
        dc_in.set_axis(2, 5, 28_000);
        dc_in.set_button(3, button_bits::DOWN | button_bits::B, true);
        dc_in.set_axis(3, 0, -32_768);
        movie.push_run(10, dc_in);

        // WMOV v2 stores SystemId::Dc == 16 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 16);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Dc);
        assert_eq!(decoded.frame_at(8), Some(dc_in));

        // JSONL export/import uses canonical slug `"dc"` and re-encodes identically.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"dc""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        // Legacy WMOV v1 (64B) container with SystemId::Dc = 16 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Dc, [0xDDu8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 4;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::A | button_bits::START).to_le_bytes());
        f1[8..10].copy_from_slice(&14_000i16.to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&4u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Dc);
        assert_eq!(decoded_v1.total_frames(), 4);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_saturn() {
        let mut movie = WmovMovie::new(SystemId::Saturn, [0x5Au8; 32]);
        movie.push_run(8, InputFrame::neutral());

        // Exercise Saturn 13-button Control Pad + 3D Control Pad analog stick & LT/RT triggers.
        let mut sat_in = InputFrame::neutral();
        sat_in.set_button(
            0,
            button_bits::A
                | button_bits::B
                | button_bits::C_RIGHT
                | button_bits::X
                | button_bits::Y
                | button_bits::Z
                | button_bits::L
                | button_bits::R
                | button_bits::START,
            true,
        );
        sat_in.set_axis(0, 0, 16_384);
        sat_in.set_axis(0, 1, -16_384);
        sat_in.set_axis(0, 4, 24_576);
        sat_in.set_axis(0, 5, 32_767);
        movie.push_run(10, sat_in);

        // WMOV v2 stores SystemId::Saturn == 17 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 17);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Saturn);
        assert_eq!(decoded.frame_at(8), Some(sat_in));

        // JSONL export/import uses canonical slug `"saturn"` and re-encodes identically.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"saturn""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_sega32x() {
        let mut movie = WmovMovie::new(SystemId::Sega32x, [0x32u8; 32]);
        movie.push_run(6, InputFrame::neutral());

        // Exercise 32X 6-button pad inputs (A/B/C/X/Y/Z/MODE/START).
        let mut s32x_in = InputFrame::neutral();
        s32x_in.set_button(
            0,
            button_bits::A
                | button_bits::B
                | button_bits::X
                | button_bits::Y
                | button_bits::Z
                | button_bits::MODE
                | button_bits::START,
            true,
        );
        movie.push_run(10, s32x_in);

        // WMOV v2 stores SystemId::Sega32x == 30 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 30);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Sega32x);
        assert_eq!(decoded.frame_at(6), Some(s32x_in));

        // JSONL export/import uses canonical slug `"32x"` and re-encodes identically.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"32x""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_neogeo() {
        let mut movie = WmovMovie::new(SystemId::NeoGeo, [0x18u8; 32]);
        movie.push_run(8, InputFrame::neutral());

        // Exercise 2P Neo Geo arcade inputs (8-way stick + A/B/C/D + Start/Select/Coin/Service/Test).
        let mut ng_in = InputFrame::neutral();
        ng_in.set_button(
            0,
            button_bits::UP
                | button_bits::RIGHT
                | button_bits::A
                | button_bits::B
                | button_bits::X
                | button_bits::Y
                | button_bits::START
                | button_bits::SELECT,
            true,
        );
        ng_in.set_button(
            1,
            button_bits::LEFT | button_bits::A | button_bits::START,
            true,
        );
        movie.push_run(10, ng_in);

        // WMOV v2 stores SystemId::NeoGeo == 18 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 18);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::NeoGeo);
        assert_eq!(decoded.frame_at(8), Some(ng_in));

        // JSONL export/import uses canonical slug `"neogeo"` and accepts `"neo-geo"` alias.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"neogeo""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        let alias_jsonl = jsonl.replacen(r#""system":"neogeo""#, r#""system":"neo-geo""#, 1);
        assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);

        // Legacy WMOV v1 (64B) container with SystemId::NeoGeo = 18 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::NeoGeo, [0x18u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 4;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::A | button_bits::START).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&4u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::NeoGeo);
        assert_eq!(decoded_v1.total_frames(), 4);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_cps() {
        let mut movie = WmovMovie::new(SystemId::Cps, [0x19u8; 32]);
        movie.push_run(6, InputFrame::neutral());

        // Exercise 4P CPS-1 / CPS-2 6-button fighting & co-op arcade controls across all 4 ports.
        let mut cps_in = InputFrame::neutral();
        cps_in.set_button(
            0,
            button_bits::RIGHT
                | button_bits::A
                | button_bits::B
                | button_bits::X
                | button_bits::Y
                | button_bits::L
                | button_bits::R
                | button_bits::START,
            true,
        );
        cps_in.set_button(1, button_bits::LEFT | button_bits::A | button_bits::B, true);
        cps_in.set_button(
            2,
            button_bits::UP | button_bits::X | button_bits::START,
            true,
        );
        cps_in.set_button(
            3,
            button_bits::DOWN | button_bits::Y | button_bits::SELECT,
            true,
        );
        movie.push_run(10, cps_in);

        // WMOV v2 stores SystemId::Cps == 19 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 19);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Cps);
        assert_eq!(decoded.frame_at(6), Some(cps_in));

        // JSONL export/import uses canonical slug `"cps"` and accepts CPS-1/CPS-2 slug aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"cps""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["cps1", "cps-1", "cps2", "cps-2"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"cps""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Cps = 19 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Cps, [0x19u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4]
            .copy_from_slice(&(button_bits::A | button_bits::B | button_bits::START).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Cps);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_ws() {
        let mut movie = WmovMovie::new(SystemId::Ws, [0x20u8; 32]);
        movie.push_run(8, InputFrame::neutral());

        // Exercise WonderSwan dual X1-X4 / Y1-Y4 directional clusters + A/B/Start buttons.
        let mut ws_in = InputFrame::neutral();
        ws_in.set_button(
            0,
            button_bits::UP
                | button_bits::RIGHT
                | button_bits::A
                | button_bits::B
                | button_bits::START
                | button_bits::X
                | button_bits::Y,
            true,
        );
        movie.push_run(10, ws_in);

        // WMOV v2 stores SystemId::Ws == 20 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 20);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Ws);
        assert_eq!(decoded.frame_at(8), Some(ws_in));

        // JSONL export/import uses canonical slug `"ws"` and accepts WonderSwan slug aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"ws""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["wsc", "wonderswan", "wonder-swan"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"ws""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Ws = 20 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Ws, [0x20u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 4;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::A | button_bits::START).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&4u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Ws);
        assert_eq!(decoded_v1.total_frames(), 4);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_ngp() {
        let mut movie = WmovMovie::new(SystemId::Ngp, [0x21u8; 32]);
        movie.push_run(6, InputFrame::neutral());

        // Exercise Neo Geo Pocket 8-way thumbstick + A/B/Option controls.
        let mut ngp_in = InputFrame::neutral();
        ngp_in.set_button(
            0,
            button_bits::UP
                | button_bits::LEFT
                | button_bits::A
                | button_bits::B
                | button_bits::START,
            true,
        );
        movie.push_run(10, ngp_in);

        // WMOV v2 stores SystemId::Ngp == 21 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 21);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Ngp);
        assert_eq!(decoded.frame_at(6), Some(ngp_in));

        // JSONL export/import uses canonical slug `"ngp"` and accepts NGP slug aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"ngp""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["ngpc", "neogeopocket", "neo-geo-pocket"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"ngp""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Ngp = 21 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Ngp, [0x21u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4]
            .copy_from_slice(&(button_bits::A | button_bits::B | button_bits::START).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Ngp);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_vb() {
        let mut movie = WmovMovie::new(SystemId::Vb, [0x22u8; 32]);
        movie.push_run(6, InputFrame::neutral());

        // Exercise Virtual Boy dual D-Pads + L/R triggers + A/B/Start/Select controls.
        let mut vb_in = InputFrame::neutral();
        vb_in.set_button(
            0,
            button_bits::UP
                | button_bits::A
                | button_bits::B
                | button_bits::L
                | button_bits::R
                | button_bits::START
                | button_bits::SELECT
                | button_bits::C_UP
                | button_bits::C_RIGHT,
            true,
        );
        movie.push_run(10, vb_in);

        // WMOV v2 stores SystemId::Vb == 22 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 22);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Vb);
        assert_eq!(decoded.frame_at(6), Some(vb_in));

        // JSONL export/import uses canonical slug `"vb"` and accepts Virtual Boy slug aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"vb""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["vboy", "virtualboy", "virtual-boy"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"vb""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Vb = 22 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Vb, [0x22u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(
            &(button_bits::A | button_bits::B | button_bits::L | button_bits::R).to_le_bytes(),
        );
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Vb);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_dos() {
        let mut movie = WmovMovie::new(SystemId::Dos, [0x23u8; 32]);
        movie.push_run(6, InputFrame::neutral());

        // Exercise IBM PC / MS-DOS keyboard matrix + PS/2/Serial mouse + 2P Gameport analog axes.
        let mut dos_in = InputFrame::neutral();
        dos_in.keyboard_matrix[0] = 0x1E; // key bits
        dos_in.keyboard_matrix[3] = 0x80;
        dos_in.pointer_x = 12;
        dos_in.pointer_y = -6;
        dos_in.pointer_buttons = 0x01;
        dos_in.pad_axes[0][0] = 16_384;
        dos_in.pad_axes[0][1] = -8_192;
        dos_in.set_button(0, button_bits::A | button_bits::B, true);
        dos_in.set_button(1, button_bits::A, true);
        movie.push_run(10, dos_in);

        // WMOV v2 stores SystemId::Dos == 23 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 23);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Dos);
        assert_eq!(decoded.frame_at(6), Some(dos_in));

        // JSONL export/import uses canonical slug `"dos"` and accepts DOS slug aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"dos""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["msdos", "ms-dos", "pc"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"dos""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Dos = 23 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Dos, [0x23u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::A | button_bits::B).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Dos);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_fmtowns() {
        let mut movie = WmovMovie::new(SystemId::FmTowns, [0x24u8; 32]);
        movie.push_run(6, InputFrame::neutral());

        // Exercise FM Towns JIS keyboard + Bus Mouse + 2P 6-button Towns Pads (Run/Select).
        let mut towns_in = InputFrame::neutral();
        towns_in.keyboard_matrix[1] = 0x42;
        towns_in.keyboard_layout = KeyboardLayout::Jis as u8;
        towns_in.pointer_x = -8;
        towns_in.pointer_y = 4;
        towns_in.pointer_buttons = 0x02;
        towns_in.set_button(
            0,
            button_bits::UP
                | button_bits::A
                | button_bits::B
                | button_bits::X
                | button_bits::Y
                | button_bits::R
                | button_bits::START
                | button_bits::SELECT,
            true,
        );
        towns_in.set_button(1, button_bits::DOWN | button_bits::A, true);
        movie.push_run(10, towns_in);

        // WMOV v2 stores SystemId::FmTowns == 24 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 24);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::FmTowns);
        assert_eq!(decoded.frame_at(6), Some(towns_in));

        // JSONL export/import uses canonical slug `"fmtowns"` and accepts FM Towns slug aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"fmtowns""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["fm-towns", "towns"] {
            let alias_jsonl = jsonl.replacen(
                r#""system":"fmtowns""#,
                &format!(r#""system":"{alias}""#),
                1,
            );
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::FmTowns = 24 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::FmTowns, [0x24u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4]
            .copy_from_slice(&(button_bits::A | button_bits::B | button_bits::START).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::FmTowns);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_mcd() {
        let mut movie = WmovMovie::new(SystemId::Mcd, [0x31u8; 32]);
        movie.push_run(6, InputFrame::neutral());

        // Exercise Mega-CD 2P/4P 6-button Mega Drive pads (C -> button_bits::R).
        let mut mcd_in = InputFrame::neutral();
        mcd_in.set_button(
            0,
            button_bits::RIGHT
                | button_bits::A
                | button_bits::B
                | button_bits::R
                | button_bits::X
                | button_bits::Y
                | button_bits::Z
                | button_bits::START
                | button_bits::MODE,
            true,
        );
        mcd_in.set_button(1, button_bits::LEFT | button_bits::A | button_bits::R, true);
        movie.push_run(10, mcd_in);

        // WMOV v2 stores SystemId::Mcd == 31 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 31);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Mcd);
        assert_eq!(decoded.frame_at(6), Some(mcd_in));

        // JSONL export/import uses canonical slug `"mcd"` and accepts Mega-CD / Sega CD aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"mcd""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["megacd", "mega-cd", "segacd", "sega-cd"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"mcd""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Mcd = 31 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Mcd, [0x31u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4]
            .copy_from_slice(&(button_bits::A | button_bits::R | button_bits::START).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Mcd);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_c64() {
        let mut movie = WmovMovie::new(SystemId::C64, [0x25u8; 32]);
        movie.push_run(5, InputFrame::neutral());

        // Exercise C64 2P Atari/C64 digital joysticks, keyboard matrix, and 1351 mouse pointer.
        let mut c64_in = InputFrame::neutral();
        c64_in.set_button(
            0,
            button_bits::UP | button_bits::RIGHT | button_bits::A,
            true,
        );
        c64_in.set_button(1, button_bits::LEFT | button_bits::A, true);
        c64_in.set_matrix_key(0, 1, true); // C64 matrix (row 0, col 1: RETURN)
        c64_in.set_matrix_key(1, 2, true); // C64 matrix (row 1, col 2: 'A')
        c64_in.pointer_x = 12;
        c64_in.pointer_y = -6;
        c64_in.pointer_buttons = 0x01;
        movie.push_run(9, c64_in);

        // WMOV v2 stores SystemId::C64 == 25 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 25);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::C64);
        assert_eq!(decoded.frame_at(5), Some(c64_in));

        // JSONL export/import uses canonical slug `"c64"` and accepts C64 aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"c64""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["commodore64", "commodore-64"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"c64""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::C64 = 25 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::C64, [0x25u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::LEFT | button_bits::A).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::C64);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_amiga() {
        let mut movie = WmovMovie::new(SystemId::Amiga, [0x26u8; 32]);
        movie.push_run(4, InputFrame::neutral());

        // Exercise Amiga 2P joysticks / CD32 7-button pad, bus mouse, and keyboard matrix.
        let mut amiga_in = InputFrame::neutral();
        amiga_in.set_button(
            0,
            button_bits::DOWN
                | button_bits::A
                | button_bits::B
                | button_bits::X
                | button_bits::Y
                | button_bits::L
                | button_bits::R
                | button_bits::START,
            true,
        );
        amiga_in.set_button(1, button_bits::UP | button_bits::A, true);
        amiga_in.set_matrix_key(8, 0, true); // Amiga key matrix (SPACE)
        amiga_in.pointer_x = -8;
        amiga_in.pointer_y = 14;
        amiga_in.pointer_buttons = 0x03;
        movie.push_run(11, amiga_in);

        // WMOV v2 stores SystemId::Amiga == 26 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 26);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Amiga);
        assert_eq!(decoded.frame_at(4), Some(amiga_in));

        // JSONL export/import uses canonical slug `"amiga"` and accepts Amiga 500/1200 aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"amiga""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["amiga500", "a500", "amiga1200", "a1200"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"amiga""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Amiga = 26 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Amiga, [0x26u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::RIGHT | button_bits::A).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Amiga);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_coleco() {
        let mut movie = WmovMovie::new(SystemId::Coleco, [0x27u8; 32]);
        movie.push_run(4, InputFrame::neutral());

        // Exercise ColecoVision 2P joystick + Left/Right Fire + 12-key numeric keypad bits.
        let mut coleco_in = InputFrame::neutral();
        coleco_in.set_button(
            0,
            button_bits::UP | button_bits::A | button_bits::B | (1u32 << 16),
            true,
        );
        coleco_in.set_button(1, button_bits::RIGHT | button_bits::A | (1u32 << 20), true);
        movie.push_run(10, coleco_in);

        // WMOV v2 stores SystemId::Coleco == 27 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 27);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Coleco);
        assert_eq!(decoded.frame_at(4), Some(coleco_in));

        // JSONL export/import uses canonical slug `"coleco"` and accepts ColecoVision aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"coleco""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["colecovision", "coleco-vision"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"coleco""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Coleco = 27 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Coleco, [0x27u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::LEFT | button_bits::A).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Coleco);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_atari() {
        let mut movie = WmovMovie::new(SystemId::Atari, [0x28u8; 32]);
        movie.push_run(5, InputFrame::neutral());

        // Exercise Atari 2600/7800 2P 2-button ProLine joysticks, console switches, and analog paddles.
        let mut atari_in = InputFrame::neutral();
        atari_in.set_button(
            0,
            button_bits::LEFT | button_bits::A | button_bits::B | button_bits::START,
            true,
        );
        atari_in.set_button(1, button_bits::DOWN | button_bits::A, true);
        atari_in.pad_axes[0][0] = 16384; // P1 Paddle axis
        atari_in.pad_axes[1][0] = -12000; // P2 Paddle axis
        movie.push_run(12, atari_in);

        // WMOV v2 stores SystemId::Atari == 28 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 28);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Atari);
        assert_eq!(decoded.frame_at(5), Some(atari_in));

        // JSONL export/import uses canonical slug `"atari"` and accepts 2600/7800 aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"atari""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in [
            "atari2600",
            "atari-2600",
            "2600",
            "vcs",
            "atari7800",
            "atari-7800",
            "7800",
            "prosystem",
        ] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"atari""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Atari = 28 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Atari, [0x28u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4].copy_from_slice(&(button_bits::RIGHT | button_bits::A).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Atari);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }

    #[test]
    fn wmov_v2_v1_and_jsonl_round_trip_for_lynx() {
        let mut movie = WmovMovie::new(SystemId::Lynx, [0x29u8; 32]);
        movie.push_run(3, InputFrame::neutral());

        // Exercise Atari Lynx 1P D-Pad, A/B, Option 1/2, Pause, and TATE orientation system_flags.
        let mut lynx_in = InputFrame::neutral();
        lynx_in.set_button(
            0,
            button_bits::UP
                | button_bits::A
                | button_bits::B
                | button_bits::L
                | button_bits::R
                | button_bits::START,
            true,
        );
        lynx_in.system_flags = 0x0001; // TATE left-90 orientation flag
        movie.push_run(8, lynx_in);

        // WMOV v2 stores SystemId::Lynx == 29 at offset 8..10.
        let bin = movie.to_bytes().unwrap();
        assert_eq!(u16::from_le_bytes([bin[4], bin[5]]), WMOV_FORMAT_VERSION);
        assert_eq!(u16::from_le_bytes([bin[8], bin[9]]), 29);
        let decoded = WmovMovie::from_bytes(&bin).unwrap();
        assert_eq!(decoded, movie);
        assert_eq!(decoded.header.system_id, SystemId::Lynx);
        assert_eq!(decoded.frame_at(3), Some(lynx_in));

        // JSONL export/import uses canonical slug `"lynx"` and accepts Atari Lynx aliases.
        let jsonl = export_jsonl(&movie).unwrap();
        assert!(jsonl.contains(r#""system":"lynx""#));
        let reimported = import_jsonl(&jsonl).unwrap();
        assert_eq!(reimported, movie);
        assert_eq!(reimported.to_bytes().unwrap(), bin);

        for alias in ["atarilynx", "atari-lynx"] {
            let alias_jsonl =
                jsonl.replacen(r#""system":"lynx""#, &format!(r#""system":"{alias}""#), 1);
            assert_eq!(import_jsonl(&alias_jsonl).unwrap(), movie);
        }

        // Legacy WMOV v1 (64B) container with SystemId::Lynx = 29 upgrades cleanly to 128B.
        let mut v1_hdr = WmovHeader::new(SystemId::Lynx, [0x29u8; 32]);
        v1_hdr.version = WMOV_FORMAT_VERSION_V1;
        v1_hdr.total_frames = 3;
        let mut f1 = [0u8; INPUT_FRAME_V1_BYTES];
        f1[0..4]
            .copy_from_slice(&(button_bits::A | button_bits::B | button_bits::START).to_le_bytes());
        let mut v1_bin = Vec::new();
        v1_bin.extend_from_slice(&v1_hdr.to_bytes());
        let mut mask = 0u64;
        for (i, &b) in f1.iter().enumerate() {
            if b != 0 {
                mask |= 1u64 << i;
            }
        }
        v1_bin.extend_from_slice(&3u32.to_le_bytes());
        v1_bin.extend_from_slice(&mask.to_le_bytes());
        for (i, &b) in f1.iter().enumerate() {
            if (mask & (1u64 << i)) != 0 {
                v1_bin.push(b);
            }
        }
        let decoded_v1 = WmovMovie::from_bytes(&v1_bin).unwrap();
        assert_eq!(decoded_v1.header.system_id, SystemId::Lynx);
        assert_eq!(decoded_v1.total_frames(), 3);
        assert_eq!(decoded_v1.frame_at(0), Some(InputFrame::from_v1_bytes(&f1)));

        // Reserved system IDs (`32..=35`) remain rejected in WMOV headers.
        for reserved in [32u16, 33, 34, 35] {
            let mut bad = bin.clone();
            bad[8..10].copy_from_slice(&reserved.to_le_bytes());
            assert_eq!(
                WmovHeader::from_bytes(&bad).unwrap_err(),
                MovieError::UnknownSystemId(reserved)
            );
        }
    }
}
