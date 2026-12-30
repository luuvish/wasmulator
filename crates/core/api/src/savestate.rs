// SPDX-License-Identifier: MIT
//! Deterministic sectioned TLV + `postcard` SaveState writer and reader.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;
use serde::{de::DeserializeOwned, Serialize};

use crate::system::SystemId;

/// Fixed ASCII tag width (zero-padded UTF-8, up to 16 bytes, e.g. `"CPU_6502"`, `"SLOTS_MAPPER"`).
pub const SECTION_TAG_LEN: usize = 16;
/// Header size of each TLV section inside a SaveState payload:
/// `[tag: 16][version: u16 LE][flags: u16 LE][len: u32 LE]`.
pub const SECTION_HEADER_LEN: usize = 24;

/// Errors produced when encoding or decoding SaveState payloads and `WMLT` containers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveStateError {
    InvalidMagic,
    UnsupportedContainerVersion(u16),
    SystemMismatch {
        expected: SystemId,
        actual: SystemId,
    },
    UnknownSystemId(u16),
    SchemaVersionMismatch {
        expected: u16,
        actual: u16,
    },
    ChecksumMismatch {
        expected: u32,
        actual: u32,
    },
    FingerprintMismatch,
    TruncatedData,
    PayloadTooLarge(usize),
    CompressionError(String),
    InvalidSectionTag(String),
    MissingSection(String),
    SectionVersionMismatch {
        tag: String,
        expected: u16,
        actual: u16,
    },
    SerializationError(String),
}

impl fmt::Display for SaveStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid WMLT savestate magic"),
            Self::UnsupportedContainerVersion(v) => {
                write!(f, "unsupported WMLT container version {v}")
            }
            Self::SystemMismatch { expected, actual } => {
                write!(
                    f,
                    "savestate system mismatch: expected {expected}, got {actual}"
                )
            }
            Self::UnknownSystemId(id) => write!(f, "unknown system id {id} in savestate"),
            Self::SchemaVersionMismatch { expected, actual } => {
                write!(
                    f,
                    "savestate schema version mismatch: expected {expected}, got {actual}"
                )
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "savestate CRC32C checksum mismatch: expected 0x{expected:08X}, got 0x{actual:08X}"
                )
            }
            Self::FingerprintMismatch => f.write_str("savestate media fingerprint mismatch"),
            Self::TruncatedData => f.write_str("truncated savestate payload"),
            Self::PayloadTooLarge(n) => write!(f, "savestate payload exceeds limit ({n} bytes)"),
            Self::CompressionError(msg) => write!(f, "savestate compression error: {msg}"),
            Self::InvalidSectionTag(tag) => write!(f, "invalid savestate section tag '{tag}'"),
            Self::MissingSection(tag) => write!(f, "missing savestate section '{tag}'"),
            Self::SectionVersionMismatch {
                tag,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "savestate section '{tag}' version mismatch: expected {expected}, got {actual}"
                )
            }
            Self::SerializationError(msg) => write!(f, "savestate serialization error: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for SaveStateError {}

fn encode_tag(tag: &str) -> Result<[u8; SECTION_TAG_LEN], SaveStateError> {
    let bytes = tag.as_bytes();
    if bytes.is_empty() || bytes.len() > SECTION_TAG_LEN || bytes.contains(&0) {
        return Err(SaveStateError::InvalidSectionTag(tag.to_string()));
    }
    let mut fixed = [0u8; SECTION_TAG_LEN];
    fixed[..bytes.len()].copy_from_slice(bytes);
    Ok(fixed)
}

fn decode_tag(raw: &[u8; SECTION_TAG_LEN]) -> Result<&str, SaveStateError> {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(SECTION_TAG_LEN);
    core::str::from_utf8(&raw[..end])
        .map_err(|_| SaveStateError::InvalidSectionTag(String::from("<non-utf8>")))
}

/// Deterministic TLV section writer passed into [`crate::Machine::save_state`].
#[derive(Clone, Debug)]
pub struct SaveStateWriter {
    system_id: SystemId,
    schema_version: u16,
    payload: Vec<u8>,
    section_count: u32,
}

impl SaveStateWriter {
    pub fn new(system_id: SystemId, schema_version: u16) -> Self {
        Self {
            system_id,
            schema_version,
            payload: Vec::new(),
            section_count: 0,
        }
    }

    pub fn with_capacity(system_id: SystemId, schema_version: u16, capacity: usize) -> Self {
        Self {
            system_id,
            schema_version,
            payload: Vec::with_capacity(capacity),
            section_count: 0,
        }
    }

    /// Resets the payload while preserving allocated capacity (ideal for Rewind loops).
    pub fn clear(&mut self, system_id: SystemId, schema_version: u16) {
        self.system_id = system_id;
        self.schema_version = schema_version;
        self.payload.clear();
        self.section_count = 0;
    }

    #[inline]
    pub const fn system_id(&self) -> SystemId {
        self.system_id
    }

    #[inline]
    pub const fn schema_version(&self) -> u16 {
        self.schema_version
    }

    #[inline]
    pub const fn section_count(&self) -> u32 {
        self.section_count
    }

    #[inline]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    #[inline]
    pub fn into_payload(self) -> Vec<u8> {
        self.payload
    }

    /// Appends a raw TLV section (`tag`, `version`, `bytes`).
    pub fn write_section_bytes(
        &mut self,
        tag: &str,
        version: u16,
        bytes: &[u8],
    ) -> Result<(), SaveStateError> {
        self.write_section_slices(tag, version, &[bytes])
    }

    /// Appends a raw TLV section concatenated directly from multiple slices with zero extra
    /// temporary allocation (ideal for multi-bank dirty-tracked RAM sections such as Dreamcast
    /// `16 MiB` Main RAM + `8 MiB` VRAM + `2 MiB` AICA RAM).
    pub fn write_section_slices(
        &mut self,
        tag: &str,
        version: u16,
        slices: &[&[u8]],
    ) -> Result<(), SaveStateError> {
        let fixed_tag = encode_tag(tag)?;
        let mut total_len = 0usize;
        for s in slices {
            total_len = total_len
                .checked_add(s.len())
                .ok_or(SaveStateError::PayloadTooLarge(usize::MAX))?;
        }
        let len_u32 =
            u32::try_from(total_len).map_err(|_| SaveStateError::PayloadTooLarge(total_len))?;
        self.payload.reserve(SECTION_HEADER_LEN + total_len);
        self.payload.extend_from_slice(&fixed_tag);
        self.payload.extend_from_slice(&version.to_le_bytes());
        self.payload.extend_from_slice(&0u16.to_le_bytes());
        self.payload.extend_from_slice(&len_u32.to_le_bytes());
        for s in slices {
            self.payload.extend_from_slice(s);
        }
        self.section_count = self.section_count.wrapping_add(1);
        Ok(())
    }

    /// Serializes `value` using deterministic `postcard` encoding into a named TLV section.
    pub fn write_section_serde<T: Serialize>(
        &mut self,
        tag: &str,
        version: u16,
        value: &T,
    ) -> Result<(), SaveStateError> {
        let encoded = postcard::to_allocvec(value)
            .map_err(|e| SaveStateError::SerializationError(e.to_string()))?;
        self.write_section_bytes(tag, version, &encoded)
    }
}

/// Metadata for a single parsed section inside [`SaveStateReader`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionInfo {
    pub tag: String,
    pub version: u16,
    pub flags: u16,
    pub offset: usize,
    pub len: usize,
}

/// Validated TLV section reader passed into [`crate::Machine::load_state`].
#[derive(Clone, Debug)]
pub struct SaveStateReader {
    system_id: SystemId,
    schema_version: u16,
    payload: Vec<u8>,
    sections: Vec<SectionInfo>,
}

impl SaveStateReader {
    /// Parses and validates all TLV section boundaries in `payload`.
    pub fn from_payload(
        system_id: SystemId,
        schema_version: u16,
        payload: Vec<u8>,
    ) -> Result<Self, SaveStateError> {
        let mut sections = Vec::new();
        let mut cursor = 0usize;
        while cursor < payload.len() {
            if cursor + SECTION_HEADER_LEN > payload.len() {
                return Err(SaveStateError::TruncatedData);
            }
            let mut raw_tag = [0u8; SECTION_TAG_LEN];
            raw_tag.copy_from_slice(&payload[cursor..cursor + SECTION_TAG_LEN]);
            let tag = decode_tag(&raw_tag)?.to_string();
            let version = u16::from_le_bytes([payload[cursor + 16], payload[cursor + 17]]);
            let flags = u16::from_le_bytes([payload[cursor + 18], payload[cursor + 19]]);
            let len = u32::from_le_bytes([
                payload[cursor + 20],
                payload[cursor + 21],
                payload[cursor + 22],
                payload[cursor + 23],
            ]) as usize;
            let data_start = cursor + SECTION_HEADER_LEN;
            let data_end = data_start
                .checked_add(len)
                .ok_or(SaveStateError::TruncatedData)?;
            if data_end > payload.len() {
                return Err(SaveStateError::TruncatedData);
            }
            sections.push(SectionInfo {
                tag,
                version,
                flags,
                offset: data_start,
                len,
            });
            cursor = data_end;
        }
        Ok(Self {
            system_id,
            schema_version,
            payload,
            sections,
        })
    }

    #[inline]
    pub const fn system_id(&self) -> SystemId {
        self.system_id
    }

    #[inline]
    pub const fn schema_version(&self) -> u16 {
        self.schema_version
    }

    #[inline]
    pub fn sections(&self) -> &[SectionInfo] {
        &self.sections
    }

    #[inline]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    /// Verifies that the SaveState targets `expected_system` and exact `expected_schema`.
    pub fn expect_system(
        &self,
        expected_system: SystemId,
        expected_schema: u16,
    ) -> Result<(), SaveStateError> {
        if self.system_id != expected_system {
            return Err(SaveStateError::SystemMismatch {
                expected: expected_system,
                actual: self.system_id,
            });
        }
        if self.schema_version != expected_schema {
            return Err(SaveStateError::SchemaVersionMismatch {
                expected: expected_schema,
                actual: self.schema_version,
            });
        }
        Ok(())
    }

    /// Looks up a TLV section by `tag`, returning `(section_version, raw_bytes)`.
    pub fn read_section_bytes(&self, tag: &str) -> Result<(u16, &[u8]), SaveStateError> {
        let info = self
            .sections
            .iter()
            .find(|s| s.tag == tag)
            .ok_or_else(|| SaveStateError::MissingSection(tag.to_string()))?;
        Ok((
            info.version,
            &self.payload[info.offset..info.offset + info.len],
        ))
    }

    /// Deserializes a `postcard`-encoded TLV section, returning `(section_version, value)`.
    pub fn read_section_serde<T: DeserializeOwned>(
        &self,
        tag: &str,
    ) -> Result<(u16, T), SaveStateError> {
        let (ver, bytes) = self.read_section_bytes(tag)?;
        let val = postcard::from_bytes(bytes)
            .map_err(|e| SaveStateError::SerializationError(e.to_string()))?;
        Ok((ver, val))
    }

    /// Deserializes a `postcard`-encoded TLV section requiring an exact `expected_version`.
    pub fn read_section_exact_version<T: DeserializeOwned>(
        &self,
        tag: &str,
        expected_version: u16,
    ) -> Result<T, SaveStateError> {
        let (actual, bytes) = self.read_section_bytes(tag)?;
        if actual != expected_version {
            return Err(SaveStateError::SectionVersionMismatch {
                tag: tag.to_string(),
                expected: expected_version,
                actual,
            });
        }
        postcard::from_bytes(bytes).map_err(|e| SaveStateError::SerializationError(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct DummyCpu {
        pc: u16,
        a: u8,
        cycles: u64,
    }

    #[test]
    fn tlv_savestate_round_trip() {
        let mut writer = SaveStateWriter::new(SystemId::Nes, 1);
        let cpu = DummyCpu {
            pc: 0xC000,
            a: 0x42,
            cycles: 123_456,
        };
        writer.write_section_serde("CPU_6502", 1, &cpu).unwrap();
        writer
            .write_section_bytes("WRAM", 1, &[0xDE, 0xAD, 0xBE, 0xEF])
            .unwrap();

        let reader =
            SaveStateReader::from_payload(SystemId::Nes, 1, writer.into_payload()).unwrap();
        reader.expect_system(SystemId::Nes, 1).unwrap();
        let loaded_cpu: DummyCpu = reader.read_section_exact_version("CPU_6502", 1).unwrap();
        assert_eq!(loaded_cpu, cpu);
        let (ver, wram) = reader.read_section_bytes("WRAM").unwrap();
        assert_eq!(ver, 1);
        assert_eq!(wram, &[0xDE, 0xAD, 0xBE, 0xEF]);
    }
}
