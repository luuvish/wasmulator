// SPDX-License-Identifier: MIT
//! Zero-overhead cheat table and decoder contracts.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use serde::{Deserialize, Serialize};

/// Width of a RAM cheat memory write.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CheatWidth {
    U8 = 1,
    U16 = 2,
    U32 = 4,
}

impl CheatWidth {
    #[inline]
    pub const fn byte_len(self) -> usize {
        self as usize
    }
}

/// Decoded cheat operation.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CheatKind {
    /// Applied once per frame boundary (zero CPU/bus hot-loop cost).
    RamWrite {
        region_id: u8,
        addr: u32,
        value: u32,
        width: CheatWidth,
        compare: Option<u32>,
    },
    /// Applied by patching Copy-on-Write 4 KiB ROM Fastmem pages (zero hot-loop cost).
    RomCompareReplace {
        addr: u32,
        value: u8,
        compare: Option<u8>,
    },
}

/// Single user cheat entry stored inside a [`CheatTable`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheatEntry {
    pub id: u32,
    pub name: String,
    pub raw_code: String,
    pub enabled: bool,
    pub kind: CheatKind,
}

/// Revision-tracked collection of cheats synchronized to [`crate::Machine::sync_cheats`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheatTable {
    entries: Vec<CheatEntry>,
    next_id: u32,
    revision: u64,
}

impl CheatTable {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            next_id: 1,
            revision: 0,
        }
    }

    /// Adds a new entry (assigning a unique `id` if `entry.id == 0`) and bumps [`Self::revision`].
    pub fn add(&mut self, mut entry: CheatEntry) -> u32 {
        if entry.id == 0 {
            entry.id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
        } else if entry.id >= self.next_id {
            self.next_id = entry.id.saturating_add(1);
        }
        let id = entry.id;
        self.entries.push(entry);
        self.revision = self.revision.wrapping_add(1);
        id
    }

    /// Removes the entry with `id`. Returns `true` if found and removed.
    pub fn remove(&mut self, id: u32) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        if self.entries.len() != before {
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Enables or disables the entry with `id`. Returns `true` if found.
    pub fn set_enabled(&mut self, id: u32, enabled: bool) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.id == id) {
            if entry.enabled != enabled {
                entry.enabled = enabled;
                self.revision = self.revision.wrapping_add(1);
            }
            true
        } else {
            false
        }
    }

    /// Removes all entries and bumps [`Self::revision`] if non-empty.
    pub fn clear(&mut self) {
        if !self.entries.is_empty() {
            self.entries.clear();
            self.revision = self.revision.wrapping_add(1);
        }
    }

    #[inline]
    pub fn entries(&self) -> &[CheatEntry] {
        &self.entries
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn has_active_cheats(&self) -> bool {
        self.entries.iter().any(|e| e.enabled)
    }

    pub fn active_entries(&self) -> impl Iterator<Item = &CheatEntry> {
        self.entries.iter().filter(|e| e.enabled)
    }

    pub fn active_ram_cheats(&self) -> impl Iterator<Item = &CheatEntry> {
        self.active_entries()
            .filter(|e| matches!(e.kind, CheatKind::RamWrite { .. }))
    }

    pub fn active_rom_cheats(&self) -> impl Iterator<Item = &CheatEntry> {
        self.active_entries()
            .filter(|e| matches!(e.kind, CheatKind::RomCompareReplace { .. }))
    }
}

/// Error returned when decoding a user-entered cheat code string fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheatDecodeError {
    EmptyCode,
    InvalidLength {
        expected: &'static str,
        actual: usize,
    },
    InvalidCharacter(char),
    InvalidSyntax(String),
    UnsupportedFormat(String),
}

impl fmt::Display for CheatDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCode => f.write_str("empty cheat code"),
            Self::InvalidLength { expected, actual } => {
                write!(
                    f,
                    "invalid cheat code length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidCharacter(c) => write!(f, "invalid character '{c}' in cheat code"),
            Self::InvalidSyntax(msg) => write!(f, "invalid cheat syntax: {msg}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported cheat format: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for CheatDecodeError {}

/// Trait implemented by clean-room cheat code decoders (Game Genie, PAR, Raw, etc.).
pub trait CheatCodeDecoder {
    fn format_name(&self) -> &'static str;
    fn decode(&self, code: &str) -> Result<CheatKind, CheatDecodeError>;
}
