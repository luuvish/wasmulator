// SPDX-License-Identifier: MIT
//! CD-ROM / GD-ROM Minute:Second:Frame (MSF) addressing, LBA conversion, and BCD helpers.

use core::fmt;
use serde::{Deserialize, Serialize};

/// Number of CD-ROM frames (sectors) per second (Red Book standard).
pub const FRAMES_PER_SECOND: u32 = 75;
/// Number of seconds per minute.
pub const SECONDS_PER_MINUTE: u32 = 60;
/// Number of CD-ROM frames (sectors) per minute (`60 * 75 = 4500`).
pub const FRAMES_PER_MINUTE: u32 = FRAMES_PER_SECOND * SECONDS_PER_MINUTE;
/// Standard 2-second (150-sector) pregap offset between LBA 0 and absolute MSF `00:02:00`.
pub const PREGAP_SECTORS: u32 = 2 * FRAMES_PER_SECOND;

/// Full raw CD-ROM / CD-DA sector size in bytes.
pub const RAW_SECTOR_SIZE: usize = 2352;
/// Standard ISO9660 / Mode 1 / Mode 2 Form 1 user data payload size in bytes.
pub const USER_DATA_SIZE: usize = 2048;
/// Mode 2 Form 2 XA audio/video payload size in bytes.
pub const MODE2_FORM2_DATA_SIZE: usize = 2324;
/// Mode 2 headerless sector size (`2352 - 12 sync - 4 header`).
pub const MODE2_RAW_SIZE: usize = 2336;
/// Raw P-W subchannel size per CD-ROM frame.
pub const SUBCHANNEL_SIZE: usize = 96;
/// Combined raw sector + subchannel frame size (`2352 + 96 = 2448`, CHD unit size).
pub const RAW_SECTOR_WITH_SUB_SIZE: usize = RAW_SECTOR_SIZE + SUBCHANNEL_SIZE;

/// Errors returned when constructing or parsing an [`Msf`] address.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MsfError {
    /// Seconds field must be in `0..60`.
    InvalidSecond(u8),
    /// Frames field must be in `0..75`.
    InvalidFrame(u8),
    /// Minute exceeds BCD range `0..=99`.
    MinuteOutOfBcdRange(u8),
    /// Byte is not a valid packed Binary-Coded Decimal (`0x00..=0x99`).
    InvalidBcd(u8),
    /// Text string did not match `MM:SS:FF`.
    InvalidString,
}

impl fmt::Display for MsfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSecond(s) => write!(f, "invalid MSF second {s} (expected 0..60)"),
            Self::InvalidFrame(fr) => write!(f, "invalid MSF frame {fr} (expected 0..75)"),
            Self::MinuteOutOfBcdRange(m) => {
                write!(f, "MSF minute {m} exceeds 2-digit BCD range (0..=99)")
            }
            Self::InvalidBcd(b) => write!(f, "invalid BCD byte 0x{b:02X}"),
            Self::InvalidString => f.write_str("invalid MSF string (expected MM:SS:FF)"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for MsfError {}

/// Decodes a packed 2-digit BCD byte (`0x00..=0x99`) into binary `0..=99`.
#[inline]
pub const fn bcd_to_u8(bcd: u8) -> Option<u8> {
    let hi = bcd >> 4;
    let lo = bcd & 0x0F;
    if hi > 9 || lo > 9 {
        return None;
    }
    Some(hi * 10 + lo)
}

/// Encodes a binary value `0..=99` into a packed 2-digit BCD byte (`0x00..=0x99`).
#[inline]
pub const fn u8_to_bcd(val: u8) -> Option<u8> {
    if val > 99 {
        return None;
    }
    Some(((val / 10) << 4) | (val % 10))
}

/// Minute:Second:Frame optical disc address at 75 frames per second.
///
/// Minute is stored as `u8` (`0..=255`) so both standard Red Book CDs (`0..=99` minutes) and
/// extended-capacity discs such as Dreamcast GD-ROMs (~122 minutes) are representable cleanly.
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Msf {
    pub minute: u8,
    pub second: u8,
    pub frame: u8,
}

impl Msf {
    /// Zero MSF (`00:00:00`).
    pub const ZERO: Self = Self {
        minute: 0,
        second: 0,
        frame: 0,
    };

    /// Standard 2-second lead-in / pregap offset (`00:02:00`, corresponding to LBA 0).
    pub const PREGAP: Self = Self {
        minute: 0,
        second: 2,
        frame: 0,
    };

    /// Constructs a validated `Msf`, checking `second < 60` and `frame < 75`.
    #[inline]
    pub const fn new(minute: u8, second: u8, frame: u8) -> Result<Self, MsfError> {
        if second >= SECONDS_PER_MINUTE as u8 {
            return Err(MsfError::InvalidSecond(second));
        }
        if frame >= FRAMES_PER_SECOND as u8 {
            return Err(MsfError::InvalidFrame(frame));
        }
        Ok(Self {
            minute,
            second,
            frame,
        })
    }

    /// Converts a disc Logical Block Address (LBA) into absolute disc MSF, adding the
    /// standard 2-second (`150`-sector) pregap so `LBA 0 -> 00:02:00`.
    #[inline]
    pub const fn from_lba(lba: u32) -> Self {
        Self::from_relative_lba(lba.saturating_add(PREGAP_SECTORS))
    }

    /// Converts an absolute disc MSF into a disc LBA by subtracting the 150-sector pregap.
    ///
    /// Returns `None` if `self < 00:02:00` (inside the initial 2-second lead-in pregap).
    #[inline]
    pub const fn to_lba(self) -> Option<u32> {
        let total = self.to_relative_lba();
        total.checked_sub(PREGAP_SECTORS)
    }

    /// Converts a track-relative or offset sector count (without the 150-sector pregap)
    /// into MSF (`0 -> 00:00:00`).
    #[inline]
    pub const fn from_relative_lba(sectors: u32) -> Self {
        let total_seconds = sectors / FRAMES_PER_SECOND;
        let frame = (sectors % FRAMES_PER_SECOND) as u8;
        let minute_u32 = total_seconds / SECONDS_PER_MINUTE;
        let minute = if minute_u32 > 255 {
            255
        } else {
            minute_u32 as u8
        };
        let second = (total_seconds % SECONDS_PER_MINUTE) as u8;
        Self {
            minute,
            second,
            frame,
        }
    }

    /// Converts MSF into raw frame count from `00:00:00` (without subtracting pregap).
    #[inline]
    pub const fn to_relative_lba(self) -> u32 {
        (self.minute as u32) * FRAMES_PER_MINUTE
            + (self.second as u32) * FRAMES_PER_SECOND
            + (self.frame as u32)
    }

    /// Converts absolute MSF into signed LBA (`-150` at `00:00:00`, `0` at `00:02:00`).
    #[inline]
    pub const fn to_signed_lba(self) -> i32 {
        self.to_relative_lba() as i32 - PREGAP_SECTORS as i32
    }

    /// Converts signed LBA (`>= -150`) into absolute MSF.
    #[inline]
    pub const fn from_signed_lba(lba: i32) -> Option<Self> {
        let shifted = match lba.checked_add(PREGAP_SECTORS as i32) {
            Some(v) => v,
            None => return None,
        };
        if shifted < 0 {
            return None;
        }
        Some(Self::from_relative_lba(shifted as u32))
    }

    /// Decodes a 3-byte BCD MSF triplet `(mm_bcd, ss_bcd, ff_bcd)`.
    #[inline]
    pub const fn from_bcd(m_bcd: u8, s_bcd: u8, f_bcd: u8) -> Result<Self, MsfError> {
        let minute = match bcd_to_u8(m_bcd) {
            Some(v) => v,
            None => return Err(MsfError::InvalidBcd(m_bcd)),
        };
        let second = match bcd_to_u8(s_bcd) {
            Some(v) => v,
            None => return Err(MsfError::InvalidBcd(s_bcd)),
        };
        let frame = match bcd_to_u8(f_bcd) {
            Some(v) => v,
            None => return Err(MsfError::InvalidBcd(f_bcd)),
        };
        Self::new(minute, second, frame)
    }

    /// Encodes `self` into a 3-byte packed BCD triplet `[mm_bcd, ss_bcd, ff_bcd]`.
    #[inline]
    pub const fn to_bcd(self) -> Result<[u8; 3], MsfError> {
        if self.second >= SECONDS_PER_MINUTE as u8 {
            return Err(MsfError::InvalidSecond(self.second));
        }
        if self.frame >= FRAMES_PER_SECOND as u8 {
            return Err(MsfError::InvalidFrame(self.frame));
        }
        let m = match u8_to_bcd(self.minute) {
            Some(v) => v,
            None => return Err(MsfError::MinuteOutOfBcdRange(self.minute)),
        };
        let s = match u8_to_bcd(self.second) {
            Some(v) => v,
            None => return Err(MsfError::InvalidSecond(self.second)),
        };
        let f = match u8_to_bcd(self.frame) {
            Some(v) => v,
            None => return Err(MsfError::InvalidFrame(self.frame)),
        };
        Ok([m, s, f])
    }

    /// Parses a `MM:SS:FF` timestamp string (used in `.cue` sheets).
    pub fn parse_str(s: &str) -> Result<Self, MsfError> {
        let mut parts = s.trim().split(':');
        let m_str = parts.next().ok_or(MsfError::InvalidString)?;
        let s_str = parts.next().ok_or(MsfError::InvalidString)?;
        let f_str = parts.next().ok_or(MsfError::InvalidString)?;
        if parts.next().is_some() {
            return Err(MsfError::InvalidString);
        }
        let minute: u8 = m_str.parse().map_err(|_| MsfError::InvalidString)?;
        let second: u8 = s_str.parse().map_err(|_| MsfError::InvalidString)?;
        let frame: u8 = f_str.parse().map_err(|_| MsfError::InvalidString)?;
        Self::new(minute, second, frame)
    }

    /// Adds `sectors` to this MSF, returning `None` if minute exceeds `u8::MAX`.
    #[inline]
    pub const fn checked_add_sectors(self, sectors: u32) -> Option<Self> {
        let total = match self.to_relative_lba().checked_add(sectors) {
            Some(v) => v,
            None => return None,
        };
        if total / FRAMES_PER_MINUTE > 255 {
            return None;
        }
        Some(Self::from_relative_lba(total))
    }

    /// Subtracts `sectors` from this MSF, returning `None` on underflow.
    #[inline]
    pub const fn checked_sub_sectors(self, sectors: u32) -> Option<Self> {
        let total = match self.to_relative_lba().checked_sub(sectors) {
            Some(v) => v,
            None => return None,
        };
        Some(Self::from_relative_lba(total))
    }

    /// Advances this MSF by 1 sector.
    #[inline]
    pub const fn next_sector(self) -> Option<Self> {
        self.checked_add_sectors(1)
    }
}

impl fmt::Display for Msf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:02}:{:02}:{:02}", self.minute, self.second, self.frame)
    }
}
