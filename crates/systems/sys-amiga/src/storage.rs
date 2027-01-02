// SPDX-License-Identifier: MIT
//! Commodore Amiga storage & expansion controllers:
//! - **4 Writable Floppy Drives (`DF0:`–`DF3:`, slots `0..=3`)**: 880 KiB DD (11 spt) / 1.76 MiB HD
//!   (22 spt) `.adf` backed by live [`BlockStorage`], clean-room AmigaDOS MFM track encoder/decoder,
//!   Paula Disk DMA (`DSKPT`, `DSKLEN` double-write latch, `DSKSYNC`, `DSKBYTR`, `DSKSYN`/`DSKBLK` IRQs),
//!   `floppy_turbo` speed toggle, hot-swap, and full `export_drive_bytes` / `flush`.
//! - **A1200 Gayle IDE + Autoconfig `.hdf` HDD (`HDF0:`, slot `4`)**: full ATA-1 task-file
//!   (`$DA0000..$DA3FFF`, Gayle ID `$DE1000 = 0xD0`, `IDENTIFY`, `READ/WRITE SECTORS`, `READ/WRITE MULTIPLE`,
//!   `FLUSH`, CHS & LBA28) wrapped in canonical [`CowBlockStorage`] (`WCOV` v1, 4 KiB sparse overlay).
//! - **Zorro II Autoconfig (`$E80000..$E8FFFF`)**: configures `2`/`4`/`8` MiB Fast RAM at `$200000`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError, MemoryBlockStorage};

use crate::cow::{CowBlockStorage, CowOverlayStats};
use crate::profile::{AMIGA_ADF_DD_BYTES, AMIGA_ADF_HD_BYTES};

/// Sector size in bytes for both `.adf` floppies and `.hdf` hard disks.
pub const SECTOR_BYTES: usize = 512;
/// Number of cylinders per Amiga `.adf` floppy.
pub const ADF_CYLINDERS: u8 = 80;
/// Number of heads/sides per `.adf` floppy.
pub const ADF_HEADS: u8 = 2;
/// Sectors per track on DD (`11`) and HD (`22`) `.adf` images.
pub const ADF_DD_SPT: usize = 11;
pub const ADF_HD_SPT: usize = 22;
/// MFM words per sector (`544` words = `1088` bytes).
pub const MFM_WORDS_PER_SECTOR: usize = 544;
/// MFM track gap padding words.
pub const MFM_TRACK_GAP_WORDS: usize = 350;

/// AmigaDOS MFM encoding helper: interleaves MFM clock bits onto odd/even data bits.
#[inline]
fn mfm_add_clock_bits(mut raw: u32, prev_lsb: u32) -> u32 {
    // Clear clock bit positions (odd bits 31,29,...,1), keep data bits (even bits 30,28,...,0).
    raw &= 0x5555_5555;
    let d_prev = (raw >> 1) | ((prev_lsb & 1) << 31);
    let d_curr = raw << 1;
    let clocks = !(d_prev | d_curr) & 0xAAAA_AAAA;
    raw | clocks
}

/// Encodes one 32-bit raw value's odd or even bits (already shifted to even positions) into 2 MFM words.
#[inline]
fn push_mfm_u32(out: &mut Vec<u16>, data_even_bits: u32, prev_bit: &mut u32) {
    let encoded = mfm_add_clock_bits(data_even_bits & 0x5555_5555, *prev_bit);
    out.push((encoded >> 16) as u16);
    out.push((encoded & 0xFFFF) as u16);
    *prev_bit = encoded & 1;
}

/// Decodes a pair of AmigaDOS MFM odd+even longwords back into one 32-bit raw big-endian value.
#[inline]
fn decode_mfm_long(odd_hi: u16, odd_lo: u16, even_hi: u16, even_lo: u16) -> u32 {
    let odd = ((u32::from(odd_hi) << 16) | u32::from(odd_lo)) & 0x5555_5555;
    let even = ((u32::from(even_hi) << 16) | u32::from(even_lo)) & 0x5555_5555;
    (odd << 1) | even
}

/// Encodes one complete AmigaDOS track (`11` DD or `22` HD sectors) into MFM 16-bit words.
pub fn encode_amigados_mfm_track(track_num: u8, raw_track: &[u8], spt: usize) -> Vec<u16> {
    let mut words = Vec::with_capacity(spt * MFM_WORDS_PER_SECTOR + MFM_TRACK_GAP_WORDS);
    let mut prev_bit = 0u32;

    for sec in 0..spt {
        let sec_off = sec * SECTOR_BYTES;
        let sec_data = if sec_off + SECTOR_BYTES <= raw_track.len() {
            &raw_track[sec_off..sec_off + SECTOR_BYTES]
        } else {
            &[0u8; SECTOR_BYTES]
        };

        // 2 words of MFM zero-gap (`0xAAAA`) + 2 sync words (`0x4489`, missing clock bit!).
        push_mfm_u32(&mut words, 0, &mut prev_bit);
        words.push(0x4489);
        words.push(0x4489);
        prev_bit = 1; // LSB of 0x4489 is 1

        // Format info longword: 0xFF, track (cyl*2 + side), sector, sectors_until_gap.
        let info = (0xFFu32 << 24)
            | (u32::from(track_num) << 16)
            | ((sec as u32) << 8)
            | ((spt - sec) as u32);
        let hdr_chk = ((info >> 1) ^ info) & 0x5555_5555;

        // Info odd/even
        push_mfm_u32(&mut words, info >> 1, &mut prev_bit);
        push_mfm_u32(&mut words, info, &mut prev_bit);

        // 16-byte OS recovery label (4 longs, all zeros -> 8 MFM longs = 16 words)
        for _ in 0..8 {
            push_mfm_u32(&mut words, 0, &mut prev_bit);
        }

        // Header checksum odd/even
        push_mfm_u32(&mut words, hdr_chk >> 1, &mut prev_bit);
        push_mfm_u32(&mut words, hdr_chk, &mut prev_bit);

        // Compute data checksum across 128 raw 32-bit big-endian longwords.
        let mut data_chk = 0u32;
        for chunk in sec_data.chunks_exact(4) {
            let v = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            data_chk ^= (v >> 1) ^ v;
        }
        data_chk &= 0x5555_5555;

        // Data checksum odd/even
        push_mfm_u32(&mut words, data_chk >> 1, &mut prev_bit);
        push_mfm_u32(&mut words, data_chk, &mut prev_bit);

        // 128 odd data longs (256 words)
        for chunk in sec_data.chunks_exact(4) {
            let v = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            push_mfm_u32(&mut words, v >> 1, &mut prev_bit);
        }
        // 128 even data longs (256 words)
        for chunk in sec_data.chunks_exact(4) {
            let v = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            push_mfm_u32(&mut words, v, &mut prev_bit);
        }
    }

    // Track gap fill
    words.resize(words.len() + MFM_TRACK_GAP_WORDS, 0xAAAA);
    words
}

/// Decodes AmigaDOS MFM sectors written by Paula Disk DMA back into raw track bytes.
/// Returns the number of valid sectors decoded and written into `raw_track`.
pub fn decode_amigados_mfm_track(mfm_words: &[u16], raw_track: &mut [u8], spt: usize) -> usize {
    let mut decoded = 0usize;
    let mut i = 0usize;
    while i + 542 <= mfm_words.len() {
        if mfm_words[i] == 0x4489 {
            // Skip any consecutive 0x4489 sync words
            while i < mfm_words.len() && mfm_words[i] == 0x4489 {
                i += 1;
            }
            // Need 2 (info odd) + 2 (info even) + 16 (label) + 4 (hdr chk) + 4 (data chk) + 512 (data) = 540 words
            if i + 540 > mfm_words.len() {
                break;
            }
            let info = decode_mfm_long(
                mfm_words[i],
                mfm_words[i + 1],
                mfm_words[i + 2],
                mfm_words[i + 3],
            );
            let fmt = (info >> 24) as u8;
            let sec = ((info >> 8) & 0xFF) as usize;
            if fmt == 0xFF && sec < spt {
                let data_odd_base = i + 28;
                let data_even_base = i + 28 + 256;
                let sec_off = sec * SECTOR_BYTES;
                if sec_off + SECTOR_BYTES <= raw_track.len() {
                    for l in 0..128usize {
                        let o = data_odd_base + l * 2;
                        let e = data_even_base + l * 2;
                        let val = decode_mfm_long(
                            mfm_words[o],
                            mfm_words[o + 1],
                            mfm_words[e],
                            mfm_words[e + 1],
                        );
                        let bytes = val.to_be_bytes();
                        raw_track[sec_off + l * 4..sec_off + l * 4 + 4].copy_from_slice(&bytes);
                    }
                    decoded += 1;
                }
                i += 540;
                continue;
            }
        }
        i += 1;
    }
    decoded
}

/// Serializable per-drive mechanical & disk-change metadata (stored in WMLT SaveState).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FloppyDriveSaveMeta {
    pub cylinder: u8,
    pub side: u8,
    pub motor_on: bool,
    pub disk_changed: bool,
    pub track_word_pos: u32,
    pub id_shift_bit: u8,
    pub id_reset_pending: bool,
    pub write_mfm_buf: Vec<u16>,
}

/// Single Amiga 3.5" floppy drive (`DF0:`..`DF3:`).
pub struct FloppyDrive {
    storage: Option<Box<dyn BlockStorage>>,
    pub is_hd: bool,
    pub write_protected: bool,
    pub dirty: bool,
    pub cylinder: u8,
    pub side: u8,
    pub motor_on: bool,
    pub disk_changed: bool,
    pub track_word_pos: u32,
    /// Drive ID shift bit index (clocked on `/SELx` rising edge while motor off:
    /// 32-bit `0x0000_0000` DD `DRT_AMIGA` or `0xAAAA_AAAA` HD `DRT_150RPM`).
    pub id_shift_bit: u8,
    /// Set on motor ON->OFF pulse so the motor-off `/SELx` rising edge leaves `id_shift_bit = 0`.
    pub id_reset_pending: bool,
    /// Cached MFM words for `(cached_track)`.
    cached_track: Option<u8>,
    mfm_cache: Vec<u16>,
    /// Accumulator for Paula MFM write DMA before committing decoded sectors to `storage`.
    write_mfm_buf: Vec<u16>,
}

impl Default for FloppyDrive {
    fn default() -> Self {
        Self::new()
    }
}

impl FloppyDrive {
    pub fn new() -> Self {
        Self {
            storage: None,
            is_hd: false,
            write_protected: false,
            dirty: false,
            cylinder: 0,
            side: 0,
            motor_on: false,
            disk_changed: true,
            track_word_pos: 0,
            id_shift_bit: 0,
            id_reset_pending: false,
            cached_track: None,
            mfm_cache: Vec::new(),
            write_mfm_buf: Vec::new(),
        }
    }

    #[inline]
    pub fn is_mounted(&self) -> bool {
        self.storage.is_some()
    }

    #[inline]
    pub fn spt(&self) -> usize {
        if self.is_hd {
            ADF_HD_SPT
        } else {
            ADF_DD_SPT
        }
    }

    #[inline]
    pub fn current_track_index(&self) -> u8 {
        self.cylinder
            .saturating_mul(2)
            .saturating_add(self.side & 1)
    }

    /// Mounts a `.adf` image (`BlockStorage`) into this drive at cold boot (`/CHNG` inactive).
    pub fn mount(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        self.mount_with_hotswap(storage, false)
    }

    /// Mounts a `.adf` image (`BlockStorage`), setting `disk_changed = true` on runtime hot-swap
    /// (`hot_swap == true`) so real Kickstart `trackdisk.device` observes `/CHNG` low until `STEP`.
    pub fn mount_with_hotswap(
        &mut self,
        storage: Box<dyn BlockStorage>,
        hot_swap: bool,
    ) -> Result<(), CoreError> {
        let len = storage.len() as usize;
        if len < SECTOR_BYTES * 2 {
            return Err(CoreError::InvalidMedia(format!(
                "Amiga .adf image too small ({len} bytes)"
            )));
        }
        self.is_hd = len >= AMIGA_ADF_HD_BYTES;
        self.write_protected = !storage.is_writable();
        self.storage = Some(storage);
        self.dirty = false;
        self.disk_changed = hot_swap;
        self.cached_track = None;
        self.mfm_cache.clear();
        self.write_mfm_buf.clear();
        self.track_word_pos = 0;
        Ok(())
    }

    /// Ejects any mounted `.adf` image cleanly.
    pub fn eject(&mut self) {
        self.storage = None;
        self.is_hd = false;
        self.write_protected = false;
        self.dirty = false;
        self.disk_changed = true; // No disk -> /CHNG low (active)
        self.cached_track = None;
        self.mfm_cache.clear();
        self.write_mfm_buf.clear();
    }

    /// Steps the drive head one cylinder inward (`dir == false`) or outward (`dir == true`).
    pub fn step(&mut self, dir_outward: bool) {
        if dir_outward {
            self.cylinder = self.cylinder.saturating_sub(1);
        } else if self.cylinder + 1 < ADF_CYLINDERS {
            self.cylinder += 1;
        }
        if self.storage.is_some() {
            self.disk_changed = false;
        }
        self.cached_track = None;
        self.track_word_pos = 0;
    }

    /// Reads raw bytes directly from the `.adf` image (used by HLE Kickstart `trackdisk.device`).
    pub fn read_raw(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, CoreError> {
        let Some(storage) = self.storage.as_mut() else {
            return Err(CoreError::InvalidState(String::from(
                "no floppy mounted in drive",
            )));
        };
        let len = storage.len();
        if offset >= len {
            out.fill(0);
            return Ok(0);
        }
        let avail = ((len - offset) as usize).min(out.len());
        let n = storage.read_at(offset, &mut out[..avail])?;
        if n < out.len() {
            out[n..].fill(0);
        }
        Ok(n)
    }

    /// Writes raw bytes directly to the `.adf` image (used by HLE Kickstart `trackdisk.device`).
    pub fn write_raw(&mut self, offset: u64, data: &[u8]) -> Result<usize, CoreError> {
        let Some(storage) = self.storage.as_mut() else {
            return Err(CoreError::InvalidState(String::from(
                "no floppy mounted in drive",
            )));
        };
        if !storage.is_writable() {
            return Err(CoreError::InvalidState(String::from(
                "floppy disk is write-protected",
            )));
        }
        let n = storage.write_at(offset, data)?;
        self.dirty = true;
        self.cached_track = None;
        Ok(n)
    }

    /// Ensures the current `(cylinder, side)` track is MFM-encoded into `mfm_cache`.
    fn ensure_mfm_track(&mut self) {
        let trk = self.current_track_index();
        if self.cached_track == Some(trk) && !self.mfm_cache.is_empty() {
            return;
        }
        let spt = self.spt();
        let track_bytes = spt * SECTOR_BYTES;
        let mut raw = vec![0u8; track_bytes];
        let offset = u64::from(trk) * (track_bytes as u64);
        if let Some(storage) = self.storage.as_mut() {
            let len = storage.len();
            if offset < len {
                let avail = ((len - offset) as usize).min(track_bytes);
                let _ = storage.read_at(offset, &mut raw[..avail]);
            }
        }
        self.mfm_cache = encode_amigados_mfm_track(trk, &raw, spt);
        self.cached_track = Some(trk);
    }

    /// Reads the next MFM 16-bit word from the rotating track, returning `(word, index_pulse)`.
    pub fn read_next_mfm_word(&mut self) -> (u16, bool) {
        if self.storage.is_none() {
            return (0xAAAA, false);
        }
        self.ensure_mfm_track();
        let len = self.mfm_cache.len().max(1) as u32;
        let idx = (self.track_word_pos % len) as usize;
        let w = self.mfm_cache[idx];
        self.track_word_pos = (self.track_word_pos + 1) % len;
        (w, self.track_word_pos == 0)
    }

    /// Appends a written MFM 16-bit word during Paula write DMA.
    pub fn push_write_mfm_word(&mut self, word: u16) {
        if self.storage.is_some() && !self.write_protected {
            self.write_mfm_buf.push(word);
        }
    }

    /// Commits accumulated Paula MFM write DMA words back to the `.adf` `BlockStorage`.
    pub fn commit_write_mfm(&mut self) -> usize {
        if self.write_mfm_buf.is_empty() || self.write_protected {
            self.write_mfm_buf.clear();
            return 0;
        }
        let spt = self.spt();
        let trk = self.current_track_index();
        let track_bytes = spt * SECTOR_BYTES;
        let offset = u64::from(trk) * (track_bytes as u64);
        let mut raw = vec![0u8; track_bytes];
        if let Some(storage) = self.storage.as_mut() {
            let len = storage.len();
            if offset < len {
                let avail = ((len - offset) as usize).min(track_bytes);
                let _ = storage.read_at(offset, &mut raw[..avail]);
            }
        }
        let decoded = decode_amigados_mfm_track(&self.write_mfm_buf, &mut raw, spt);
        self.write_mfm_buf.clear();
        if decoded > 0 {
            if let Some(storage) = self.storage.as_mut() {
                if storage.is_writable() && offset + (track_bytes as u64) <= storage.len() {
                    let _ = storage.write_at(offset, &raw);
                    self.dirty = true;
                    self.cached_track = None;
                }
            }
        }
        decoded
    }

    /// Exports the full `.adf` image bytes for persistent host saving.
    pub fn export_bytes(&mut self) -> Vec<u8> {
        let Some(storage) = self.storage.as_mut() else {
            return Vec::new();
        };
        let len = (storage.len() as usize).min(AMIGA_ADF_HD_BYTES * 2);
        let mut out = vec![0u8; len];
        let _ = storage.read_at(0, &mut out);
        out
    }

    pub fn flush(&mut self) -> Result<(), CoreError> {
        if let Some(storage) = self.storage.as_mut() {
            storage.flush()?;
        }
        self.dirty = false;
        Ok(())
    }

    /// Returns the number of MFM words buffered in an in-flight write DMA transfer.
    #[inline]
    pub fn write_mfm_buf_len(&self) -> usize {
        self.write_mfm_buf.len()
    }

    pub fn save_meta(&self) -> FloppyDriveSaveMeta {
        FloppyDriveSaveMeta {
            cylinder: self.cylinder,
            side: self.side,
            motor_on: self.motor_on,
            disk_changed: self.disk_changed,
            track_word_pos: self.track_word_pos,
            id_shift_bit: self.id_shift_bit,
            id_reset_pending: self.id_reset_pending,
            write_mfm_buf: self.write_mfm_buf.clone(),
        }
    }

    pub fn load_meta(&mut self, meta: &FloppyDriveSaveMeta) {
        self.cylinder = meta.cylinder.min(ADF_CYLINDERS - 1);
        self.side = meta.side & 1;
        self.motor_on = meta.motor_on;
        self.disk_changed = meta.disk_changed;
        self.track_word_pos = meta.track_word_pos;
        self.id_shift_bit = meta.id_shift_bit & 31;
        self.id_reset_pending = meta.id_reset_pending;
        self.write_mfm_buf = meta.write_mfm_buf.clone();
        self.cached_track = None;
    }
}

/// Serializable state of the Paula floppy controller + 4 drives metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaulaFloppySaveState {
    pub dskpt: u32,
    pub dsklen: u16,
    pub dsklen_armed: bool,
    pub dsksync: u16,
    pub dskbytr: u16,
    pub dma_active: bool,
    pub dma_write: bool,
    pub dma_words_rem: u16,
    pub waiting_sync: bool,
    pub prev_ciab_prb: u8,
    pub selected_mask: u8,
    pub turbo: bool,
    pub drives: [FloppyDriveSaveMeta; 4],
}

/// Paula MFM floppy DMA controller owning `DF0:`–`DF3:` (`slots 0..=3`).
pub struct PaulaFloppyController {
    pub drives: [FloppyDrive; 4],
    pub dskpt: u32,
    pub dsklen: u16,
    /// Paula requires two consecutive `DSKLEN` writes with bit 15 (`DMAEN`) set to start DMA.
    pub dsklen_armed: bool,
    pub dsksync: u16,
    pub dskbytr: u16,
    pub dma_active: bool,
    pub dma_write: bool,
    pub dma_words_rem: u16,
    pub waiting_sync: bool,
    pub prev_ciab_prb: u8,
    /// Active-high bitmask of currently selected drives (`bit 0 = DF0 .. bit 3 = DF3`).
    pub selected_mask: u8,
    pub turbo: bool,
    pub dma_blocks_completed: u32,
}

impl Default for PaulaFloppyController {
    fn default() -> Self {
        Self::new()
    }
}

impl PaulaFloppyController {
    pub fn new() -> Self {
        Self {
            drives: [
                FloppyDrive::new(),
                FloppyDrive::new(),
                FloppyDrive::new(),
                FloppyDrive::new(),
            ],
            dskpt: 0,
            dsklen: 0,
            dsklen_armed: false,
            dsksync: 0x4489,
            dskbytr: 0,
            dma_active: false,
            dma_write: false,
            dma_words_rem: 0,
            waiting_sync: false,
            prev_ciab_prb: 0xFF,
            selected_mask: 0,
            turbo: false,
            dma_blocks_completed: 0,
        }
    }

    pub fn reset(&mut self) {
        self.dskpt = 0;
        self.dsklen = 0;
        self.dsklen_armed = false;
        self.dsksync = 0x4489;
        self.dskbytr = 0;
        self.dma_active = false;
        self.dma_write = false;
        self.dma_words_rem = 0;
        self.waiting_sync = false;
        self.prev_ciab_prb = 0xFF;
        self.selected_mask = 0;
        for d in &mut self.drives {
            d.cylinder = 0;
            d.side = 0;
            d.motor_on = false;
            d.disk_changed = !d.is_mounted();
            d.track_word_pos = 0;
            d.id_shift_bit = 0;
            d.id_reset_pending = false;
            d.cached_track = None;
            d.write_mfm_buf.clear();
        }
    }

    /// Returns index of the lowest-numbered currently selected drive (`0..4`), if any.
    #[inline]
    pub fn active_drive_index(&self) -> Option<usize> {
        (0..4).find(|&i| (self.selected_mask & (1u8 << i)) != 0)
    }

    /// Processes `CIAB PRB` output transitions (motor latch, drive select, side, dir, step pulse).
    pub fn on_ciab_prb_write(&mut self, prb_out: u8) {
        let prev = self.prev_ciab_prb;
        self.prev_ciab_prb = prb_out;

        let mtr_low = (prb_out & 0x80) == 0;
        let side = u8::from((prb_out & 0x04) == 0); // /SIDE=0 -> head 1, /SIDE=1 -> head 0
        let dir_outward = (prb_out & 0x02) != 0; // DIR=1 -> outward toward track 0
        let step_falling = (prev & 0x01) != 0 && (prb_out & 0x01) == 0;

        self.selected_mask = 0;
        for i in 0..4 {
            let sel_bit = 1u8 << (3 + i);
            let now_sel = (prb_out & sel_bit) == 0;
            let prev_sel = (prev & sel_bit) == 0;

            if now_sel {
                self.selected_mask |= 1u8 << i;
                self.drives[i].side = side;
                if !prev_sel {
                    // Falling edge of /SELx latches /MTR into drive motor flip-flop.
                    let was_motor_on = self.drives[i].motor_on;
                    self.drives[i].motor_on = mtr_low;
                    if self.drives[i].motor_on {
                        self.drives[i].id_shift_bit = 0;
                        self.drives[i].id_reset_pending = false;
                    } else if was_motor_on {
                        // Motor ON -> OFF resets the 32-bit Drive ID shift register to bit 0;
                        // suppress increment on the rising edge of this motor-off pulse.
                        self.drives[i].id_shift_bit = 0;
                        self.drives[i].id_reset_pending = true;
                    }
                }
                if step_falling {
                    self.drives[i].step(dir_outward);
                }
            } else if prev_sel && !self.drives[i].motor_on {
                // Rising edge of /SELx while motor is off advances the Drive ID shift register.
                if self.drives[i].id_reset_pending {
                    self.drives[i].id_reset_pending = false;
                } else {
                    self.drives[i].id_shift_bit = self.drives[i].id_shift_bit.wrapping_add(1) & 31;
                }
            }
        }
    }

    /// Computes live active-low floppy status bits (`bits 5..2`) for `CIAA PRA` input.
    /// - bit 5 = `/RDY` (0 = ready / motor on & disk present, or drive ID bit when motor off)
    /// - bit 4 = `/TK0` (0 = head on cylinder 0)
    /// - bit 3 = `/WPROT` (0 = write protected)
    /// - bit 2 = `/CHNG` (0 = disk changed / no disk)
    pub fn ciaa_pra_status_bits(&self) -> u8 {
        let mut bits = 0x3Cu8; // Default all high (inactive)
        let Some(idx) = self.active_drive_index() else {
            return bits;
        };
        let d = &self.drives[idx];
        if d.motor_on {
            if d.is_mounted() {
                bits &= !0x20; // /RDY active low
            }
        } else {
            // 32-bit Drive ID shift register (Amiga HRM Appendix F):
            // 3.5" DD (`DRT_AMIGA`, including attached empty slots DF0..DF3) = `0x0000_0000`,
            // 3.5" HD (`DRT_150RPM`) = `0xAAAA_AAAA`.
            let id_word: u32 = if d.is_hd { 0xAAAA_AAAA } else { 0x0000_0000 };
            let id_bit = (id_word >> (31 - (d.id_shift_bit & 31))) & 1;
            if id_bit == 0 {
                bits &= !0x20;
            }
        }
        if d.cylinder == 0 {
            bits &= !0x10; // /TK0 active low
        }
        if d.write_protected {
            bits &= !0x08; // /WPROT active low
        }
        if d.disk_changed || !d.is_mounted() {
            bits &= !0x04; // /CHNG active low
        }
        bits
    }

    /// Writes `DSKPTH` (`$020`), `DSKPTL` (`$022`), `DSKLEN` (`$024`), `DSKSYNC` (`$07E`).
    pub fn write_reg(&mut self, reg: u16, val: u16, adkcon: u16, chip_mask: u32) {
        match reg {
            0x020 => {
                self.dskpt =
                    ((self.dskpt & 0x0000_FFFF) | ((u32::from(val) & 0x001F) << 16)) & chip_mask
            }
            0x022 => {
                self.dskpt = ((self.dskpt & 0x001F_0000) | u32::from(val & 0xFFFE)) & chip_mask
            }
            0x024 => {
                let dmaen = (val & 0x8000) != 0;
                let write = (val & 0x4000) != 0;
                let len = val & 0x3FFF;
                if !dmaen {
                    if self.dma_active && self.dma_write {
                        if let Some(idx) = self.active_drive_index() {
                            self.drives[idx].commit_write_mfm();
                        }
                    }
                    self.dma_active = false;
                    self.dsklen_armed = false;
                    self.dma_words_rem = 0;
                } else if self.dsklen_armed && len > 0 {
                    // Second consecutive write with bit 15 set starts Paula Disk DMA!
                    self.dma_active = true;
                    self.dma_write = write;
                    self.dma_words_rem = len;
                    self.waiting_sync = !write && (adkcon & 0x0400) != 0; // ADKCON WORDSYNC
                    if write {
                        if let Some(idx) = self.active_drive_index() {
                            self.drives[idx].write_mfm_buf.clear();
                        }
                    }
                } else {
                    self.dsklen_armed = true;
                }
                self.dsklen = val;
            }
            0x07E => self.dsksync = val,
            _ => {}
        }
    }

    /// Side-effect-free peek of `DSKBYTR` (`$01A`) for debugger inspection.
    pub fn peek_dskbytr(&self) -> u16 {
        let mut val = self.dskbytr & 0x90FF;
        if self.dma_active {
            val |= 0x4000;
            if self.dma_write {
                val |= 0x2000;
            }
        }
        val
    }

    /// Reads `DSKBYTR` (`$01A`) exposing live status & MFM byte.
    pub fn read_dskbytr(&mut self) -> u16 {
        let val = self.peek_dskbytr();
        self.dskbytr &= !0x8000;
        val
    }

    /// Steps floppy rotation & Paula Disk DMA once per scanline.
    /// Returns `(intreq_bits, ciab_index_pulse)` where `intreq_bits` may set `DSKSYN` (`1<<12`)
    /// and/or `DSKBLK` (`1<<1`).
    pub fn step_scanline<F>(
        &mut self,
        dmacon: u16,
        chip_ram: &mut [u8],
        mut mark_chip_dirty: F,
    ) -> (u16, bool)
    where
        F: FnMut(u32),
    {
        let mut irq_bits = 0u16;
        let mut index_pulse = false;
        let Some(drv_idx) = self.active_drive_index() else {
            return (0, false);
        };

        // Disk only rotates (and DMA only runs) when the selected drive's motor is spinning
        // and a disk is inserted!
        if !self.drives[drv_idx].motor_on || !self.drives[drv_idx].is_mounted() {
            return (0, false);
        }

        let words_per_line = if self.turbo { 512usize } else { 32usize };
        let dma_enabled = self.dma_active && (dmacon & 0x0210) == 0x0210;

        if !dma_enabled {
            // Free-running disk rotation with DMA off: continuously updates DSKBYTR (`BYTEREADY`),
            // detects DSKSYNC (`DSKSYN`), and asserts `/INDEX` (`CIAB icr::FLG`) once per revolution!
            for _ in 0..words_per_line {
                let (w, idx) = self.drives[drv_idx].read_next_mfm_word();
                if idx {
                    index_pulse = true;
                }
                let matched = w == self.dsksync;
                if matched {
                    irq_bits |= 1u16 << 12; // DSKSYN
                }
                self.dskbytr = 0x8000 | if matched { 0x1000 } else { 0 } | (w & 0x00FF);
            }
            return (irq_bits, index_pulse);
        }

        let chip_mask = (chip_ram.len().saturating_sub(1)) as u32 & !1;

        for _ in 0..words_per_line {
            if !self.dma_active || self.dma_words_rem == 0 {
                break;
            }
            if self.dma_write {
                let (_, idx) = self.drives[drv_idx].read_next_mfm_word();
                if idx {
                    index_pulse = true;
                }
                let a = (self.dskpt & chip_mask) as usize;
                let w = if a + 1 < chip_ram.len() {
                    u16::from_be_bytes([chip_ram[a], chip_ram[a + 1]])
                } else {
                    0
                };
                self.dskpt = self.dskpt.wrapping_add(2) & chip_mask;
                self.drives[drv_idx].push_write_mfm_word(w);
                self.dskbytr = 0xE000 | (w & 0x00FF);
                self.dma_words_rem -= 1;
            } else {
                let (w, idx) = self.drives[drv_idx].read_next_mfm_word();
                if idx {
                    index_pulse = true;
                }
                let matched = w == self.dsksync;
                if matched {
                    irq_bits |= 1u16 << 12; // DSKSYN
                }
                if self.waiting_sync {
                    if matched {
                        self.waiting_sync = false;
                        // Write the sync word or start immediately on following word (Amiga stores words after sync)
                        self.dskbytr = 0xD000 | (w & 0x00FF);
                    }
                    continue;
                }
                let a = (self.dskpt & chip_mask) as usize;
                if a + 1 < chip_ram.len() {
                    let [hi, lo] = w.to_be_bytes();
                    chip_ram[a] = hi;
                    chip_ram[a + 1] = lo;
                    mark_chip_dirty(a as u32);
                }
                self.dskpt = self.dskpt.wrapping_add(2) & chip_mask;
                self.dskbytr = 0xC000 | if matched { 0x1000 } else { 0 } | (w & 0x00FF);
                self.dma_words_rem -= 1;
            }

            if self.dma_words_rem == 0 {
                if self.dma_write {
                    self.drives[drv_idx].commit_write_mfm();
                }
                self.dma_active = false;
                self.dsklen_armed = false;
                self.dma_blocks_completed = self.dma_blocks_completed.wrapping_add(1);
                irq_bits |= 1u16 << 1; // DSKBLK
                break;
            }
        }

        (irq_bits, index_pulse)
    }

    pub fn any_dirty(&self) -> bool {
        self.drives.iter().any(|d| d.dirty)
    }

    pub fn flush_all(&mut self) -> Result<(), CoreError> {
        for d in &mut self.drives {
            d.flush()?;
        }
        Ok(())
    }

    pub fn save_state(&self) -> PaulaFloppySaveState {
        PaulaFloppySaveState {
            dskpt: self.dskpt,
            dsklen: self.dsklen,
            dsklen_armed: self.dsklen_armed,
            dsksync: self.dsksync,
            dskbytr: self.dskbytr,
            dma_active: self.dma_active,
            dma_write: self.dma_write,
            dma_words_rem: self.dma_words_rem,
            waiting_sync: self.waiting_sync,
            prev_ciab_prb: self.prev_ciab_prb,
            selected_mask: self.selected_mask,
            turbo: self.turbo,
            drives: [
                self.drives[0].save_meta(),
                self.drives[1].save_meta(),
                self.drives[2].save_meta(),
                self.drives[3].save_meta(),
            ],
        }
    }

    pub fn load_state(&mut self, s: &PaulaFloppySaveState) {
        self.dskpt = s.dskpt;
        self.dsklen = s.dsklen;
        self.dsklen_armed = s.dsklen_armed;
        self.dsksync = s.dsksync;
        self.dskbytr = s.dskbytr;
        self.dma_active = s.dma_active;
        self.dma_write = s.dma_write;
        self.dma_words_rem = s.dma_words_rem;
        self.waiting_sync = s.waiting_sync;
        self.prev_ciab_prb = s.prev_ciab_prb;
        self.selected_mask = s.selected_mask;
        self.turbo = s.turbo;
        for i in 0..4 {
            self.drives[i].load_meta(&s.drives[i]);
        }
    }
}

// =============================================================================
// A1200 Gayle IDE Controller + CoW WCOV .hdf Storage (`HDF0:`, slot 4)
// =============================================================================

/// Serializable Gayle IDE register & transfer buffer state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GayleIdeSaveState {
    pub features: u8,
    pub error: u8,
    pub sector_count: u8,
    pub lba_lo: u8,
    pub lba_mid: u8,
    pub lba_hi: u8,
    pub drive_head: u8,
    pub status: u8,
    pub dev_ctrl: u8,
    pub gayle_intchg: u8,
    pub gayle_intena: u8,
    pub gayle_id_bit: u8,
    pub multiple_sectors: u8,
    pub transfer_sectors_rem: u16,
    pub transfer_lba: u32,
    pub transfer_write: bool,
    pub buf_pos: u16,
    pub buf_len: u16,
    pub buf: Vec<u8>,
}

/// A1200 Gayle IDE controller backed by [`CowBlockStorage`] (`WCOV` v1) for `.hdf` HDD images.
pub struct GayleIdeController {
    cow: Option<CowBlockStorage>,
    pub features: u8,
    pub error: u8,
    pub sector_count: u8,
    pub lba_lo: u8,
    pub lba_mid: u8,
    pub lba_hi: u8,
    pub drive_head: u8,
    pub status: u8,
    pub dev_ctrl: u8,
    pub gayle_intchg: u8,
    pub gayle_intena: u8,
    pub gayle_id_bit: u8,
    pub multiple_sectors: u8,
    pub transfer_sectors_rem: u16,
    pub transfer_lba: u32,
    pub transfer_write: bool,
    pub buf_pos: u16,
    pub buf_len: u16,
    pub buf: [u8; SECTOR_BYTES],
    pub sectors_read_total: u32,
    pub sectors_written_total: u32,
}

impl Default for GayleIdeController {
    fn default() -> Self {
        Self::new()
    }
}

impl GayleIdeController {
    pub fn new() -> Self {
        Self {
            cow: None,
            features: 0,
            error: 0x01,
            sector_count: 1,
            lba_lo: 1,
            lba_mid: 0,
            lba_hi: 0,
            drive_head: 0xA0,
            status: 0x50, // DRDY | DSC
            dev_ctrl: 0,
            gayle_intchg: 0,
            gayle_intena: 0,
            gayle_id_bit: 0,
            multiple_sectors: 1,
            transfer_sectors_rem: 0,
            transfer_lba: 0,
            transfer_write: false,
            buf_pos: 0,
            buf_len: 0,
            buf: [0u8; SECTOR_BYTES],
            sectors_read_total: 0,
            sectors_written_total: 0,
        }
    }

    pub fn reset(&mut self) {
        self.features = 0;
        self.error = 0x01;
        self.sector_count = 1;
        self.lba_lo = 1;
        self.lba_mid = 0;
        self.lba_hi = 0;
        self.drive_head = 0xA0;
        self.status = if self.cow.is_some() { 0x50 } else { 0x00 };
        self.dev_ctrl = 0;
        self.gayle_intchg = 0;
        self.gayle_intena = 0;
        self.gayle_id_bit = 0;
        self.transfer_sectors_rem = 0;
        self.transfer_lba = 0;
        self.transfer_write = false;
        self.buf_pos = 0;
        self.buf_len = 0;
        self.buf.fill(0);
    }

    pub fn mount_hdf(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        if storage.len() < SECTOR_BYTES as u64 {
            return Err(CoreError::InvalidMedia(format!(
                "Amiga .hdf image too small ({} bytes)",
                storage.len()
            )));
        }
        self.cow = Some(CowBlockStorage::new(storage));
        self.reset();
        Ok(())
    }

    pub fn eject_hdf(&mut self) {
        self.cow = None;
        self.reset();
    }

    #[inline]
    pub fn is_mounted(&self) -> bool {
        self.cow.is_some()
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.cow.as_ref().is_some_and(|c| c.is_dirty())
    }

    pub fn total_sectors(&self) -> u32 {
        self.cow
            .as_ref()
            .map(|c| (c.len() / (SECTOR_BYTES as u64)).min(u64::from(u32::MAX)) as u32)
            .unwrap_or(0)
    }

    pub fn cow_stats(&self) -> CowOverlayStats {
        match &self.cow {
            Some(c) => c.stats(),
            None => CowOverlayStats::default(),
        }
    }

    pub fn cow_stats_json(&self) -> String {
        self.cow_stats().to_json_string()
    }

    pub fn export_cow_overlay(&self) -> Vec<u8> {
        match &self.cow {
            Some(c) => c.export_overlay_bytes(),
            None => Vec::new(),
        }
    }

    pub fn import_cow_overlay(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let Some(cow) = self.cow.as_mut() else {
            if bytes.is_empty() {
                return Ok(());
            }
            return Err(CoreError::InvalidState(String::from(
                "cannot import WCOV overlay: no HDF0 image mounted",
            )));
        };
        cow.import_overlay_bytes(bytes)?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<(), CoreError> {
        if let Some(c) = self.cow.as_mut() {
            c.flush()?;
        }
        Ok(())
    }

    /// Direct raw read for HLE Kickstart `scsi.device`.
    pub fn read_raw(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, CoreError> {
        let Some(cow) = self.cow.as_mut() else {
            return Err(CoreError::InvalidState(String::from("no HDF0 mounted")));
        };
        Ok(cow.read_at(offset, out)?)
    }

    /// Direct raw write for HLE Kickstart `scsi.device` (goes through `CowBlockStorage`).
    pub fn write_raw(&mut self, offset: u64, data: &[u8]) -> Result<usize, CoreError> {
        let Some(cow) = self.cow.as_mut() else {
            return Err(CoreError::InvalidState(String::from("no HDF0 mounted")));
        };
        Ok(cow.write_at(offset, data)?)
    }

    #[inline]
    pub fn irq_active(&self) -> bool {
        (self.gayle_intchg & self.gayle_intena & 0x80) != 0
    }

    /// Latches Gayle IDE interrupt bit 7 unless ATA `dev_ctrl` bit 1 (`nIEN`) suppresses IRQs.
    #[inline]
    fn raise_ide_irq(&mut self) {
        if (self.dev_ctrl & 0x02) == 0 {
            self.gayle_intchg |= 0x80;
        }
    }

    /// Computes active ATA sector LBA from LBA28 or CHS task-file registers.
    fn current_lba(&self) -> u32 {
        if (self.drive_head & 0x40) != 0 {
            // LBA28 mode
            u32::from(self.lba_lo)
                | (u32::from(self.lba_mid) << 8)
                | (u32::from(self.lba_hi) << 16)
                | (u32::from(self.drive_head & 0x0F) << 24)
        } else {
            // CHS mode (16 heads x 63 sectors geometry)
            let cyl = u32::from(self.lba_mid) | (u32::from(self.lba_hi) << 8);
            let head = u32::from(self.drive_head & 0x0F);
            let sec = u32::from(self.lba_lo.max(1)) - 1;
            (cyl * 16 + head) * 63 + sec
        }
    }

    fn load_sector_for_read(&mut self, lba: u32) -> bool {
        let Some(cow) = self.cow.as_mut() else {
            return false;
        };
        let off = u64::from(lba) * (SECTOR_BYTES as u64);
        if off + (SECTOR_BYTES as u64) > cow.len() {
            return false;
        }
        self.buf.fill(0);
        if cow.read_at(off, &mut self.buf).is_ok() {
            self.buf_pos = 0;
            self.buf_len = SECTOR_BYTES as u16;
            self.sectors_read_total = self.sectors_read_total.wrapping_add(1);
            true
        } else {
            false
        }
    }

    fn commit_sector_write(&mut self, lba: u32) -> bool {
        let Some(cow) = self.cow.as_mut() else {
            return false;
        };
        let off = u64::from(lba) * (SECTOR_BYTES as u64);
        if off + (SECTOR_BYTES as u64) > cow.len() {
            return false;
        }
        if cow.write_at(off, &self.buf).is_ok() {
            self.sectors_written_total = self.sectors_written_total.wrapping_add(1);
            true
        } else {
            false
        }
    }

    fn build_identify_sector(&mut self) {
        self.buf.fill(0);
        let total = self.total_sectors();
        let sectors = 63u16;
        let heads = 16u16;
        let cyls = (total / (u32::from(heads) * u32::from(sectors))).clamp(1, 16_383) as u16;
        let put_word = |buf: &mut [u8; 512], word_idx: usize, v: u16| {
            let [hi, lo] = v.to_be_bytes();
            buf[word_idx * 2] = hi;
            buf[word_idx * 2 + 1] = lo;
        };
        put_word(&mut self.buf, 0, 0x0040); // Fixed disk
        put_word(&mut self.buf, 1, cyls);
        put_word(&mut self.buf, 3, heads);
        put_word(&mut self.buf, 6, sectors);
        // Model string (words 27..46): "WASMULATOR AMIGA IDE HDF"
        let model = b"WASMULATOR AMIGA IDE HDF                ";
        self.buf[54..94].copy_from_slice(model);
        put_word(&mut self.buf, 47, 0x8010); // Max 16 sectors per multiple
        put_word(&mut self.buf, 49, 0x0200); // LBA supported
        put_word(&mut self.buf, 60, (total & 0xFFFF) as u16);
        put_word(&mut self.buf, 61, (total >> 16) as u16);
        self.buf_pos = 0;
        self.buf_len = SECTOR_BYTES as u16;
    }

    fn execute_command(&mut self, cmd: u8) {
        if self.cow.is_none() || (self.drive_head & 0x10) != 0 {
            // Only master drive 0 is attached
            self.error = 0x04; // ABRT
            self.status = 0x51; // DRDY | DSC | ERR
            return;
        }
        self.error = 0;
        self.transfer_write = false;
        let count = if self.sector_count == 0 {
            256u16
        } else {
            u16::from(self.sector_count)
        };
        match cmd {
            0xEC => {
                // IDENTIFY DEVICE
                self.build_identify_sector();
                self.transfer_sectors_rem = 1;
                self.status = 0x58; // DRDY | DSC | DRQ
                self.raise_ide_irq();
            }
            0x20 | 0x21 | 0xC4 => {
                // READ SECTORS / READ MULTIPLE
                let lba = self.current_lba();
                self.transfer_lba = lba;
                self.transfer_sectors_rem = count;
                if self.load_sector_for_read(lba) {
                    self.status = 0x58; // DRDY | DSC | DRQ
                    self.raise_ide_irq();
                } else {
                    self.error = 0x10; // IDNF
                    self.status = 0x51;
                }
            }
            0x30 | 0x31 | 0xC5 => {
                // WRITE SECTORS / WRITE MULTIPLE
                let lba = self.current_lba();
                self.transfer_lba = lba;
                self.transfer_sectors_rem = count;
                self.transfer_write = true;
                self.buf_pos = 0;
                self.buf_len = SECTOR_BYTES as u16;
                self.status = 0x58; // DRDY | DSC | DRQ
            }
            0xC6 => {
                // SET MULTIPLE MODE
                self.multiple_sectors = self.sector_count.clamp(1, 16);
                self.status = 0x50;
                self.raise_ide_irq();
            }
            0x10 | 0x91 | 0xE7 | 0xE0 | 0xE1 => {
                // RECALIBRATE / INIT DRIVE PARAMS / FLUSH CACHE / STANDBY / IDLE
                self.status = 0x50;
                self.raise_ide_irq();
            }
            _ => {
                self.error = 0x04; // ABRT
                self.status = 0x51;
            }
        }
    }

    /// Reads 16-bit ATA DATA word (`$DA0000`).
    pub fn read_data16(&mut self) -> u16 {
        if self.transfer_write || self.buf_pos + 2 > self.buf_len {
            return 0xFFFF;
        }
        let p = self.buf_pos as usize;
        let w = u16::from_be_bytes([self.buf[p], self.buf[p + 1]]);
        self.buf_pos += 2;
        if self.buf_pos >= self.buf_len {
            self.transfer_sectors_rem = self.transfer_sectors_rem.saturating_sub(1);
            if self.transfer_sectors_rem > 0 {
                self.transfer_lba = self.transfer_lba.wrapping_add(1);
                if self.load_sector_for_read(self.transfer_lba) {
                    self.status = 0x58;
                    self.raise_ide_irq();
                } else {
                    self.error = 0x10;
                    self.status = 0x51;
                    self.transfer_sectors_rem = 0;
                }
            } else {
                self.status = 0x50; // DRDY | DSC
                self.buf_len = 0;
            }
        }
        w
    }

    /// Writes 16-bit ATA DATA word (`$DA0000` / `$DA2000`).
    pub fn write_data16(&mut self, val: u16) {
        if !self.transfer_write || self.buf_pos + 2 > self.buf_len {
            return;
        }
        let p = self.buf_pos as usize;
        let [hi, lo] = val.to_be_bytes();
        self.buf[p] = hi;
        self.buf[p + 1] = lo;
        self.buf_pos += 2;
        if self.buf_pos >= self.buf_len {
            if !self.commit_sector_write(self.transfer_lba) {
                self.error = 0x10;
                self.status = 0x51;
                self.transfer_sectors_rem = 0;
                self.transfer_write = false;
                return;
            }
            self.transfer_sectors_rem = self.transfer_sectors_rem.saturating_sub(1);
            self.raise_ide_irq();
            if self.transfer_sectors_rem > 0 {
                self.transfer_lba = self.transfer_lba.wrapping_add(1);
                self.buf_pos = 0;
                self.status = 0x58;
            } else {
                self.transfer_write = false;
                self.buf_len = 0;
                self.status = 0x50;
            }
        }
    }

    /// Side-effect-free peek of Gayle IDE / Gayle status register byte (`$DA0000..$DE1FFF`).
    pub fn peek8(&self, addr: u32) -> u8 {
        if (addr & 0xFFFF_F000) == 0x00DE_1000 {
            const GAYLE_ID: u8 = 0xD0;
            let bit = (GAYLE_ID >> (7 - (self.gayle_id_bit & 7))) & 1;
            return if bit != 0 { 0x80 } else { 0x00 };
        }
        let off = addr & 0xFFFF;
        if off < 0x4000 {
            // A1200 Gayle mirrors ATA CS1/CS2 across $DA0000..$DA1FFF and $DA2000..$DA3FFF!
            match off & 0x1FFF {
                0x0000 => {
                    let p = self.buf_pos as usize;
                    if !self.transfer_write && p < self.buf_len as usize {
                        self.buf[p]
                    } else {
                        0xFF
                    }
                }
                0x0004 | 0x0006 => self.error,
                0x0008 | 0x000A => self.sector_count,
                0x000C | 0x000E => self.lba_lo,
                0x0010 | 0x0012 => self.lba_mid,
                0x0014 | 0x0016 => self.lba_hi,
                0x0018 | 0x001A => self.drive_head,
                0x001C | 0x001E | 0x1018 | 0x101A if self.cow.is_some() => self.status,
                _ => 0x00,
            }
        } else {
            match off {
                0x8000 => self.gayle_intchg & 0x80,
                0x9000 => self.gayle_intchg,
                0xA000 => self.gayle_intena,
                _ => 0x00,
            }
        }
    }

    /// Reads Gayle IDE / Gayle status register byte (`addr` in `$DA0000..$DE1FFF`).
    pub fn read8(&mut self, addr: u32) -> u8 {
        if (addr & 0xFFFF_F000) == 0x00DE_1000 {
            // A1200 Gayle ID register (`$DE1000`): shifts out `0xD0` MSB-first in bit 7.
            const GAYLE_ID: u8 = 0xD0;
            let bit = (GAYLE_ID >> (7 - (self.gayle_id_bit & 7))) & 1;
            self.gayle_id_bit = (self.gayle_id_bit + 1) & 7;
            return if bit != 0 { 0x80 } else { 0x00 };
        }
        let off = addr & 0xFFFF;
        if off < 0x4000 {
            // A1200 Gayle mirrors ATA CS1 ($DA0000/$DA2000) and CS2 ($DA1000/$DA3000).
            // Note: reading ATA Status does NOT clear Gayle INTCHG ($DA9000); only writing $DA9000 clears it!
            match off & 0x1FFF {
                0x0000 => (self.read_data16() >> 8) as u8,
                0x0004 | 0x0006 => self.error,
                0x0008 | 0x000A => self.sector_count,
                0x000C | 0x000E => self.lba_lo,
                0x0010 | 0x0012 => self.lba_mid,
                0x0014 | 0x0016 => self.lba_hi,
                0x0018 | 0x001A => self.drive_head,
                0x001C | 0x001E | 0x1018 | 0x101A if self.cow.is_some() => self.status,
                _ => 0x00,
            }
        } else {
            match off {
                // Gayle Status ($DA8000): bit 7 mirrors live IDE IRQ (`gayle_intchg & 0x80`).
                0x8000 => self.gayle_intchg & 0x80,
                0x9000 => self.gayle_intchg,
                0xA000 => self.gayle_intena,
                _ => 0x00,
            }
        }
    }

    /// Writes Gayle IDE / Gayle control register byte (`addr` in `$DA0000..$DE1FFF`).
    pub fn write8(&mut self, addr: u32, val: u8) {
        if (addr & 0xFFFF_F000) == 0x00DE_1000 {
            self.gayle_id_bit = 0;
            return;
        }
        let off = addr & 0xFFFF;
        if off < 0x4000 {
            match off & 0x1FFF {
                0x0004 | 0x0006 => self.features = val,
                0x0008 | 0x000A => self.sector_count = val,
                0x000C | 0x000E => self.lba_lo = val,
                0x0010 | 0x0012 => self.lba_mid = val,
                0x0014 | 0x0016 => self.lba_hi = val,
                0x0018 | 0x001A => self.drive_head = val,
                0x001C | 0x001E => self.execute_command(val),
                0x1018 | 0x101A => {
                    let srst_falling = (self.dev_ctrl & 0x04) != 0 && (val & 0x04) == 0;
                    self.dev_ctrl = val;
                    if srst_falling {
                        self.reset();
                    }
                }
                _ => {}
            }
        } else {
            match off {
                0x9000 => self.gayle_intchg &= val,
                0xA000 => self.gayle_intena = val,
                _ => {}
            }
        }
    }

    pub fn save_state(&self) -> GayleIdeSaveState {
        GayleIdeSaveState {
            features: self.features,
            error: self.error,
            sector_count: self.sector_count,
            lba_lo: self.lba_lo,
            lba_mid: self.lba_mid,
            lba_hi: self.lba_hi,
            drive_head: self.drive_head,
            status: self.status,
            dev_ctrl: self.dev_ctrl,
            gayle_intchg: self.gayle_intchg,
            gayle_intena: self.gayle_intena,
            gayle_id_bit: self.gayle_id_bit,
            multiple_sectors: self.multiple_sectors,
            transfer_sectors_rem: self.transfer_sectors_rem,
            transfer_lba: self.transfer_lba,
            transfer_write: self.transfer_write,
            buf_pos: self.buf_pos,
            buf_len: self.buf_len,
            buf: self.buf.to_vec(),
        }
    }

    pub fn load_state(&mut self, s: &GayleIdeSaveState) {
        self.features = s.features;
        self.error = s.error;
        self.sector_count = s.sector_count;
        self.lba_lo = s.lba_lo;
        self.lba_mid = s.lba_mid;
        self.lba_hi = s.lba_hi;
        self.drive_head = s.drive_head;
        self.status = s.status;
        self.dev_ctrl = s.dev_ctrl;
        self.gayle_intchg = s.gayle_intchg;
        self.gayle_intena = s.gayle_intena;
        self.gayle_id_bit = s.gayle_id_bit;
        self.multiple_sectors = s.multiple_sectors.clamp(1, 16);
        self.transfer_sectors_rem = s.transfer_sectors_rem;
        self.transfer_lba = s.transfer_lba;
        self.transfer_write = s.transfer_write;
        self.buf_pos = s.buf_pos.min(SECTOR_BYTES as u16);
        self.buf_len = s.buf_len.min(SECTOR_BYTES as u16);
        self.buf.fill(0);
        let n = s.buf.len().min(SECTOR_BYTES);
        self.buf[..n].copy_from_slice(&s.buf[..n]);
    }
}

// =============================================================================
// Zorro II Autoconfig Controller (`$E80000..$E8FFFF`) for Fast RAM (`2`/`4`/`8` MiB)
// =============================================================================

/// Clean-room Zorro II Autoconfig state machine exposing `2`/`4`/`8` MiB Fast RAM at `$200000`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoconfigController {
    pub fast_ram_mb: u8,
    pub fast_ram_mapped: bool,
    pub fast_ram_base: u32,
    pub board_done: bool,
    /// Latched low address nibble (A19..A16) written to `$E8004A` before `$E80048` commits base.
    pub base_lo_nibble: u8,
}

impl Default for AutoconfigController {
    fn default() -> Self {
        Self::new(0)
    }
}

impl AutoconfigController {
    pub fn new(fast_ram_mb: u8) -> Self {
        Self {
            fast_ram_mb,
            fast_ram_mapped: false,
            fast_ram_base: 0x0020_0000,
            board_done: fast_ram_mb == 0,
            base_lo_nibble: 0,
        }
    }

    pub fn reset(&mut self, fast_ram_mb: u8, pre_configure: bool) {
        self.fast_ram_mb = fast_ram_mb;
        self.base_lo_nibble = 0;
        if fast_ram_mb == 0 {
            self.fast_ram_mapped = false;
            self.fast_ram_base = 0x0020_0000;
            self.board_done = true;
        } else if pre_configure {
            self.fast_ram_mapped = true;
            self.fast_ram_base = 0x0020_0000;
            self.board_done = true;
        } else {
            self.fast_ram_mapped = false;
            self.fast_ram_base = 0x0020_0000;
            self.board_done = false;
        }
    }

    /// Reads an Autoconfig nibble register (`offset` in `0x00..=0x7E`, even addresses).
    pub fn read8(&self, offset: u32) -> u8 {
        // Real Zorro II Autoconfig: terminated/empty chain MUST read `0x00` (`er_Type` is active-high!).
        if self.board_done || self.fast_ram_mb == 0 {
            return 0x00;
        }
        // Zorro II RAM board type byte (`$00/$02`):
        // bits 7..6 = 11 (Zorro II), bit 5 = 1 (add to free memory list),
        // bits 2..0 = size code (`6` = 2 MiB, `7` = 4 MiB, `0` = 8 MiB).
        let size_code: u8 = match self.fast_ram_mb {
            2 => 0x06,
            4 => 0x07,
            8 => 0x00,
            _ => return 0x00,
        };
        let er_type: u8 = 0xE0 | size_code;
        let er_product: u8 = 0x01;
        let er_flags: u8 = 0x80; // Any space
        let mfr_hi: u8 = 0x07; // Clean-room expansion manufacturer ID (`0x07DB`)
        let mfr_lo: u8 = 0xDB;

        // First byte ($00/$02) is active-high; all subsequent bytes are active-low inverted!
        match offset & 0xFF {
            0x00 => er_type & 0xF0,
            0x02 => (er_type & 0x0F) << 4,
            0x04 => (!er_product) & 0xF0,
            0x06 => ((!er_product) & 0x0F) << 4,
            0x08 => (!er_flags) & 0xF0,
            0x0A => ((!er_flags) & 0x0F) << 4,
            0x10 => (!mfr_hi) & 0xF0,
            0x12 => ((!mfr_hi) & 0x0F) << 4,
            0x14 => (!mfr_lo) & 0xF0,
            0x16 => ((!mfr_lo) & 0x0F) << 4,
            _ => 0xF0,
        }
    }

    /// Writes an Autoconfig register (`$4A` latches A19..A16 low nibble, `$48` latches A23..A20
    /// high nibble and activates board; `$4C` shutup).
    pub fn write8(&mut self, offset: u32, val: u8) {
        if self.board_done || self.fast_ram_mb == 0 {
            return;
        }
        match offset & 0xFF {
            0x4A => {
                // Low nibble (A19..A16) written in bits 7..4 of $E8004A before $E80048!
                self.base_lo_nibble = (val >> 4) & 0x0F;
            }
            0x48 => {
                // High nibble (A23..A20) in bits 7..4 combined with latched A19..A16 low nibble.
                let base_byte = (val & 0xF0) | (self.base_lo_nibble & 0x0F);
                let base = u32::from(base_byte) << 16;
                self.fast_ram_base = if (0x0020_0000..=0x009F_0000).contains(&base) {
                    base
                } else {
                    0x0020_0000
                };
                self.fast_ram_mapped = true;
                self.board_done = true;
            }
            0x4C => {
                // Shut-up register
                self.fast_ram_mapped = false;
                self.board_done = true;
            }
            _ => {}
        }
    }
}

/// Convenience helper constructing an in-memory writable `.adf` `BlockStorage`.
pub fn memory_adf_storage(bytes: Vec<u8>, writable: bool) -> Box<dyn BlockStorage> {
    if writable {
        Box::new(MemoryBlockStorage::new_writable(bytes))
    } else {
        Box::new(MemoryBlockStorage::new_read_only(bytes))
    }
}

/// Ensures an `.adf` buffer is padded to canonical DD (`901,120 B`) size.
pub fn pad_dd_adf(mut bytes: Vec<u8>) -> Vec<u8> {
    if bytes.len() < AMIGA_ADF_DD_BYTES {
        bytes.resize(AMIGA_ADF_DD_BYTES, 0);
    }
    bytes
}
