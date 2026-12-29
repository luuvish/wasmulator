// SPDX-License-Identifier: MIT
//! Clean-room PC Engine CD-ROM² / Super CD-ROM² / Arcade Card Subsystem reusing
//! `wasmulator-cdrom-drive`:
//! - Mounts `.cue`/`.bin`/`.iso` and `.chd` v4/v5 optical discs over synchronous `BlockStorage`
//!   (both in-memory RAM and >64 MiB streaming `HostBlockStorage` / `FileReaderSync`)
//! - Full NEC/PCE SCSI controller (`TEST UNIT READY`, `REQUEST SENSE`, `READ(6)`,
//!   `AUDIO START/PLAY/PAUSE`, `READ SUB-CHANNEL Q`, `READ TOC`) + IRQ2 signaling
//! - Red Book CD-DA stereo playback via `wasmulator_cdrom_drive::decode_cdda_sector_stereo` + fader (`$180F`)
//! - `64 KiB` CD RAM (`$80..=$87`), `192 KiB` Super CD RAM (`$68..=$7F`, `256 KiB` total),
//!   `2 KiB` `HUBM` BRAM (`$F7`) persisted via `BlockStorage`, and `2 MiB` Arcade Card DRAM
//!   with 4 auto-increment/offset/control ports (`$1A00..=$1AFF` & banks `$40..=$43`).

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    decode_cdda_sector_stereo, u8_to_bcd, CdError, CdImage, DiscTray, Msf, OpenedDisc, TrackMode,
    CDDA_STEREO_SAMPLES_PER_SECTOR, RAW_SECTOR_SIZE, USER_DATA_SIZE,
};
use wasmulator_core_api::{BlockStorage, CoreError};

use crate::adpcm::{Adpcm, AdpcmSaveState};
use crate::profile::{create_formatted_bram, PCE_BRAM_SIZE_BYTES};

/// Standard CD-ROM² RAM size (`64 KiB`, banks `$80..=$87`).
pub const CD_RAM_BYTES: usize = 64 * 1024;
/// Super CD-ROM² expanded RAM size (`192 KiB`, banks `$68..=$7F`; total CD RAM = `256 KiB`).
pub const SUPER_CD_RAM_BYTES: usize = 192 * 1024;
/// Arcade Card DRAM size (`2 MiB`, accessed via 4 ports `$1A00..=$1A3F` and banks `$40..=$43`).
pub const ARCADE_DRAM_BYTES: usize = 2 * 1024 * 1024;

/// CD-ROM² IRQ2 mask/status bits (`$1802` enable mask, `$1803` active flags).
pub mod cd_irq {
    pub const ADPCM_HALF: u8 = 1 << 2;
    pub const ADPCM_END: u8 = 1 << 3;
    pub const SUBCODE: u8 = 1 << 4;
    pub const DATA_READY: u8 = 1 << 5;
    pub const DATA_DONE: u8 = 1 << 6;
    pub const ALL: u8 = ADPCM_HALF | ADPCM_END | SUBCODE | DATA_READY | DATA_DONE;
}

/// SCSI bus phase state machine.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum ScsiPhase {
    #[default]
    BusFree = 0,
    Command = 1,
    DataIn = 2,
    Status = 3,
    MessageIn = 4,
}

/// Red Book CD-DA playback state.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum CddaState {
    #[default]
    Stopped = 0,
    Playing = 1,
    Paused = 2,
}

/// Single Arcade Card auto-increment / offset DRAM port (`0..=3`, `$1A00 + port * 0x10`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArcadePort {
    /// 21-bit base address in 2 MiB DRAM (`+$02..=$04`).
    pub base_addr: u32,
    /// 16-bit offset (`+$05..=$06`).
    pub offset: u16,
    /// 16-bit auto-increment value (`+$07..=$08`).
    pub increment: u16,
    /// Control register (`+$09`).
    pub control: u8,
}

impl ArcadePort {
    #[inline]
    pub fn effective_addr(&self) -> usize {
        let mut addr = self.base_addr;
        if (self.control & 0x02) != 0 {
            let off = if (self.control & 0x08) != 0 {
                i32::from(self.offset as i16) as u32
            } else {
                u32::from(self.offset)
            };
            addr = addr.wrapping_add(off);
        }
        (addr & 0x001F_FFFF) as usize
    }

    #[inline]
    pub fn step_auto_increment(&mut self) {
        if (self.control & 0x01) == 0 {
            return;
        }
        if (self.control & 0x10) != 0 {
            self.base_addr = self.base_addr.wrapping_add(u32::from(self.increment)) & 0x001F_FFFF;
        } else {
            self.offset = self.offset.wrapping_add(self.increment);
        }
    }

    #[inline]
    pub fn apply_offset_to_base(&mut self) {
        let off = if (self.control & 0x08) != 0 {
            i32::from(self.offset as i16) as u32
        } else {
            u32::from(self.offset)
        };
        self.base_addr = self.base_addr.wrapping_add(off) & 0x001F_FFFF;
    }
}

/// Complete Arcade Card controller state (`$1A00..=$1AFF`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArcadeCard {
    pub ports: [ArcadePort; 4],
    pub shift_reg: u32,
    pub shift_amount: u8,
    pub rotate_amount: u8,
}

impl ArcadeCard {
    pub fn reset(&mut self) {
        self.ports = [ArcadePort::default(); 4];
        self.shift_reg = 0;
        self.shift_amount = 0;
        self.rotate_amount = 0;
    }

    /// Reads one byte from Arcade Card port data register (`port` in `0..4`).
    #[inline]
    pub fn read_port_data(&mut self, port: usize, dram: &[u8]) -> u8 {
        let p = &mut self.ports[port & 3];
        let addr = p.effective_addr();
        let val = dram.get(addr).copied().unwrap_or(0xFF);
        p.step_auto_increment();
        val
    }

    /// Writes one byte to Arcade Card port data register (`port` in `0..4`), returning the
    /// DRAM byte address modified (for dirty-page tracking).
    #[inline]
    pub fn write_port_data(&mut self, port: usize, val: u8, dram: &mut [u8]) -> Option<usize> {
        let p = &mut self.ports[port & 3];
        let addr = p.effective_addr();
        p.step_auto_increment();
        if let Some(slot) = dram.get_mut(addr) {
            *slot = val;
            Some(addr)
        } else {
            None
        }
    }

    /// CPU read from `$1A00..=$1AFF` (`reg = offset & 0xFF`).
    pub fn read_reg(&mut self, reg: u8, dram: &[u8]) -> u8 {
        if reg < 0x40 {
            let port = usize::from(reg >> 4);
            let sub = reg & 0x0F;
            let p = &self.ports[port];
            return match sub {
                0x00 | 0x01 => self.read_port_data(port, dram),
                0x02 => (p.base_addr & 0xFF) as u8,
                0x03 => ((p.base_addr >> 8) & 0xFF) as u8,
                0x04 => ((p.base_addr >> 16) & 0xFF) as u8,
                0x05 => (p.offset & 0xFF) as u8,
                0x06 => (p.offset >> 8) as u8,
                0x07 => (p.increment & 0xFF) as u8,
                0x08 => (p.increment >> 8) as u8,
                0x09 => p.control,
                _ => 0x00,
            };
        }
        match reg {
            0xE0 => (self.shift_reg & 0xFF) as u8,
            0xE1 => ((self.shift_reg >> 8) & 0xFF) as u8,
            0xE2 => ((self.shift_reg >> 16) & 0xFF) as u8,
            0xE3 => ((self.shift_reg >> 24) & 0xFF) as u8,
            0xE4 => self.shift_amount,
            0xE5 => self.rotate_amount,
            0xFC => 0x00, // Version low
            0xFD => 0x10, // Version high (v1.0)
            0xFE => 0x51, // Arcade Card signature
            0xFF => 0x51,
            _ => 0xFF,
        }
    }

    /// Side-effect-free peek for debugger inspection.
    pub fn peek_reg(&self, reg: u8, dram: &[u8]) -> u8 {
        if reg < 0x40 {
            let port = usize::from(reg >> 4);
            let sub = reg & 0x0F;
            let p = &self.ports[port];
            return match sub {
                0x00 | 0x01 => dram.get(p.effective_addr()).copied().unwrap_or(0xFF),
                0x02 => (p.base_addr & 0xFF) as u8,
                0x03 => ((p.base_addr >> 8) & 0xFF) as u8,
                0x04 => ((p.base_addr >> 16) & 0xFF) as u8,
                0x05 => (p.offset & 0xFF) as u8,
                0x06 => (p.offset >> 8) as u8,
                0x07 => (p.increment & 0xFF) as u8,
                0x08 => (p.increment >> 8) as u8,
                0x09 => p.control,
                _ => 0x00,
            };
        }
        match reg {
            0xE0 => (self.shift_reg & 0xFF) as u8,
            0xE1 => ((self.shift_reg >> 8) & 0xFF) as u8,
            0xE2 => ((self.shift_reg >> 16) & 0xFF) as u8,
            0xE3 => ((self.shift_reg >> 24) & 0xFF) as u8,
            0xE4 => self.shift_amount,
            0xE5 => self.rotate_amount,
            0xFC => 0x00,
            0xFD => 0x10,
            0xFE | 0xFF => 0x51,
            _ => 0xFF,
        }
    }

    /// CPU write to `$1A00..=$1AFF`, returning modified DRAM offset if a DRAM write occurred.
    pub fn write_reg(&mut self, reg: u8, val: u8, dram: &mut [u8]) -> Option<usize> {
        if reg < 0x40 {
            let port = usize::from(reg >> 4);
            let sub = reg & 0x0F;
            match sub {
                0x00 | 0x01 => return self.write_port_data(port, val, dram),
                0x02 => {
                    let p = &mut self.ports[port];
                    p.base_addr = (p.base_addr & 0x1F_FF00) | u32::from(val);
                }
                0x03 => {
                    let p = &mut self.ports[port];
                    p.base_addr = (p.base_addr & 0x1F_00FF) | (u32::from(val) << 8);
                }
                0x04 => {
                    let p = &mut self.ports[port];
                    p.base_addr = (p.base_addr & 0x00_FFFF) | (u32::from(val & 0x1F) << 16);
                }
                0x05 => {
                    let p = &mut self.ports[port];
                    p.offset = (p.offset & 0xFF00) | u16::from(val);
                    if ((p.control >> 5) & 0x03) == 1 {
                        p.apply_offset_to_base();
                    }
                }
                0x06 => {
                    let p = &mut self.ports[port];
                    p.offset = (p.offset & 0x00FF) | (u16::from(val) << 8);
                    if ((p.control >> 5) & 0x03) == 2 {
                        p.apply_offset_to_base();
                    }
                }
                0x07 => {
                    let p = &mut self.ports[port];
                    p.increment = (p.increment & 0xFF00) | u16::from(val);
                }
                0x08 => {
                    let p = &mut self.ports[port];
                    p.increment = (p.increment & 0x00FF) | (u16::from(val) << 8);
                }
                0x09 => {
                    self.ports[port].control = val & 0x7F;
                }
                0x0A => {
                    self.ports[port].apply_offset_to_base();
                }
                _ => {}
            }
            return None;
        }
        match reg {
            0xE0 => self.shift_reg = (self.shift_reg & 0xFFFF_FF00) | u32::from(val),
            0xE1 => self.shift_reg = (self.shift_reg & 0xFFFF_00FF) | (u32::from(val) << 8),
            0xE2 => self.shift_reg = (self.shift_reg & 0xFF00_FFFF) | (u32::from(val) << 16),
            0xE3 => self.shift_reg = (self.shift_reg & 0x00FF_FFFF) | (u32::from(val) << 24),
            0xE4 => {
                self.shift_amount = val & 0x0F;
                let signed = ((val & 0x0F) as i8) << 4 >> 4; // 4-bit two's complement (-8..=7)
                if signed >= 0 {
                    self.shift_reg = self.shift_reg.wrapping_shl(signed as u32);
                } else {
                    self.shift_reg = self.shift_reg.wrapping_shr((-signed) as u32);
                }
            }
            0xE5 => {
                self.rotate_amount = val & 0x0F;
                let signed = ((val & 0x0F) as i8) << 4 >> 4;
                if signed >= 0 {
                    self.shift_reg = self.shift_reg.rotate_left(signed as u32);
                } else {
                    self.shift_reg = self.shift_reg.rotate_right((-signed) as u32);
                }
            }
            _ => {}
        }
        None
    }
}

/// Serializable CD-ROM² / Super CD-ROM² / Arcade Card snapshot (excludes optical disc image bytes
/// and large 2 MiB Arcade DRAM which is serialized separately for O(dirty) sparse rewind!).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CdRomSaveState {
    pub cd_ram: Vec<u8>,
    pub super_cd_ram: Vec<u8>,
    pub bram: Vec<u8>,
    pub bram_unlocked: bool,
    pub scsi_phase: ScsiPhase,
    pub scsi_data_bus: u8,
    pub scsi_ack: bool,
    pub scsi_cmd_buf: [u8; 10],
    pub scsi_cmd_len: u8,
    pub scsi_cmd_expected: u8,
    pub scsi_data_fifo: Vec<u8>,
    pub scsi_data_pos: usize,
    pub scsi_status_byte: u8,
    pub sense_key: u8,
    pub sense_asc: u8,
    pub irq_mask: u8,
    pub irq_status: u8,
    pub cdda_state: CddaState,
    pub cdda_lba: u32,
    pub cdda_start_lba: u32,
    pub cdda_end_lba: u32,
    pub cdda_play_mode: u8,
    pub cdda_sample_idx: usize,
    pub cdda_phase: f64,
    pub cdda_chan_toggle: bool,
    pub cdda_last_l: i16,
    pub cdda_last_r: i16,
    pub fader_reg: u8,
    pub cdda_fader_gain: f32,
    pub adpcm_fader_gain: f32,
    pub adpcm: AdpcmSaveState,
    pub arcade: ArcadeCard,
}

/// Clean-room PC Engine CD-ROM² / Super CD-ROM² / Arcade Card hardware unit.
pub struct CdRomUnit {
    /// Mounted optical disc tray backed by `wasmulator-cdrom-drive`.
    pub tray: DiscTray,
    /// `64 KiB` CD-ROM² RAM (`$80..=$87`).
    pub cd_ram: Vec<u8>,
    /// `192 KiB` Super CD-ROM² RAM (`$68..=$7F`).
    pub super_cd_ram: Vec<u8>,
    /// `2 KiB` Battery-backed BRAM (`$F7`, `HUBM` header).
    pub bram: [u8; PCE_BRAM_SIZE_BYTES],
    /// Optional persistent `BlockStorage` backing for 2 KiB BRAM (Slot 2).
    pub bram_storage: Option<Box<dyn BlockStorage>>,
    /// Whether BRAM has been modified since the last flush.
    pub bram_dirty: bool,
    /// Hardware BRAM unlock latch (`$1807` bit 7 sets `true`; reading `$1803` clears `false`).
    pub bram_unlocked: bool,
    /// `2 MiB` Arcade Card DRAM (empty unless Arcade Card mode is active).
    pub arcade_dram: Vec<u8>,
    /// Arcade Card registers (`$1A00..=$1AFF`).
    pub arcade: ArcadeCard,

    // --- SCSI Controller (`$1800..=$1807`) ---
    pub scsi_phase: ScsiPhase,
    pub scsi_data_bus: u8,
    pub scsi_ack: bool,
    pub scsi_cmd_buf: [u8; 10],
    pub scsi_cmd_len: u8,
    pub scsi_cmd_expected: u8,
    pub scsi_data_fifo: Vec<u8>,
    pub scsi_data_pos: usize,
    pub scsi_status_byte: u8,
    pub sense_key: u8,
    pub sense_asc: u8,
    pub irq_mask: u8,
    pub irq_status: u8,

    // --- Red Book CD-DA Playback & Fader (`$180F`) ---
    pub cdda_state: CddaState,
    pub cdda_lba: u32,
    pub cdda_start_lba: u32,
    pub cdda_end_lba: u32,
    pub cdda_play_mode: u8,
    pub cdda_sector_pcm: Vec<i16>,
    pub cdda_sector_loaded_lba: Option<u32>,
    pub cdda_sample_idx: usize,
    pub cdda_phase: f64,
    pub cdda_chan_toggle: bool,
    pub cdda_last_l: i16,
    pub cdda_last_r: i16,
    pub fader_reg: u8,
    pub cdda_fader_gain: f32,
    pub adpcm_fader_gain: f32,

    // --- OKI MSM5205 ADPCM (`$1808..=$180E`) ---
    pub adpcm: Adpcm,
}

impl Default for CdRomUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl CdRomUnit {
    pub fn new() -> Self {
        Self {
            tray: DiscTray::new(),
            cd_ram: vec![0u8; CD_RAM_BYTES],
            super_cd_ram: vec![0u8; SUPER_CD_RAM_BYTES],
            bram: create_formatted_bram(),
            bram_storage: None,
            bram_dirty: false,
            bram_unlocked: false,
            arcade_dram: Vec::new(),
            arcade: ArcadeCard::default(),
            scsi_phase: ScsiPhase::BusFree,
            scsi_data_bus: 0,
            scsi_ack: false,
            scsi_cmd_buf: [0; 10],
            scsi_cmd_len: 0,
            scsi_cmd_expected: 6,
            scsi_data_fifo: Vec::new(),
            scsi_data_pos: 0,
            scsi_status_byte: 0,
            sense_key: 0,
            sense_asc: 0,
            irq_mask: 0,
            irq_status: 0,
            cdda_state: CddaState::Stopped,
            cdda_lba: 0,
            cdda_start_lba: 0,
            cdda_end_lba: 0,
            cdda_play_mode: 0,
            cdda_sector_pcm: vec![0i16; CDDA_STEREO_SAMPLES_PER_SECTOR * 2],
            cdda_sector_loaded_lba: None,
            cdda_sample_idx: 0,
            cdda_phase: 0.0,
            cdda_chan_toggle: false,
            cdda_last_l: 0,
            cdda_last_r: 0,
            fader_reg: 0,
            cdda_fader_gain: 1.0,
            adpcm_fader_gain: 1.0,
            adpcm: Adpcm::new(),
        }
    }

    /// Ensures the 2 MiB Arcade Card DRAM buffer is allocated (when Arcade Card is enabled)
    /// or freed (to keep non-Arcade memory footprint lean in wasm32).
    pub fn set_arcade_card_enabled(&mut self, enabled: bool) {
        if enabled {
            if self.arcade_dram.len() != ARCADE_DRAM_BYTES {
                self.arcade_dram = vec![0u8; ARCADE_DRAM_BYTES];
            }
        } else {
            self.arcade_dram.clear();
            self.arcade_dram.shrink_to_fit();
        }
    }

    pub fn reset(&mut self, hard: bool, arcade_enabled: bool) {
        self.set_arcade_card_enabled(arcade_enabled);
        if hard {
            self.cd_ram.fill(0);
            self.super_cd_ram.fill(0);
            if !self.arcade_dram.is_empty() {
                self.arcade_dram.fill(0);
            }
        }
        self.bram_unlocked = false;
        self.arcade.reset();
        self.reset_scsi();
        self.cdda_state = CddaState::Stopped;
        self.cdda_lba = 0;
        self.cdda_start_lba = 0;
        self.cdda_end_lba = 0;
        self.cdda_play_mode = 0;
        self.cdda_sector_loaded_lba = None;
        self.cdda_sample_idx = 0;
        self.cdda_phase = 0.0;
        self.cdda_last_l = 0;
        self.cdda_last_r = 0;
        self.fader_reg = 0;
        self.cdda_fader_gain = 1.0;
        self.adpcm_fader_gain = 1.0;
        self.adpcm.reset(hard);
    }

    pub fn reset_scsi(&mut self) {
        self.scsi_phase = ScsiPhase::BusFree;
        self.scsi_data_bus = 0;
        self.scsi_ack = false;
        self.scsi_cmd_buf = [0; 10];
        self.scsi_cmd_len = 0;
        self.scsi_cmd_expected = 6;
        self.scsi_data_fifo.clear();
        self.scsi_data_pos = 0;
        self.scsi_status_byte = 0;
        self.irq_mask = 0;
        self.irq_status = 0;
    }

    /// Mounts a single-file optical disc (`CHD` v4/v5 or raw `.iso`/`.bin`) over `BlockStorage`.
    pub fn mount_disc_storage(&mut self, storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        let opened = OpenedDisc::open_auto(storage)
            .map_err(|e| CoreError::InvalidMedia(format!("CD-ROM² disc open failed: {e}")))?;
        self.tray = DiscTray::with_disc(Box::new(opened));
        self.cdda_sector_loaded_lba = None;
        self.cdda_state = CddaState::Stopped;
        Ok(())
    }

    /// Mounts a `.cue` sheet paired with its backing `BlockStorage` track files.
    pub fn mount_cue_disc(
        &mut self,
        cue_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<(), CoreError> {
        let opened = OpenedDisc::open_cue(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("CD-ROM² CUE open failed: {e}")))?;
        self.tray = DiscTray::with_disc(Box::new(opened));
        self.cdda_sector_loaded_lba = None;
        self.cdda_state = CddaState::Stopped;
        Ok(())
    }

    /// Mounts a pre-opened [`CdImage`] directly into the disc tray.
    pub fn mount_cd_image(&mut self, disc: Box<dyn CdImage>) {
        self.tray = DiscTray::with_disc(disc);
        self.cdda_sector_loaded_lba = None;
        self.cdda_state = CddaState::Stopped;
    }

    /// Ejects the active CD-ROM² disc.
    pub fn eject_disc(&mut self) {
        self.tray = DiscTray::new();
        self.cdda_state = CddaState::Stopped;
        self.cdda_sector_loaded_lba = None;
    }

    #[inline]
    pub fn has_disc(&self) -> bool {
        self.tray.has_disc()
    }

    /// Returns the SHA-256 fingerprint of the active CD-ROM² disc, if mounted.
    pub fn disc_fingerprint(&self) -> Option<[u8; 32]> {
        self.tray.active_disc().ok().map(CdImage::disc_fingerprint)
    }

    /// Mounts persistent 2 KiB BRAM backing storage (`Slot 2`).
    pub fn mount_bram_storage(
        &mut self,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        let existing = storage.read_all()?;
        if !existing.is_empty() {
            let mut normalized = [0u8; PCE_BRAM_SIZE_BYTES];
            let n = existing.len().min(PCE_BRAM_SIZE_BYTES);
            normalized[..n].copy_from_slice(&existing[..n]);
            self.bram = normalized;
        } else {
            self.bram = create_formatted_bram();
        }
        self.bram_storage = Some(storage);
        self.bram_dirty = false;
        Ok(())
    }

    /// Flushes dirty 2 KiB BRAM back to its `BlockStorage` backing (if mounted and writable).
    pub fn flush_bram(&mut self) -> Result<(), CoreError> {
        if !self.bram_dirty {
            return Ok(());
        }
        if let Some(storage) = self.bram_storage.as_mut() {
            if storage.is_writable() {
                storage.write_at(0, &self.bram)?;
                storage.flush()?;
            }
        }
        self.bram_dirty = false;
        Ok(())
    }

    /// Reads one byte from 2 KiB BRAM (only visible when unlocked via `$1807` bit 7).
    #[inline]
    pub fn read_bram(&self, offset: usize) -> u8 {
        if self.bram_unlocked {
            self.bram[offset & (PCE_BRAM_SIZE_BYTES - 1)]
        } else {
            0xFF
        }
    }

    /// Writes one byte to 2 KiB BRAM (ignored while hardware-locked).
    #[inline]
    pub fn write_bram(&mut self, offset: usize, val: u8) {
        if self.bram_unlocked {
            let idx = offset & (PCE_BRAM_SIZE_BYTES - 1);
            if self.bram[idx] != val {
                self.bram[idx] = val;
                self.bram_dirty = true;
            }
        }
    }

    /// Returns whether any enabled CD-ROM² / SCSI / ADPCM interrupt source is asserting `IRQ2`.
    #[inline]
    pub fn irq2_line(&self) -> bool {
        let mut active =
            self.irq_status & (cd_irq::DATA_READY | cd_irq::DATA_DONE | cd_irq::SUBCODE);
        if self.adpcm.half_irq {
            active |= cd_irq::ADPCM_HALF;
        }
        if self.adpcm.end_irq {
            active |= cd_irq::ADPCM_END;
        }
        (active & self.irq_mask & cd_irq::ALL) != 0
    }

    /// Computes `$1800` SCSI bus signal bits (`BSY`, `REQ`, `MSG`, `CD`, `IO`).
    #[inline]
    fn scsi_bus_status_byte(&self) -> u8 {
        let req = match self.scsi_phase {
            ScsiPhase::BusFree => false,
            _ => !self.scsi_ack,
        };
        let mut b = 0u8;
        match self.scsi_phase {
            ScsiPhase::BusFree => {}
            ScsiPhase::Command => {
                // BSY=1, CD=1, IO=0, MSG=0
                b |= 0x80 | 0x10;
            }
            ScsiPhase::DataIn => {
                // BSY=1, CD=0, IO=1, MSG=0
                b |= 0x80 | 0x08;
            }
            ScsiPhase::Status => {
                // BSY=1, CD=1, IO=1, MSG=0
                b |= 0x80 | 0x10 | 0x08;
            }
            ScsiPhase::MessageIn => {
                // BSY=1, MSG=1, CD=1, IO=1
                b |= 0x80 | 0x20 | 0x10 | 0x08;
            }
        }
        if req {
            b |= 0x40;
        }
        b
    }

    /// Reads one byte from CD-ROM² I/O space (`$1800..=$18FF`, `reg = offset & 0xFF`).
    pub fn read_io(&mut self, reg: u8, super_cd_enabled: bool) -> u8 {
        match reg {
            0x00 => self.scsi_bus_status_byte(),
            0x01 => self.read_scsi_data_bus(),
            0x02 => self.irq_mask | if self.scsi_ack { 0x80 } else { 0x00 },
            0x03 => {
                // Reading `$1803` locks BRAM and toggles the CD-DA channel meter bit (bit 1).
                self.bram_unlocked = false;
                self.cdda_chan_toggle = !self.cdda_chan_toggle;
                let mut st =
                    self.irq_status & (cd_irq::DATA_READY | cd_irq::DATA_DONE | cd_irq::SUBCODE);
                if self.adpcm.half_irq {
                    st |= cd_irq::ADPCM_HALF;
                }
                if self.adpcm.end_irq {
                    st |= cd_irq::ADPCM_END;
                }
                if self.cdda_chan_toggle {
                    st |= 0x02;
                }
                st
            }
            0x04 => 0x00,
            0x05 => {
                let s = if self.cdda_chan_toggle {
                    self.cdda_last_r
                } else {
                    self.cdda_last_l
                };
                (s as u16 & 0xFF) as u8
            }
            0x06 => {
                let s = if self.cdda_chan_toggle {
                    self.cdda_last_r
                } else {
                    self.cdda_last_l
                };
                ((s as u16) >> 8) as u8
            }
            0x07 => 0x00,
            // `$1808` read: fast SCSI DataIn auto-ACK read port (used by TIN/TAI transfer loops).
            0x08 => self.read_scsi_data_auto_ack(),
            0x0A..=0x0E => self.adpcm.read_reg(reg),
            0x0F => self.fader_reg,
            0xC1 if super_cd_enabled => 0xAA,
            0xC2 if super_cd_enabled => 0x55,
            0xC3 if super_cd_enabled => 0x00,
            _ => 0xFF,
        }
    }

    /// Side-effect-free peek for debugger inspection.
    pub fn peek_io(&self, reg: u8, super_cd_enabled: bool) -> u8 {
        match reg {
            0x00 => self.scsi_bus_status_byte(),
            0x01 | 0x08 => self.peek_scsi_data_bus(),
            0x02 => self.irq_mask | if self.scsi_ack { 0x80 } else { 0x00 },
            0x03 => {
                let mut st =
                    self.irq_status & (cd_irq::DATA_READY | cd_irq::DATA_DONE | cd_irq::SUBCODE);
                if self.adpcm.half_irq {
                    st |= cd_irq::ADPCM_HALF;
                }
                if self.adpcm.end_irq {
                    st |= cd_irq::ADPCM_END;
                }
                if self.cdda_chan_toggle {
                    st |= 0x02;
                }
                st
            }
            0x0A..=0x0E => self.adpcm.peek_reg(reg),
            0x0F => self.fader_reg,
            0xC1 if super_cd_enabled => 0xAA,
            0xC2 if super_cd_enabled => 0x55,
            0xC3 if super_cd_enabled => 0x00,
            _ => 0xFF,
        }
    }

    /// Writes one byte to CD-ROM² I/O space (`$1800..=$18FF`, `reg = offset & 0xFF`).
    pub fn write_io(&mut self, reg: u8, val: u8) {
        match reg {
            0x00 => {
                // Writing `$81` selects the CD-ROM target and enters SCSI Command phase.
                if val == 0x81 {
                    self.scsi_phase = ScsiPhase::Command;
                    self.scsi_ack = false;
                    self.scsi_cmd_len = 0;
                    self.scsi_cmd_expected = 6;
                    self.scsi_data_fifo.clear();
                    self.scsi_data_pos = 0;
                    self.irq_status &= !(cd_irq::DATA_READY | cd_irq::DATA_DONE);
                }
            }
            0x01 => {
                self.scsi_data_bus = val;
            }
            0x02 => {
                let next_ack = (val & 0x80) != 0;
                self.irq_mask = val & cd_irq::ALL;
                if next_ack && !self.scsi_ack {
                    self.scsi_ack = true;
                    self.handle_scsi_ack_rising();
                } else if !next_ack && self.scsi_ack {
                    self.scsi_ack = false;
                    self.handle_scsi_ack_falling();
                }
            }
            0x04 => {
                if (val & 0x02) != 0 {
                    self.reset_scsi();
                    self.cdda_state = CddaState::Stopped;
                }
            }
            0x07 => {
                if (val & 0x80) != 0 {
                    self.bram_unlocked = true;
                }
            }
            0x08..=0x0E => {
                self.adpcm.write_reg(reg, val);
                if reg == 0x0B && (val & 0x03) != 0 {
                    self.transfer_scsi_fifo_to_adpcm();
                }
            }
            0x0F => {
                self.fader_reg = val & 0x0F;
                if (val & 0x08) == 0 {
                    // Fade disabled -> restore full volume cleanly.
                    self.cdda_fader_gain = 1.0;
                    self.adpcm_fader_gain = 1.0;
                }
            }
            _ => {}
        }
    }

    fn peek_scsi_data_bus(&self) -> u8 {
        match self.scsi_phase {
            ScsiPhase::DataIn => self
                .scsi_data_fifo
                .get(self.scsi_data_pos)
                .copied()
                .unwrap_or(0),
            ScsiPhase::Status => self.scsi_status_byte,
            ScsiPhase::MessageIn => 0x00,
            _ => self.scsi_data_bus,
        }
    }

    fn read_scsi_data_bus(&self) -> u8 {
        self.peek_scsi_data_bus()
    }

    fn read_scsi_data_auto_ack(&mut self) -> u8 {
        let val = self.peek_scsi_data_bus();
        if self.scsi_phase == ScsiPhase::DataIn {
            self.scsi_data_pos += 1;
            if self.scsi_data_pos >= self.scsi_data_fifo.len() {
                self.enter_status_phase(0x00);
            }
        }
        val
    }

    fn handle_scsi_ack_rising(&mut self) {
        match self.scsi_phase {
            ScsiPhase::Command => {
                let idx = self.scsi_cmd_len as usize;
                if idx < self.scsi_cmd_buf.len() {
                    self.scsi_cmd_buf[idx] = self.scsi_data_bus;
                    if idx == 0 {
                        self.scsi_cmd_expected = scsi_command_length(self.scsi_data_bus);
                    }
                    self.scsi_cmd_len += 1;
                }
            }
            ScsiPhase::DataIn => {
                if self.scsi_data_pos < self.scsi_data_fifo.len() {
                    self.scsi_data_pos += 1;
                }
            }
            ScsiPhase::Status | ScsiPhase::MessageIn | ScsiPhase::BusFree => {}
        }
    }

    fn handle_scsi_ack_falling(&mut self) {
        match self.scsi_phase {
            ScsiPhase::Command => {
                if self.scsi_cmd_len >= self.scsi_cmd_expected {
                    self.execute_scsi_command();
                }
            }
            ScsiPhase::DataIn => {
                if self.scsi_data_pos >= self.scsi_data_fifo.len() {
                    self.enter_status_phase(0x00);
                }
            }
            ScsiPhase::Status => {
                self.scsi_phase = ScsiPhase::MessageIn;
            }
            ScsiPhase::MessageIn => {
                self.scsi_phase = ScsiPhase::BusFree;
                self.irq_status &= !(cd_irq::DATA_READY | cd_irq::DATA_DONE);
            }
            ScsiPhase::BusFree => {}
        }
    }

    fn enter_data_in_phase(&mut self, data: Vec<u8>) {
        self.scsi_data_fifo = data;
        self.scsi_data_pos = 0;
        self.scsi_phase = ScsiPhase::DataIn;
        self.irq_status |= cd_irq::DATA_READY;
        self.irq_status &= !cd_irq::DATA_DONE;
        if (self.adpcm.dma_control & 0x03) != 0 {
            self.transfer_scsi_fifo_to_adpcm();
        }
    }

    fn enter_status_phase(&mut self, status: u8) {
        self.scsi_status_byte = status;
        self.scsi_phase = ScsiPhase::Status;
        self.irq_status &= !cd_irq::DATA_READY;
        self.irq_status |= cd_irq::DATA_DONE;
    }

    fn transfer_scsi_fifo_to_adpcm(&mut self) {
        if self.scsi_phase != ScsiPhase::DataIn {
            return;
        }
        while self.scsi_data_pos < self.scsi_data_fifo.len() {
            let b = self.scsi_data_fifo[self.scsi_data_pos];
            self.scsi_data_pos += 1;
            self.adpcm.write_data_port(b);
        }
        self.adpcm.dma_control &= !0x03;
        self.enter_status_phase(0x00);
    }

    fn set_sense(&mut self, key: u8, asc: u8) {
        self.sense_key = key;
        self.sense_asc = asc;
    }

    /// Resolves NEC audio address modes (`cmd[9]` bits 6..7: `0x00` = LBA, `0x40` = MSF BCD, `0x80` = Track BCD).
    fn resolve_nec_audio_lba(&self, cmd: &[u8; 10]) -> u32 {
        match cmd[9] & 0xC0 {
            0x00 => (u32::from(cmd[2]) << 16) | (u32::from(cmd[3]) << 8) | u32::from(cmd[4]),
            0x40 => {
                let m = bcd_decode(cmd[2]);
                let s = bcd_decode(cmd[3]);
                let f = bcd_decode(cmd[4]);
                Msf::new(m, s, f).ok().and_then(Msf::to_lba).unwrap_or(0)
            }
            0x80 => {
                let track_num = bcd_decode(cmd[2]);
                if let Ok(disc) = self.tray.active_disc() {
                    disc.toc()
                        .track(track_num)
                        .map(|t| t.start_lba)
                        .unwrap_or(0)
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// Executes the accumulated SCSI command in `self.scsi_cmd_buf`.
    fn execute_scsi_command(&mut self) {
        let cmd = self.scsi_cmd_buf;
        let opcode = cmd[0];

        match opcode {
            // TEST UNIT READY (6B)
            0x00 => {
                if self.has_disc() {
                    self.set_sense(0x00, 0x00);
                    self.enter_status_phase(0x00);
                } else {
                    self.set_sense(0x02, 0x3A); // NOT READY / MEDIUM NOT PRESENT
                    self.enter_status_phase(0x02);
                }
            }
            // REQUEST SENSE (6B)
            0x03 => {
                let alloc_len = (cmd[4] as usize).clamp(4, 18);
                let mut sense = vec![0u8; alloc_len];
                sense[0] = 0x70;
                sense[2] = self.sense_key;
                if alloc_len > 12 {
                    sense[12] = self.sense_asc;
                }
                self.set_sense(0x00, 0x00);
                self.enter_data_in_phase(sense);
            }
            // READ(6) (6B)
            0x08 => {
                let lba =
                    (u32::from(cmd[1] & 0x1F) << 16) | (u32::from(cmd[2]) << 8) | u32::from(cmd[3]);
                let count = if cmd[4] == 0 {
                    256usize
                } else {
                    usize::from(cmd[4])
                };
                self.cdda_state = CddaState::Stopped;
                match self.read_data_sectors(lba, count) {
                    Ok(buf) => {
                        self.set_sense(0x00, 0x00);
                        self.enter_data_in_phase(buf);
                    }
                    Err(_) => {
                        self.set_sense(0x05, 0x21); // ILLEGAL REQUEST / LBA OUT OF RANGE
                        self.enter_status_phase(0x02);
                    }
                }
            }
            // NEC AUDIO START POSITION (10B)
            0xD8 => {
                let start = self.resolve_nec_audio_lba(&cmd);
                let total = self
                    .tray
                    .active_disc()
                    .map(CdImage::total_sectors)
                    .unwrap_or(0);
                self.cdda_start_lba = start;
                self.cdda_lba = start;
                self.cdda_end_lba = total;
                self.cdda_sample_idx = 0;
                self.cdda_sector_loaded_lba = None;
                self.cdda_play_mode = 3;
                self.cdda_state = if (cmd[1] & 0x01) != 0 {
                    CddaState::Playing
                } else {
                    CddaState::Paused
                };
                self.set_sense(0x00, 0x00);
                self.enter_status_phase(0x00);
            }
            // NEC AUDIO END POSITION / PLAY (10B)
            0xD9 => {
                let end = self.resolve_nec_audio_lba(&cmd);
                let mode = cmd[1] & 0x03;
                self.cdda_end_lba = end;
                self.cdda_play_mode = mode;
                self.cdda_state = if mode == 0 {
                    CddaState::Stopped
                } else {
                    CddaState::Playing
                };
                self.set_sense(0x00, 0x00);
                self.enter_status_phase(0x00);
            }
            // NEC AUDIO PAUSE (10B)
            0xDA => {
                if self.cdda_state == CddaState::Playing {
                    self.cdda_state = CddaState::Paused;
                }
                self.set_sense(0x00, 0x00);
                self.enter_status_phase(0x00);
            }
            // NEC READ SUB-CHANNEL Q (10B)
            0xDD => {
                let q = self.build_subchannel_q();
                self.set_sense(0x00, 0x00);
                self.enter_data_in_phase(q.to_vec());
            }
            // NEC READ TOC / DISC INFO (10B)
            0xDE => {
                let info = self.build_nec_toc_info(cmd[1], cmd[2]);
                self.set_sense(0x00, 0x00);
                self.enter_data_in_phase(info.to_vec());
            }
            // Unknown command -> return GOOD cleanly with zeroed sense or CHECK CONDITION.
            _ => {
                self.set_sense(0x05, 0x20);
                self.enter_status_phase(0x02);
            }
        }
    }

    /// Reads `count` 2048-byte Mode 1/Mode 2 Form 1 sectors starting at `lba`.
    pub fn read_data_sectors(&mut self, start_lba: u32, count: usize) -> Result<Vec<u8>, CdError> {
        let mut out = Vec::with_capacity(count * USER_DATA_SIZE);
        let mut sec = [0u8; USER_DATA_SIZE];
        for i in 0..count {
            let lba = start_lba.saturating_add(i as u32);
            self.tray.read_sector_data(lba, &mut sec)?;
            out.extend_from_slice(&sec);
        }
        Ok(out)
    }

    /// Builds the 10-byte NEC `READ SUB-CHANNEL Q` (`0xDD`) response.
    pub fn build_subchannel_q(&self) -> [u8; 10] {
        let status = match self.cdda_state {
            CddaState::Playing => 0x00,
            CddaState::Paused => 0x02,
            CddaState::Stopped => 0x03,
        };
        let (track_num, rel_lba, ctrl) = if let Ok(disc) = self.tray.active_disc() {
            if let Some(tr) = disc.track_at_lba(self.cdda_lba) {
                let c = if tr.mode == TrackMode::Audio {
                    0x01
                } else {
                    0x41
                };
                (tr.number, self.cdda_lba.saturating_sub(tr.start_lba), c)
            } else {
                (1, 0, 0x01)
            }
        } else {
            (1, 0, 0x01)
        };
        let rel_msf = Msf::from_lba(rel_lba);
        let abs_msf = Msf::from_lba(self.cdda_lba);
        [
            status,
            ctrl,
            u8_to_bcd(track_num.min(99)).unwrap_or(0),
            0x01, // Index 01
            u8_to_bcd(rel_msf.minute.min(99)).unwrap_or(0),
            u8_to_bcd(rel_msf.second.min(59)).unwrap_or(0),
            u8_to_bcd(rel_msf.frame.min(74)).unwrap_or(0),
            u8_to_bcd(abs_msf.minute.min(99)).unwrap_or(0),
            u8_to_bcd(abs_msf.second.min(59)).unwrap_or(0),
            u8_to_bcd(abs_msf.frame.min(74)).unwrap_or(0),
        ]
    }

    /// Builds the 4-byte NEC `READ TOC` (`0xDE`) response.
    pub fn build_nec_toc_info(&self, mode: u8, track_bcd: u8) -> [u8; 4] {
        let Ok(disc) = self.tray.active_disc() else {
            return [0x01, 0x01, 0x00, 0x00];
        };
        let toc = disc.toc();
        match mode {
            0x00 => [
                u8_to_bcd(toc.first_track().min(99)).unwrap_or(1),
                u8_to_bcd(toc.last_track().min(99)).unwrap_or(1),
                0x00,
                0x00,
            ],
            0x01 => {
                let lo = toc.lead_out_msf();
                [
                    u8_to_bcd(lo.minute.min(99)).unwrap_or(0),
                    u8_to_bcd(lo.second.min(59)).unwrap_or(0),
                    u8_to_bcd(lo.frame.min(74)).unwrap_or(0),
                    0x00,
                ]
            }
            0x02 => {
                let tr_num = bcd_decode(track_bcd);
                if let Some(tr) = toc.track(tr_num) {
                    let msf = Msf::from_lba(tr.start_lba);
                    let flag = if tr.mode == TrackMode::Audio {
                        0x00
                    } else {
                        0x04
                    };
                    [
                        u8_to_bcd(msf.minute.min(99)).unwrap_or(0),
                        u8_to_bcd(msf.second.min(59)).unwrap_or(0),
                        u8_to_bcd(msf.frame.min(74)).unwrap_or(0),
                        flag,
                    ]
                } else {
                    let lo = toc.lead_out_msf();
                    [
                        u8_to_bcd(lo.minute.min(99)).unwrap_or(0),
                        u8_to_bcd(lo.second.min(59)).unwrap_or(0),
                        u8_to_bcd(lo.frame.min(74)).unwrap_or(0),
                        0x00,
                    ]
                }
            }
            _ => [0; 4],
        }
    }

    /// Steps Red Book CD-DA playback & hardware fader by one mixer tick (`mixer_rate_hz`),
    /// returning stereo `(left, right)` in `[-1.0, 1.0]`.
    pub fn step_cdda_and_fader(&mut self, mixer_rate_hz: f64) -> (f32, f32) {
        // Update audio fader (`$180F`).
        if (self.fader_reg & 0x08) != 0 {
            let fade_secs = if (self.fader_reg & 0x04) != 0 {
                2.5
            } else {
                6.0
            };
            let delta = (1.0 / (fade_secs * mixer_rate_hz)) as f32;
            if (self.fader_reg & 0x02) != 0 {
                self.adpcm_fader_gain = (self.adpcm_fader_gain - delta).max(0.0);
            } else {
                self.cdda_fader_gain = (self.cdda_fader_gain - delta).max(0.0);
            }
        }

        if self.cdda_state != CddaState::Playing || !self.has_disc() {
            self.cdda_last_l = 0;
            self.cdda_last_r = 0;
            return (0.0, 0.0);
        }

        // Load current Red Book sector on demand via `wasmulator_cdrom_drive::decode_cdda_sector_stereo`.
        if self.cdda_sector_loaded_lba != Some(self.cdda_lba) {
            let mut raw = [0u8; RAW_SECTOR_SIZE];
            if self.tray.read_sector_2352(self.cdda_lba, &mut raw).is_ok() {
                let mut pairs = [(0i16, 0i16); CDDA_STEREO_SAMPLES_PER_SECTOR];
                decode_cdda_sector_stereo(&raw, &mut pairs);
                for (i, (l, r)) in pairs.iter().enumerate() {
                    self.cdda_sector_pcm[i * 2] = *l;
                    self.cdda_sector_pcm[i * 2 + 1] = *r;
                }
                self.cdda_sector_loaded_lba = Some(self.cdda_lba);
            } else {
                self.cdda_state = CddaState::Stopped;
                return (0.0, 0.0);
            }
        }

        let idx = self.cdda_sample_idx.min(CDDA_STEREO_SAMPLES_PER_SECTOR - 1);
        let l = self.cdda_sector_pcm[idx * 2];
        let r = self.cdda_sector_pcm[idx * 2 + 1];
        self.cdda_last_l = l;
        self.cdda_last_r = r;

        // Advance Red Book 44.1 kHz clock.
        self.cdda_phase += 44_100.0 / mixer_rate_hz;
        while self.cdda_phase >= 1.0 {
            self.cdda_phase -= 1.0;
            self.cdda_sample_idx += 1;
            if self.cdda_sample_idx >= CDDA_STEREO_SAMPLES_PER_SECTOR {
                self.cdda_sample_idx = 0;
                self.cdda_lba = self.cdda_lba.saturating_add(1);
                if self.cdda_end_lba > 0 && self.cdda_lba >= self.cdda_end_lba {
                    match self.cdda_play_mode {
                        1 => {
                            // Loop seamlessly back to `cdda_start_lba`.
                            self.cdda_lba = self.cdda_start_lba;
                        }
                        2 => {
                            // Stop and assert DATA_DONE IRQ2.
                            self.cdda_state = CddaState::Stopped;
                            self.irq_status |= cd_irq::DATA_DONE;
                            break;
                        }
                        _ => {
                            self.cdda_state = CddaState::Stopped;
                            break;
                        }
                    }
                }
                self.cdda_sector_loaded_lba = None;
            }
        }

        let gain = self.cdda_fader_gain * (1.0 / 32768.0);
        (f32::from(l) * gain, f32::from(r) * gain)
    }

    pub fn save_state(&self) -> CdRomSaveState {
        CdRomSaveState {
            cd_ram: self.cd_ram.clone(),
            super_cd_ram: self.super_cd_ram.clone(),
            bram: self.bram.to_vec(),
            bram_unlocked: self.bram_unlocked,
            scsi_phase: self.scsi_phase,
            scsi_data_bus: self.scsi_data_bus,
            scsi_ack: self.scsi_ack,
            scsi_cmd_buf: self.scsi_cmd_buf,
            scsi_cmd_len: self.scsi_cmd_len,
            scsi_cmd_expected: self.scsi_cmd_expected,
            scsi_data_fifo: self.scsi_data_fifo.clone(),
            scsi_data_pos: self.scsi_data_pos,
            scsi_status_byte: self.scsi_status_byte,
            sense_key: self.sense_key,
            sense_asc: self.sense_asc,
            irq_mask: self.irq_mask,
            irq_status: self.irq_status,
            cdda_state: self.cdda_state,
            cdda_lba: self.cdda_lba,
            cdda_start_lba: self.cdda_start_lba,
            cdda_end_lba: self.cdda_end_lba,
            cdda_play_mode: self.cdda_play_mode,
            cdda_sample_idx: self.cdda_sample_idx,
            cdda_phase: self.cdda_phase,
            cdda_chan_toggle: self.cdda_chan_toggle,
            cdda_last_l: self.cdda_last_l,
            cdda_last_r: self.cdda_last_r,
            fader_reg: self.fader_reg,
            cdda_fader_gain: self.cdda_fader_gain,
            adpcm_fader_gain: self.adpcm_fader_gain,
            adpcm: self.adpcm.save_state(),
            arcade: self.arcade.clone(),
        }
    }

    pub fn load_state(&mut self, st: &CdRomSaveState) {
        if st.cd_ram.len() == CD_RAM_BYTES {
            self.cd_ram.copy_from_slice(&st.cd_ram);
        }
        if st.super_cd_ram.len() == SUPER_CD_RAM_BYTES {
            self.super_cd_ram.copy_from_slice(&st.super_cd_ram);
        }
        if st.bram.len() == PCE_BRAM_SIZE_BYTES {
            self.bram.copy_from_slice(&st.bram);
        }
        self.bram_unlocked = st.bram_unlocked;
        self.scsi_phase = st.scsi_phase;
        self.scsi_data_bus = st.scsi_data_bus;
        self.scsi_ack = st.scsi_ack;
        self.scsi_cmd_buf = st.scsi_cmd_buf;
        self.scsi_cmd_len = st.scsi_cmd_len;
        self.scsi_cmd_expected = st.scsi_cmd_expected;
        self.scsi_data_fifo = st.scsi_data_fifo.clone();
        self.scsi_data_pos = st.scsi_data_pos;
        self.scsi_status_byte = st.scsi_status_byte;
        self.sense_key = st.sense_key;
        self.sense_asc = st.sense_asc;
        self.irq_mask = st.irq_mask;
        self.irq_status = st.irq_status;
        self.cdda_state = st.cdda_state;
        self.cdda_lba = st.cdda_lba;
        self.cdda_start_lba = st.cdda_start_lba;
        self.cdda_end_lba = st.cdda_end_lba;
        self.cdda_play_mode = st.cdda_play_mode;
        self.cdda_sector_loaded_lba = None;
        self.cdda_sample_idx = st.cdda_sample_idx;
        self.cdda_phase = if st.cdda_phase.is_finite() {
            st.cdda_phase
        } else {
            0.0
        };
        self.cdda_chan_toggle = st.cdda_chan_toggle;
        self.cdda_last_l = st.cdda_last_l;
        self.cdda_last_r = st.cdda_last_r;
        self.fader_reg = st.fader_reg;
        self.cdda_fader_gain = st.cdda_fader_gain;
        self.adpcm_fader_gain = st.adpcm_fader_gain;
        self.adpcm.load_state(&st.adpcm);
        self.arcade = st.arcade.clone();
    }
}

/// Returns expected SCSI command length in bytes (`6` or `10`) for NEC/PCE opcodes.
#[inline]
const fn scsi_command_length(opcode: u8) -> u8 {
    match opcode >> 5 {
        0 => 6,          // Group 0 (0x00..0x1F): TEST UNIT READY, REQUEST SENSE, READ(6)
        1 | 2 | 6 => 10, // Group 1/2/6 (0xD8..0xDF NEC vendor audio/TOC/SubQ)
        _ => 10,
    }
}

/// Decodes a 2-digit packed BCD byte cleanly (clamping invalid nibbles safely).
#[inline]
const fn bcd_decode(bcd: u8) -> u8 {
    let hi_raw = bcd >> 4;
    let lo_raw = bcd & 0x0F;
    let hi = if hi_raw > 9 { 9 } else { hi_raw };
    let lo = if lo_raw > 9 { 9 } else { lo_raw };
    hi * 10 + lo
}
