// SPDX-License-Identifier: MIT
//! Clean-room PS1 7-Channel DMA Controller (`0x1F80_1080..=0x1F80_10FF`):
//! - Channel 0: `MDECin` (Main RAM -> MDEC)
//! - Channel 1: `MDECout` (MDEC -> Main RAM)
//! - Channel 2: `GPU` (Block CPU->VRAM / VRAM->CPU & Linked-List Ordering Table)
//! - Channel 3: `CD-ROM` (CD-ROM Data FIFO -> Main RAM)
//! - Channel 4: `SPU` (Main RAM <-> SPU Sound RAM)
//! - Channel 5: `PIO` (Expansion Port)
//! - Channel 6: `OTC` (Ordering Table Clear reverse linked-list builder)
//! - `DPCR` (`0x1F80_10F0`) and `DICR` (`0x1F80_10F4`) with channel & master `IRQ3` latching.

use serde::{Deserialize, Serialize};

/// PS1 Interrupt bit for DMA Controller (`IRQ3`).
pub const IRQ_DMA: u32 = 1 << 3;

/// Number of PS1 hardware DMA channels (`0..7`).
pub const DMA_CHANNEL_COUNT: usize = 7;

/// Maximum nodes traversed in a single GPU Linked-List Ordering Table (prevents infinite loops).
const MAX_OT_LINKED_LIST_NODES: usize = 65_536;

/// Single PS1 DMA channel register block (`MADR`, `BCR`, `CHCR`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaChannel {
    /// Base Address (`+0x0`, bits `0..=23` in Main RAM).
    pub madr: u32,
    /// Block Control (`+0x4`: manual `[15:0] = words`, block `[15:0] = block_size, [31:16] = block_count`).
    pub bcr: u32,
    /// Channel Control (`+0x8`: dir, step, chopping, sync_mode, start_busy, start_trigger).
    pub chcr: u32,
}

impl DmaChannel {
    /// Returns `true` if the channel is currently triggered (`CHCR.bit24` busy and, for sync mode 0
    /// on channels without hardware DREQ like OTC, `CHCR.bit28` manual trigger set).
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.is_active_for_channel(6)
    }

    /// Channel-aware trigger check: Channel 4 (SPU) SyncMode 0 can start via SPU DREQ even when
    /// `CHCR.bit28` is 0; Channel 6 (OTC) and manual CPU transfers require `CHCR.bit28 == 1`.
    #[inline]
    pub const fn is_active_for_channel(&self, ch: usize) -> bool {
        let enabled = (self.chcr & (1 << 24)) != 0;
        let sync_mode = (self.chcr >> 9) & 3;
        if sync_mode == 0 && ch != 4 {
            enabled && (self.chcr & (1 << 28)) != 0
        } else {
            enabled
        }
    }

    /// Direction: `true` = From Main RAM to Device, `false` = From Device to Main RAM.
    #[inline]
    pub const fn from_ram(&self) -> bool {
        (self.chcr & 1) != 0
    }

    /// Address step in bytes (`+4` if `CHCR.bit1 == 0`, `-4` if `CHCR.bit1 == 1`).
    #[inline]
    pub const fn step_bytes(&self) -> i32 {
        if (self.chcr & 2) != 0 {
            -4
        } else {
            4
        }
    }

    /// Sync mode (`0` = Manual/Immediate, `1` = Request/Block, `2` = Linked-List).
    #[inline]
    pub const fn sync_mode(&self) -> u32 {
        (self.chcr >> 9) & 3
    }

    /// Computes total 32-bit word count for Manual (mode 0) or Block (mode 1) transfers.
    #[inline]
    pub const fn transfer_words(&self) -> u32 {
        match self.sync_mode() {
            0 => {
                let n = self.bcr & 0xFFFF;
                if n == 0 {
                    0x1_0000
                } else {
                    n
                }
            }
            1 => {
                let bs = self.bcr & 0xFFFF;
                let ba = (self.bcr >> 16) & 0xFFFF;
                let bs_eff = if bs == 0 { 0x1_0000 } else { bs };
                bs_eff.saturating_mul(ba)
            }
            _ => 0,
        }
    }

    /// Marks transfer complete by clearing start/busy (`bit 24`) and manual trigger (`bit 28`).
    #[inline]
    pub fn finish(&mut self) {
        self.chcr &= !((1 << 24) | (1 << 28));
    }
}

/// Complete PS1 7-Channel DMA Controller state (`0x1F80_1080..=0x1F80_10FF`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PsxDma {
    pub channels: [DmaChannel; DMA_CHANNEL_COUNT],
    /// DMA Control Register (`0x1F80_10F0`, reset value `0x0765_4321`).
    pub dpcr: u32,
    /// DMA Interrupt Register (`0x1F80_10F4`).
    pub dicr: u32,
    /// Bitmask of channels (`0..7`) triggered and waiting to execute cleanly.
    pub pending_channels: u8,
    /// Remaining CPU cycles until an active SPU DMA4 SyncMode 1 transfer completes (`0` = idle).
    pub dma4_busy_cycles: u32,
}

impl Default for PsxDma {
    fn default() -> Self {
        Self::new()
    }
}

impl PsxDma {
    pub const fn new() -> Self {
        Self {
            channels: [DmaChannel {
                madr: 0,
                bcr: 0,
                chcr: 0,
            }; DMA_CHANNEL_COUNT],
            dpcr: 0x0765_4321,
            dicr: 0,
            pending_channels: 0,
            dma4_busy_cycles: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` if `DPCR` master enable bit for channel `ch` (`0..7`) is set.
    #[inline]
    pub const fn channel_master_enabled(&self, ch: usize) -> bool {
        (self.dpcr & (1 << (ch * 4 + 3))) != 0
    }

    /// Recomputes `DICR` bit 31 (Master IRQ Flag) and returns `true` on 0->1 rising edge.
    fn update_dicr_master(&mut self) -> bool {
        let prev = (self.dicr & (1 << 31)) != 0;
        let force = (self.dicr & (1 << 15)) != 0;
        let master_en = (self.dicr & (1 << 23)) != 0;
        let ch_en = (self.dicr >> 16) & 0x7F;
        let ch_flags = (self.dicr >> 24) & 0x7F;
        let new_master = force || (master_en && (ch_en & ch_flags) != 0);
        if new_master {
            self.dicr |= 1 << 31;
        } else {
            self.dicr &= !(1 << 31);
        }
        !prev && new_master
    }

    /// Signals completion of channel `ch` (`0..7`), updating `DICR` flags and returning `IRQ_DMA`
    /// if the DMA Master IRQ transitioned `0 -> 1`.
    pub fn mark_channel_complete(&mut self, ch: usize) -> u32 {
        self.channels[ch].finish();
        self.pending_channels &= !(1 << ch);
        let ch_en = (self.dicr & (1 << (16 + ch))) != 0;
        if ch_en {
            self.dicr |= 1 << (24 + ch);
        }
        if self.update_dicr_master() {
            IRQ_DMA
        } else {
            0
        }
    }

    /// Reads a 32-bit DMA register at `0x1F80_1080..=0x1F80_10FF`.
    pub fn read32(&self, addr: u32) -> u32 {
        let off = addr & 0x7F;
        if off < 0x70 {
            let ch = (off >> 4) as usize;
            return match off & 0x0C {
                0x00 => self.channels[ch].madr,
                0x04 => self.channels[ch].bcr,
                0x08 => self.channels[ch].chcr,
                _ => 0,
            };
        }
        match off {
            0x70 => self.dpcr,
            0x74 => self.dicr,
            _ => 0,
        }
    }

    /// Writes a 32-bit DMA register at `0x1F80_1080..=0x1F80_10FF`.
    /// Returns `(triggered_channel, irq_mask)`.
    pub fn write32(&mut self, addr: u32, val: u32) -> (Option<usize>, u32) {
        let off = addr & 0x7F;
        if off < 0x70 {
            let ch = (off >> 4) as usize;
            match off & 0x0C {
                0x00 => {
                    self.channels[ch].madr = val & 0x00FF_FFFF;
                }
                0x04 => {
                    self.channels[ch].bcr = val;
                }
                0x08 => {
                    // Channel 6 (OTC) hardwires direction/step/sync fields cleanly.
                    if ch == 6 {
                        self.channels[ch].chcr = (val & 0x5100_0000) | 0x0000_0002;
                    } else {
                        self.channels[ch].chcr = val;
                    }
                    if self.channel_master_enabled(ch)
                        && self.channels[ch].is_active_for_channel(ch)
                    {
                        self.pending_channels |= 1 << ch;
                        return (Some(ch), 0);
                    }
                }
                _ => {}
            }
            return (None, 0);
        }

        match off {
            0x70 => {
                self.dpcr = val;
                // Re-check if any already-active channel became master-enabled.
                for ch in 0..DMA_CHANNEL_COUNT {
                    if self.channel_master_enabled(ch)
                        && self.channels[ch].is_active_for_channel(ch)
                    {
                        self.pending_channels |= 1 << ch;
                    }
                }
                (None, 0)
            }
            0x74 => {
                // Bits 24..30 are cleared by writing 1! Bits 0..=23 writable (bits 6..14 unused).
                let ack = val & 0x7F00_0000;
                let kept_flags = (self.dicr & 0x7F00_0000) & !ack;
                let writable = val & 0x00FF_803F;
                self.dicr = kept_flags | writable;
                let irq = if self.update_dicr_master() {
                    IRQ_DMA
                } else {
                    0
                };
                (None, irq)
            }
            _ => (None, 0),
        }
    }

    /// Maximum linked-list nodes guard constant for GPU OT traversal.
    #[inline]
    pub const fn max_ot_nodes() -> usize {
        MAX_OT_LINKED_LIST_NODES
    }
}
