// SPDX-License-Identifier: MIT
//! Unified Sega Dreamcast Holly System Bus ([`DcBus`]) implementing [`wasmulator_cpu_sh4::BusSh4`]:
//! - `16 MiB` Main RAM (`0x0C00_0000..=0x0CFF_FFFF`, mirrored across P0/P1/P2/P3) with 4 KiB
//!   `DirtyPageBitset` for Dirty-Page Rewind AND per-page SH-4 SMC cache invalidation.
//! - `8 MiB` PowerVR2 VRAM (`0x0400_0000` 64-bit linear, `0x0500_0000` 32-bit interleaved) &
//!   PowerVR2 CLX2 MMIO (`0x005F_8000..=0x005F_9FFF`).
//! - Store Queue (`0x1000_0000..=0x13FF_FFFF`) & Ch2 TA DMA feeding `dc-pvr2::TileAccelerator`.
//! - `2 MiB` AICA Wave RAM (`0x0080_0000`), AICA registers (`0x0070_0000`), RTC (`0x0071_0000`),
//!   and G2 AICA DMA (`0x005F_7800..`).
//! - Holly System Block (`0x005F_6800..=0x005F_69FF`): `SB_ISTNRM`/`SB_ISTEXT`/`SB_ISTERR` +
//!   `SB_IML2/4/6*` routing VBlank-in/out, HBlank, End-of-Render, TA EOL lists, Maple DMA, G1
//!   GD-ROM DMA, Ch2 TA DMA, G2 AICA DMA, and AICA/GD-ROM external IRQs to SH-4 `INTC` `IRL`.
//! - Maple Bus DMA (`0x005F_6C00`), G1-ATA GD-ROM + G1 DMA (`0x005F_7000`/`0x005F_7400`),
//!   Clean-Room HLE BIOS / Optional BYO `dc-bios` (`2 MiB`) & `dc-flash` (`128 KiB`), and
//!   Clean-Room **Local Loopback Modem / BBA Stub** (`0x0060_0000`, zero network sockets).

use serde::{Deserialize, Serialize};
use wasmulator_cpu_sh4::{BusSh4, CacheOp};
use wasmulator_dc_pvr2::{Pvr2, PVR2_VRAM_BYTES};
use wasmulator_runtime::{DirtyPageBitset, PAGE_SHIFT};
use wasmulator_sound_aica::{Aica, AICA_RAM_BYTES, AICA_RAM_MASK};

use crate::gdrom::{GdromController, GdromSnapshot};
use crate::hle_bios::{
    build_clean_room_flash_rom, build_clean_room_hle_bios_rom, HleBiosState, HLE_SYSCALL_MMIO_BASE,
    HLE_SYSCALL_MMIO_END,
};
use crate::maple::MapleBus;
use crate::profile::{
    DcCableKind, DcRegion, DC_AICA_RAM_BYTES, DC_BIOS_BYTES, DC_FLASH_BYTES, DC_MAIN_RAM_BYTES,
    DC_VRAM_BYTES,
};

/// Number of 4 KiB pages in `16 MiB` Main RAM (`4096`).
pub const MAIN_RAM_PAGES: usize = DC_MAIN_RAM_BYTES >> PAGE_SHIFT;
/// Number of 4 KiB pages in `8 MiB` PowerVR2 VRAM (`2048`).
pub const VRAM_PAGES: usize = DC_VRAM_BYTES >> PAGE_SHIFT;
/// Number of 4 KiB pages in `2 MiB` AICA Wave RAM (`512`).
pub const AICA_RAM_PAGES: usize = DC_AICA_RAM_BYTES >> PAGE_SHIFT;
/// Number of `u64` words in the 4096-page Main RAM SMC bitset (`64`).
pub const MAIN_RAM_SMC_WORDS: usize = MAIN_RAM_PAGES / 64;

/// Holly System Block (`0x005F_6800..=0x005F_69FF`) normal interrupt (`SB_ISTNRM`) bitmasks.
pub mod istnrm {
    pub const END_OF_RENDER_VIDEO: u32 = 1 << 0;
    pub const END_OF_RENDER_ISP: u32 = 1 << 1;
    pub const END_OF_RENDER_TSP: u32 = 1 << 2;
    pub const VBLANK_IN: u32 = 1 << 3;
    pub const VBLANK_OUT: u32 = 1 << 4;
    pub const HBLANK_IN: u32 = 1 << 5;
    pub const END_OF_YUV: u32 = 1 << 6;
    pub const END_OF_OPAQUE: u32 = 1 << 7;
    pub const END_OF_OPAQUE_MV: u32 = 1 << 8;
    pub const END_OF_TRANSLUCENT: u32 = 1 << 9;
    pub const END_OF_TRANSLUCENT_MV: u32 = 1 << 10;
    pub const MAPLE_DMA: u32 = 1 << 12;
    pub const MAPLE_VBLANK_OVER: u32 = 1 << 13;
    pub const G1_GDROM_DMA: u32 = 1 << 14;
    pub const G2_AICA_DMA: u32 = 1 << 15;
    pub const G2_EXT1_DMA: u32 = 1 << 16;
    pub const G2_EXT2_DMA: u32 = 1 << 17;
    pub const G2_DEV_DMA: u32 = 1 << 18;
    pub const CH2_TA_DMA: u32 = 1 << 19;
    pub const SORT_DMA: u32 = 1 << 20;
    pub const END_OF_PUNCH_THROUGH: u32 = 1 << 21;
    /// Summary bits (read-only) reflecting unmasked `ISTEXT` / `ISTERR`.
    pub const EXT_SUMMARY: u32 = 1 << 30;
    pub const ERR_SUMMARY: u32 = 1 << 31;
}

/// Holly external interrupt (`SB_ISTEXT`) bitmasks.
pub mod istext {
    pub const GDROM: u32 = 1 << 0;
    pub const AICA: u32 = 1 << 1;
    pub const MODEM: u32 = 1 << 2;
    pub const EXPANSION: u32 = 1 << 3;
}

/// Holly System Block MMIO register offsets relative to `0x005F_6800`.
pub mod sb_reg {
    pub const SB_C2DSTAT: u32 = 0x0000;
    pub const SB_C2DLEN: u32 = 0x0004;
    pub const SB_C2DST: u32 = 0x0008;
    pub const SB_SDSTAW: u32 = 0x0010;
    pub const SB_SDBAAW: u32 = 0x0014;
    pub const SB_SDWLT: u32 = 0x0018;
    pub const SB_SDLAS: u32 = 0x001C;
    pub const SB_SDST: u32 = 0x0020;
    pub const SB_DBREQM: u32 = 0x0040;
    pub const SB_BAVLWC: u32 = 0x0044;
    pub const SB_C2DPRYC: u32 = 0x0048;
    pub const SB_C2DMAXL: u32 = 0x004C;
    pub const SB_LMMODE0: u32 = 0x0084;
    pub const SB_LMMODE1: u32 = 0x0088;
    pub const SB_FFST: u32 = 0x008C;
    pub const SB_SBREV: u32 = 0x009C;
    pub const SB_RBSPLT: u32 = 0x00A0;
    pub const SB_ISTNRM: u32 = 0x0100;
    pub const SB_ISTEXT: u32 = 0x0104;
    pub const SB_ISTERR: u32 = 0x0108;
    pub const SB_IML2NRM: u32 = 0x0110;
    pub const SB_IML2EXT: u32 = 0x0114;
    pub const SB_IML2ERR: u32 = 0x0118;
    pub const SB_IML4NRM: u32 = 0x0120;
    pub const SB_IML4EXT: u32 = 0x0124;
    pub const SB_IML4ERR: u32 = 0x0128;
    pub const SB_IML6NRM: u32 = 0x0130;
    pub const SB_IML6EXT: u32 = 0x0134;
    pub const SB_IML6ERR: u32 = 0x0138;
    pub const SB_PDTNRM: u32 = 0x0140;
    pub const SB_PDTEXT: u32 = 0x0144;
    pub const SB_G2DTNRM: u32 = 0x0150;
    pub const SB_G2DTEXT: u32 = 0x0154;
}

/// G2 AICA DMA MMIO register offsets relative to `0x005F_7800`.
pub mod g2_reg {
    pub const SB_ADSTAG: u32 = 0x00;
    pub const SB_ADSTAR: u32 = 0x04;
    pub const SB_ADLEN: u32 = 0x08;
    pub const SB_ADDIR: u32 = 0x0C;
    pub const SB_ADTSEL: u32 = 0x10;
    pub const SB_ADEN: u32 = 0x14;
    pub const SB_ADST: u32 = 0x18;
    pub const SB_ADSUSP: u32 = 0x1C;
    pub const SB_G2ID: u32 = 0x80;
    pub const SB_G2APRO: u32 = 0xBC;
    pub const SB_ADSTAGD: u32 = 0xC0;
    pub const SB_ADSTARD: u32 = 0xC4;
    pub const SB_ADLEND: u32 = 0xC8;
}

/// Holly ASIC System Block, Interrupt Mask, Ch2 TA DMA, and G2 AICA DMA registers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HollyRegs {
    // Interrupt status & level masks
    pub istnrm: u32,
    pub istext: u32,
    pub isterr: u32,
    pub iml2nrm: u32,
    pub iml2ext: u32,
    pub iml2err: u32,
    pub iml4nrm: u32,
    pub iml4ext: u32,
    pub iml4err: u32,
    pub iml6nrm: u32,
    pub iml6ext: u32,
    pub iml6err: u32,
    // Ch2 TA DMA & LMMODE
    pub c2dstat: u32,
    pub c2dlen: u32,
    pub c2dst: u32,
    pub lmmode0: u32,
    pub lmmode1: u32,
    pub rbsplt: u32,
    // G2 AICA DMA
    pub adstag: u32,
    pub adstar: u32,
    pub adlen: u32,
    pub addir: u32,
    pub adtsel: u32,
    pub aden: u32,
    pub adst: u32,
    pub adsusp: u32,
    pub adlend: u32,
    pub g2apro: u32,
}

impl HollyRegs {
    pub fn reset(&mut self) {
        *self = Self::default();
        self.c2dstat = 0x1000_0000;
    }

    /// Computes active SH-4 external IRL priority level (`6 > 4 > 2`, or `0` if none):
    /// - `SB_IML6*` -> priority `6` (`INTEVT = 0x320`, KOS `EXC_IRQ9`)
    /// - `SB_IML4*` -> priority `4` (`INTEVT = 0x360`, KOS `EXC_IRQ11`)
    /// - `SB_IML2*` -> priority `2` (`INTEVT = 0x3A0`, KOS `EXC_IRQ13`)
    #[inline]
    pub const fn compute_external_irl(&self) -> u8 {
        if ((self.istnrm & self.iml6nrm)
            | (self.istext & self.iml6ext)
            | (self.isterr & self.iml6err))
            != 0
        {
            6
        } else if ((self.istnrm & self.iml4nrm)
            | (self.istext & self.iml4ext)
            | (self.isterr & self.iml4err))
            != 0
        {
            4
        } else if ((self.istnrm & self.iml2nrm)
            | (self.istext & self.iml2ext)
            | (self.isterr & self.iml2err))
            != 0
        {
            2
        } else {
            0
        }
    }
}

fn default_gaps_141c() -> u32 {
    LoopbackNetStub::GAPS_DEFAULT_VERIFY_ID
}

/// Clean-room Local Loopback Dreamcast Modem / Broadband Adapter (BBA / RTL8139C) stub at
/// `0x0060_0000..=0x006F_FFFF` (**zero host network sockets**).
///
/// Allows network-aware Dreamcast homebrew & titles to probe G2 Expansion ID / BBA MAC and
/// perform local TX->RX loopback tests deterministically without opening sockets or stalling.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopbackNetStub {
    pub mac: [u8; 6],
    pub cmd_reg: u8,
    pub irq_mask: u16,
    pub irq_status: u16,
    pub loopback_fifo: Vec<u8>,
    pub tx_packets: u32,
    pub rx_packets: u32,
    /// GAPS PCI controller verify / scratchpad register (`0x0100_141C`, default `0x4147_4553` `"SEGA"`).
    #[serde(default = "default_gaps_141c")]
    pub gaps_141c: u32,
    /// RTL8139C multicast address filter registers (`RT_MAR0` `0x0100_1708`, `RT_MAR4` `0x0100_170C`).
    #[serde(default)]
    pub mar: [u32; 2],
}

impl Default for LoopbackNetStub {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopbackNetStub {
    pub const MAX_LOOPBACK_BYTES: usize = 2048;
    /// Default GAPS PCI controller verify ID (`"SEGA"` little-endian, checked by KOS `gaps_init`).
    pub const GAPS_DEFAULT_VERIFY_ID: u32 = 0x4147_4553;

    pub fn new() -> Self {
        Self {
            mac: [0x00, 0xD0, 0xF1, 0x00, 0x00, 0x01],
            cmd_reg: 0x0C, // RX + TX enabled
            irq_mask: 0,
            irq_status: 0,
            loopback_fifo: Vec::new(),
            tx_packets: 0,
            rx_packets: 0,
            gaps_141c: Self::GAPS_DEFAULT_VERIFY_ID,
            mar: [0; 2],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        (self.irq_status & self.irq_mask) != 0
    }

    pub fn read_u32(&mut self, offset: u32) -> u32 {
        match offset & 0xFFFF {
            // G2 Extension ID (`0x0060_0400`): BBA / GAPS bridge ID (`0x0400_0000`)
            0x0400 => 0x0400_0000,
            // GAPS PCI Vendor/Device ID (`0x0060_1400`): RTL8139C (`0x8139_10EC`)
            0x1400 => 0x8139_10EC,
            // MAC address registers (`0x0060_1700..=0x0060_1707`)
            0x1700 => u32::from_le_bytes([self.mac[0], self.mac[1], self.mac[2], self.mac[3]]),
            0x1704 => u32::from_le_bytes([self.mac[4], self.mac[5], 0, 0]),
            // Command / status / IRQ registers
            0x1734 => u32::from(self.cmd_reg),
            0x173C => u32::from(self.irq_mask) | (u32::from(self.irq_status) << 16),
            // Loopback RX FIFO dequeue (`0x0060_1780`)
            0x1780 => {
                if self.loopback_fifo.is_empty() {
                    0
                } else {
                    let mut b = [0u8; 4];
                    let take = self.loopback_fifo.len().min(4);
                    for (dst, src) in b.iter_mut().zip(self.loopback_fifo.drain(..take)) {
                        *dst = src;
                    }
                    self.rx_packets = self.rx_packets.wrapping_add(1);
                    u32::from_le_bytes(b)
                }
            }
            // Loopback RX byte count (`0x0060_1784`)
            0x1784 => self.loopback_fifo.len() as u32,
            _ => 0,
        }
    }

    pub fn write_u32(&mut self, offset: u32, val: u32) {
        match offset & 0xFFFF {
            0x1734 => {
                self.cmd_reg = (val & 0xFF) as u8;
                if (self.cmd_reg & 0x10) != 0 {
                    // Software reset bit
                    self.loopback_fifo.clear();
                    self.cmd_reg &= !0x10;
                }
            }
            0x173C => {
                self.irq_mask = (val & 0xFFFF) as u16;
                let ack = ((val >> 16) & 0xFFFF) as u16;
                self.irq_status &= !ack;
            }
            // Loopback TX FIFO enqueue (`0x0060_1780`): echoes directly into local RX FIFO
            0x1780 if self.loopback_fifo.len() + 4 <= Self::MAX_LOOPBACK_BYTES => {
                self.loopback_fifo.extend_from_slice(&val.to_le_bytes());
                self.tx_packets = self.tx_packets.wrapping_add(1);
                self.irq_status |= 0x0005; // TX OK + RX OK
            }
            _ => {}
        }
    }

    /// GAPS PCI BBA bridge identification string at `0x0100_1400..=0x0100_140F`.
    pub const GAPS_BRIDGE_ID: &'static [u8; 16] = b"GAPSPCI_BRIDGE_2";

    /// Reads an 8-bit register from the Dreamcast GAPS PCI / RTL8139C loopback BBA aperture
    /// (`0x0100_0000..=0x01FF_FFFF`, zero host sockets).
    ///
    /// GAPS bridge / PCI config / RTL8139C registers live in `0x0100_1400..=0x0100_17FF`;
    /// GAPS DMA RAM at `0x0184_0000..=0x0184_7FFF` must NOT alias into register space.
    pub fn read_gaps_u8(&mut self, offset: u32) -> u8 {
        if (offset & 0x00FF_0000) != 0 {
            return 0;
        }
        let reg = offset & 0xFFFF;
        if (0x1400..0x1410).contains(&reg) {
            return Self::GAPS_BRIDGE_ID[(reg - 0x1400) as usize];
        }
        if (0x1700..0x1706).contains(&reg) {
            return self.mac[(reg - 0x1700) as usize];
        }
        if reg == 0x1737 {
            // RTL8139C RT_CHIPCMD: bit 4 (reset) always 0, bit 0 = RX buffer empty.
            let rx_empty = if self.loopback_fifo.is_empty() { 0x01 } else { 0x00 };
            return (self.cmd_reg & !0x10) | rx_empty;
        }
        let w = self.read_gaps_u32(offset & !3);
        (w >> ((offset & 3) * 8)) as u8
    }

    /// Reads a 16-bit register from the GAPS PCI / RTL8139C loopback BBA aperture.
    pub fn read_gaps_u16(&mut self, offset: u32) -> u16 {
        if (offset & 0x00FF_0000) != 0 {
            return 0;
        }
        let reg = offset & 0xFFFE;
        if (0x1400..0x1410).contains(&reg) {
            let i = (reg - 0x1400) as usize;
            return u16::from_le_bytes([Self::GAPS_BRIDGE_ID[i], Self::GAPS_BRIDGE_ID[i + 1]]);
        }
        match reg {
            0x173C => self.irq_mask,
            0x173E => self.irq_status,
            0x1762 => 0x1000, // MII BMCR: auto-negotiation enabled
            0x1764 => 0x782D, // MII BMSR: link up, auto-neg complete, 100BASE-TX FD
            0x1766 | 0x1768 => 0x05E1, // MII ANAR / ANLPAR: 100BASE-TX FD capable
            _ => {
                let w = self.read_gaps_u32(offset & !3);
                (w >> ((offset & 2) * 8)) as u16
            }
        }
    }

    /// Reads a 32-bit register from the GAPS PCI / RTL8139C loopback BBA aperture.
    pub fn read_gaps_u32(&mut self, offset: u32) -> u32 {
        if (offset & 0x00FF_0000) != 0 {
            return 0;
        }
        let reg = offset & 0xFFFC;
        if (0x1400..0x1410).contains(&reg) {
            let i = (reg - 0x1400) as usize;
            return u32::from_le_bytes([
                Self::GAPS_BRIDGE_ID[i],
                Self::GAPS_BRIDGE_ID[i + 1],
                Self::GAPS_BRIDGE_ID[i + 2],
                Self::GAPS_BRIDGE_ID[i + 3],
            ]);
        }
        match reg {
            // GAPS bridge ready status (`bit 0 = 1`)
            0x1418 => 0x0000_0001,
            // GAPS PCI controller verify / scratchpad (`0x4147_4553` default, R/W verified by KOS `gaps_init`)
            0x141C => self.gaps_141c,
            // GAPS PCI Config space: RTL8139C Vendor/Device ID
            0x1600 => 0x8139_10EC,
            // RTL8139C IDR0..IDR5 MAC address
            0x1700 => u32::from_le_bytes([self.mac[0], self.mac[1], self.mac[2], self.mac[3]]),
            0x1704 => u32::from_le_bytes([self.mac[4], self.mac[5], 0, 0]),
            // RTL8139C multicast address filter (`RT_MAR0` / `RT_MAR4`, R/W verified by KOS `rtl_init`)
            0x1708 => self.mar[0],
            0x170C => self.mar[1],
            // RTL8139C TXSTATUS0..3: TX_HOST_OWNS (bit 13) set so TX descriptors never stall
            0x1710 | 0x1714 | 0x1718 | 0x171C => 0x0000_2000,
            // RT_CHIPCMD in byte 3 (`0x1737`)
            0x1734 => {
                let rx_empty = if self.loopback_fifo.is_empty() { 0x01 } else { 0x00 };
                let chipcmd = (self.cmd_reg & !0x10) | rx_empty;
                u32::from(chipcmd) << 24
            }
            // RT_INTRMASK (lo16) | RT_INTRSTATUS (hi16)
            0x173C => u32::from(self.irq_mask) | (u32::from(self.irq_status) << 16),
            // RT_TXCONFIG: RTL8139C hardware version ID
            0x1740 => 0x7000_0000,
            // MII BMCR / BMSR
            0x1760 => 0x1000u32 << 16,
            0x1764 => 0x782D | (0x05E1u32 << 16),
            0x1768 => 0x05E1,
            _ => 0,
        }
    }

    fn write_u32_byte(dst: &mut u32, offset: u32, val: u8) {
        let shift = (offset & 3) * 8;
        *dst = (*dst & !(0xFFu32 << shift)) | (u32::from(val) << shift);
    }

    fn write_u32_half(dst: &mut u32, offset: u32, val: u16) {
        let shift = (offset & 2) * 8;
        *dst = (*dst & !(0xFFFFu32 << shift)) | (u32::from(val) << shift);
    }

    /// Writes an 8-bit register in the GAPS PCI / RTL8139C loopback BBA aperture.
    pub fn write_gaps_u8(&mut self, offset: u32, val: u8) {
        if (offset & 0x00FF_0000) != 0 {
            return;
        }
        let reg = offset & 0xFFFF;
        match reg {
            0x141C..=0x141F => Self::write_u32_byte(&mut self.gaps_141c, offset, val),
            0x1708..=0x170B => Self::write_u32_byte(&mut self.mar[0], offset, val),
            0x170C..=0x170F => Self::write_u32_byte(&mut self.mar[1], offset, val),
            0x1737 => {
                if (val & 0x10) != 0 {
                    self.loopback_fifo.clear();
                }
                self.cmd_reg = val & !0x10;
            }
            _ => {}
        }
    }

    /// Writes a 16-bit register in the GAPS PCI / RTL8139C loopback BBA aperture.
    pub fn write_gaps_u16(&mut self, offset: u32, val: u16) {
        if (offset & 0x00FF_0000) != 0 {
            return;
        }
        match offset & 0xFFFE {
            0x141C | 0x141E => Self::write_u32_half(&mut self.gaps_141c, offset, val),
            0x1708 | 0x170A => Self::write_u32_half(&mut self.mar[0], offset, val),
            0x170C | 0x170E => Self::write_u32_half(&mut self.mar[1], offset, val),
            0x173C => self.irq_mask = val,
            0x173E => self.irq_status &= !val,
            // MII BMCR reset (`0x8000`) or restart auto-negotiation (`0x0200`):
            // loopback PHY completes negotiation immediately and signals `RT_INT_LINKCHG`.
            0x1762 if (val & 0x8200) != 0 => self.irq_status |= 0x0020,
            _ => {}
        }
    }

    /// Writes a 32-bit register in the GAPS PCI / RTL8139C loopback BBA aperture.
    pub fn write_gaps_u32(&mut self, offset: u32, val: u32) {
        if (offset & 0x00FF_0000) != 0 {
            return;
        }
        match offset & 0xFFFC {
            0x141C => self.gaps_141c = val,
            0x1708 => self.mar[0] = val,
            0x170C => self.mar[1] = val,
            0x1734 => self.write_gaps_u8(0x1737, ((val >> 24) & 0xFF) as u8),
            0x173C => {
                self.irq_mask = (val & 0xFFFF) as u16;
                let ack = ((val >> 16) & 0xFFFF) as u16;
                self.irq_status &= !ack;
            }
            0x1760 => self.write_gaps_u16(0x1762, ((val >> 16) & 0xFFFF) as u16),
            _ => {}
        }
    }
}

/// Guest-only serializable snapshot of Dreamcast peripherals (Holly, Maple/VMUs, GD-ROM state,
/// HLE BIOS state, Flash ROM, and Loopback Modem/BBA stub).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcPeripheralsSnapshot {
    pub holly: HollyRegs,
    pub maple: MapleBus,
    pub gdrom: GdromSnapshot,
    pub hle_bios: HleBiosState,
    pub flash_rom: Vec<u8>,
    pub net_stub: LoopbackNetStub,
    pub cable: DcCableKind,
    pub hle_bios_active: bool,
}

/// Unified Sega Dreamcast System Bus owning 16 MiB Main RAM, PowerVR2 CLX2, Yamaha AICA,
/// Maple Bus + 4× VMUs, GD-ROM drive, Holly ASIC, BIOS/Flash, and Loopback Modem/BBA stub.
pub struct DcBus {
    /// `16 MiB` SH-4 Main RAM (`0x0C00_0000..=0x0CFF_FFFF`).
    pub main_ram: Vec<u8>,
    /// `2 MiB` Boot BIOS ROM (clean-room HLE BIOS default, or optional user BYO `dc-bios`).
    pub bios_rom: Vec<u8>,
    /// `true` when clean-room HLE BIOS is active; `false` when user BYO `dc-bios` is mounted.
    pub hle_bios_active: bool,
    /// `128 KiB` Dreamcast System Flash ROM (clean-room default or optional BYO `dc-flash`).
    pub flash_rom: Vec<u8>,
    /// Optional user-mounted BYO Flash backup (preserved across soft/hard resets until cleared).
    pub user_flash_rom: Option<Vec<u8>>,
    /// PowerVR2 CLX2 3D GPU (`8 MiB` VRAM, Tile Accelerator, SW Rasterizer, `WGP1` Emitter).
    pub pvr2: Pvr2,
    /// Yamaha AICA 64-ch Sound Engine + 128-step DSP + Reused `ARM7DI` + `2 MiB` Wave RAM + RTC.
    pub aica: Aica,
    /// Maple Bus DMA controller + 4P controllers + 4P Jump Packs + 4× `128 KiB` VMUs.
    pub maple: MapleBus,
    /// G1-ATA GD-ROM drive controller + G1 DMA + Red Book CD-DA streamer (`cdrom-drive`).
    pub gdrom: GdromController,
    /// Holly System Block, Interrupt Controller, Ch2 TA DMA, and G2 AICA DMA registers.
    pub holly: HollyRegs,
    /// Clean-room HLE BIOS runtime state.
    pub hle_bios: HleBiosState,
    /// Clean-room Local Loopback Modem / BBA stub (`0x0060_0000`, zero network sockets).
    pub net_stub: LoopbackNetStub,
    /// Active AV cable mode reported to SH-4 BSC `PDTRA`.
    pub cable: DcCableKind,
    /// Whether `STARTRENDER` executes the deterministic SW rasterizer into VRAM.
    pub software_3d_enabled: bool,

    // --- Ephemeral host-only tracking (never serialized) ---
    /// Dirty 4 KiB page bitset for `16 MiB` Main RAM (`4096` pages -> words `0..64`).
    pub main_ram_dirty: DirtyPageBitset,
    /// Dirty 4 KiB page bitset for `2 MiB` AICA Wave RAM (`512` pages -> words `96..104`).
    pub aica_ram_dirty: DirtyPageBitset,
    /// Set if ARM7DI ran out of reset since last `take_dirty_pages` (ensures ARM7 RAM writes
    /// are captured cleanly in Rewind without hot-loop overhead).
    pub aica_arm_ran: bool,
    /// 4 KiB page SMC invalidation bitset for SH-4 JIT/IR caches (`16 MiB` = 64 words).
    pub smc_pages: [u64; MAIN_RAM_SMC_WORDS],
    pub smc_any: bool,
    pub full_icache_dirty: bool,
    /// Pending HLE BIOS syscall ID written via trampoline MMIO `0x005F_6E00 + id * 4`.
    pub pending_hle_syscall: Option<u8>,
    /// Requests immediate early yield from `CpuSh4::step_block`.
    pub yield_requested: bool,
    /// Captured SCIF serial debug output bytes (for diagnostics / homebrew tests).
    pub scif_tx_log: Vec<u8>,
    /// Optional memory watchpoint tracking for `DebugInspector`.
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u32, u32, bool)>,
}

impl DcBus {
    pub fn new(cable: DcCableKind, region: DcRegion, detected_pal: bool) -> Self {
        Self {
            main_ram: vec![0u8; DC_MAIN_RAM_BYTES],
            bios_rom: build_clean_room_hle_bios_rom(),
            hle_bios_active: true,
            flash_rom: build_clean_room_flash_rom(region, detected_pal),
            user_flash_rom: None,
            pvr2: Pvr2::new(),
            aica: Aica::new(),
            maple: MapleBus::new(),
            gdrom: GdromController::new(),
            holly: HollyRegs::default(),
            hle_bios: HleBiosState::default(),
            net_stub: LoopbackNetStub::new(),
            cable,
            software_3d_enabled: true,
            main_ram_dirty: DirtyPageBitset::new(MAIN_RAM_PAGES),
            aica_ram_dirty: DirtyPageBitset::new(AICA_RAM_PAGES),
            aica_arm_ran: false,
            smc_pages: [0u64; MAIN_RAM_SMC_WORDS],
            smc_any: false,
            full_icache_dirty: false,
            pending_hle_syscall: None,
            yield_requested: false,
            scif_tx_log: Vec::new(),
            track_mem_access: false,
            last_mem_access: None,
        }
    }

    /// Resets volatile bus devices and registers while preserving mounted disc, BYO BIOS/Flash,
    /// and VMU flash contents.
    pub fn reset(&mut self, region: DcRegion, detected_pal: bool, clear_main_ram: bool) {
        if clear_main_ram {
            self.main_ram.fill(0);
        }
        if let Some(ref user_flash) = self.user_flash_rom {
            if user_flash.len() == DC_FLASH_BYTES {
                self.flash_rom.copy_from_slice(user_flash);
            }
        } else {
            self.flash_rom = build_clean_room_flash_rom(region, detected_pal);
        }
        self.pvr2.reset();
        self.aica.reset();
        self.maple.reset();
        self.gdrom.reset();
        self.holly.reset();
        self.hle_bios.reset();
        self.net_stub.reset();
        self.pending_hle_syscall = None;
        self.yield_requested = false;
        self.scif_tx_log.clear();
        self.mark_all_dirty();
        self.full_icache_dirty = true;
    }

    /// Mounts optional user-supplied `2 MiB` BYO Dreamcast BIOS (`dc-bios`), overriding HLE BIOS.
    pub fn mount_byo_bios(&mut self, bytes: Vec<u8>) {
        if bytes.len() == DC_BIOS_BYTES {
            self.bios_rom = bytes;
            self.hle_bios_active = false;
            self.full_icache_dirty = true;
        }
    }

    /// Unmounts BYO BIOS and restores clean-room HLE BIOS ROM.
    pub fn clear_byo_bios(&mut self) {
        self.bios_rom = build_clean_room_hle_bios_rom();
        self.hle_bios_active = true;
        self.full_icache_dirty = true;
    }

    /// Mounts optional user-supplied `128 KiB` BYO Dreamcast Flash (`dc-flash`).
    pub fn mount_byo_flash(&mut self, bytes: Vec<u8>) {
        if bytes.len() == DC_FLASH_BYTES {
            self.flash_rom = bytes.clone();
            self.user_flash_rom = Some(bytes);
        }
    }

    /// Unmounts BYO Flash and restores clean-room synthesized Flash.
    pub fn clear_byo_flash(&mut self, region: DcRegion, detected_pal: bool) {
        self.user_flash_rom = None;
        self.flash_rom = build_clean_room_flash_rom(region, detected_pal);
    }

    pub fn mark_all_dirty(&mut self) {
        self.main_ram_dirty.mark_all_dirty();
        self.aica_ram_dirty.mark_all_dirty();
        self.pvr2.vram.mark_range_dirty(0, PVR2_VRAM_BYTES);
    }

    #[inline]
    pub fn mark_main_ram_page(&mut self, offset: usize) {
        let page = (offset & (DC_MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT;
        self.main_ram_dirty.mark_dirty(page);
        self.smc_pages[page >> 6] |= 1u64 << (page & 63);
        self.smc_any = true;
    }

    pub fn mark_main_ram_range(&mut self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        if len >= DC_MAIN_RAM_BYTES {
            self.main_ram_dirty.mark_all_dirty();
            self.smc_pages.fill(u64::MAX);
            self.smc_any = true;
            return;
        }
        let start = (offset & (DC_MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT;
        let end = (offset.wrapping_add(len - 1) & (DC_MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT;
        if start <= end {
            for p in start..=end {
                self.main_ram_dirty.mark_dirty(p);
                self.smc_pages[p >> 6] |= 1u64 << (p & 63);
            }
        } else {
            for p in start..MAIN_RAM_PAGES {
                self.main_ram_dirty.mark_dirty(p);
                self.smc_pages[p >> 6] |= 1u64 << (p & 63);
            }
            for p in 0..=end {
                self.main_ram_dirty.mark_dirty(p);
                self.smc_pages[p >> 6] |= 1u64 << (p & 63);
            }
        }
        self.smc_any = true;
    }

    #[inline]
    pub fn mark_aica_ram_page(&mut self, offset: usize) {
        let page = (offset & AICA_RAM_MASK) >> PAGE_SHIFT;
        self.aica_ram_dirty.mark_dirty(page);
    }

    pub fn mark_aica_ram_range(&mut self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        if len >= AICA_RAM_BYTES {
            self.aica_ram_dirty.mark_all_dirty();
            return;
        }
        let start = (offset & AICA_RAM_MASK) >> PAGE_SHIFT;
        let end = (offset.wrapping_add(len - 1) & AICA_RAM_MASK) >> PAGE_SHIFT;
        if start <= end {
            for p in start..=end {
                self.aica_ram_dirty.mark_dirty(p);
            }
        } else {
            self.aica_ram_dirty.mark_all_dirty();
        }
    }

    /// Writes a slice into 16 MiB Main RAM while updating dirty pages and SH-4 SMC flags.
    pub fn write_main_ram_slice(&mut self, offset: usize, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let mask = DC_MAIN_RAM_BYTES - 1;
        for (i, &b) in data.iter().enumerate() {
            self.main_ram[offset.wrapping_add(i) & mask] = b;
        }
        self.mark_main_ram_range(offset, data.len());
    }

    /// Drains combined 4 KiB dirty pages for all 26 MiB tracked RAM:
    /// - Words `0..64` (pages `0..4096`): `16 MiB` Main RAM
    /// - Words `64..96` (pages `4096..6144`): `8 MiB` PowerVR2 VRAM
    /// - Words `96..104` (pages `6144..6656`): `2 MiB` AICA Wave RAM
    pub fn take_combined_dirty_pages(&mut self, out: &mut [u64]) {
        out.fill(0);
        // 1. Main RAM (64 words)
        let main_words = out.len().min(64);
        if main_words > 0 {
            self.main_ram_dirty.take_into(&mut out[..main_words]);
        }
        // 2. PowerVR2 VRAM (32 words at offset 64..96)
        if out.len() > 64 {
            let vram_avail = (out.len() - 64).min(32);
            for w in 0..vram_avail {
                let mut bits = 0u64;
                for b in 0..64 {
                    let page = w * 64 + b;
                    if self.pvr2.vram.is_range_dirty(page << PAGE_SHIFT, 4096) {
                        bits |= 1u64 << b;
                    }
                }
                out[64 + w] = bits;
            }
            self.pvr2.vram.clear_dirty_pages();
        }
        // 3. AICA Wave RAM (8 words at offset 96..104)
        if out.len() > 96 {
            let aica_avail = (out.len() - 96).min(8);
            if self.aica_arm_ran {
                self.aica_ram_dirty.mark_all_dirty();
                self.aica_arm_ran = false;
            }
            self.aica_ram_dirty.take_into(&mut out[96..96 + aica_avail]);
        }
    }

    /// Harvests any pending PowerVR2 / TA / SPG interrupts into Holly `SB_ISTNRM`.
    pub fn sync_pvr2_interrupts(&mut self) {
        let irqs = self.pvr2.take_interrupts();
        if !irqs.any() {
            return;
        }
        if irqs.end_of_render_video {
            self.holly.istnrm |= istnrm::END_OF_RENDER_VIDEO;
        }
        if irqs.end_of_render_isp {
            self.holly.istnrm |= istnrm::END_OF_RENDER_ISP;
        }
        if irqs.end_of_render_tsp {
            self.holly.istnrm |= istnrm::END_OF_RENDER_TSP;
        }
        if irqs.vblank_in {
            self.holly.istnrm |= istnrm::VBLANK_IN;
        }
        if irqs.vblank_out {
            self.holly.istnrm |= istnrm::VBLANK_OUT;
        }
        if irqs.hblank_in {
            self.holly.istnrm |= istnrm::HBLANK_IN;
        }
        if irqs.end_of_yuv {
            self.holly.istnrm |= istnrm::END_OF_YUV;
        }
        if irqs.end_of_opaque {
            self.holly.istnrm |= istnrm::END_OF_OPAQUE;
        }
        if irqs.end_of_opaque_mv {
            self.holly.istnrm |= istnrm::END_OF_OPAQUE_MV;
        }
        if irqs.end_of_translucent {
            self.holly.istnrm |= istnrm::END_OF_TRANSLUCENT;
        }
        if irqs.end_of_translucent_mv {
            self.holly.istnrm |= istnrm::END_OF_TRANSLUCENT_MV;
        }
        if irqs.end_of_punch_through {
            self.holly.istnrm |= istnrm::END_OF_PUNCH_THROUGH;
        }
    }

    /// Synchronizes live external device IRQ lines (GD-ROM, AICA, Loopback BBA) into `SB_ISTEXT`.
    #[inline]
    pub fn sync_external_interrupts(&mut self) {
        if self.gdrom.irq_pending {
            self.holly.istext |= istext::GDROM;
        } else {
            self.holly.istext &= !istext::GDROM;
        }
        if self.aica.sh4_irq_pending() {
            self.holly.istext |= istext::AICA;
        } else {
            self.holly.istext &= !istext::AICA;
        }
        if self.net_stub.irq_pending() {
            self.holly.istext |= istext::EXPANSION;
        } else {
            self.holly.istext &= !istext::EXPANSION;
        }
    }

    /// Executes a 32-byte Store-Queue / Ch2 DMA burst targeting TA FIFO (`0x1000_0000` /
    /// `0x1200_0000`), TA YUV converter (`0x1080_0000` / `0x1280_0000`), Area 4 LMMODE0/1 VRAM
    /// (`0x1100_0000` / `0x1300_0000`), or direct 64-bit/32-bit VRAM (`0x0400_0000` / `0x0500_0000`).
    fn submit_ta_or_vram_burst(&mut self, dest: u32, data: &[u8; 32]) {
        let p = dest & 0x1FFF_FFE0;
        if (0x1000_0000..=0x107F_FFFF).contains(&p) || (0x1200_0000..=0x127F_FFFF).contains(&p) {
            self.pvr2.ta_submit_32b(data);
            self.sync_pvr2_interrupts();
        } else if (0x1080_0000..=0x10FF_FFFF).contains(&p)
            || (0x1280_0000..=0x12FF_FFFF).contains(&p)
        {
            self.pvr2.ta_submit_yuv_32b(data);
            self.sync_pvr2_interrupts();
        } else if (0x1100_0000..=0x11FF_FFFF).contains(&p)
            || (0x1300_0000..=0x13FF_FFFF).contains(&p)
        {
            // Direct Texture / VRAM burst via Area 4 TA aperture:
            //   `0x1100_0000` -> `SB_LMMODE0`, `0x1300_0000` -> `SB_LMMODE1`.
            let use_32bit = if (p & 0x0200_0000) == 0 {
                (self.holly.lmmode0 & 1) != 0
            } else {
                (self.holly.lmmode1 & 1) != 0
            };
            let vram_off = p & 0x007F_FFE0;
            if use_32bit {
                for i in 0..8 {
                    let o = i * 4;
                    let w = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                    self.pvr2.vram32_write_u32(vram_off.wrapping_add(o as u32), w);
                }
            } else {
                self.pvr2.vram.write64_slice(vram_off, data);
            }
        } else if (0x0400_0000..=0x04FF_FFFF).contains(&p) {
            self.pvr2.vram.write64_slice(p & 0x007F_FFE0, data);
        } else if (0x0500_0000..=0x05FF_FFFF).contains(&p) {
            let vram_off = p & 0x007F_FFE0;
            for i in 0..8 {
                let o = i * 4;
                let w = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                self.pvr2.vram32_write_u32(vram_off.wrapping_add(o as u32), w);
            }
        }
    }

    /// Executes G2 AICA DMA (`SB_ADST` bit 0 written when `SB_ADEN` bit 0 set).
    fn execute_g2_aica_dma(&mut self) {
        if (self.holly.aden & 1) == 0 || (self.holly.adst & 1) == 0 {
            self.holly.adst = 0;
            return;
        }
        let len = (self.holly.adlen & 0x01FF_FFE0) as usize;
        let main_off = (self.holly.adstar as usize) & (DC_MAIN_RAM_BYTES - 1);
        let aica_off = (self.holly.adstag as usize) & AICA_RAM_MASK;

        if (self.holly.addir & 1) == 0 {
            // Main RAM -> AICA Wave RAM
            let mut tmp = vec![0u8; len];
            let mask = DC_MAIN_RAM_BYTES - 1;
            for (i, dst) in tmp.iter_mut().enumerate() {
                *dst = self.main_ram[main_off.wrapping_add(i) & mask];
            }
            self.aica.sh4_write_ram_slice(aica_off as u32, &tmp);
            self.mark_aica_ram_range(aica_off, len);
        } else {
            // AICA Wave RAM -> Main RAM
            let mut tmp = vec![0u8; len];
            self.aica.sh4_read_ram_slice(aica_off as u32, &mut tmp);
            self.write_main_ram_slice(main_off, &tmp);
        }

        self.holly.adlend = len as u32;
        self.holly.adst = 0;
        self.holly.istnrm |= istnrm::G2_AICA_DMA;
    }

    fn read_sb_u32(&self, offset: u32) -> u32 {
        match offset & 0x1FF {
            sb_reg::SB_C2DSTAT => self.holly.c2dstat,
            sb_reg::SB_C2DLEN => self.holly.c2dlen,
            sb_reg::SB_C2DST => self.holly.c2dst,
            sb_reg::SB_LMMODE0 => self.holly.lmmode0,
            sb_reg::SB_LMMODE1 => self.holly.lmmode1,
            sb_reg::SB_FFST => 0, // FIFOs always ready
            sb_reg::SB_SBREV => 0x0B,
            sb_reg::SB_RBSPLT => self.holly.rbsplt,
            sb_reg::SB_ISTNRM => {
                let mut v = self.holly.istnrm & 0x3FFF_FFFF;
                if self.holly.istext != 0 {
                    v |= istnrm::EXT_SUMMARY;
                }
                if self.holly.isterr != 0 {
                    v |= istnrm::ERR_SUMMARY;
                }
                v
            }
            sb_reg::SB_ISTEXT => self.holly.istext,
            sb_reg::SB_ISTERR => self.holly.isterr,
            sb_reg::SB_IML2NRM => self.holly.iml2nrm,
            sb_reg::SB_IML2EXT => self.holly.iml2ext,
            sb_reg::SB_IML2ERR => self.holly.iml2err,
            sb_reg::SB_IML4NRM => self.holly.iml4nrm,
            sb_reg::SB_IML4EXT => self.holly.iml4ext,
            sb_reg::SB_IML4ERR => self.holly.iml4err,
            sb_reg::SB_IML6NRM => self.holly.iml6nrm,
            sb_reg::SB_IML6EXT => self.holly.iml6ext,
            sb_reg::SB_IML6ERR => self.holly.iml6err,
            _ => 0,
        }
    }

    fn write_sb_u32(&mut self, offset: u32, val: u32) {
        match offset & 0x1FF {
            sb_reg::SB_C2DSTAT => self.holly.c2dstat = val & 0x1FFF_FFE0,
            sb_reg::SB_C2DLEN => self.holly.c2dlen = val & 0x00FF_FFE0,
            sb_reg::SB_C2DST => {
                self.holly.c2dst = val & 1;
                if self.holly.c2dst != 0 {
                    // Yield CPU quantum immediately so `DcMachine` executes the armed SH-4 Ch2 DMA!
                    self.yield_requested = true;
                }
            }
            sb_reg::SB_LMMODE0 => self.holly.lmmode0 = val & 1,
            sb_reg::SB_LMMODE1 => self.holly.lmmode1 = val & 1,
            sb_reg::SB_RBSPLT => self.holly.rbsplt = val,
            sb_reg::SB_ISTNRM => {
                // Write-1-to-clear normal interrupts (bits 0..29)
                self.holly.istnrm &= !(val & 0x3FFF_FFFF);
            }
            sb_reg::SB_ISTERR => {
                self.holly.isterr &= !val;
            }
            sb_reg::SB_IML2NRM => self.holly.iml2nrm = val & 0x3FFF_FFFF,
            sb_reg::SB_IML2EXT => self.holly.iml2ext = val & 0x0F,
            sb_reg::SB_IML2ERR => self.holly.iml2err = val,
            sb_reg::SB_IML4NRM => self.holly.iml4nrm = val & 0x3FFF_FFFF,
            sb_reg::SB_IML4EXT => self.holly.iml4ext = val & 0x0F,
            sb_reg::SB_IML4ERR => self.holly.iml4err = val,
            sb_reg::SB_IML6NRM => self.holly.iml6nrm = val & 0x3FFF_FFFF,
            sb_reg::SB_IML6EXT => self.holly.iml6ext = val & 0x0F,
            sb_reg::SB_IML6ERR => self.holly.iml6err = val,
            _ => {}
        }
    }

    fn read_g2_u32(&self, offset: u32) -> u32 {
        match offset & 0xFF {
            g2_reg::SB_ADSTAG => self.holly.adstag,
            g2_reg::SB_ADSTAR => self.holly.adstar,
            g2_reg::SB_ADLEN => self.holly.adlen,
            g2_reg::SB_ADDIR => self.holly.addir,
            g2_reg::SB_ADTSEL => self.holly.adtsel,
            g2_reg::SB_ADEN => self.holly.aden,
            g2_reg::SB_ADST => self.holly.adst,
            g2_reg::SB_ADSUSP => self.holly.adsusp,
            g2_reg::SB_G2ID => 0x0000_0012,
            g2_reg::SB_G2APRO => self.holly.g2apro,
            g2_reg::SB_ADSTAGD => self.holly.adstag.wrapping_add(self.holly.adlend),
            g2_reg::SB_ADSTARD => self.holly.adstar.wrapping_add(self.holly.adlend),
            g2_reg::SB_ADLEND => self.holly.adlend,
            _ => 0,
        }
    }

    fn write_g2_u32(&mut self, offset: u32, val: u32) {
        match offset & 0xFF {
            g2_reg::SB_ADSTAG => self.holly.adstag = val & 0x1FFF_FFE0,
            g2_reg::SB_ADSTAR => self.holly.adstar = val & 0x1FFF_FFE0,
            g2_reg::SB_ADLEN => self.holly.adlen = val & 0x81FF_FFE0,
            g2_reg::SB_ADDIR => self.holly.addir = val & 1,
            g2_reg::SB_ADTSEL => self.holly.adtsel = val & 7,
            g2_reg::SB_ADEN => self.holly.aden = val & 1,
            g2_reg::SB_ADST => {
                self.holly.adst = val & 1;
                if self.holly.adst != 0 {
                    self.execute_g2_aica_dma();
                }
            }
            g2_reg::SB_ADSUSP => self.holly.adsusp = val,
            g2_reg::SB_G2APRO => self.holly.g2apro = val,
            _ => {}
        }
    }

    /// Captures a guest-only peripherals snapshot for `WMLT` SaveState.
    pub fn peripherals_snapshot(&self) -> DcPeripheralsSnapshot {
        DcPeripheralsSnapshot {
            holly: self.holly.clone(),
            maple: self.maple.clone(),
            gdrom: self.gdrom.save_snapshot(),
            hle_bios: self.hle_bios.clone(),
            flash_rom: self.flash_rom.clone(),
            net_stub: self.net_stub.clone(),
            cable: self.cable,
            hle_bios_active: self.hle_bios_active,
        }
    }

    /// Restores a validated peripherals snapshot.
    pub fn restore_peripherals(&mut self, snap: DcPeripheralsSnapshot) {
        self.holly = snap.holly;
        self.maple = snap.maple;
        self.maple.post_load_restore();
        self.gdrom.restore_snapshot(snap.gdrom);
        self.hle_bios = snap.hle_bios;
        if snap.flash_rom.len() == DC_FLASH_BYTES {
            self.flash_rom = snap.flash_rom;
        }
        self.net_stub = snap.net_stub;
        self.cable = snap.cable;
        self.hle_bios_active = snap.hle_bios_active;
        self.pending_hle_syscall = None;
        self.yield_requested = false;
        self.sync_external_interrupts();
    }
}

impl BusSh4 for DcBus {
    #[inline]
    fn read8(&mut self, paddr: u32) -> u8 {
        let p = paddr & 0x1FFF_FFFF;
        if self.track_mem_access {
            self.last_mem_access = Some((p, 1, false));
        }
        if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
            return self.main_ram[(p as usize) & (DC_MAIN_RAM_BYTES - 1)];
        }
        if p < DC_BIOS_BYTES as u32 {
            return self.bios_rom[p as usize];
        }
        if (0x0020_0000..=0x0021_FFFF).contains(&p) {
            return self.flash_rom[(p - 0x0020_0000) as usize];
        }
        if (0x0400_0000..=0x04FF_FFFF).contains(&p) {
            return self.pvr2.vram.read64_u8(p);
        }
        if (0x0500_0000..=0x05FF_FFFF).contains(&p) {
            return self.pvr2.vram.read32_area_u8(p);
        }
        if (0x0070_0000..=0x009F_FFFF).contains(&p) {
            return self.aica.sh4_read_u8(p);
        }
        if (0x005F_7000..=0x005F_70FF).contains(&p) {
            let v = self.gdrom.ata_read_u16(p) as u8;
            self.sync_external_interrupts();
            return v;
        }
        if (0x0060_0000..=0x006F_FFFF).contains(&p) {
            let w = self.net_stub.read_u32(p & !3);
            return (w >> ((p & 3) * 8)) as u8;
        }
        if (0x0100_0000..=0x01FF_FFFF).contains(&p) {
            return self.net_stub.read_gaps_u8(p - 0x0100_0000);
        }
        let w = self.read32(p & !3);
        (w >> ((p & 3) * 8)) as u8
    }

    #[inline]
    fn read16(&mut self, paddr: u32) -> u16 {
        let p = paddr & 0x1FFF_FFFE;
        if self.track_mem_access {
            self.last_mem_access = Some((p, 2, false));
        }
        if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
            let off = (p as usize) & (DC_MAIN_RAM_BYTES - 1);
            return u16::from_le_bytes([self.main_ram[off], self.main_ram[off + 1]]);
        }
        if p < DC_BIOS_BYTES as u32 {
            let off = p as usize;
            return u16::from_le_bytes([self.bios_rom[off], self.bios_rom[off + 1]]);
        }
        if (0x0020_0000..=0x0021_FFFF).contains(&p) {
            let off = (p - 0x0020_0000) as usize;
            return u16::from_le_bytes([self.flash_rom[off], self.flash_rom[off + 1]]);
        }
        if (0x0400_0000..=0x04FF_FFFF).contains(&p) {
            return self.pvr2.vram.read64_u16(p);
        }
        if (0x0500_0000..=0x05FF_FFFF).contains(&p) {
            return self.pvr2.vram.read32_area_u16(p);
        }
        if (0x0070_0000..=0x009F_FFFF).contains(&p) {
            return self.aica.sh4_read_u16(p);
        }
        if (0x005F_7000..=0x005F_70FF).contains(&p) {
            let v = self.gdrom.ata_read_u16(p);
            self.sync_external_interrupts();
            return v;
        }
        if (0x0060_0000..=0x006F_FFFF).contains(&p) {
            let w = self.net_stub.read_u32(p & !3);
            return (w >> ((p & 2) * 8)) as u16;
        }
        if (0x0100_0000..=0x01FF_FFFF).contains(&p) {
            return self.net_stub.read_gaps_u16(p - 0x0100_0000);
        }
        let w = self.read32(p & !3);
        (w >> ((p & 2) * 8)) as u16
    }

    #[inline]
    fn read32(&mut self, paddr: u32) -> u32 {
        let p = paddr & 0x1FFF_FFFC;
        if self.track_mem_access {
            self.last_mem_access = Some((p, 4, false));
        }
        if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
            let off = (p as usize) & (DC_MAIN_RAM_BYTES - 1);
            return u32::from_le_bytes([
                self.main_ram[off],
                self.main_ram[off + 1],
                self.main_ram[off + 2],
                self.main_ram[off + 3],
            ]);
        }
        if p < DC_BIOS_BYTES as u32 {
            let off = p as usize;
            return u32::from_le_bytes([
                self.bios_rom[off],
                self.bios_rom[off + 1],
                self.bios_rom[off + 2],
                self.bios_rom[off + 3],
            ]);
        }
        if (0x0020_0000..=0x0021_FFFF).contains(&p) {
            let off = (p - 0x0020_0000) as usize;
            return u32::from_le_bytes([
                self.flash_rom[off],
                self.flash_rom[off + 1],
                self.flash_rom[off + 2],
                self.flash_rom[off + 3],
            ]);
        }
        if (0x0400_0000..=0x04FF_FFFF).contains(&p) {
            return self.pvr2.vram64_read_u32(p);
        }
        if (0x0500_0000..=0x05FF_FFFF).contains(&p) {
            return self.pvr2.vram32_read_u32(p);
        }
        if (0x005F_6800..=0x005F_69FF).contains(&p) {
            self.sync_external_interrupts();
            return self.read_sb_u32(p - 0x005F_6800);
        }
        if (0x005F_6C00..=0x005F_6CFF).contains(&p) {
            return self.maple.mmio_read_u32(p - 0x005F_6C00);
        }
        if (0x005F_7000..=0x005F_70FF).contains(&p) {
            let v = u32::from(self.gdrom.ata_read_u16(p));
            self.sync_external_interrupts();
            return v;
        }
        if (0x005F_7400..=0x005F_74FF).contains(&p) {
            return self.gdrom.g1_read_u32(p - 0x005F_7400);
        }
        if (0x005F_7800..=0x005F_78FF).contains(&p) {
            return self.read_g2_u32(p - 0x005F_7800);
        }
        if (0x005F_8000..=0x005F_9FFF).contains(&p) {
            return self.pvr2.mmio_read_u32(p);
        }
        if (0x0060_0000..=0x006F_FFFF).contains(&p) {
            return self.net_stub.read_u32(p - 0x0060_0000);
        }
        if (0x0100_0000..=0x01FF_FFFF).contains(&p) {
            return self.net_stub.read_gaps_u32(p - 0x0100_0000);
        }
        if (0x0070_0000..=0x009F_FFFF).contains(&p) {
            return self.aica.sh4_read_u32(p);
        }
        0
    }

    #[inline]
    fn write8(&mut self, paddr: u32, val: u8) {
        let p = paddr & 0x1FFF_FFFF;
        if self.track_mem_access {
            self.last_mem_access = Some((p, 1, true));
        }
        if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
            let off = (p as usize) & (DC_MAIN_RAM_BYTES - 1);
            self.main_ram[off] = val;
            self.mark_main_ram_page(off);
            return;
        }
        if (0x0400_0000..=0x04FF_FFFF).contains(&p) {
            self.pvr2.vram.write64_u8(p, val);
            return;
        }
        if (0x0500_0000..=0x05FF_FFFF).contains(&p) {
            self.pvr2.vram.write32_area_u8(p, val);
            return;
        }
        if (0x0070_0000..=0x009F_FFFF).contains(&p) {
            self.aica.sh4_write_u8(p, val);
            if p >= 0x0080_0000 {
                self.mark_aica_ram_page((p - 0x0080_0000) as usize);
            }
            self.sync_external_interrupts();
            return;
        }
        if (0x005F_7000..=0x005F_70FF).contains(&p) {
            self.gdrom.ata_write_u16(p, u16::from(val));
            self.sync_external_interrupts();
            return;
        }
        if (0x0060_0000..=0x006F_FFFF).contains(&p) {
            self.net_stub.write_u32(p - 0x0060_0000, u32::from(val));
            self.sync_external_interrupts();
            return;
        }
        if (0x0100_0000..=0x01FF_FFFF).contains(&p) {
            self.net_stub.write_gaps_u8(p - 0x0100_0000, val);
            self.sync_external_interrupts();
        }
    }

    #[inline]
    fn write16(&mut self, paddr: u32, val: u16) {
        let p = paddr & 0x1FFF_FFFE;
        if self.track_mem_access {
            self.last_mem_access = Some((p, 2, true));
        }
        if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
            let off = (p as usize) & (DC_MAIN_RAM_BYTES - 1);
            let b = val.to_le_bytes();
            self.main_ram[off] = b[0];
            self.main_ram[off + 1] = b[1];
            self.mark_main_ram_page(off);
            return;
        }
        if (0x0400_0000..=0x04FF_FFFF).contains(&p) {
            self.pvr2.vram.write64_u16(p, val);
            return;
        }
        if (0x0500_0000..=0x05FF_FFFF).contains(&p) {
            self.pvr2.vram.write32_area_u16(p, val);
            return;
        }
        if (0x0070_0000..=0x009F_FFFF).contains(&p) {
            self.aica.sh4_write_u16(p, val);
            if p >= 0x0080_0000 {
                self.mark_aica_ram_page((p - 0x0080_0000) as usize);
            }
            self.sync_external_interrupts();
            return;
        }
        if (0x005F_7000..=0x005F_70FF).contains(&p) {
            self.gdrom.ata_write_u16(p, val);
            self.sync_external_interrupts();
            return;
        }
        if (0x0060_0000..=0x006F_FFFF).contains(&p) {
            self.net_stub.write_u32(p - 0x0060_0000, u32::from(val));
            self.sync_external_interrupts();
            return;
        }
        if (0x0100_0000..=0x01FF_FFFF).contains(&p) {
            self.net_stub.write_gaps_u16(p - 0x0100_0000, val);
            self.sync_external_interrupts();
        }
    }

    #[inline]
    fn write32(&mut self, paddr: u32, val: u32) {
        let p = paddr & 0x1FFF_FFFC;
        if self.track_mem_access {
            self.last_mem_access = Some((p, 4, true));
        }
        if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
            let off = (p as usize) & (DC_MAIN_RAM_BYTES - 1);
            self.main_ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
            self.mark_main_ram_page(off);
            return;
        }
        if (0x0400_0000..=0x04FF_FFFF).contains(&p) {
            self.pvr2.vram64_write_u32(p, val);
            return;
        }
        if (0x0500_0000..=0x05FF_FFFF).contains(&p) {
            self.pvr2.vram32_write_u32(p, val);
            return;
        }
        if (0x1000_0000..=0x107F_FFFF).contains(&p) {
            self.pvr2.ta_submit_u32(val);
            self.sync_pvr2_interrupts();
            return;
        }
        if (0x1100_0000..=0x13FF_FFFF).contains(&p) {
            if (0x1200_0000..=0x127F_FFFF).contains(&p) {
                self.pvr2.ta_submit_u32(val);
                self.sync_pvr2_interrupts();
                return;
            }
            let use_32bit = if (p & 0x0200_0000) == 0 {
                (self.holly.lmmode0 & 1) != 0
            } else {
                (self.holly.lmmode1 & 1) != 0
            };
            if use_32bit {
                self.pvr2.vram32_write_u32(p, val);
            } else {
                self.pvr2.vram64_write_u32(p, val);
            }
            return;
        }
        if (0x005F_6800..=0x005F_69FF).contains(&p) {
            self.write_sb_u32(p - 0x005F_6800, val);
            return;
        }
        if (0x005F_6C00..=0x005F_6CFF).contains(&p) {
            if self.maple.mmio_write_u32(p - 0x005F_6C00, val) {
                let mut dirty_ranges: Vec<(usize, usize)> = Vec::new();
                if self.maple.execute_dma(&mut self.main_ram, |off, len| {
                    dirty_ranges.push((off, len));
                }) {
                    for (off, len) in dirty_ranges {
                        self.mark_main_ram_range(off, len);
                    }
                    self.holly.istnrm |= istnrm::MAPLE_DMA;
                }
            }
            return;
        }
        if self.hle_bios_active && (HLE_SYSCALL_MMIO_BASE..=HLE_SYSCALL_MMIO_END).contains(&p) {
            let id = ((p - HLE_SYSCALL_MMIO_BASE) >> 2) as u8;
            self.pending_hle_syscall = Some(id);
            self.yield_requested = true;
            return;
        }
        if (0x005F_7000..=0x005F_70FF).contains(&p) {
            self.gdrom.ata_write_u16(p, val as u16);
            self.sync_external_interrupts();
            return;
        }
        if (0x005F_7400..=0x005F_74FF).contains(&p) {
            if self.gdrom.g1_write_u32(p - 0x005F_7400, val) {
                let mut dirty_ranges: Vec<(usize, usize)> = Vec::new();
                if self.gdrom.execute_g1_dma(&mut self.main_ram, |off, len| {
                    dirty_ranges.push((off, len));
                }) {
                    for (off, len) in dirty_ranges {
                        self.mark_main_ram_range(off, len);
                    }
                    self.holly.istnrm |= istnrm::G1_GDROM_DMA;
                    self.sync_external_interrupts();
                }
            }
            return;
        }
        if (0x005F_7800..=0x005F_78FF).contains(&p) {
            self.write_g2_u32(p - 0x005F_7800, val);
            return;
        }
        if (0x005F_8000..=0x005F_9FFF).contains(&p) {
            if (p & 0x1FFF) == wasmulator_dc_pvr2::reg::STARTRENDER {
                self.pvr2.start_render(self.software_3d_enabled);
            } else {
                self.pvr2.mmio_write_u32(p, val);
            }
            self.sync_pvr2_interrupts();
            return;
        }
        if (0x0060_0000..=0x006F_FFFF).contains(&p) {
            self.net_stub.write_u32(p - 0x0060_0000, val);
            self.sync_external_interrupts();
            return;
        }
        if (0x0100_0000..=0x01FF_FFFF).contains(&p) {
            self.net_stub.write_gaps_u32(p - 0x0100_0000, val);
            self.sync_external_interrupts();
            return;
        }
        if (0x0070_0000..=0x009F_FFFF).contains(&p) {
            self.aica.sh4_write_u32(p, val);
            if p >= 0x0080_0000 {
                self.mark_aica_ram_page((p - 0x0080_0000) as usize);
            }
            self.sync_external_interrupts();
        }
    }

    #[inline]
    fn peek16(&self, paddr: u32) -> u16 {
        let p = paddr & 0x1FFF_FFFE;
        if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
            let off = (p as usize) & (DC_MAIN_RAM_BYTES - 1);
            u16::from_le_bytes([self.main_ram[off], self.main_ram[off + 1]])
        } else if p < DC_BIOS_BYTES as u32 {
            let off = p as usize;
            u16::from_le_bytes([self.bios_rom[off], self.bios_rom[off + 1]])
        } else if (0x0020_0000..=0x0021_FFFF).contains(&p) {
            let off = (p - 0x0020_0000) as usize;
            u16::from_le_bytes([self.flash_rom[off], self.flash_rom[off + 1]])
        } else {
            0
        }
    }

    #[inline]
    fn write_store_queue(&mut self, paddr: u32, data: &[u8; 32]) {
        let p = paddr & 0x1FFF_FFE0;
        if (0x1000_0000..=0x13FF_FFFF).contains(&p) {
            self.submit_ta_or_vram_burst(p, data);
        } else if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
            let off = (p as usize) & (DC_MAIN_RAM_BYTES - 1);
            self.write_main_ram_slice(off, data);
        } else if (0x0400_0000..=0x04FF_FFFF).contains(&p) {
            self.pvr2.vram.write64_slice(p, data);
        } else if (0x0500_0000..=0x05FF_FFFF).contains(&p) {
            let vram_off = p & 0x007F_FFE0;
            for i in 0..8 {
                let o = i * 4;
                let w = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                self.pvr2.vram32_write_u32(vram_off.wrapping_add(o as u32), w);
            }
        } else if (0x0080_0000..=0x009F_FFFF).contains(&p) {
            let off = p - 0x0080_0000;
            self.aica.sh4_write_ram_slice(off, data);
            self.mark_aica_ram_range(off as usize, 32);
        } else {
            for i in 0..8 {
                let o = i * 4;
                let w = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                self.write32(p.wrapping_add(o as u32), w);
            }
        }
    }

    #[inline]
    fn external_irl(&self) -> u8 {
        self.holly.compute_external_irl()
    }

    #[inline]
    fn on_cache_op(&mut self, op: CacheOp, _vaddr: u32, paddr: u32) {
        if matches!(op, CacheOp::Ocbi | CacheOp::Ocbp | CacheOp::Ocbwb) {
            let p = paddr & 0x1FFF_FFFF;
            if (0x0C00_0000..=0x0FFF_FFFF).contains(&p) {
                self.mark_main_ram_page((p as usize) & (DC_MAIN_RAM_BYTES - 1));
            }
        }
    }

    #[inline]
    fn on_scif_tx(&mut self, byte: u8) {
        if self.scif_tx_log.len() < 65_536 {
            self.scif_tx_log.push(byte);
        }
    }

    #[inline]
    fn read_pdtra(&mut self) -> Option<u16> {
        Some(self.cable.pdtra_bits() | 0x00FF)
    }

    fn on_dmac_transfer(&mut self, ch: u8, sar: u32, _dar: u32, bytes: u32) -> bool {
        // Holly Ch2 DMA only executes once `SB_C2DST` bit 0 is set (so arming `CHCR2` BEFORE
        // configuring `SB_C2DSTAT`/`SB_C2DLEN`/`SB_C2DST = 1` does not fire prematurely).
        if ch != 2 || bytes == 0 || (self.holly.c2dst & 1) == 0 {
            return false;
        }
        let dest = if self.holly.c2dstat == 0 {
            0x1000_0000
        } else {
            self.holly.c2dstat
        };
        let len = if self.holly.c2dlen > 0 {
            self.holly.c2dlen.min(bytes)
        } else {
            bytes
        };
        let packets = (len / 32).min(262_144);
        let src_base = (sar as usize) & (DC_MAIN_RAM_BYTES - 1);
        let mask = DC_MAIN_RAM_BYTES - 1;
        let dest_p = dest & 0x1FFF_FFE0;
        let increments_dest = (0x1100_0000..=0x11FF_FFFF).contains(&dest_p)
            || (0x1300_0000..=0x13FF_FFFF).contains(&dest_p)
            || (0x0400_0000..=0x05FF_FFFF).contains(&dest_p);
        for i in 0..packets as usize {
            let mut pkt = [0u8; 32];
            let s = src_base.wrapping_add(i * 32);
            for (j, dst) in pkt.iter_mut().enumerate() {
                *dst = self.main_ram[(s + j) & mask];
            }
            let burst_dest = if increments_dest {
                dest.wrapping_add((i * 32) as u32)
            } else {
                dest
            };
            self.submit_ta_or_vram_burst(burst_dest, &pkt);
        }
        if increments_dest {
            self.holly.c2dstat = dest.wrapping_add(packets * 32);
        }
        self.holly.c2dlen = 0;
        self.holly.c2dst = 0;
        self.holly.istnrm |= istnrm::CH2_TA_DMA;
        self.sync_pvr2_interrupts();
        true
    }

    #[inline]
    fn should_yield(&self) -> bool {
        self.yield_requested
    }
}
