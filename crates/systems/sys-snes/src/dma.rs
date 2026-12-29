// SPDX-License-Identifier: MIT
//! SNES 8-channel General DMA (`$420B`, `$43x0..=$43xB`) and HBlank HDMA (`$420C`).
//!
//! Uses a static generic [`DmaBus`] trait (zero `dyn` in hot paths) so `SnesMachine` can plug
//! the 24-bit A-bus and 8-bit B-bus (`$2100..=$21FF`) directly into the DMA engine.

use serde::{Deserialize, Serialize};

/// Static-dispatch bus interface connecting the SNES DMA/HDMA controller to the 24-bit A-bus
/// and 8-bit B-bus (`$2100..=$21FF`).
pub trait DmaBus {
    /// Reads a byte from the 24-bit A-bus (`bank:addr`).
    fn read_a(&mut self, bank: u8, addr: u16) -> u8;
    /// Writes a byte to the 24-bit A-bus (`bank:addr`).
    fn write_a(&mut self, bank: u8, addr: u16, val: u8);
    /// Reads a byte from the 8-bit B-bus (`$2100 + b_addr`).
    fn read_b(&mut self, b_addr: u8) -> u8;
    /// Writes a byte to the 8-bit B-bus (`$2100 + b_addr`).
    fn write_b(&mut self, b_addr: u8, val: u8);

    /// Notification fired right before General DMA channel `ch` (`0..8`) begins transferring.
    /// Used by coprocessors such as S-DD1 to arm stream decompression at the channel's base
    /// 24-bit source address across incrementing transfers.
    #[inline]
    fn begin_dma_channel(&mut self, _ch: u8, _bank: u8, _start_addr: u16, _b_to_a: bool) {}

    /// Notification fired immediately after General DMA channel `ch` (`0..8`) completes.
    #[inline]
    fn end_dma_channel(&mut self, _ch: u8) {}
}

/// B-bus register offset patterns for SNES DMA/HDMA transfer modes `0..=7`.
const TRANSFER_PATTERNS: [&[u8]; 8] = [
    &[0],          // Mode 0: 1 register write once (p)
    &[0, 1],       // Mode 1: 2 registers write once (p, p+1)
    &[0, 0],       // Mode 2: 1 register write twice (p, p)
    &[0, 0, 1, 1], // Mode 3: 2 registers write twice (p, p, p+1, p+1)
    &[0, 1, 2, 3], // Mode 4: 4 registers write once (p, p+1, p+2, p+3)
    &[0, 1, 0, 1], // Mode 5: 2 registers write twice alternating (p, p+1, p, p+1)
    &[0, 0],       // Mode 6: identical to Mode 2 (p, p)
    &[0, 0, 1, 1], // Mode 7: identical to Mode 3 (p, p, p+1, p+1)
];

/// State for a single SNES DMA/HDMA channel (`0..8`, registers `$43x0..=$43xB`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaChannel {
    /// `$43x0` `DMAPx`: control byte (dir, indirect, unused, dec, fixed, mode[2:0]).
    pub dmap: u8,
    /// `$43x1` `BBADx`: B-bus destination/source base register (`$2100 + bbad`).
    pub bbad: u8,
    /// `$43x2/$43x3` `A1TxL/H`: A-bus current address (General DMA) / HDMA table start.
    pub a1t: u16,
    /// `$43x4` `A1Bx`: A-bus bank byte.
    pub a1b: u8,
    /// `$43x5/$43x6` `DASxL/H`: General DMA byte count (`0` = 65536) / HDMA indirect address.
    pub das: u16,
    /// `$43x7` `DASBx`: HDMA indirect data bank byte.
    pub dasb: u8,
    /// `$43x8/$43x9` `A2AxL/H`: HDMA current table pointer.
    pub a2a: u16,
    /// `$43xA` `NTRLx`: HDMA line counter (`bit 7` = repeat, `bits 6..=0` = scanlines left).
    pub ntrl: u8,
    /// `$43xB` / `$43xF` `UNUSEDx`: read/write general-purpose register preserved by hardware.
    pub unused: u8,

    // Internal per-frame HDMA execution flags
    /// Whether this channel was active during the current frame's HDMA init.
    pub hdma_active: bool,
    /// Whether this channel has terminated (encountered `$00` count or aborted by General DMA).
    pub hdma_completed: bool,
    /// Whether this channel should transfer data on the next HBlank scanline.
    pub hdma_do_transfer: bool,
}

impl Default for DmaChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl DmaChannel {
    /// Hardware power-on state (`$43x0..=$43xB` power up as `$FF`).
    pub const fn new() -> Self {
        Self {
            dmap: 0xFF,
            bbad: 0xFF,
            a1t: 0xFFFF,
            a1b: 0xFF,
            das: 0xFFFF,
            dasb: 0xFF,
            a2a: 0xFFFF,
            ntrl: 0xFF,
            unused: 0xFF,
            hdma_active: false,
            hdma_completed: false,
            hdma_do_transfer: false,
        }
    }

    /// Returns `true` when direction is B-bus -> A-bus (`DMAP` bit 7 = 1).
    #[inline]
    pub const fn b_to_a(&self) -> bool {
        (self.dmap & 0x80) != 0
    }

    /// Returns `true` when HDMA uses Indirect addressing (`DMAP` bit 6 = 1).
    #[inline]
    pub const fn hdma_indirect(&self) -> bool {
        (self.dmap & 0x40) != 0
    }

    /// Returns `true` when General DMA holds `A1T` fixed (`DMAP` bit 3 = 1).
    #[inline]
    pub const fn fixed_a(&self) -> bool {
        (self.dmap & 0x08) != 0
    }

    /// Returns `true` when General DMA decrements `A1T` (`DMAP` bit 4 = 1).
    #[inline]
    pub const fn decrement_a(&self) -> bool {
        (self.dmap & 0x10) != 0
    }

    /// Returns the 3-bit transfer mode (`0..=7`).
    #[inline]
    pub const fn transfer_mode(&self) -> usize {
        (self.dmap & 0x07) as usize
    }
}

/// Complete 8-channel SNES General DMA + HBlank HDMA controller.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DmaController {
    pub channels: [DmaChannel; 8],
    /// `$420C` `HDMAEN`: bitmask of channels enabled for HBlank HDMA.
    pub hdma_enable: u8,
}

impl Default for DmaController {
    fn default() -> Self {
        Self::new()
    }
}

impl DmaController {
    pub const fn new() -> Self {
        Self {
            channels: [DmaChannel::new(); 8],
            hdma_enable: 0,
        }
    }

    /// Resets DMA/HDMA state (`hard` restores `$43xx` to `$FF`; soft reset preserves channel regs
    /// while clearing `$420C` `HDMAEN` and active HDMA flags).
    pub fn reset(&mut self, hard: bool) {
        if hard {
            *self = Self::new();
        } else {
            self.hdma_enable = 0;
            for ch in &mut self.channels {
                ch.hdma_active = false;
                ch.hdma_completed = false;
                ch.hdma_do_transfer = false;
            }
        }
    }

    /// Writes `$420C` (`HDMAEN`).
    #[inline]
    pub fn write_hdma_enable(&mut self, val: u8) {
        self.hdma_enable = val;
    }

    /// Reads a DMA channel register (`$4300..=$437F`). Unmapped offsets `$43xC..=$43xE` return `open_bus`.
    pub fn read_register(&self, addr: u16, open_bus: u8) -> u8 {
        let ch_idx = ((addr >> 4) & 0x07) as usize;
        let reg = (addr & 0x0F) as u8;
        let ch = &self.channels[ch_idx];
        match reg {
            0x00 => ch.dmap,
            0x01 => ch.bbad,
            0x02 => ch.a1t as u8,
            0x03 => (ch.a1t >> 8) as u8,
            0x04 => ch.a1b,
            0x05 => ch.das as u8,
            0x06 => (ch.das >> 8) as u8,
            0x07 => ch.dasb,
            0x08 => ch.a2a as u8,
            0x09 => (ch.a2a >> 8) as u8,
            0x0A => ch.ntrl,
            0x0B | 0x0F => ch.unused,
            _ => open_bus,
        }
    }

    /// Writes a DMA channel register (`$4300..=$437F`).
    pub fn write_register(&mut self, addr: u16, val: u8) {
        let ch_idx = ((addr >> 4) & 0x07) as usize;
        let reg = (addr & 0x0F) as u8;
        let ch = &mut self.channels[ch_idx];
        match reg {
            0x00 => ch.dmap = val,
            0x01 => ch.bbad = val,
            0x02 => ch.a1t = (ch.a1t & 0xFF00) | u16::from(val),
            0x03 => ch.a1t = (ch.a1t & 0x00FF) | (u16::from(val) << 8),
            0x04 => ch.a1b = val,
            0x05 => ch.das = (ch.das & 0xFF00) | u16::from(val),
            0x06 => ch.das = (ch.das & 0x00FF) | (u16::from(val) << 8),
            0x07 => ch.dasb = val,
            0x08 => ch.a2a = (ch.a2a & 0xFF00) | u16::from(val),
            0x09 => ch.a2a = (ch.a2a & 0x00FF) | (u16::from(val) << 8),
            0x0A => ch.ntrl = val,
            0x0B | 0x0F => ch.unused = val,
            _ => {}
        }
    }

    /// Executes General DMA triggered by a write to `$420B` (`MDMAEN`), returning the exact
    /// unaligned base master-cycle cost (`8` startup + `8` per channel + `8` per byte).
    pub fn execute_general_dma<B: DmaBus>(&mut self, bus: &mut B, mask: u8) -> u32 {
        if mask == 0 {
            return 0;
        }
        let mut master_cycles = 8u32; // Whole-DMA synchronization overhead

        for ch_idx in 0..8 {
            if (mask & (1u8 << ch_idx)) == 0 {
                continue;
            }
            master_cycles = master_cycles.saturating_add(8); // Per-channel setup overhead

            let ch = &mut self.channels[ch_idx];
            // Triggering General DMA on a channel cancels its active HDMA for the current frame.
            ch.hdma_completed = true;

            let pattern = TRANSFER_PATTERNS[ch.transfer_mode()];
            let pat_len = pattern.len();
            let b_to_a = ch.b_to_a();
            let fixed = ch.fixed_a();
            let dec = ch.decrement_a();
            let bank = ch.a1b;
            let bbad = ch.bbad;
            let start_addr = ch.a1t;

            // Byte count of 0 means 65,536 bytes.
            let total_bytes: usize = if ch.das == 0 {
                65_536
            } else {
                usize::from(ch.das)
            };

            bus.begin_dma_channel(ch_idx as u8, bank, start_addr, b_to_a);

            let mut pat_idx = 0usize;
            for _ in 0..total_bytes {
                let b_addr = bbad.wrapping_add(pattern[pat_idx]);
                pat_idx += 1;
                if pat_idx == pat_len {
                    pat_idx = 0;
                }

                if b_to_a {
                    let val = bus.read_b(b_addr);
                    bus.write_a(bank, ch.a1t, val);
                } else {
                    let val = bus.read_a(bank, ch.a1t);
                    bus.write_b(b_addr, val);
                }

                if !fixed {
                    if dec {
                        ch.a1t = ch.a1t.wrapping_sub(1);
                    } else {
                        ch.a1t = ch.a1t.wrapping_add(1);
                    }
                }
                ch.das = ch.das.wrapping_sub(1);
                master_cycles = master_cycles.saturating_add(8);
            }

            bus.end_dma_channel(ch_idx as u8);
        }

        master_cycles
    }

    /// Executes General DMA (`$420B`) including the `0..=7` master-cycle alignment stall needed
    /// to synchronize the CPU clock with the 8-master-cycle DMA clock divider.
    #[inline]
    pub fn execute_general_dma_aligned<B: DmaBus>(
        &mut self,
        bus: &mut B,
        mask: u8,
        current_master_cycle: u64,
    ) -> u32 {
        if mask == 0 {
            return 0;
        }
        let align = ((8 - (current_master_cycle & 7)) & 7) as u32;
        align + self.execute_general_dma(bus, mask)
    }

    /// Initializes all HDMA channels at scanline 0 (around dot 6) per `$420C` (`HDMAEN`),
    /// returning exact master cycles consumed.
    pub fn hdma_init<B: DmaBus>(&mut self, bus: &mut B) -> u32 {
        for ch in &mut self.channels {
            ch.hdma_active = false;
            ch.hdma_completed = false;
            ch.hdma_do_transfer = false;
        }
        if self.hdma_enable == 0 {
            return 0;
        }

        let mut master_cycles = 18u32; // HDMA frame-init overhead

        for ch_idx in 0..8 {
            if (self.hdma_enable & (1u8 << ch_idx)) == 0 {
                continue;
            }
            let ch = &mut self.channels[ch_idx];
            ch.hdma_active = true;
            ch.a2a = ch.a1t;

            ch.ntrl = bus.read_a(ch.a1b, ch.a2a);
            ch.a2a = ch.a2a.wrapping_add(1);
            master_cycles = master_cycles.saturating_add(8);

            if ch.ntrl == 0 {
                ch.hdma_completed = true;
                ch.hdma_do_transfer = false;
            } else {
                if ch.hdma_indirect() {
                    let lo = bus.read_a(ch.a1b, ch.a2a);
                    ch.a2a = ch.a2a.wrapping_add(1);
                    let hi = bus.read_a(ch.a1b, ch.a2a);
                    ch.a2a = ch.a2a.wrapping_add(1);
                    ch.das = u16::from_le_bytes([lo, hi]);
                    master_cycles = master_cycles.saturating_add(16);
                }
                ch.hdma_do_transfer = true;
            }
        }

        master_cycles
    }

    /// Runs one visible scanline's HBlank HDMA step (transfer + line counter decrement/reload),
    /// returning exact master cycles consumed.
    pub fn hdma_step_scanline<B: DmaBus>(&mut self, bus: &mut B) -> u32 {
        let mut active_mask = 0u8;
        for ch_idx in 0..8 {
            let bit = 1u8 << ch_idx;
            let ch = &self.channels[ch_idx];
            if (self.hdma_enable & bit) != 0 && ch.hdma_active && !ch.hdma_completed {
                active_mask |= bit;
            }
        }
        if active_mask == 0 {
            return 0;
        }

        let mut master_cycles = 18u32; // Per-scanline HDMA active overhead

        // Phase 1: Perform data transfers for channels with `hdma_do_transfer == true`.
        for ch_idx in 0..8 {
            if (active_mask & (1u8 << ch_idx)) == 0 {
                continue;
            }
            let ch = &mut self.channels[ch_idx];
            if !ch.hdma_do_transfer {
                continue;
            }

            let pattern = TRANSFER_PATTERNS[ch.transfer_mode()];
            let b_to_a = ch.b_to_a();
            let indirect = ch.hdma_indirect();
            let bbad = ch.bbad;

            for &off in pattern {
                let b_addr = bbad.wrapping_add(off);
                if indirect {
                    if b_to_a {
                        let val = bus.read_b(b_addr);
                        bus.write_a(ch.dasb, ch.das, val);
                    } else {
                        let val = bus.read_a(ch.dasb, ch.das);
                        bus.write_b(b_addr, val);
                    }
                    ch.das = ch.das.wrapping_add(1);
                } else {
                    if b_to_a {
                        let val = bus.read_b(b_addr);
                        bus.write_a(ch.a1b, ch.a2a, val);
                    } else {
                        let val = bus.read_a(ch.a1b, ch.a2a);
                        bus.write_b(b_addr, val);
                    }
                    ch.a2a = ch.a2a.wrapping_add(1);
                }
                master_cycles = master_cycles.saturating_add(8);
            }
        }

        // Phase 2: Decrement `$43xA` line counters and reload next table entry when count hits 0.
        for ch_idx in 0..8 {
            if (active_mask & (1u8 << ch_idx)) == 0 {
                continue;
            }
            let any_later_active = (active_mask >> (ch_idx + 1)) != 0;
            let ch = &mut self.channels[ch_idx];

            let repeat = (ch.ntrl & 0x80) != 0;
            let next_count = (ch.ntrl & 0x7F).wrapping_sub(1) & 0x7F;
            ch.ntrl = (ch.ntrl & 0x80) | next_count;
            ch.hdma_do_transfer = repeat;
            master_cycles = master_cycles.saturating_add(8);

            if next_count == 0 {
                ch.ntrl = bus.read_a(ch.a1b, ch.a2a);
                ch.a2a = ch.a2a.wrapping_add(1);

                if ch.ntrl == 0 {
                    ch.hdma_completed = true;
                    ch.hdma_do_transfer = false;
                    // Hardware quirk: indirect mode still fetches 2 bytes if a higher channel remains active.
                    if ch.hdma_indirect() && any_later_active {
                        let lo = bus.read_a(ch.a1b, ch.a2a);
                        ch.a2a = ch.a2a.wrapping_add(1);
                        let hi = bus.read_a(ch.a1b, ch.a2a);
                        ch.a2a = ch.a2a.wrapping_add(1);
                        ch.das = u16::from_le_bytes([lo, hi]);
                        master_cycles = master_cycles.saturating_add(16);
                    }
                } else {
                    if ch.hdma_indirect() {
                        let lo = bus.read_a(ch.a1b, ch.a2a);
                        ch.a2a = ch.a2a.wrapping_add(1);
                        let hi = bus.read_a(ch.a1b, ch.a2a);
                        ch.a2a = ch.a2a.wrapping_add(1);
                        ch.das = u16::from_le_bytes([lo, hi]);
                        master_cycles = master_cycles.saturating_add(16);
                    }
                    ch.hdma_do_transfer = true;
                }
            }
        }

        master_cycles
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockDmaBus {
        ram: Vec<u8>, // 2 banks (128 KiB): bank 0x7E & 0x7F or bank 0 & 1
        b_regs: [u8; 256],
        b_log: Vec<(u8, u8)>,
    }

    impl MockDmaBus {
        fn new() -> Self {
            Self {
                ram: vec![0u8; 2 * 65536],
                b_regs: [0u8; 256],
                b_log: Vec::new(),
            }
        }

        fn a_index(bank: u8, addr: u16) -> usize {
            (usize::from(bank & 1) << 16) | usize::from(addr)
        }
    }

    impl DmaBus for MockDmaBus {
        fn read_a(&mut self, bank: u8, addr: u16) -> u8 {
            self.ram[Self::a_index(bank, addr)]
        }

        fn write_a(&mut self, bank: u8, addr: u16, val: u8) {
            let idx = Self::a_index(bank, addr);
            self.ram[idx] = val;
        }

        fn read_b(&mut self, b_addr: u8) -> u8 {
            self.b_regs[usize::from(b_addr)]
        }

        fn write_b(&mut self, b_addr: u8, val: u8) {
            self.b_regs[usize::from(b_addr)] = val;
            self.b_log.push((b_addr, val));
        }
    }

    #[test]
    fn general_dma_all_modes_directions_addressing_and_cycles() {
        let mut dma = DmaController::new();
        let mut bus = MockDmaBus::new();

        // Populate A-bus bank 0 at $1000..$1008
        for i in 0..8u8 {
            bus.ram[0x1000 + usize::from(i)] = 0x10 + i;
        }

        // Mode 1 (p, p+1), increment A-bus, A->B, 4 bytes to $2118/$2119
        dma.write_register(0x4300, 0x01); // mode 1, inc, A->B
        dma.write_register(0x4301, 0x18); // $2118
        dma.write_register(0x4302, 0x00);
        dma.write_register(0x4303, 0x10);
        dma.write_register(0x4304, 0x00);
        dma.write_register(0x4305, 0x04);
        dma.write_register(0x4306, 0x00);

        let cyc = dma.execute_general_dma(&mut bus, 0x01);
        assert_eq!(cyc, 8 + 8 + 4 * 8);
        assert_eq!(
            bus.b_log,
            vec![(0x18, 0x10), (0x19, 0x11), (0x18, 0x12), (0x19, 0x13)]
        );
        assert_eq!(dma.channels[0].a1t, 0x1004);
        assert_eq!(dma.channels[0].das, 0);

        // Mode 4 (p, p+1, p+2, p+3), fixed A-bus
        bus.b_log.clear();
        dma.write_register(0x4310, 0x0C); // fixed=1 (bit 3), mode=4
        dma.write_register(0x4311, 0x26);
        dma.write_register(0x4312, 0x02);
        dma.write_register(0x4313, 0x10);
        dma.write_register(0x4314, 0x00);
        dma.write_register(0x4315, 0x04);
        dma.write_register(0x4316, 0x00);
        let _ = dma.execute_general_dma(&mut bus, 0x02);
        assert_eq!(
            bus.b_log,
            vec![(0x26, 0x12), (0x27, 0x12), (0x28, 0x12), (0x29, 0x12)]
        );
        assert_eq!(dma.channels[1].a1t, 0x1002);

        // B->A transfer with decrement
        bus.b_regs[0x80] = 0xAB;
        dma.write_register(0x4320, 0x90); // B->A (bit 7), decrement (bit 4), mode 0
        dma.write_register(0x4321, 0x80);
        dma.write_register(0x4322, 0x05);
        dma.write_register(0x4323, 0x20);
        dma.write_register(0x4324, 0x00);
        dma.write_register(0x4325, 0x03);
        dma.write_register(0x4326, 0x00);
        let _ = dma.execute_general_dma(&mut bus, 0x04);
        assert_eq!(bus.ram[0x2005], 0xAB);
        assert_eq!(bus.ram[0x2004], 0xAB);
        assert_eq!(bus.ram[0x2003], 0xAB);
        assert_eq!(dma.channels[2].a1t, 0x2002);
    }

    #[test]
    fn general_dma_zero_length_transfers_65536_bytes() {
        let mut dma = DmaController::new();
        let mut bus = MockDmaBus::new();
        bus.ram[0x0000] = 0x77;

        dma.write_register(0x4300, 0x08); // fixed (bit 3) A->B mode 0
        dma.write_register(0x4301, 0x80);
        dma.write_register(0x4302, 0x00);
        dma.write_register(0x4303, 0x00);
        dma.write_register(0x4304, 0x00);
        dma.write_register(0x4305, 0x00);
        dma.write_register(0x4306, 0x00); // 0 => 65,536 bytes

        let cyc = dma.execute_general_dma(&mut bus, 0x01);
        assert_eq!(cyc, 8 + 8 + 65_536 * 8);
        assert_eq!(bus.b_log.len(), 65_536);
        assert!(bus.b_log.iter().all(|&(_, v)| v == 0x77));
        assert_eq!(dma.channels[0].a1t, 0x0000);
        assert_eq!(dma.channels[0].das, 0);
    }

    #[test]
    fn general_dma_dmap_08_wram_and_09_vram_fixed_zero_fill() {
        let mut dma = DmaController::new();
        let mut bus = MockDmaBus::new();

        // Source zero byte at $00:0000; place non-zero sentinels at $00:FFFC..=$00:FFFF to
        // catch any erroneous A1T decrement wrap-around into $FFFF (e.g. ROM reset vectors).
        bus.ram[0x0000] = 0x00;
        bus.ram[0xFFFC] = 0xDE;
        bus.ram[0xFFFD] = 0xAD;
        bus.ram[0xFFFE] = 0xBE;
        bus.ram[0xFFFF] = 0xEF;

        // 1. DMAP = $08 (fixed bit 3, mode 0 -> $2180 WMDATA WRAM zero-fill)
        dma.write_register(0x4300, 0x08);
        dma.write_register(0x4301, 0x80);
        dma.write_register(0x4302, 0x00);
        dma.write_register(0x4303, 0x00);
        dma.write_register(0x4304, 0x00);
        dma.write_register(0x4305, 0x08);
        dma.write_register(0x4306, 0x00);
        let _ = dma.execute_general_dma(&mut bus, 0x01);
        assert_eq!(bus.b_log, vec![(0x80, 0x00); 8]);
        assert_eq!(dma.channels[0].a1t, 0x0000);
        assert_eq!(dma.channels[0].das, 0);

        // 2. DMAP = $09 (fixed bit 3, mode 1 -> $2118/$2119 VMDATA VRAM 16-bit zero-fill)
        bus.b_log.clear();
        dma.write_register(0x4300, 0x09);
        dma.write_register(0x4301, 0x18);
        dma.write_register(0x4302, 0x00);
        dma.write_register(0x4303, 0x00);
        dma.write_register(0x4304, 0x00);
        dma.write_register(0x4305, 0x06);
        dma.write_register(0x4306, 0x00);
        let _ = dma.execute_general_dma(&mut bus, 0x01);
        assert_eq!(
            bus.b_log,
            vec![
                (0x18, 0x00),
                (0x19, 0x00),
                (0x18, 0x00),
                (0x19, 0x00),
                (0x18, 0x00),
                (0x19, 0x00),
            ]
        );
        assert_eq!(dma.channels[0].a1t, 0x0000);
        assert_eq!(dma.channels[0].das, 0);

        // 3. DMAP = $18 (both fixed bit 3 and dec bit 4 set): fixed takes precedence on hardware
        bus.b_log.clear();
        bus.ram[0x0000] = 0x5A;
        dma.write_register(0x4300, 0x18);
        dma.write_register(0x4301, 0x80);
        dma.write_register(0x4302, 0x00);
        dma.write_register(0x4303, 0x00);
        dma.write_register(0x4304, 0x00);
        dma.write_register(0x4305, 0x04);
        dma.write_register(0x4306, 0x00);
        let _ = dma.execute_general_dma(&mut bus, 0x01);
        assert_eq!(bus.b_log, vec![(0x80, 0x5A); 4]);
        assert_eq!(dma.channels[0].a1t, 0x0000);

        // 4. DMAP = $10 (decrement bit 4 only): A1T decrements cleanly from $0000 -> $FFFF -> $FFFE
        bus.b_log.clear();
        dma.write_register(0x4300, 0x10);
        dma.write_register(0x4301, 0x80);
        dma.write_register(0x4302, 0x00);
        dma.write_register(0x4303, 0x00);
        dma.write_register(0x4304, 0x00);
        dma.write_register(0x4305, 0x03);
        dma.write_register(0x4306, 0x00);
        let _ = dma.execute_general_dma(&mut bus, 0x01);
        assert_eq!(bus.b_log, vec![(0x80, 0x5A), (0x80, 0xEF), (0x80, 0xBE)]);
        assert_eq!(dma.channels[0].a1t, 0xFFFD);
    }

    #[test]
    fn hdma_direct_repeat_and_non_repeat() {
        let mut dma = DmaController::new();
        let mut bus = MockDmaBus::new();

        // Direct HDMA table at bank 0, $0200 (Mode 2: write twice to $210D BG1HOFS):
        // - 0x02 (non-repeat, 2 lines): write [0x11, 0x00] on line 0, hold line 1
        // - 0x82 (repeat, 2 lines): write [0x22, 0x00] on line 2, [0x33, 0x00] on line 3
        // - 0x00 (terminate)
        let table: &[u8] = &[0x02, 0x11, 0x00, 0x82, 0x22, 0x00, 0x33, 0x00, 0x00];
        bus.ram[0x0200..0x0200 + table.len()].copy_from_slice(table);

        dma.write_register(0x4300, 0x02); // direct, mode 2 (p, p)
        dma.write_register(0x4301, 0x0D); // BG1HOFS
        dma.write_register(0x4302, 0x00);
        dma.write_register(0x4303, 0x02);
        dma.write_register(0x4304, 0x00);
        dma.write_hdma_enable(0x01);

        let init_cyc = dma.hdma_init(&mut bus);
        assert_eq!(init_cyc, 18 + 8);
        assert_eq!(dma.channels[0].ntrl, 0x02);

        // Scanline 0: transfers 0x11, 0x00
        bus.b_log.clear();
        let _ = dma.hdma_step_scanline(&mut bus);
        assert_eq!(bus.b_log, vec![(0x0D, 0x11), (0x0D, 0x00)]);

        // Scanline 1: non-repeat -> no transfer, then reloads 0x82
        bus.b_log.clear();
        let _ = dma.hdma_step_scanline(&mut bus);
        assert!(bus.b_log.is_empty());
        assert_eq!(dma.channels[0].ntrl, 0x82);

        // Scanline 2: repeat -> transfers 0x22, 0x00
        bus.b_log.clear();
        let _ = dma.hdma_step_scanline(&mut bus);
        assert_eq!(bus.b_log, vec![(0x0D, 0x22), (0x0D, 0x00)]);

        // Scanline 3: repeat -> transfers 0x33, 0x00, then reloads 0x00 (terminates)
        bus.b_log.clear();
        let _ = dma.hdma_step_scanline(&mut bus);
        assert_eq!(bus.b_log, vec![(0x0D, 0x33), (0x0D, 0x00)]);
        assert!(dma.channels[0].hdma_completed);

        // Scanline 4: completed -> 0 cycles, no transfer
        bus.b_log.clear();
        assert_eq!(dma.hdma_step_scanline(&mut bus), 0);
        assert!(bus.b_log.is_empty());
    }

    #[test]
    fn hdma_indirect_mode_and_serde_round_trip() {
        let mut dma = DmaController::new();
        let mut bus = MockDmaBus::new();

        // Indirect table at bank 0 $0300: 1 line -> ptr bank 1 $0400; then 0x00 terminate.
        bus.ram[0x0300] = 0x01;
        bus.ram[0x0301] = 0x00;
        bus.ram[0x0302] = 0x04;
        bus.ram[0x0303] = 0x00;

        // Indirect data in bank 1 $0400 (Mode 3: 4 bytes p, p, p+1, p+1)
        let b1 = 0x10000 + 0x0400;
        bus.ram[b1..b1 + 4].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);

        dma.write_register(0x4330, 0x43); // indirect=1, mode=3
        dma.write_register(0x4331, 0x21); // $2121/$2122
        dma.write_register(0x4332, 0x00);
        dma.write_register(0x4333, 0x03);
        dma.write_register(0x4334, 0x00); // table bank 0
        dma.write_register(0x4337, 0x01); // indirect data bank 1
        dma.write_register(0x433F, 0x5E); // unused mirror check
        assert_eq!(dma.read_register(0x433B, 0x00), 0x5E);

        dma.write_hdma_enable(1 << 3);
        assert_eq!(dma.hdma_init(&mut bus), 18 + 8 + 16);

        let _ = dma.hdma_step_scanline(&mut bus);
        assert_eq!(
            bus.b_log,
            vec![(0x21, 0xAA), (0x21, 0xBB), (0x22, 0xCC), (0x22, 0xDD)]
        );
        assert!(dma.channels[3].hdma_completed);

        let bytes = postcard::to_allocvec(&dma).unwrap();
        let decoded: DmaController = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, dma);
    }

    #[test]
    fn dma_all_8_modes_aligned_cycles_and_hdma_128_repeat() {
        let mut dma = DmaController::new();
        let mut bus = MockDmaBus::new();
        for i in 0..4u8 {
            bus.ram[0x0500 + usize::from(i)] = i + 1;
        }
        let expected_addrs: [&[u8]; 8] = [
            &[0x10, 0x10, 0x10, 0x10],
            &[0x10, 0x11, 0x10, 0x11],
            &[0x10, 0x10, 0x10, 0x10],
            &[0x10, 0x10, 0x11, 0x11],
            &[0x10, 0x11, 0x12, 0x13],
            &[0x10, 0x11, 0x10, 0x11],
            &[0x10, 0x10, 0x10, 0x10],
            &[0x10, 0x10, 0x11, 0x11],
        ];
        for (mode, exp) in expected_addrs.iter().enumerate() {
            bus.b_log.clear();
            dma.write_register(0x4300, mode as u8);
            dma.write_register(0x4301, 0x10);
            dma.write_register(0x4302, 0x00);
            dma.write_register(0x4303, 0x05);
            dma.write_register(0x4304, 0x00);
            dma.write_register(0x4305, 0x04);
            dma.write_register(0x4306, 0x00);
            let cyc = dma.execute_general_dma_aligned(&mut bus, 0x01, 3);
            // Alignment from cycle 3 -> +5 cycles; plus 8 + 8 + 4*8 = 48 -> 53
            assert_eq!(cyc, 53);
            let got: Vec<u8> = bus.b_log.iter().map(|&(a, _)| a).collect();
            assert_eq!(got.as_slice(), *exp, "mode {mode} B-bus pattern mismatch");
        }

        // HDMA NTRL = 0x80 (repeat bit set, count 0 => 128 lines!)
        bus.ram[0x0600] = 0x80;
        for i in 0..128usize {
            bus.ram[0x0601 + i] = (i as u8).wrapping_add(1);
        }
        bus.ram[0x0681] = 0x00; // terminate
        dma.write_register(0x4300, 0x00); // direct mode 0 (1 byte/line)
        dma.write_register(0x4301, 0x26);
        dma.write_register(0x4302, 0x00);
        dma.write_register(0x4303, 0x06);
        dma.write_register(0x4304, 0x00);
        dma.write_hdma_enable(0x01);
        let _ = dma.hdma_init(&mut bus);
        bus.b_log.clear();
        for _ in 0..128 {
            assert!(!dma.channels[0].hdma_completed);
            let _ = dma.hdma_step_scanline(&mut bus);
        }
        assert!(dma.channels[0].hdma_completed);
        assert_eq!(bus.b_log.len(), 128);
        assert_eq!(bus.b_log[0], (0x26, 1));
        assert_eq!(bus.b_log[127], (0x26, 128));
    }
}
