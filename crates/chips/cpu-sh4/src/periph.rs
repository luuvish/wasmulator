// SPDX-License-Identifier: MIT
//! Hitachi SH-4 On-Chip Peripheral Modules:
//! - **TMU**: 3-channel 32-bit Timer Unit (`TSTR`, `TCOR0..2`, `TCNT0..2`, `TCR0..2`, `TCPR2`)
//! - **INTC**: Interrupt Priority Controller (`ICR`, `IPRA`, `IPRB`, `IPRC`, `IPRD`, `INTEVT`)
//! - **DMAC**: 4-channel DMA Controller (`SAR0..3`, `DAR0..3`, `DMATCR0..3`, `CHCR0..3`, `DMAOR`)
//! - **BSC**: Bus State Controller (`BCR1/2`, `WCR1..3`, `MCR`, `PCR`, `RTCSR`/`RTCNT`/`RTCOR`/`RFCR`, `PCTRA/B`, `PDTRA/B`, `GPIOIC`)
//! - **SCIF**: Serial Communication Interface with FIFO (`SCSMR2`..`SCLSR2`)
//! - **CPG / RTC**: Clock Pulse Generator & Real-Time Clock stubs (`FRQCR`, `STBCR`, `RCR1/2`)

/// SH-4 `INTEVT` interrupt event codes.
pub mod intevt {
    pub const NMI: u32 = 0x1C0;
    /// External IRL priority `15` (`0x200`) down to priority `1` (`0x3C0`).
    #[inline(always)]
    pub const fn irl(level: u8) -> u32 {
        0x200 + ((15u32.saturating_sub(level as u32)) << 5)
    }
    pub const TMU0_TUNI: u32 = 0x400;
    pub const TMU1_TUNI: u32 = 0x420;
    pub const TMU2_TUNI: u32 = 0x440;
    pub const TMU2_TICPI: u32 = 0x460;
    pub const DMAC_DMTE0: u32 = 0x640;
    pub const DMAC_DMTE1: u32 = 0x660;
    pub const DMAC_DMTE2: u32 = 0x680;
    pub const DMAC_DMTE3: u32 = 0x6A0;
    pub const DMAC_DMAE: u32 = 0x6C0;
    pub const SCIF_ERI2: u32 = 0x700;
    pub const SCIF_RXI2: u32 = 0x720;
    pub const SCIF_BRI2: u32 = 0x740;
    pub const SCIF_TXI2: u32 = 0x760;
}

/// One 32-bit Timer Unit (TMU) down-counter channel (`0..=2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TmuChannel {
    /// Constant reload value (`TCOR`, reset `0xFFFF_FFFF`).
    pub tcor: u32,
    /// Current 32-bit down-counter (`TCNT`, reset `0xFFFF_FFFF`).
    pub tcnt: u32,
    /// Timer Control Register (`TCR`: `TPSC[2:0]`, `UNIE[5]`, `UNF[8]`).
    pub tcr: u16,
    /// Sub-tick CPU cycle accumulator (`0..prescaler_cpu_cycles`).
    pub sub_cycles: u16,
}

impl Default for TmuChannel {
    fn default() -> Self {
        Self::new()
    }
}

impl TmuChannel {
    /// Underflow interrupt enable bit (`TCR.UNIE`, bit 5).
    pub const TCR_UNIE: u16 = 1 << 5;
    /// Underflow flag bit (`TCR.UNF`, bit 8).
    pub const TCR_UNF: u16 = 1 << 8;

    pub const fn new() -> Self {
        Self {
            tcor: 0xFFFF_FFFF,
            tcnt: 0xFFFF_FFFF,
            tcr: 0,
            sub_cycles: 0,
        }
    }

    /// Number of 200 MHz CPU cycles per single TMU tick (`Pphi = 50 MHz = CPU / 4`).
    ///
    /// - `TPSC = 0`: `Pphi / 4` = `16` CPU cycles
    /// - `TPSC = 1`: `Pphi / 16` = `64` CPU cycles
    /// - `TPSC = 2`: `Pphi / 64` = `256` CPU cycles
    /// - `TPSC = 3`: `Pphi / 256` = `1024` CPU cycles
    /// - `TPSC = 4`: `Pphi / 1024` = `4096` CPU cycles
    #[inline(always)]
    pub const fn cpu_cycles_per_tick(&self) -> u32 {
        match self.tcr & 7 {
            0 => 16,
            1 => 64,
            2 => 256,
            3 => 1024,
            _ => 4096,
        }
    }

    /// Power-of-two shift matching [`Self::cpu_cycles_per_tick`] (`4, 6, 8, 10, 12`).
    #[inline(always)]
    const fn tick_shift(&self) -> u32 {
        match self.tcr & 7 {
            0 => 4,
            1 => 6,
            2 => 8,
            3 => 10,
            _ => 12,
        }
    }

    /// True if underflow flag (`UNF`) and interrupt enable (`UNIE`) are both set.
    #[inline(always)]
    pub const fn irq_pending(&self) -> bool {
        (self.tcr & (Self::TCR_UNF | Self::TCR_UNIE)) == (Self::TCR_UNF | Self::TCR_UNIE)
    }

    /// Advance this running TMU channel by `cpu_cycles` in O(1) time without division.
    #[inline(always)]
    pub fn tick(&mut self, cpu_cycles: u32) {
        let shift = self.tick_shift();
        let total = u64::from(self.sub_cycles) + u64::from(cpu_cycles);
        let mask = (1u64 << shift) - 1;
        self.sub_cycles = (total & mask) as u16;
        let ticks = total >> shift;
        if ticks == 0 {
            return;
        }
        let cur = u64::from(self.tcnt);
        if ticks <= cur {
            self.tcnt = (cur - ticks) as u32;
        } else {
            self.tcr |= Self::TCR_UNF;
            let rem = ticks - cur - 1;
            let period = u64::from(self.tcor) + 1;
            self.tcnt = self.tcor.wrapping_sub((rem % period) as u32);
        }
    }

    /// Exact CPU cycles until the next underflow when this channel is running.
    #[inline]
    pub const fn cycles_until_underflow(&self) -> u32 {
        let div = self.cpu_cycles_per_tick() as u64;
        let ticks_needed = (self.tcnt as u64) + 1;
        let total = ticks_needed
            .saturating_mul(div)
            .saturating_sub(self.sub_cycles as u64);
        if total == 0 {
            1
        } else if total > u32::MAX as u64 {
            u32::MAX
        } else {
            total as u32
        }
    }
}

/// 3-channel SH-4 Timer Unit (`0xFFD8_0000..=0xFFD8_002F`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TmuState {
    /// Timer Output Control Register (`0xFFD8_0000`).
    pub tocr: u8,
    /// Timer Start Register (`0xFFD8_0004`: bits `0..=2` start TMU0..2).
    pub tstr: u8,
    /// Three 32-bit timer channels (`TMU0`, `TMU1`, `TMU2`).
    pub channels: [TmuChannel; 3],
    /// TMU2 Input Capture Register (`0xFFD8_002C`).
    pub tcpr2: u32,
}

impl Default for TmuState {
    fn default() -> Self {
        Self::new()
    }
}

impl TmuState {
    pub const fn new() -> Self {
        Self {
            tocr: 0,
            tstr: 0,
            channels: [TmuChannel::new(); 3],
            tcpr2: 0,
        }
    }

    /// Advance all enabled TMU channels by `cpu_cycles` in O(1).
    #[inline]
    pub fn tick(&mut self, cpu_cycles: u32) {
        if self.tstr == 0 || cpu_cycles == 0 {
            return;
        }
        if (self.tstr & 1) != 0 {
            self.channels[0].tick(cpu_cycles);
        }
        if (self.tstr & 2) != 0 {
            self.channels[1].tick(cpu_cycles);
        }
        if (self.tstr & 4) != 0 {
            self.channels[2].tick(cpu_cycles);
        }
    }

    /// Compute minimum CPU cycles until any running TMU channel can raise an unmasked IRQ.
    ///
    /// Returns `None` if no running channel has `UNIE` enabled above `imask` (or if `blocked`).
    #[inline]
    pub fn cycles_until_next_irq(&self, intc: &IntcState, imask: u8, blocked: bool) -> Option<u32> {
        if blocked || self.tstr == 0 || imask == 15 {
            return None;
        }
        let mut min_cyc: Option<u32> = None;
        for i in 0..3 {
            if (self.tstr & (1 << i)) == 0 {
                continue;
            }
            let ch = &self.channels[i];
            if (ch.tcr & TmuChannel::TCR_UNIE) == 0 || (ch.tcr & TmuChannel::TCR_UNF) != 0 {
                continue;
            }
            if intc.tmu_priority(i) <= imask {
                continue;
            }
            let c = ch.cycles_until_underflow();
            min_cyc = Some(match min_cyc {
                Some(prev) => prev.min(c),
                None => c,
            });
        }
        min_cyc
    }
}

/// SH-4 Interrupt Controller (`INTC`, `0xFFD0_0000..=0xFFD0_0013`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IntcState {
    /// Interrupt Control Register (`0xFFD0_0000`).
    pub icr: u16,
    /// Interrupt Priority Register A (`0xFFD0_0004`: TMU0[15:12], TMU1[11:8], TMU2[7:4], RTC[3:0]).
    pub ipra: u16,
    /// Interrupt Priority Register B (`0xFFD0_0008`: WDT[15:12], REF[11:8], SCI1[7:4]).
    pub iprb: u16,
    /// Interrupt Priority Register C (`0xFFD0_000C`: GPIO[15:12], DMAC[11:8], SCIF[7:4], HUDI[3:0]).
    pub iprc: u16,
    /// Interrupt Priority Register D (`0xFFD0_0010`: IRL0..3 when `ICR.IRLM == 1`).
    pub iprd: u16,
}

impl IntcState {
    pub const fn new() -> Self {
        Self {
            icr: 0,
            ipra: 0,
            iprb: 0,
            iprc: 0,
            iprd: 0,
        }
    }

    #[inline(always)]
    pub const fn tmu_priority(&self, ch: usize) -> u8 {
        match ch {
            0 => ((self.ipra >> 12) & 0xF) as u8,
            1 => ((self.ipra >> 8) & 0xF) as u8,
            _ => ((self.ipra >> 4) & 0xF) as u8,
        }
    }

    #[inline(always)]
    pub const fn dmac_priority(&self) -> u8 {
        ((self.iprc >> 8) & 0xF) as u8
    }

    #[inline(always)]
    pub const fn scif_priority(&self) -> u8 {
        ((self.iprc >> 4) & 0xF) as u8
    }

    /// Select the highest-priority pending interrupt `(priority, intevt)` across
    /// NMI, external IRL, TMU0..2, DMAC0..3, and SCIF.
    ///
    /// Ties in priority are broken by lowest `INTEVT` code (exact SH-4 priority order).
    #[inline]
    pub fn highest_pending_irq(
        &self,
        tmu: &TmuState,
        dmac: &DmacState,
        scif: &ScifState,
        external_irl: u8,
        nmi: bool,
    ) -> Option<(u8, u32)> {
        if nmi {
            return Some((16, intevt::NMI));
        }

        let mut best_prio = 0u8;
        let mut best_evt = u32::MAX;

        let mut consider = |prio: u8, evt: u32| {
            if prio > 0 && (prio > best_prio || (prio == best_prio && evt < best_evt)) {
                best_prio = prio;
                best_evt = evt;
            }
        };

        // 1. External IRL (`1..=15`).
        let irl = external_irl & 0xF;
        if irl > 0 {
            consider(irl, intevt::irl(irl));
        }

        // 2. On-chip TMU0..2 underflow IRQs.
        if tmu.channels[0].irq_pending() {
            consider(self.tmu_priority(0), intevt::TMU0_TUNI);
        }
        if tmu.channels[1].irq_pending() {
            consider(self.tmu_priority(1), intevt::TMU1_TUNI);
        }
        if tmu.channels[2].irq_pending() {
            consider(self.tmu_priority(2), intevt::TMU2_TUNI);
        }

        // 3. On-chip DMAC channel 0..3 transfer-end IRQs.
        let dmac_prio = self.dmac_priority();
        if dmac_prio > 0 {
            const DMTE_EVTS: [u32; 4] = [
                intevt::DMAC_DMTE0,
                intevt::DMAC_DMTE1,
                intevt::DMAC_DMTE2,
                intevt::DMAC_DMTE3,
            ];
            for (i, &evt) in DMTE_EVTS.iter().enumerate() {
                if dmac.channels[i].irq_pending() {
                    consider(dmac_prio, evt);
                }
            }
        }

        // 4. On-chip SCIF RX/TX IRQs.
        let scif_prio = self.scif_priority();
        if scif_prio > 0 {
            if scif.rx_irq_pending() {
                consider(scif_prio, intevt::SCIF_RXI2);
            }
            if scif.tx_irq_pending() {
                consider(scif_prio, intevt::SCIF_TXI2);
            }
        }

        if best_prio > 0 {
            Some((best_prio, best_evt))
        } else {
            None
        }
    }
}

/// One SH-4 DMAC channel (`0..=3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DmacChannel {
    /// Source Address Register (`SARn`).
    pub sar: u32,
    /// Destination Address Register (`DARn`).
    pub dar: u32,
    /// Transfer Count Register (`DMATCRn`, 24-bit).
    pub dmatcr: u32,
    /// Channel Control Register (`CHCRn`).
    pub chcr: u32,
}

impl DmacChannel {
    /// DMA Enable (`bit 0`).
    pub const CHCR_DE: u32 = 1 << 0;
    /// Transfer End flag (`bit 1`).
    pub const CHCR_TE: u32 = 1 << 1;
    /// Interrupt Enable (`bit 2`).
    pub const CHCR_IE: u32 = 1 << 2;

    /// True if transfer-end interrupt is pending (`TE == 1 && IE == 1`).
    #[inline(always)]
    pub const fn irq_pending(&self) -> bool {
        (self.chcr & (Self::CHCR_TE | Self::CHCR_IE)) == (Self::CHCR_TE | Self::CHCR_IE)
    }

    /// Bytes per transfer unit (`CHCR.TS[6:4]`).
    #[inline(always)]
    pub const fn unit_bytes(&self) -> u32 {
        match (self.chcr >> 4) & 7 {
            0 => 8,  // 64-bit
            1 => 1,  // 8-bit
            2 => 2,  // 16-bit
            3 => 4,  // 32-bit
            4 => 32, // 32-byte burst
            _ => 4,
        }
    }

    /// Resource Select (`CHCR.RS[11:8]`): `0x4..=0x7` are auto-request modes.
    #[inline(always)]
    pub const fn is_auto_request(&self) -> bool {
        let rs = (self.chcr >> 8) & 0xF;
        matches!(rs, 4..=7)
    }

    /// Source address mode (`SM[13:12]`): `0`=fixed, `1`=increment, `2`=decrement.
    #[inline(always)]
    pub const fn src_mode(&self) -> u32 {
        (self.chcr >> 12) & 3
    }

    /// Destination address mode (`DM[15:14]`): `0`=fixed, `1`=increment, `2`=decrement.
    #[inline(always)]
    pub const fn dst_mode(&self) -> u32 {
        (self.chcr >> 14) & 3
    }

    /// True if channel is armed and waiting to execute (`DE == 1 && TE == 0`).
    #[inline(always)]
    pub const fn is_armed(&self) -> bool {
        (self.chcr & (Self::CHCR_DE | Self::CHCR_TE)) == Self::CHCR_DE
    }
}

/// 4-channel SH-4 DMA Controller (`0xFFA0_0000..=0xFFA0_0043`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DmacState {
    pub channels: [DmacChannel; 4],
    /// DMA Operation Register (`0xFFA0_0040`: `DME` = bit 0, `NMIF` = bit 1, `AE` = bit 2).
    pub dmaor: u32,
}

impl DmacState {
    pub const DMAOR_DME: u32 = 1 << 0;
    pub const DMAOR_NMIF: u32 = 1 << 1;
    pub const DMAOR_AE: u32 = 1 << 2;

    pub const fn new() -> Self {
        Self {
            channels: [DmacChannel {
                sar: 0,
                dar: 0,
                dmatcr: 0,
                chcr: 0,
            }; 4],
            dmaor: 0,
        }
    }

    /// True if global DMA master enable is active and no error flags block DMA.
    #[inline(always)]
    pub const fn master_enabled(&self) -> bool {
        (self.dmaor & (Self::DMAOR_DME | Self::DMAOR_NMIF | Self::DMAOR_AE)) == Self::DMAOR_DME
    }
}

/// SH-4 Bus State Controller (`BSC`, `0xFF80_0000..=0xFF80_004B`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BscState {
    pub bcr1: u32,
    pub bcr2: u16,
    pub wcr1: u32,
    pub wcr2: u32,
    pub wcr3: u32,
    pub mcr: u32,
    pub pcr: u16,
    pub rtcsr: u16,
    pub rtcnt: u16,
    pub rtcor: u16,
    pub rfcr: u16,
    pub pctra: u32,
    pub pdtra: u16,
    pub pctrb: u32,
    pub pdtrb: u16,
    pub gpioic: u16,
}

impl Default for BscState {
    fn default() -> Self {
        Self::new()
    }
}

impl BscState {
    pub const fn new() -> Self {
        Self {
            bcr1: 0,
            bcr2: 0x3FFC,
            wcr1: 0x7777_7777,
            wcr2: 0xFFFEEFFF,
            wcr3: 0x0777_7777,
            mcr: 0,
            pcr: 0,
            rtcsr: 0,
            rtcnt: 0,
            rtcor: 0,
            rfcr: 0,
            pctra: 0,
            pdtra: 0,
            pctrb: 0,
            pdtrb: 0,
            gpioic: 0,
        }
    }
}

/// SH-4 Serial Communication Interface with FIFO (`SCIF`, `0xFFE8_0000..=0xFFE8_0027`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScifState {
    pub scsmr2: u16,
    pub scbrr2: u8,
    pub scscr2: u16,
    /// Serial Status Register (`reset = 0x0060`: `TDFE` bit 5 | `TEND` bit 6).
    pub scfsr2: u16,
    pub scfcr2: u16,
    pub scsptr2: u16,
    pub sclsr2: u16,
    pub rx_fifo: [u8; 16],
    pub rx_head: u8,
    pub rx_len: u8,
    pub tx_bytes: u64,
}

impl Default for ScifState {
    fn default() -> Self {
        Self::new()
    }
}

impl ScifState {
    pub const SCFSR_RDF: u16 = 1 << 1;
    pub const SCFSR_TDFE: u16 = 1 << 5;
    pub const SCFSR_TEND: u16 = 1 << 6;
    pub const SCSCR_RIE: u16 = 1 << 6;
    pub const SCSCR_TIE: u16 = 1 << 7;

    pub const fn new() -> Self {
        Self {
            scsmr2: 0,
            scbrr2: 0xFF,
            scscr2: 0,
            scfsr2: Self::SCFSR_TDFE | Self::SCFSR_TEND,
            scfcr2: 0,
            scsptr2: 0,
            sclsr2: 0,
            rx_fifo: [0; 16],
            rx_head: 0,
            rx_len: 0,
            tx_bytes: 0,
        }
    }

    /// Push a received byte into the 16-byte SCIF RX FIFO.
    pub fn push_rx(&mut self, byte: u8) {
        if self.rx_len < 16 {
            let tail = ((self.rx_head as usize) + (self.rx_len as usize)) & 15;
            self.rx_fifo[tail] = byte;
            self.rx_len += 1;
            self.scfsr2 |= Self::SCFSR_RDF;
        } else {
            self.sclsr2 |= 1; // ORER overrun
        }
    }

    /// Pop a byte from the 16-byte SCIF RX FIFO.
    pub fn pop_rx(&mut self) -> u8 {
        if self.rx_len == 0 {
            return 0;
        }
        let b = self.rx_fifo[self.rx_head as usize];
        self.rx_head = (self.rx_head + 1) & 15;
        self.rx_len -= 1;
        if self.rx_len == 0 {
            self.scfsr2 &= !Self::SCFSR_RDF;
        }
        b
    }

    #[inline(always)]
    pub const fn rx_irq_pending(&self) -> bool {
        (self.scscr2 & Self::SCSCR_RIE) != 0 && (self.scfsr2 & Self::SCFSR_RDF) != 0
    }

    #[inline(always)]
    pub const fn tx_irq_pending(&self) -> bool {
        (self.scscr2 & Self::SCSCR_TIE) != 0 && (self.scfsr2 & Self::SCFSR_TDFE) != 0
    }
}

/// SH-4 Clock Pulse Generator (`CPG`, `0xFFC0_xxxx`) & Real-Time Clock (`RTC`, `0xFFC8_xxxx`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CpgRtcState {
    pub frqcr: u16,
    pub stbcr: u8,
    pub stbcr2: u8,
    pub wtcnt: u8,
    pub wtcsr: u8,
    pub rcr1: u8,
    pub rcr2: u8,
    pub r64cnt: u8,
}

impl Default for CpgRtcState {
    fn default() -> Self {
        Self::new()
    }
}

impl CpgRtcState {
    pub const fn new() -> Self {
        Self {
            frqcr: 0x0E1A,
            stbcr: 0,
            stbcr2: 0,
            wtcnt: 0,
            wtcsr: 0,
            rcr1: 0,
            rcr2: 0x09,
            r64cnt: 0,
        }
    }
}

/// Aggregate SH-4 On-Chip Peripheral State (`TMU`, `INTC`, `DMAC`, `BSC`, `SCIF`, `CPG/RTC`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OnChipPeripherals {
    pub tmu: TmuState,
    pub intc: IntcState,
    pub dmac: DmacState,
    pub bsc: BscState,
    pub scif: ScifState,
    pub cpg_rtc: CpgRtcState,
}

impl Default for OnChipPeripherals {
    fn default() -> Self {
        Self::new()
    }
}

impl OnChipPeripherals {
    pub const fn new() -> Self {
        Self {
            tmu: TmuState::new(),
            intc: IntcState::new(),
            dmac: DmacState::new(),
            bsc: BscState::new(),
            scif: ScifState::new(),
            cpg_rtc: CpgRtcState::new(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }
}
