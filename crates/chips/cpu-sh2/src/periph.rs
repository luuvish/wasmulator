// SPDX-License-Identifier: MIT
//! Complete Hitachi SH7604 (SH-2) On-Chip Peripheral Modules (`0xFFFF_FE00..=0xFFFF_FFFF`):
//! - **DIVU** (`0xFFFF_FF00..=0xFFFF_FF1F`): 32/32 and 64/32 signed hardware divider
//!   with overflow saturation (`OVF`) & `OVFIE` interrupt vectoring (`VCRDIV`).
//! - **DMAC** (`0xFFFF_FF80..=0xFFFF_FFB3`, `DRCR0/1` `0xFFFF_FE71..=0xFFFF_FE72`):
//!   2-channel DMA controller supporting auto-request (`AR=1`) AND external `DREQ0`/`DREQ1`
//!   (`AR=0`) with 1/2/4/16-byte transfers & `TE` interrupt vectoring (`VCRDMA0/1`).
//! - **FRT** (`0xFFFF_FE10..=0xFFFF_FE19`): Free-Running Timer (`TIER`, `FTCSR`, `FRC`,
//!   `OCRA`/`OCRB` muxed by `TOCR.OCRS`, `TCR` ÷8/÷32/÷128/ext, `TOCR`, `ICR`, `trigger_fti()`).
//! - **WDT** (`0xFFFF_FE80..=0xFFFF_FE83`): Watchdog / Interval Timer with 16-bit
//!   `0xA5`/`0x5A` password-protected writes (`WTCSR`, `WTCNT`, `RSTCSR`).
//! - **SCI** (`0xFFFF_FE00..=0xFFFF_FE05`): Serial Communication Interface (`SMR`, `BRR`,
//!   `SCR`, `TDR`, `SSR`, `RDR`).
//! - **INTC** (`0xFFFF_FE60..=0xFFFF_FE68`, `0xFFFF_FEE0..=0xFFFF_FEE5`): `IPRA`, `IPRB`,
//!   `VCRA..VCRD`, `VCRWDT`, `ICR`, external IRL 1..=15 explicit/autovector & NMI.
//! - **BSC** (`0xFFFF_FFE0..=0xFFFF_FFFF`) & `SBYCR` (`0xFFFF_FE91`).

use crate::vec_num;

/// Source of an accepted SH-2 interrupt (for optional external bus acknowledgment).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IrqSource {
    /// Non-Maskable Interrupt (priority 16, vector 11).
    Nmi,
    /// External IRL interrupt (priority 1..=15, external or autovector).
    ExternalIrl,
    /// Internal SH7604 on-chip peripheral interrupt (DIVU, DMAC, WDT, BSC, SCI, FRT).
    OnChip,
}

/// Resolved pending interrupt ready for SH-2 dispatch.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PendingIrq {
    /// Interrupt priority level (`1..=15` for maskable IRQs, `16` for NMI).
    pub level: u8,
    /// Exception vector table index (`VBR + vector * 4`).
    pub vector: u8,
    /// Origin of this interrupt.
    pub source: IrqSource,
}

// ============================================================================
// DIVU — 32/64-Bit Signed Hardware Divider (`0xFFFF_FF00..=0xFFFF_FF1F`)
// ============================================================================

/// SH7604 32/64-bit Hardware Divider (`DIVU`, `0xFFFF_FF00..=0xFFFF_FF1F`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DivuState {
    /// Divisor Register (`0xFFFF_FF00`).
    pub dvsr: u32,
    /// Division Control Register (`0xFFFF_FF08`: `OVF` bit 0, `OVFIE` bit 1).
    pub dvcr: u32,
    /// Vector Number Setting Register (`0xFFFF_FF0C`: low 7 bits).
    pub vcrdiv: u32,
    /// 64-bit Dividend High / Remainder Register (`0xFFFF_FF10`, alias `DVDNTUH` `0xFFFF_FF18`).
    pub dvdnth: u32,
    /// 64-bit Dividend Low / 32-bit Dividend / Quotient Register (`0xFFFF_FF14`,
    /// aliases `DVDNT` `0xFFFF_FF04` & `DVDNTUL` `0xFFFF_FF1C`).
    pub dvdntl: u32,
}

impl DivuState {
    /// Overflow flag (`DVCR.OVF`, bit 0).
    pub const DVCR_OVF: u32 = 1 << 0;
    /// Overflow interrupt enable (`DVCR.OVFIE`, bit 1).
    pub const DVCR_OVFIE: u32 = 1 << 1;

    pub const fn new() -> Self {
        Self {
            dvsr: 0,
            dvcr: 0,
            vcrdiv: 0,
            dvdnth: 0,
            dvdntl: 0,
        }
    }

    /// Perform signed 32-bit ÷ 32-bit division triggered by writing `DVDNT` (`0xFFFF_FF04`).
    pub fn div_32(&mut self, dividend_u32: u32) {
        let dividend = (dividend_u32 as i32) as i64;
        let divisor = (self.dvsr as i32) as i64;
        // Hardware sign-extends DVDNT into DVDNTH and writes DVDNTL before dividing.
        self.dvdnth = ((dividend_u32 as i32) >> 31) as u32;
        self.dvdntl = dividend_u32;

        if divisor == 0 {
            self.dvcr |= Self::DVCR_OVF;
            self.dvdntl = if dividend >= 0 {
                0x7FFF_FFFF
            } else {
                0x8000_0000
            };
            return;
        }

        let q = dividend / divisor;
        let r = dividend % divisor;
        if q > i64::from(i32::MAX) {
            self.dvcr |= Self::DVCR_OVF;
            self.dvdntl = 0x7FFF_FFFF;
            self.dvdnth = (r as i32) as u32;
        } else if q < i64::from(i32::MIN) {
            self.dvcr |= Self::DVCR_OVF;
            self.dvdntl = 0x8000_0000;
            self.dvdnth = (r as i32) as u32;
        } else {
            self.dvdntl = (q as i32) as u32;
            self.dvdnth = (r as i32) as u32;
        }
    }

    /// Perform signed 64-bit ÷ 32-bit division triggered by writing `DVDNTL` (`0xFFFF_FF14`).
    pub fn div_64(&mut self, low_u32: u32) {
        self.dvdntl = low_u32;
        let dividend = ((i64::from(self.dvdnth as i32)) << 32) | (u64::from(low_u32) as i64);
        let divisor = i64::from(self.dvsr as i32);

        if divisor == 0 {
            self.dvcr |= Self::DVCR_OVF;
            self.dvdntl = if dividend >= 0 {
                0x7FFF_FFFF
            } else {
                0x8000_0000
            };
            return;
        }

        // Compute in i128 to handle `i64::MIN / -1` without host overflow.
        let q = i128::from(dividend) / i128::from(divisor);
        let r = i128::from(dividend) % i128::from(divisor);
        if q > i128::from(i32::MAX) {
            self.dvcr |= Self::DVCR_OVF;
            self.dvdntl = 0x7FFF_FFFF;
            self.dvdnth = (r as i32) as u32;
        } else if q < i128::from(i32::MIN) {
            self.dvcr |= Self::DVCR_OVF;
            self.dvdntl = 0x8000_0000;
            self.dvdnth = (r as i32) as u32;
        } else {
            self.dvdntl = (q as i32) as u32;
            self.dvdnth = (r as i32) as u32;
        }
    }

    /// Write `DVCR` (`0xFFFF_FF08`). `OVF` (bit 0) can be cleared by writing `0`.
    #[inline]
    pub fn write_dvcr(&mut self, val: u32) {
        // Allow clearing OVF by writing 0 (and setting OVFIE via bit 1).
        self.dvcr = val & (Self::DVCR_OVF | Self::DVCR_OVFIE);
    }

    #[inline(always)]
    pub const fn irq_pending(&self) -> bool {
        (self.dvcr & (Self::DVCR_OVF | Self::DVCR_OVFIE)) == (Self::DVCR_OVF | Self::DVCR_OVFIE)
    }

    #[inline(always)]
    pub const fn vector(&self) -> u8 {
        (self.vcrdiv & 0x7F) as u8
    }
}

// ============================================================================
// DMAC — 2-Channel DMA Controller (`0xFFFF_FF80..=0xFFFF_FFB3`, `DRCR0/1`)
// ============================================================================

/// One SH7604 DMAC channel (`0` or `1`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DmacChannel {
    /// Source Address Register (`SAR0`: `0xFFFF_FF80`, `SAR1`: `0xFFFF_FF90`).
    pub sar: u32,
    /// Destination Address Register (`DAR0`: `0xFFFF_FF84`, `DAR1`: `0xFFFF_FF94`).
    pub dar: u32,
    /// Transfer Count Register (`TCR0`: `0xFFFF_FF88`, `TCR1`: `0xFFFF_FF98`, 24-bit).
    pub tcr: u32,
    /// Channel Control Register (`CHCR0`: `0xFFFF_FF8C`, `CHCR1`: `0xFFFF_FF9C`).
    pub chcr: u32,
    /// Vector Number Register (`VCRDMA0`: `0xFFFF_FFA0`, `VCRDMA1`: `0xFFFF_FFA8`).
    pub vcrdma: u32,
    /// DMA Request/Response Selection Control (`DRCR0`: `0xFFFF_FE71`, `DRCR1`: `0xFFFF_FE72`).
    pub drcr: u8,
}

impl DmacChannel {
    /// DMA Enable (`bit 0`).
    pub const CHCR_DE: u32 = 1 << 0;
    /// Transfer End flag (`bit 1`).
    pub const CHCR_TE: u32 = 1 << 1;
    /// Interrupt Enable (`bit 2`).
    pub const CHCR_IE: u32 = 1 << 2;
    /// Transfer Address Mode (`bit 3`: 0=dual, 1=single).
    pub const CHCR_TA: u32 = 1 << 3;
    /// Transfer Bus Mode (`bit 4`: 0=cycle-steal, 1=burst).
    pub const CHCR_TB: u32 = 1 << 4;
    /// Auto-Request Mode (`bit 9`: 1=auto-request mem-to-mem, 0=external DREQ/module).
    pub const CHCR_AR: u32 = 1 << 9;

    pub const fn new() -> Self {
        Self {
            sar: 0,
            dar: 0,
            tcr: 0,
            chcr: 0,
            vcrdma: 0,
            drcr: 0,
        }
    }

    /// True if channel transfer-end interrupt is pending (`TE == 1 && IE == 1`).
    #[inline(always)]
    pub const fn irq_pending(&self) -> bool {
        (self.chcr & (Self::CHCR_TE | Self::CHCR_IE)) == (Self::CHCR_TE | Self::CHCR_IE)
    }

    /// True if channel is armed and ready to transfer (`DE == 1 && TE == 0`).
    #[inline(always)]
    pub const fn is_armed(&self) -> bool {
        (self.chcr & (Self::CHCR_DE | Self::CHCR_TE)) == Self::CHCR_DE
    }

    /// True if Auto-Request mode (`CHCR.AR == 1`), false for External `DREQ` / module request.
    #[inline(always)]
    pub const fn is_auto_request(&self) -> bool {
        (self.chcr & Self::CHCR_AR) != 0
    }

    /// Transfer unit size in bytes (`CHCR.TS[11:10]`: 0=1B, 1=2B, 2=4B, 3=16B).
    #[inline(always)]
    pub const fn unit_bytes(&self) -> u32 {
        match (self.chcr >> 10) & 3 {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => 16,
        }
    }

    /// Source address mode (`SM[13:12]`: 0=fixed, 1=increment, 2=decrement).
    #[inline(always)]
    pub const fn src_mode(&self) -> u32 {
        (self.chcr >> 12) & 3
    }

    /// Destination address mode (`DM[15:14]`: 0=fixed, 1=increment, 2=decrement).
    #[inline(always)]
    pub const fn dst_mode(&self) -> u32 {
        (self.chcr >> 14) & 3
    }

    /// Effective remaining transfer count (`TCR == 0` encodes `16_777_216`).
    #[inline(always)]
    pub const fn effective_count(&self) -> u32 {
        let raw = self.tcr & 0x00FF_FFFF;
        if raw == 0 {
            0x0100_0000
        } else {
            raw
        }
    }

    #[inline(always)]
    pub const fn vector(&self) -> u8 {
        (self.vcrdma & 0x7F) as u8
    }

    /// Write `CHCRn`, preserving `TE` unless cleared to `0` (SH7604 write-0-to-clear rule).
    #[inline]
    pub fn write_chcr(&mut self, val: u32) {
        let kept_te = self.chcr & val & Self::CHCR_TE;
        self.chcr = (val & 0xFFFF & !Self::CHCR_TE) | kept_te;
    }
}

/// 2-Channel SH7604 DMA Controller (`0xFFFF_FF80..=0xFFFF_FFB3`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DmacState {
    pub channels: [DmacChannel; 2],
    /// DMA Operation Register (`0xFFFF_FFB0`: `DME` bit 0, `NMIF` bit 1, `AE` bit 2, `PR` bit 3).
    pub dmaor: u32,
}

impl DmacState {
    pub const DMAOR_DME: u32 = 1 << 0;
    pub const DMAOR_NMIF: u32 = 1 << 1;
    pub const DMAOR_AE: u32 = 1 << 2;
    pub const DMAOR_PR: u32 = 1 << 3;

    pub const fn new() -> Self {
        Self {
            channels: [DmacChannel::new(); 2],
            dmaor: 0,
        }
    }

    /// True when master DMA is enabled and neither `NMIF` nor `AE` blocks transfers.
    #[inline(always)]
    pub const fn master_enabled(&self) -> bool {
        (self.dmaor & (Self::DMAOR_DME | Self::DMAOR_NMIF | Self::DMAOR_AE)) == Self::DMAOR_DME
    }

    /// Write `DMAOR` (`0xFFFF_FFB0`), allowing `NMIF`/`AE` to be cleared by writing `0`.
    #[inline]
    pub fn write_dmaor(&mut self, val: u32) {
        let kept_flags = self.dmaor & val & (Self::DMAOR_NMIF | Self::DMAOR_AE);
        self.dmaor = (val & (Self::DMAOR_DME | Self::DMAOR_PR)) | kept_flags;
    }
}

// ============================================================================
// FRT — Free-Running Timer (`0xFFFF_FE10..=0xFFFF_FE19`)
// ============================================================================

/// SH7604 Free-Running Timer (`FRT`, `0xFFFF_FE10..=0xFFFF_FE19`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrtState {
    /// Timer Interrupt Enable Register (`0xFFFF_FE10`, reset `0x01`).
    pub tier: u8,
    /// Timer Control/Status Register (`0xFFFF_FE11`, reset `0x00`).
    pub ftcsr: u8,
    /// 16-bit Free-Running Counter (`0xFFFF_FE12..=0xFFFF_FE13`, reset `0x0000`).
    pub frc: u16,
    /// Output Compare Register A (`0xFFFF_FE14..=0xFFFF_FE15` when `TOCR.OCRS == 0`, reset `0xFFFF`).
    pub ocra: u16,
    /// Output Compare Register B (`0xFFFF_FE14..=0xFFFF_FE15` when `TOCR.OCRS == 1`, reset `0xFFFF`).
    pub ocrb: u16,
    /// Timer Control Register (`0xFFFF_FE16`, reset `0x00`: `CKS[1:0]` = ÷8/÷32/÷128/ext).
    pub tcr: u8,
    /// Timer Output Compare Control Register (`0xFFFF_FE17`, reset `0xE0`: `OCRS` bit 4).
    pub tocr: u8,
    /// 16-bit Input Capture Register (`0xFFFF_FE18..=0xFFFF_FE19`, latched on `trigger_fti()`).
    pub icr: u16,
    /// Sub-tick CPU cycle accumulator (`0..prescaler`).
    pub sub_cycles: u16,
}

impl Default for FrtState {
    fn default() -> Self {
        Self::new()
    }
}

impl FrtState {
    pub const TIER_ICIE: u8 = 1 << 7;
    pub const TIER_OCIAE: u8 = 1 << 3;
    pub const TIER_OCIBE: u8 = 1 << 2;
    pub const TIER_OVIE: u8 = 1 << 1;

    pub const FTCSR_ICF: u8 = 1 << 7;
    pub const FTCSR_OCFA: u8 = 1 << 3;
    pub const FTCSR_OCFB: u8 = 1 << 2;
    pub const FTCSR_OVF: u8 = 1 << 1;
    pub const FTCSR_CCLRA: u8 = 1 << 0;

    pub const TOCR_OCRS: u8 = 1 << 4;

    pub const fn new() -> Self {
        Self {
            tier: 0x01,
            ftcsr: 0x00,
            frc: 0x0000,
            ocra: 0xFFFF,
            ocrb: 0xFFFF,
            tcr: 0x00,
            tocr: 0xE0,
            icr: 0x0000,
            sub_cycles: 0,
        }
    }

    /// Log2 prescaler shift (`3` = ÷8, `5` = ÷32, `7` = ÷128), or `None` for external clock (`CKS = 3`).
    #[inline(always)]
    pub const fn prescaler_shift(&self) -> Option<u32> {
        match self.tcr & 3 {
            0 => Some(3), // ÷8
            1 => Some(5), // ÷32
            2 => Some(7), // ÷128
            _ => None,    // external FTCI clock
        }
    }

    /// Write `TIER` (`0xFFFF_FE10`). Bit 0 always reads as `1`.
    #[inline]
    pub fn write_tier(&mut self, val: u8) {
        self.tier = (val & 0x8E) | 0x01;
    }

    /// Write `FTCSR` (`0xFFFF_FE11`). Status flags (`ICF`/`OCFA`/`OCFB`/`OVF`) clear on writing `0`.
    #[inline]
    pub fn write_ftcsr(&mut self, val: u8) {
        let kept_flags = self.ftcsr & (val & 0x8E);
        self.ftcsr = kept_flags | (val & Self::FTCSR_CCLRA);
    }

    /// Write `TOCR` (`0xFFFF_FE17`). Bits 7..5 always read as `1`.
    #[inline]
    pub fn write_tocr(&mut self, val: u8) {
        self.tocr = (val & 0x13) | 0xE0;
    }

    /// Read currently selected OCR (`OCRA` when `TOCR.OCRS == 0`, `OCRB` when `TOCR.OCRS == 1`).
    #[inline(always)]
    pub const fn active_ocr(&self) -> u16 {
        if (self.tocr & Self::TOCR_OCRS) != 0 {
            self.ocrb
        } else {
            self.ocra
        }
    }

    /// Write currently selected OCR high byte.
    #[inline]
    pub fn write_active_ocr_hi(&mut self, hi: u8) {
        if (self.tocr & Self::TOCR_OCRS) != 0 {
            self.ocrb = (self.ocrb & 0x00FF) | (u16::from(hi) << 8);
        } else {
            self.ocra = (self.ocra & 0x00FF) | (u16::from(hi) << 8);
        }
    }

    /// Write currently selected OCR low byte.
    #[inline]
    pub fn write_active_ocr_lo(&mut self, lo: u8) {
        if (self.tocr & Self::TOCR_OCRS) != 0 {
            self.ocrb = (self.ocrb & 0xFF00) | u16::from(lo);
        } else {
            self.ocra = (self.ocra & 0xFF00) | u16::from(lo);
        }
    }

    /// Trigger an external `FTI` input-capture pulse (e.g., Sega Saturn Master↔Slave
    /// `MINIT`/`SINIT` synchronization): latches `ICR = FRC` and sets `FTCSR.ICF`.
    #[inline]
    pub fn trigger_fti(&mut self) {
        self.icr = self.frc;
        self.ftcsr |= Self::FTCSR_ICF;
    }

    #[inline(always)]
    pub const fn ici_pending(&self) -> bool {
        (self.tier & Self::TIER_ICIE) != 0 && (self.ftcsr & Self::FTCSR_ICF) != 0
    }

    #[inline(always)]
    pub const fn oci_pending(&self) -> bool {
        ((self.tier & Self::TIER_OCIAE) != 0 && (self.ftcsr & Self::FTCSR_OCFA) != 0)
            || ((self.tier & Self::TIER_OCIBE) != 0 && (self.ftcsr & Self::FTCSR_OCFB) != 0)
    }

    #[inline(always)]
    pub const fn ovi_pending(&self) -> bool {
        (self.tier & Self::TIER_OVIE) != 0 && (self.ftcsr & Self::FTCSR_OVF) != 0
    }

    /// Advance FRT by `cpu_cycles` in O(1) time (handling `OCRA`, `OCRB`, `CCLRA`, and `OVF`).
    #[inline]
    pub fn tick(&mut self, cpu_cycles: u32) {
        if cpu_cycles == 0 {
            return;
        }
        let Some(shift) = self.prescaler_shift() else {
            return;
        };
        let total = u64::from(self.sub_cycles) + u64::from(cpu_cycles);
        let mask = (1u64 << shift) - 1;
        self.sub_cycles = (total & mask) as u16;
        let ticks = total >> shift;
        if ticks == 0 {
            return;
        }

        let cur = u64::from(self.frc);
        let cclra = (self.ftcsr & Self::FTCSR_CCLRA) != 0;

        if !cclra {
            let da = {
                let d = u64::from(self.ocra.wrapping_sub(self.frc));
                if d == 0 {
                    65536
                } else {
                    d
                }
            };
            let db = {
                let d = u64::from(self.ocrb.wrapping_sub(self.frc));
                if d == 0 {
                    65536
                } else {
                    d
                }
            };
            let dovf = 65536u64 - cur;
            if ticks >= da {
                self.ftcsr |= Self::FTCSR_OCFA;
            }
            if ticks >= db {
                self.ftcsr |= Self::FTCSR_OCFB;
            }
            if ticks >= dovf {
                self.ftcsr |= Self::FTCSR_OVF;
            }
            self.frc = (cur.wrapping_add(ticks)) as u16;
        } else {
            // Counter clears to 0 on matching OCRA (`FRC == OCRA` -> next count 0, period = OCRA + 1).
            let ocra = u64::from(self.ocra);
            let ocrb = u64::from(self.ocrb);
            let dist_a = if cur < ocra {
                ocra - cur
            } else {
                // Must wrap 0xFFFF -> 0x0000 before reaching OCRA (unless OCRA == 0xFFFF & cur == 0xFFFF).
                (65536 - cur) + ocra
            };
            let dist_a = if dist_a == 0 { 65536 } else { dist_a };

            if ticks < dist_a {
                // Does not reach OCRA yet; simple modulo-65536 advance.
                let db = {
                    let d = u64::from(self.ocrb.wrapping_sub(self.frc));
                    if d == 0 {
                        65536
                    } else {
                        d
                    }
                };
                let dovf = 65536u64 - cur;
                if ticks >= db {
                    self.ftcsr |= Self::FTCSR_OCFB;
                }
                if ticks >= dovf {
                    self.ftcsr |= Self::FTCSR_OVF;
                }
                self.frc = (cur.wrapping_add(ticks)) as u16;
            } else {
                // Reaches OCRA at tick `dist_a` and clears FRC to 0!
                self.ftcsr |= Self::FTCSR_OCFA;
                // Check overflow before reaching OCRA (if cur >= ocra, wrapped 0xFFFF -> 0x0000).
                if cur >= ocra && dist_a >= (65536 - cur) {
                    self.ftcsr |= Self::FTCSR_OVF;
                }
                // Check OCRB hit in the initial segment `(cur, cur + dist_a] mod 65536`.
                let db0 = {
                    let d = u64::from(self.ocrb.wrapping_sub(self.frc));
                    if d == 0 {
                        65536
                    } else {
                        d
                    }
                };
                if db0 <= dist_a {
                    self.ftcsr |= Self::FTCSR_OCFB;
                }

                // Remaining ticks after clearing FRC to 0 at tick `dist_a`.
                // Starting from `FRC == 0`, reaching `OCRA` and clearing back to `0` takes
                // exactly `period = if ocra == 0 { 65536 } else { ocra }` ticks.
                let rem = ticks - dist_a;
                let period = if ocra == 0 { 65536 } else { ocra };
                if rem == 0 {
                    self.frc = 0;
                } else {
                    let full_cycles = rem / period;
                    let tail = rem % period;
                    let db_from_zero = if ocrb == 0 { 65536 } else { ocrb };
                    if full_cycles > 0 {
                        if db_from_zero <= period {
                            self.ftcsr |= Self::FTCSR_OCFB;
                        }
                        if period == 65536 {
                            self.ftcsr |= Self::FTCSR_OVF;
                        }
                    } else if tail > 0 && db_from_zero <= tail {
                        self.ftcsr |= Self::FTCSR_OCFB;
                    }
                    self.frc = tail as u16;
                }
            }
        }
    }

    /// Exact minimum CPU cycles until FRT can raise a NEW unmasked interrupt, or `None`.
    #[inline]
    pub fn cycles_until_next_irq(&self, intc: &IntcState, imask: u8) -> Option<u32> {
        if imask == 15 || intc.frt_priority() <= imask {
            return None;
        }
        let shift = self.prescaler_shift()?;
        let div = 1u64 << shift;
        let cur = u64::from(self.frc);
        let cclra = (self.ftcsr & Self::FTCSR_CCLRA) != 0;

        let mut min_ticks: Option<u64> = None;
        let mut consider_ticks = |t: u64| {
            min_ticks = Some(match min_ticks {
                Some(prev) => prev.min(t),
                None => t,
            });
        };

        if (self.tier & Self::TIER_OCIAE) != 0 && (self.ftcsr & Self::FTCSR_OCFA) == 0 {
            let da = u64::from(self.ocra.wrapping_sub(self.frc));
            consider_ticks(if da == 0 { 65536 } else { da });
        }

        if (self.tier & Self::TIER_OCIBE) != 0 && (self.ftcsr & Self::FTCSR_OCFB) == 0 {
            if !cclra {
                let db = u64::from(self.ocrb.wrapping_sub(self.frc));
                consider_ticks(if db == 0 { 65536 } else { db });
            } else {
                let ocra = u64::from(self.ocra);
                let ocrb = u64::from(self.ocrb);
                let dist_a = if cur < ocra {
                    ocra - cur
                } else {
                    (65536 - cur) + ocra
                };
                let dist_a = if dist_a == 0 { 65536 } else { dist_a };
                let db0 = {
                    let d = u64::from(self.ocrb.wrapping_sub(self.frc));
                    if d == 0 {
                        65536
                    } else {
                        d
                    }
                };
                if db0 <= dist_a {
                    consider_ticks(db0);
                } else if ocrb <= ocra {
                    // Hits OCRB after FRC clears to 0 at tick `dist_a`.
                    consider_ticks(dist_a + ocrb);
                }
            }
        }

        if (self.tier & Self::TIER_OVIE) != 0 && (self.ftcsr & Self::FTCSR_OVF) == 0 {
            let dovf = 65536u64 - cur;
            if !cclra || self.frc >= self.ocra || self.ocra == 0xFFFF {
                consider_ticks(dovf);
            }
        }

        let ticks = min_ticks?;
        let total = ticks
            .saturating_mul(div)
            .saturating_sub(u64::from(self.sub_cycles));
        if total == 0 {
            Some(1)
        } else if total > u64::from(u32::MAX) {
            Some(u32::MAX)
        } else {
            Some(total as u32)
        }
    }
}

// ============================================================================
// WDT — Watchdog / Interval Timer (`0xFFFF_FE80..=0xFFFF_FE83`)
// ============================================================================

/// SH7604 Watchdog / Interval Timer (`WDT`, `0xFFFF_FE80..=0xFFFF_FE83`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WdtState {
    /// Watchdog Timer Control/Status Register (`0xFFFF_FE80` read, reset `0x18`).
    pub wtcsr: u8,
    /// 8-bit Watchdog Timer Counter (`0xFFFF_FE81` read, reset `0x00`).
    pub wtcnt: u8,
    /// Reset Control/Status Register (`0xFFFF_FE83` read, reset `0x1F`).
    pub rstcsr: u8,
    /// Sub-tick CPU cycle accumulator (`0..prescaler`).
    pub sub_cycles: u16,
    /// Latched flag set when watchdog mode (`WT/IT == 1 && RSTE == 1`) overflows.
    pub reset_triggered: bool,
}

impl Default for WdtState {
    fn default() -> Self {
        Self::new()
    }
}

impl WdtState {
    pub const WTCSR_OVF: u8 = 1 << 7;
    pub const WTCSR_WT_IT: u8 = 1 << 6;
    pub const WTCSR_TME: u8 = 1 << 5;
    pub const WTCSR_FIXED_ONES: u8 = 0x18;

    pub const RSTCSR_WOVF: u8 = 1 << 7;
    pub const RSTCSR_RSTE: u8 = 1 << 6;
    pub const RSTCSR_RSTS: u8 = 1 << 5;
    pub const RSTCSR_FIXED_ONES: u8 = 0x1F;

    pub const fn new() -> Self {
        Self {
            wtcsr: Self::WTCSR_FIXED_ONES,
            wtcnt: 0x00,
            rstcsr: Self::RSTCSR_FIXED_ONES,
            sub_cycles: 0,
            reset_triggered: false,
        }
    }

    #[inline(always)]
    pub const fn prescaler_shift(&self) -> u32 {
        match self.wtcsr & 7 {
            0 => 1,  // ÷2
            1 => 6,  // ÷64
            2 => 7,  // ÷128
            3 => 8,  // ÷256
            4 => 9,  // ÷512
            5 => 10, // ÷1024
            6 => 12, // ÷4096
            _ => 13, // ÷8192
        }
    }

    /// 16-bit password-protected write to `0xFFFF_FE80` (`0xA5xx` -> `WTCSR`, `0x5Axx` -> `WTCNT`).
    #[inline]
    pub fn write_wtcsr_or_wtcnt(&mut self, val: u16) {
        let key = (val >> 8) as u8;
        let data = val as u8;
        match key {
            0xA5 => {
                let kept_ovf = self.wtcsr & data & Self::WTCSR_OVF;
                self.wtcsr = (data & 0x67) | kept_ovf | Self::WTCSR_FIXED_ONES;
                if (self.wtcsr & Self::WTCSR_TME) == 0 {
                    self.wtcnt = 0;
                    self.sub_cycles = 0;
                }
            }
            0x5A => {
                self.wtcnt = data;
                self.sub_cycles = 0;
            }
            _ => {}
        }
    }

    /// 16-bit password-protected write to `0xFFFF_FE82` (`0xA5xx` -> clear `WOVF`, `0x5Axx` -> `RSTE`/`RSTS`).
    #[inline]
    pub fn write_rstcsr(&mut self, val: u16) {
        let key = (val >> 8) as u8;
        let data = val as u8;
        match key {
            0xA5 => {
                if (data & Self::RSTCSR_WOVF) == 0 {
                    self.rstcsr &= !Self::RSTCSR_WOVF;
                }
            }
            0x5A => {
                let wovf = self.rstcsr & Self::RSTCSR_WOVF;
                self.rstcsr = wovf | (data & (Self::RSTCSR_RSTE | Self::RSTCSR_RSTS)) | Self::RSTCSR_FIXED_ONES;
            }
            _ => {}
        }
    }

    #[inline(always)]
    pub const fn irq_pending(&self) -> bool {
        (self.wtcsr & Self::WTCSR_WT_IT) == 0 && (self.wtcsr & Self::WTCSR_OVF) != 0
    }

    /// Advance WDT by `cpu_cycles` in O(1) time.
    #[inline]
    pub fn tick(&mut self, cpu_cycles: u32) {
        if (self.wtcsr & Self::WTCSR_TME) == 0 || cpu_cycles == 0 {
            return;
        }
        let shift = self.prescaler_shift();
        let total = u64::from(self.sub_cycles) + u64::from(cpu_cycles);
        let mask = (1u64 << shift) - 1;
        self.sub_cycles = (total & mask) as u16;
        let ticks = total >> shift;
        if ticks == 0 {
            return;
        }

        let cur = u64::from(self.wtcnt);
        let dist_ovf = 256u64 - cur;
        if ticks >= dist_ovf {
            if (self.wtcsr & Self::WTCSR_WT_IT) == 0 {
                self.wtcsr |= Self::WTCSR_OVF;
            } else {
                self.rstcsr |= Self::RSTCSR_WOVF;
                if (self.rstcsr & Self::RSTCSR_RSTE) != 0 {
                    self.reset_triggered = true;
                }
            }
        }
        self.wtcnt = cur.wrapping_add(ticks) as u8;
    }

    /// Exact CPU cycles until WDT Interval Timer overflow IRQ, or `None`.
    #[inline]
    pub fn cycles_until_next_irq(&self, intc: &IntcState, imask: u8) -> Option<u32> {
        if imask == 15
            || (self.wtcsr & Self::WTCSR_TME) == 0
            || (self.wtcsr & Self::WTCSR_WT_IT) != 0
            || (self.wtcsr & Self::WTCSR_OVF) != 0
            || intc.wdt_priority() <= imask
        {
            return None;
        }
        let div = 1u64 << self.prescaler_shift();
        let ticks = 256u64 - u64::from(self.wtcnt);
        let total = ticks
            .saturating_mul(div)
            .saturating_sub(u64::from(self.sub_cycles));
        if total == 0 {
            Some(1)
        } else if total > u64::from(u32::MAX) {
            Some(u32::MAX)
        } else {
            Some(total as u32)
        }
    }
}

// ============================================================================
// SCI — Serial Communication Interface (`0xFFFF_FE00..=0xFFFF_FE05`)
// ============================================================================

/// SH7604 Serial Communication Interface (`SCI`, `0xFFFF_FE00..=0xFFFF_FE05`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SciState {
    pub smr: u8,
    pub brr: u8,
    pub scr: u8,
    pub tdr: u8,
    /// Serial Status Register (`reset = 0x84`: `TDRE | TEND`).
    pub ssr: u8,
    pub rdr: u8,
    pub rx_fifo: [u8; 16],
    pub rx_head: u8,
    pub rx_len: u8,
    pub tx_bytes: u64,
}

impl Default for SciState {
    fn default() -> Self {
        Self::new()
    }
}

impl SciState {
    pub const SCR_TIE: u8 = 1 << 7;
    pub const SCR_RIE: u8 = 1 << 6;
    pub const SCR_TE: u8 = 1 << 5;
    pub const SCR_RE: u8 = 1 << 4;
    pub const SCR_TEIE: u8 = 1 << 2;

    pub const SSR_TDRE: u8 = 1 << 7;
    pub const SSR_RDRF: u8 = 1 << 6;
    pub const SSR_ORER: u8 = 1 << 5;
    pub const SSR_FER: u8 = 1 << 4;
    pub const SSR_PER: u8 = 1 << 3;
    pub const SSR_TEND: u8 = 1 << 2;

    pub const fn new() -> Self {
        Self {
            smr: 0x00,
            brr: 0xFF,
            scr: 0x00,
            tdr: 0xFF,
            ssr: Self::SSR_TDRE | Self::SSR_TEND,
            rdr: 0x00,
            rx_fifo: [0; 16],
            rx_head: 0,
            rx_len: 0,
            tx_bytes: 0,
        }
    }

    /// Push a received serial byte into the SCI receive buffer.
    pub fn push_rx(&mut self, byte: u8) {
        if self.rx_len < 16 {
            let tail = ((self.rx_head as usize) + (self.rx_len as usize)) & 15;
            self.rx_fifo[tail] = byte;
            self.rx_len += 1;
            self.rdr = self.rx_fifo[self.rx_head as usize];
            self.ssr |= Self::SSR_RDRF;
        } else {
            self.ssr |= Self::SSR_ORER;
        }
    }

    /// Read `RDR` (`0xFFFF_FE05`) and advance receive queue.
    pub fn read_rdr(&mut self) -> u8 {
        if self.rx_len == 0 {
            return self.rdr;
        }
        let b = self.rx_fifo[self.rx_head as usize];
        self.rdr = b;
        self.rx_head = (self.rx_head + 1) & 15;
        self.rx_len -= 1;
        if self.rx_len == 0 {
            self.ssr &= !Self::SSR_RDRF;
        } else {
            self.rdr = self.rx_fifo[self.rx_head as usize];
        }
        b
    }

    /// Write `SSR` (`0xFFFF_FE04`): bits 7..3 can only be cleared by writing `0`.
    pub fn write_ssr(&mut self, val: u8) {
        let kept_status = self.ssr & (val & 0xF8);
        self.ssr = kept_status | (self.ssr & Self::SSR_TEND) | (val & 0x03);
        // Immediate TX completion when TDRE was cleared while TE is enabled.
        if (self.scr & Self::SCR_TE) != 0 && (self.ssr & Self::SSR_TDRE) == 0 {
            self.ssr |= Self::SSR_TDRE | Self::SSR_TEND;
        }
    }

    #[inline(always)]
    pub const fn eri_pending(&self) -> bool {
        (self.scr & Self::SCR_RIE) != 0
            && (self.ssr & (Self::SSR_ORER | Self::SSR_FER | Self::SSR_PER)) != 0
    }

    #[inline(always)]
    pub const fn rxi_pending(&self) -> bool {
        (self.scr & Self::SCR_RIE) != 0 && (self.ssr & Self::SSR_RDRF) != 0
    }

    #[inline(always)]
    pub const fn txi_pending(&self) -> bool {
        (self.scr & Self::SCR_TIE) != 0 && (self.ssr & Self::SSR_TDRE) != 0
    }

    #[inline(always)]
    pub const fn tei_pending(&self) -> bool {
        (self.scr & Self::SCR_TEIE) != 0 && (self.ssr & Self::SSR_TEND) != 0
    }
}

// ============================================================================
// INTC — Interrupt Controller (`0xFFFF_FE60..=0xFFFF_FE68`, `0xFFFF_FEE0..=0xFFFF_FEE5`)
// ============================================================================

/// SH7604 Interrupt Controller (`INTC`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IntcState {
    /// Priority Register A (`0xFFFF_FEE0`: DIVU[15:12], DMAC[11:8], WDT/BSC[7:4]).
    pub ipra: u16,
    /// Priority Register B (`0xFFFF_FE60`: SCI[15:12], FRT[11:8]).
    pub iprb: u16,
    /// Vector Register A (`0xFFFF_FE62`: SCI ERI[14:8], SCI RXI[6:0]).
    pub vcra: u16,
    /// Vector Register B (`0xFFFF_FE64`: SCI TXI[14:8], SCI TEI[6:0]).
    pub vcrb: u16,
    /// Vector Register C (`0xFFFF_FE66`: FRT ICI[14:8], FRT OCI[6:0]).
    pub vcrc: u16,
    /// Vector Register D (`0xFFFF_FE68`: FRT OVI[14:8]).
    pub vcrd: u16,
    /// Vector Register WDT (`0xFFFF_FEE4`: WDT ITI[14:8], BSC CMI[6:0]).
    pub vcrwdt: u16,
    /// Interrupt Control Register (`0xFFFF_FEE2`: `NMIL` bit 15, `NMIE` bit 8, `VECMD` bit 0).
    pub icr: u16,
}

impl IntcState {
    /// External interrupt vector mode (`ICR.VECMD`, bit 0: `0` = external fetch, `1` = autovector).
    pub const ICR_VECMD: u16 = 1 << 0;
    /// NMI edge select (`ICR.NMIE`, bit 8).
    pub const ICR_NMIE: u16 = 1 << 8;
    /// NMI input level (`ICR.NMIL`, bit 15, read-only).
    pub const ICR_NMIL: u16 = 1 << 15;

    pub const fn new() -> Self {
        Self {
            ipra: 0,
            iprb: 0,
            vcra: 0,
            vcrb: 0,
            vcrc: 0,
            vcrd: 0,
            vcrwdt: 0,
            icr: 0,
        }
    }

    #[inline(always)]
    pub const fn divu_priority(&self) -> u8 {
        ((self.ipra >> 12) & 0xF) as u8
    }

    #[inline(always)]
    pub const fn dmac_priority(&self) -> u8 {
        ((self.ipra >> 8) & 0xF) as u8
    }

    #[inline(always)]
    pub const fn wdt_priority(&self) -> u8 {
        ((self.ipra >> 4) & 0xF) as u8
    }

    #[inline(always)]
    pub const fn sci_priority(&self) -> u8 {
        ((self.iprb >> 12) & 0xF) as u8
    }

    #[inline(always)]
    pub const fn frt_priority(&self) -> u8 {
        ((self.iprb >> 8) & 0xF) as u8
    }

    /// Compute the SH7604 external IRL autovector number (`64..=71`) for IRL priority `1..=15`.
    #[inline(always)]
    pub const fn irl_autovector(level: u8) -> u8 {
        64 + ((level & 0xF) >> 1)
    }

    /// Resolve the highest-priority pending interrupt across NMI, external IRL,
    /// DIVU, DMAC0/1, WDT, BSC, SCI, and FRT using exact SH7604 tie-breaking order.
    #[inline]
    pub fn highest_pending_irq(
        &self,
        periph: &OnChipPeripherals,
        external_irq: Option<(u8, Option<u8>)>,
        nmi: bool,
    ) -> Option<PendingIrq> {
        if nmi {
            return Some(PendingIrq {
                level: 16,
                vector: vec_num::NMI,
                source: IrqSource::Nmi,
            });
        }

        let mut best: Option<PendingIrq> = None;

        // Strictly `>` preserves SH7604 default tie-break priority order (earlier wins ties!).
        let mut consider = |level: u8, vector: u8, source: IrqSource| {
            if level == 0 {
                return;
            }
            if best.is_none_or(|b| level > b.level) {
                best = Some(PendingIrq {
                    level,
                    vector,
                    source,
                });
            }
        };

        // 1. External IRL (`1..=15`): autovector if `ICR.VECMD == 1` or bus passed `None`.
        if let Some((raw_lvl, opt_vec)) = external_irq {
            let lvl = raw_lvl & 0xF;
            if lvl > 0 {
                let vec = if (self.icr & Self::ICR_VECMD) != 0 {
                    Self::irl_autovector(lvl)
                } else {
                    opt_vec.unwrap_or_else(|| Self::irl_autovector(lvl))
                };
                consider(lvl, vec, IrqSource::ExternalIrl);
            }
        }

        // 2. DIVU overflow interrupt (`OVFI`).
        if periph.divu.irq_pending() {
            consider(self.divu_priority(), periph.divu.vector(), IrqSource::OnChip);
        }

        // 3. DMAC Channel 0 then Channel 1 transfer-end interrupts.
        let dmac_prio = self.dmac_priority();
        if dmac_prio > 0 {
            if periph.dmac.channels[0].irq_pending() {
                consider(dmac_prio, periph.dmac.channels[0].vector(), IrqSource::OnChip);
            }
            if periph.dmac.channels[1].irq_pending() {
                consider(dmac_prio, periph.dmac.channels[1].vector(), IrqSource::OnChip);
            }
        }

        // 4. WDT interval timer (`ITI`) and BSC refresh compare-match (`CMI`).
        let wdt_prio = self.wdt_priority();
        if wdt_prio > 0 {
            if periph.wdt.irq_pending() {
                consider(wdt_prio, ((self.vcrwdt >> 8) & 0x7F) as u8, IrqSource::OnChip);
            }
            if periph.bsc.cmi_pending() {
                consider(wdt_prio, (self.vcrwdt & 0x7F) as u8, IrqSource::OnChip);
            }
        }

        // 5. SCI (`ERI`, `RXI`, `TXI`, `TEI`).
        let sci_prio = self.sci_priority();
        if sci_prio > 0 {
            if periph.sci.eri_pending() {
                consider(sci_prio, ((self.vcra >> 8) & 0x7F) as u8, IrqSource::OnChip);
            }
            if periph.sci.rxi_pending() {
                consider(sci_prio, (self.vcra & 0x7F) as u8, IrqSource::OnChip);
            }
            if periph.sci.txi_pending() {
                consider(sci_prio, ((self.vcrb >> 8) & 0x7F) as u8, IrqSource::OnChip);
            }
            if periph.sci.tei_pending() {
                consider(sci_prio, (self.vcrb & 0x7F) as u8, IrqSource::OnChip);
            }
        }

        // 6. FRT (`ICI`, `OCI`, `OVI`).
        let frt_prio = self.frt_priority();
        if frt_prio > 0 {
            if periph.frt.ici_pending() {
                consider(frt_prio, ((self.vcrc >> 8) & 0x7F) as u8, IrqSource::OnChip);
            }
            if periph.frt.oci_pending() {
                consider(frt_prio, (self.vcrc & 0x7F) as u8, IrqSource::OnChip);
            }
            if periph.frt.ovi_pending() {
                consider(frt_prio, ((self.vcrd >> 8) & 0x7F) as u8, IrqSource::OnChip);
            }
        }

        best
    }
}

// ============================================================================
// BSC — Bus State Controller (`0xFFFF_FFE0..=0xFFFF_FFFF`) & SBYCR (`0xFFFF_FE91`)
// ============================================================================

/// SH7604 Bus State Controller (`BSC`, `0xFFFF_FFE0..=0xFFFF_FFFF`) & Standby Control.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BscState {
    /// Bus Control Register 1 (`0xFFFF_FFE0`; bit 15 = `0` Master / `1` Slave strapping).
    pub bcr1: u16,
    /// Bus Control Register 2 (`0xFFFF_FFE4`, reset `0x00FC`).
    pub bcr2: u16,
    /// Wait Control Register (`0xFFFF_FFE8`, reset `0xAAFF`).
    pub wcr: u16,
    /// Individual Memory Control Register (`0xFFFF_FFEC`, reset `0x0000`).
    pub mcr: u16,
    /// Refresh Timer Control/Status Register (`0xFFFF_FFF0`, reset `0x0000`).
    pub rtcsr: u16,
    /// Refresh Timer Counter (`0xFFFF_FFF4`, reset `0x0000`).
    pub rtcnt: u16,
    /// Refresh Time Constant Register (`0xFFFF_FFF8`, reset `0x0000`).
    pub rtcor: u16,
    /// Standby Control Register (`0xFFFF_FE91`, reset `0x00`).
    pub sbycr: u8,
    /// Hardware Master/Slave pin strapping (`false` = Master, `true` = Slave).
    pub is_slave: bool,
}

impl Default for BscState {
    fn default() -> Self {
        Self::new(false)
    }
}

impl BscState {
    pub const BCR1_MASTER_BIT: u16 = 1 << 15;
    pub const RTCSR_CMF: u16 = 1 << 7;
    pub const RTCSR_CMIE: u16 = 1 << 6;

    pub const fn new(is_slave: bool) -> Self {
        let bcr1 = if is_slave { 0x83F0 } else { 0x03F0 };
        Self {
            bcr1,
            bcr2: 0x00FC,
            wcr: 0xAAFF,
            mcr: 0x0000,
            rtcsr: 0x0000,
            rtcnt: 0x0000,
            rtcor: 0x0000,
            sbycr: 0x00,
            is_slave,
        }
    }

    #[inline(always)]
    pub const fn read_bcr1(&self) -> u32 {
        let val = (self.bcr1 & !Self::BCR1_MASTER_BIT)
            | if self.is_slave {
                Self::BCR1_MASTER_BIT
            } else {
                0
            };
        val as u32
    }

    #[inline]
    pub fn write_bcr1(&mut self, val: u32) {
        self.bcr1 = ((val as u16) & !Self::BCR1_MASTER_BIT)
            | if self.is_slave {
                Self::BCR1_MASTER_BIT
            } else {
                0
            };
    }

    #[inline(always)]
    pub const fn cmi_pending(&self) -> bool {
        (self.rtcsr & (Self::RTCSR_CMF | Self::RTCSR_CMIE)) == (Self::RTCSR_CMF | Self::RTCSR_CMIE)
    }
}

// ============================================================================
// Unified SH7604 On-Chip Peripheral Container
// ============================================================================

/// Complete SH7604 on-chip peripheral block (`DIVU`, `DMAC`, `FRT`, `WDT`, `SCI`, `INTC`, `BSC`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OnChipPeripherals {
    pub divu: DivuState,
    pub dmac: DmacState,
    pub frt: FrtState,
    pub wdt: WdtState,
    pub sci: SciState,
    pub intc: IntcState,
    pub bsc: BscState,
}

impl OnChipPeripherals {
    pub const fn new(is_slave: bool) -> Self {
        Self {
            divu: DivuState::new(),
            dmac: DmacState::new(),
            frt: FrtState::new(),
            wdt: WdtState::new(),
            sci: SciState::new(),
            intc: IntcState::new(),
            bsc: BscState::new(is_slave),
        }
    }

    /// Advance all ticking SH7604 timers (`FRT` and `WDT`) by `cpu_cycles` in O(1).
    #[inline(always)]
    pub fn tick(&mut self, cpu_cycles: u32) {
        self.frt.tick(cpu_cycles);
        self.wdt.tick(cpu_cycles);
    }

    /// Minimum CPU cycles until either `FRT` or `WDT` can raise an unmasked interrupt.
    #[inline]
    pub fn cycles_until_timer_irq(&self, imask: u8) -> Option<u32> {
        let frt_c = self.frt.cycles_until_next_irq(&self.intc, imask);
        let wdt_c = self.wdt.cycles_until_next_irq(&self.intc, imask);
        match (frt_c, wdt_c) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }
}
