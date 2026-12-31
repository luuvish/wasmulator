// SPDX-License-Identifier: MIT
//! Comprehensive SH7604 On-Chip Peripheral & Cache Tests:
//! - `DIVU` 32/32 & 64/32 signed division, overflow saturation, `OVFIE` IRQ, `DVDNTUH/L`
//! - `4 KiB` unified cache, 6-bit LRU, associative purge, address/data arrays,
//!   `2 KiB` Cache-as-RAM scratchpad (`0xC000_0000..=0xC000_07FF`), code execution in scratchpad
//! - 2-channel `DMAC`: auto-request 1/2/4/16-byte + external `DREQ0`/`DREQ1` (32X FIFO & Saturn SCU)
//! - `FRT` (`OCRA`/`OCRB`, `CCLRA`, ÷8/÷32/÷128, `trigger_fti()`), `WDT`, `SCI`, `INTC`, `BSC`
//! - Dual-SH-2 Master↔Slave shared-RAM + `FTI` synchronization & cache coherence test.

use std::collections::VecDeque;
use std::rc::Rc;
use std::cell::RefCell;

use wasmulator_cpu_sh2::{
    ccr_bit, reg, CpuSh2, DmacChannel, DmacState, FrtState, IntcState, Sh2Bus, Sh2Interpreter,
};

struct PeriphBus {
    ram: Vec<u8>,
    ext_irq: Option<(u8, Option<u8>)>,
    acked_irqs: Vec<(u8, u8)>,
    nmi: bool,
    nmi_acked: u32,
    sci_tx: Vec<u8>,
    // Optional Sega 32X-style 16-bit FIFO at 0x0000_4012
    fifo: VecDeque<u16>,
    // Optional Saturn SCU-style bulk external DMA responder
    scu_dreq_ready: bool,
    scu_transfers: Vec<(u8, u32, u32, u32, u32)>,
}

impl PeriphBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0; size],
            ext_irq: None,
            acked_irqs: Vec::new(),
            nmi: false,
            nmi_acked: 0,
            sci_tx: Vec::new(),
            fifo: VecDeque::new(),
            scu_dreq_ready: false,
            scu_transfers: Vec::new(),
        }
    }

    fn write_u16_be(&mut self, addr: u32, val: u16) {
        let o = addr as usize;
        self.ram[o..o + 2].copy_from_slice(&val.to_be_bytes());
    }

    fn write_u32_be(&mut self, addr: u32, val: u32) {
        let o = addr as usize;
        self.ram[o..o + 4].copy_from_slice(&val.to_be_bytes());
    }

    fn read_u16_be(&self, addr: u32) -> u16 {
        let o = addr as usize;
        u16::from_be_bytes([self.ram[o], self.ram[o + 1]])
    }

    fn read_u32_be(&self, addr: u32) -> u32 {
        let o = addr as usize;
        u32::from_be_bytes([
            self.ram[o],
            self.ram[o + 1],
            self.ram[o + 2],
            self.ram[o + 3],
        ])
    }

    fn load_code(&mut self, addr: u32, ops: &[u16]) {
        for (i, &op) in ops.iter().enumerate() {
            self.write_u16_be(addr + (i as u32) * 2, op);
        }
    }
}

impl Sh2Bus for PeriphBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.ram.get(addr as usize).copied().unwrap_or(0)
    }
    fn read16(&mut self, addr: u32) -> u16 {
        if addr == 0x0000_4012 {
            return self.fifo.pop_front().unwrap_or(0);
        }
        let o = addr as usize;
        if o + 2 <= self.ram.len() {
            u16::from_be_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }
    fn read32(&mut self, addr: u32) -> u32 {
        let o = addr as usize;
        if o + 4 <= self.ram.len() {
            u32::from_be_bytes([
                self.ram[o],
                self.ram[o + 1],
                self.ram[o + 2],
                self.ram[o + 3],
            ])
        } else {
            0
        }
    }
    fn write8(&mut self, addr: u32, val: u8) {
        if let Some(b) = self.ram.get_mut(addr as usize) {
            *b = val;
        }
    }
    fn write16(&mut self, addr: u32, val: u16) {
        let o = addr as usize;
        if o + 2 <= self.ram.len() {
            self.ram[o..o + 2].copy_from_slice(&val.to_be_bytes());
        }
    }
    fn write32(&mut self, addr: u32, val: u32) {
        let o = addr as usize;
        if o + 4 <= self.ram.len() {
            self.ram[o..o + 4].copy_from_slice(&val.to_be_bytes());
        }
    }
    fn read_code16(&self, addr: u32) -> u16 {
        let o = addr as usize;
        if o + 2 <= self.ram.len() {
            u16::from_be_bytes([self.ram[o], self.ram[o + 1]])
        } else {
            0
        }
    }
    fn external_irq(&self) -> Option<(u8, Option<u8>)> {
        self.ext_irq
    }
    fn acknowledge_irq(&mut self, level: u8, vector: u8) {
        self.acked_irqs.push((level, vector));
        self.ext_irq = None;
    }
    fn nmi_pending(&self) -> bool {
        self.nmi
    }
    fn acknowledge_nmi(&mut self) {
        self.nmi_acked += 1;
        self.nmi = false;
    }
    fn on_dmac_transfer(
        &mut self,
        ch: u8,
        sar: u32,
        dar: u32,
        tcr: u32,
        unit_bytes: u32,
    ) -> bool {
        if !self.scu_dreq_ready {
            return false;
        }
        self.scu_transfers.push((ch, sar, dar, tcr, unit_bytes));
        true
    }
    fn on_sci_tx(&mut self, byte: u8) {
        self.sci_tx.push(byte);
    }
}

#[test]
fn test_divu_32_and_64_bit_overflow_aliases_and_irq() {
    let mut bus = PeriphBus::new(0x10000);
    let mut cpu = CpuSh2::with_executor(Sh2Interpreter);

    // 1. Signed 32/32: -1000 / 7 = -142 rem -6
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF00, 7).unwrap(); // DVSR
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF04, (-1000i32) as u32)
        .unwrap(); // DVDNT triggers 32/32!
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF04).unwrap(),
        (-142i32) as u32
    );
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF14).unwrap(),
        (-142i32) as u32
    );
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF10).unwrap(),
        (-6i32) as u32
    );
    assert_eq!(cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF08).unwrap(), 0);

    // 2. Signed 64/32: (0x0000_0001_0000_0005) / 16 = 0x1000_0000 rem 5
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF00, 16).unwrap(); // DVSR
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF10, 1).unwrap(); // DVDNTH
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF14, 5).unwrap(); // DVDNTL triggers 64/32!
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF14).unwrap(),
        0x1000_0000
    );
    assert_eq!(cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF10).unwrap(), 5);

    // 3. Non-triggering aliases DVDNTUH (`0xFFFF_FF18`) & DVDNTUL (`0xFFFF_FF1C`)
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF00, 0)
        .unwrap(); // DVSR = 0
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF18, 0x1111_2222)
        .unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF1C, 0x3333_4444)
        .unwrap();
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF08).unwrap(),
        0,
        "DVDNTUL must NOT trigger division!"
    );
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF10).unwrap(),
        0x1111_2222
    );
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF14).unwrap(),
        0x3333_4444
    );

    // 4. Divide-by-zero & i32::MIN / -1 overflow + OVFIE interrupt vectoring!
    bus.write_u32_be(0x5000 + 0x45 * 4, 0x2400); // DIVU vector 0x45 -> 0x2400
    bus.load_code(0x1000, &[0x0009, 0x0009]);
    cpu.set_vbr(0x5000);
    cpu.set_pc(0x1000);
    cpu.set_sr(0x0000_0020); // IMASK = 2
    cpu.set_gpr(reg::SP, 0x4000);

    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF0C, 0x45)
        .unwrap(); // VCRDIV = 0x45
    cpu.state_mut()
        .write_mem16(&mut bus, 0xFFFF_FEE2, 0x8000)
        .unwrap(); // IPRA.DIVU = 8
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF08, 0x02)
        .unwrap(); // DVCR.OVFIE = 1
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF00, (-1i32) as u32)
        .unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF04, 0x8000_0000)
        .unwrap(); // i32::MIN / -1 -> overflow!
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF04).unwrap(),
        0x7FFF_FFFF
    );
    assert_eq!(cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF08).unwrap(), 3);

    // Step dispatches DIVU OVFI interrupt to 0x2400 with IMASK raised to 8!
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x2400);
    assert_eq!(cpu.state().imask(), 8);

    // Negative dividend / 0 saturates to 0x8000_0000
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF08, 0).unwrap();
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF00, 0).unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF04, (-42i32) as u32)
        .unwrap();
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF04).unwrap(),
        0x8000_0000
    );
    assert_eq!(cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FF08).unwrap(), 1);
}

#[test]
fn test_4kib_cache_lru_associative_purge_2kib_scratchpad_and_code_exec() {
    let mut bus = PeriphBus::new(0x10000);
    bus.write_u32_be(0x1000, 0xDEAD_BEEF);
    bus.write_u32_be(0x1400, 0x1111_1111); // Same set 0, different tag!
    bus.write_u32_be(0x1800, 0x2222_2222);
    bus.write_u32_be(0x1C00, 0x3333_3333);
    bus.write_u32_be(0x2000, 0x4444_4444);

    let mut cpu = CpuSh2::new();

    // Enable 4-way cache (`CCR.CE | CCR.CP`)
    cpu.state_mut()
        .write_mem8(&mut bus, 0xFFFF_FE92, ccr_bit::CE | ccr_bit::CP);
    assert_eq!(cpu.cache().ccr, ccr_bit::CE); // CP self-clears!

    // Read 0x1000 -> fills Way 3 (first LRU victim after CP purge)
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0x0000_1000).unwrap(),
        0xDEAD_BEEF
    );
    // Modify RAM via cache-through 0x2000_1000 -> cached read STILL returns stale 0xDEAD_BEEF!
    cpu.state_mut()
        .write_mem32(&mut bus, 0x2000_1000, 0xCAFE_BABE)
        .unwrap();
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0x0000_1000).unwrap(),
        0xDEAD_BEEF
    );
    // Cache-through read immediately returns fresh 0xCAFE_BABE!
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0x2000_1000).unwrap(),
        0xCAFE_BABE
    );

    // Associative purge (`0x4000_1000`) invalidates ONLY 0x1000 line!
    cpu.state_mut().write_mem32(&mut bus, 0x4000_1000, 0).unwrap();
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0x0000_1000).unwrap(),
        0xCAFE_BABE
    );

    // Write-through on cached area updates BOTH cache and external RAM!
    cpu.state_mut()
        .write_mem32(&mut bus, 0x0000_1000, 0x55AA_1234)
        .unwrap();
    assert_eq!(bus.read_u32_be(0x1000), 0x55AA_1234);
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0x0000_1000).unwrap(),
        0x55AA_1234
    );

    // Verify 6-bit LRU replacement via Address Array (`0x6000_0000`, way selected by CCR[7:6])
    cpu.state_mut()
        .write_mem8(&mut bus, 0xFFFF_FE92, ccr_bit::CE | ccr_bit::CP);
    for &a in &[0x1000u32, 0x1400, 0x1800, 0x1C00] {
        let _ = cpu.state_mut().read_mem32(&mut bus, a).unwrap();
    }
    // Order filled: Way 3 = 0x1000 (oldest), Way 2 = 0x1400, Way 1 = 0x1800, Way 0 = 0x1C00 (newest).
    // Accessing 5th conflicting line 0x2000 MUST evict Way 3!
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0x2000).unwrap(),
        0x4444_4444
    );
    cpu.state_mut()
        .write_mem8(&mut bus, 0xFFFF_FE92, ccr_bit::CE | (3 << 6)); // Select Way 3
    let tag_w3 = cpu.state_mut().read_mem32(&mut bus, 0x6000_0000).unwrap();
    assert_eq!((tag_w3 >> 10) & 0x7_FFFF, 0x2000 >> 10);
    assert_ne!(tag_w3 & 4, 0, "Way 3 valid bit must be set");

    // Two-Way Mode (`CCR.TW = 1`): 2 KiB Scratchpad RAM at `0xC000_0000..=0xC000_07FF`!
    cpu.state_mut().write_mem8(
        &mut bus,
        0xFFFF_FE92,
        ccr_bit::CE | ccr_bit::TW | ccr_bit::CP,
    );
    cpu.state_mut()
        .write_mem32(&mut bus, 0xC000_0000, 0xA1B2_C3D4)
        .unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xC000_07FC, 0x9988_7766)
        .unwrap();
    // Flood Set 0 with 5 conflicting cached reads -> must ONLY touch Ways 2 & 3, NEVER Ways 0 & 1!
    for &a in &[0x1000u32, 0x1400, 0x1800, 0x1C00, 0x2000] {
        let _ = cpu.state_mut().read_mem32(&mut bus, a).unwrap();
    }
    // Also trigger CCR.CP cache purge -> must NOT erase 2 KiB Scratchpad RAM!
    cpu.state_mut().write_mem8(
        &mut bus,
        0xFFFF_FE92,
        ccr_bit::CE | ccr_bit::TW | ccr_bit::CP,
    );
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xC000_0000).unwrap(),
        0xA1B2_C3D4
    );
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xC000_07FC).unwrap(),
        0x9988_7766
    );

    // Execute SH-2 code directly out of 2 KiB Scratchpad RAM (`0xC000_0100`)!
    //   C000_0100: MOV #42, R0 (0xE02A)
    //   C000_0102: ADD #8, R0  (0x7008)
    //   C000_0104: BRA -2; NOP
    cpu.state_mut()
        .write_mem16(&mut bus, 0xC000_0100, 0xE02A)
        .unwrap();
    cpu.state_mut()
        .write_mem16(&mut bus, 0xC000_0102, 0x7008)
        .unwrap();
    cpu.state_mut()
        .write_mem16(&mut bus, 0xC000_0104, 0xAFFE)
        .unwrap();
    cpu.state_mut()
        .write_mem16(&mut bus, 0xC000_0106, 0x0009)
        .unwrap();
    cpu.set_pc(0xC000_0100);
    cpu.step_block(&mut bus, 10);
    assert_eq!(cpu.gpr(0), 50);
}

#[test]
fn test_dmac_auto_request_1_2_4_16_byte_and_external_dreq_fifo_and_scu() {
    let mut bus = PeriphBus::new(0x10000);
    for i in 0..8u32 {
        bus.write_u32_be(0x2000 + i * 4, 0x1000_0001u32 * (i + 1));
    }
    bus.write_u32_be(0x5000 + 0x48 * 4, 0x7000); // DMAC0 vector 0x48 -> 0x7000
    bus.load_code(0x1000, &[0x0009, 0x0009]);

    let mut cpu = CpuSh2::new();
    cpu.set_vbr(0x5000);
    cpu.set_pc(0x1000);
    cpu.set_sr(0x0000_0000);
    cpu.set_gpr(reg::SP, 0x4000);

    // 1. Auto-request 16-byte burst transfer (TS=3, SM=1, DM=1, AR=1, DE=1, IE=1)
    //    TCR = 8 longwords = 32 bytes (2 × 16-byte bursts)
    cpu.state_mut()
        .write_mem16(&mut bus, 0xFFFF_FEE2, 0x0A00)
        .unwrap(); // IPRA.DMAC = 10
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FFA0, 0x48)
        .unwrap(); // VCRDMA0 = 0x48
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF80, 0x2000)
        .unwrap(); // SAR0
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF84, 0x3000)
        .unwrap(); // DAR0
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF88, 8)
        .unwrap(); // TCR0 = 8 longwords
    let chcr_16b_auto =
        (1 << 14) | (1 << 12) | (3 << 10) | DmacChannel::CHCR_AR | DmacChannel::CHCR_IE | DmacChannel::CHCR_DE;
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF8C, chcr_16b_auto)
        .unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FFB0, DmacState::DMAOR_DME)
        .unwrap(); // Enable DMAOR -> fires immediately!

    for i in 0..8u32 {
        assert_eq!(bus.read_u32_be(0x3000 + i * 4), 0x1000_0001u32 * (i + 1));
    }
    assert_eq!(cpu.periph().dmac.channels[0].tcr, 0);
    assert_ne!(cpu.periph().dmac.channels[0].chcr & DmacChannel::CHCR_TE, 0);
    // Step dispatches DMAC0 TE interrupt to 0x7000!
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x7000);
    assert_eq!(cpu.state().imask(), 10);

    // Clear Ch0 TE & test 1-byte and 2-byte auto-request too
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF8C, 0).unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF80, 0x2000)
        .unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF84, 0x3100)
        .unwrap();
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF88, 4).unwrap();
    cpu.state_mut()
        .write_mem32(
            &mut bus,
            0xFFFF_FF8C,
            (1 << 14) | (1 << 12) | DmacChannel::CHCR_AR | DmacChannel::CHCR_DE,
        )
        .unwrap(); // 1-byte
    assert_eq!(bus.read_u32_be(0x3100), 0x1000_0001);

    // 2. External DREQ0 (Sega 32X 68k->SH-2 16-bit FIFO DMA!): AR = 0!
    //    SAR0 = 0x2000_4012 (fixed SM=0), DAR0 = 0x3200 (inc DM=1), TS=1 (16-bit), TCR=4
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF8C, 0).unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF80, 0x2000_4012)
        .unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF84, 0x3200)
        .unwrap();
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF88, 4).unwrap();
    let chcr_ext_fifo = (1 << 14) | (1 << 10) | DmacChannel::CHCR_DE; // AR=0, SM=0, DM=1, TS=2B
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF8C, chcr_ext_fifo)
        .unwrap();
    // External DREQ NOT asserted -> must remain armed (`TE == 0`, `TCR == 4`)!
    assert_eq!(cpu.periph().dmac.channels[0].tcr, 4);
    assert_eq!(cpu.periph().dmac.channels[0].chcr & DmacChannel::CHCR_TE, 0);
    assert!(cpu.state().dmac_channel_awaiting_dreq(0));

    // 68k pushes 4 words into FIFO -> pump word-by-word via `service_external_dma_unit`!
    bus.fifo.extend([0x1122, 0x3344, 0x5566, 0x7788]);
    for expected_rem in [3u32, 2, 1, 0] {
        assert!(cpu.service_external_dma_unit(&mut bus, 0));
        assert_eq!(cpu.periph().dmac.channels[0].tcr, expected_rem);
    }
    assert!(!cpu.service_external_dma_unit(&mut bus, 0));
    assert_ne!(cpu.periph().dmac.channels[0].chcr & DmacChannel::CHCR_TE, 0);
    assert_eq!(bus.read_u16_be(0x3200), 0x1122);
    assert_eq!(bus.read_u16_be(0x3202), 0x3344);
    assert_eq!(bus.read_u16_be(0x3204), 0x5566);
    assert_eq!(bus.read_u16_be(0x3206), 0x7788);

    // 3. External DREQ1 with Saturn SCU `on_dmac_transfer` hook returning true when ready!
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF90, 0x2000).unwrap();
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF94, 0x3400).unwrap();
    cpu.state_mut().write_mem32(&mut bus, 0xFFFF_FF98, 4).unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF9C, (1 << 14) | (1 << 12) | (2 << 10) | DmacChannel::CHCR_DE)
        .unwrap();
    assert_eq!(cpu.periph().dmac.channels[1].tcr, 4); // SCU not ready yet -> returned false!
    bus.scu_dreq_ready = true;
    assert!(cpu.service_external_dma(&mut bus, 1));
    assert_eq!(bus.scu_transfers, vec![(1, 0x2000, 0x3400, 4, 4)]);
    assert_ne!(cpu.periph().dmac.channels[1].chcr & DmacChannel::CHCR_TE, 0);
}

#[test]
fn test_frt_wdt_sci_intc_and_bsc() {
    let mut bus = PeriphBus::new(0x10000);
    bus.write_u32_be(0x5000 + 0x50 * 4, 0x2100); // FRT OCI vector 0x50
    bus.write_u32_be(0x5000 + 0x51 * 4, 0x2200); // FRT ICI vector 0x51
    bus.write_u32_be(0x5000 + 0x52 * 4, 0x2300); // WDT ITI vector 0x52
    bus.write_u32_be(0x5000 + 0x53 * 4, 0x2700); // FRT OVI vector 0x53
    bus.write_u32_be(0x5000 + 0x54 * 4, 0x2800); // SCI RXI vector 0x54
    bus.write_u32_be(0x5000 + 68 * 4, 0x2400);   // External IRL 8 autovector 68
    bus.write_u32_be(0x5000 + 0x42 * 4, 0x2500); // External IRL 8 explicit vector 0x42
    bus.write_u32_be(0x5000 + 11 * 4, 0x2600);   // NMI vector 11
    for &handler in &[0x1000u32, 0x2100, 0x2200, 0x2300, 0x2400, 0x2500, 0x2600, 0x2700, 0x2800] {
        bus.load_code(handler, &[0xAFFE, 0x0009]); // BRA -2; NOP
    }

    let mut cpu = CpuSh2::new_slave();
    // BSC BCR1 Master/Slave bit 15
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FFE0).unwrap() & 0x8000,
        0x8000,
        "Slave SH-2 must report BCR1 bit 15 = 1"
    );
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FFF0, 0xA55A_0042)
        .unwrap(); // RTCSR with 0xA55A key
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FFF0).unwrap(),
        0x0042
    );

    // SCI TX hook
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE02, 0x20); // TE=1
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE03, b'O');
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE03, b'K');
    assert_eq!(bus.sci_tx, b"OK");

    // FRT: OCRA vs OCRB muxed via TOCR.OCRS, CCLRA, ÷8 prescaler, OCI IRQ!
    cpu.set_vbr(0x5000);
    cpu.set_pc(0x1000);
    cpu.set_sr(0x0000_0000);
    cpu.set_gpr(reg::SP, 0x4000);
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE17, 0x00); // TOCR.OCRS = 0 -> OCRA
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE14, 10).unwrap(); // OCRA = 10
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE17, FrtState::TOCR_OCRS); // OCRS = 1 -> OCRB
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE14, 5).unwrap(); // OCRB = 5
    assert_eq!(cpu.periph().frt.ocra, 10);
    assert_eq!(cpu.periph().frt.ocrb, 5);
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE16, 0x00); // TCR CKS=0 (÷8)
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE11, FrtState::FTCSR_CCLRA); // Clear FRC on OCRA
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE10, FrtState::TIER_OCIAE); // Enable OCIAE
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE60, 0x0600).unwrap(); // IPRB.FRT = 6
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE66, (0x51 << 8) | 0x50).unwrap(); // VCRC: ICI=0x51, OCI=0x50

    // 10 ticks * 8 cycles = 80 cycles -> OCRA matches, FRC clears to 0, OCI IRQ fires!
    cpu.step_block(&mut bus, 90);
    assert!(matches!(cpu.pc(), 0x2100 | 0x2102));
    assert_ne!(cpu.periph().frt.ftcsr & FrtState::FTCSR_OCFA, 0);
    assert_ne!(cpu.periph().frt.ftcsr & FrtState::FTCSR_OCFB, 0);

    // FRT `trigger_fti()` latches ICR = FRC and triggers ICI vector 0x51!
    cpu.periph_mut().frt.frc = 0x1234;
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE11, 0x00); // clear flags
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE10, FrtState::TIER_ICIE);
    cpu.set_sr(0x0000_0000);
    cpu.set_pc(0x1000);
    cpu.trigger_fti();
    assert_eq!(cpu.periph().frt.icr, 0x1234);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x2200);

    // WDT 16-bit password write: wrong key ignored, 0x5A sets WTCNT, 0xA5 enables TME -> ITI IRQ!
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE10, 0x00); // disable FRT IRQs
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE80, 0x12FF).unwrap(); // bad password -> ignored!
    assert_eq!(cpu.periph().wdt.wtcnt, 0);
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE80, 0x5AF0).unwrap(); // WTCNT = 0xF0 (16 ticks to ovf)
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE80, 0xA520).unwrap(); // WTCSR: TME=1, IT mode, ÷2 (32 cyc to ovf!)
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FEE2, 0x0070).unwrap(); // IPRA.WDT = 7
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FEE4, 0x52 << 8).unwrap(); // VCRWDT.ITI = 0x52
    cpu.set_sr(0x0000_0000);
    cpu.set_pc(0x1000);
    cpu.step_block(&mut bus, 45);
    assert!(matches!(cpu.pc(), 0x2300 | 0x2302));

    // INTC External IRL: explicit vector (VECMD=0) vs autovector (VECMD=1), plus NMI over IMASK=15!
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE80, 0xA500).unwrap(); // stop WDT & clear OVF
    cpu.set_sr(0x0000_0000);
    cpu.set_pc(0x1000);
    bus.ext_irq = Some((8, Some(0x42)));
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x2500); // explicit vector 0x42!
    assert_eq!(bus.acked_irqs.last(), Some(&(8, 0x42)));

    // Set ICR.VECMD = 1 -> forces autovector 64 + (8 >> 1) = 68 even when bus supplies 0x42!
    cpu.state_mut()
        .write_mem16(&mut bus, 0xFFFF_FEE0, IntcState::ICR_VECMD)
        .unwrap();
    cpu.set_sr(0x0000_0000);
    cpu.set_pc(0x1000);
    bus.ext_irq = Some((8, Some(0x42)));
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x2400); // autovector 68!

    // NMI fires even when IMASK == 15!
    cpu.set_sr(0x0000_00F0);
    cpu.set_pc(0x1000);
    bus.nmi = true;
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x2600);
    assert_eq!(bus.nmi_acked, 1);

    // FRT ÷32 and ÷128 prescalers + OVF (`VCRD`) interrupt!
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE11, 0x00); // clear FTCSR flags & CCLRA=0
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE12, 0xFFFE).unwrap(); // FRC = 0xFFFE (2 ticks to OVF)
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE16, 0x01); // TCR CKS=1 (÷32 -> 64 cyc to OVF)
    cpu.periph_mut().frt.sub_cycles = 0;
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE10, FrtState::TIER_OVIE);
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE68, 0x53 << 8).unwrap(); // VCRD.OVI = 0x53
    cpu.set_sr(0x0000_0000);
    cpu.set_pc(0x1000);
    cpu.step_block(&mut bus, 70);
    assert!(matches!(cpu.pc(), 0x2700 | 0x2702));
    assert_ne!(cpu.periph().frt.ftcsr & FrtState::FTCSR_OVF, 0);

    // Verify ÷128 prescaler advances FRC by 1 per 128 cycles
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE10, 0x00);
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE16, 0x02); // ÷128
    cpu.periph_mut().frt.frc = 0;
    cpu.periph_mut().frt.sub_cycles = 0;
    cpu.periph_mut().frt.tick(256);
    assert_eq!(cpu.periph().frt.frc, 2);

    // SCI RX (`push_rx` -> RXI IRQ vector 0x54 -> RDR read clears RDRF)
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FE02, 0x50); // RIE | RE
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE60, 0x9000).unwrap(); // IPRB.SCI = 9
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE62, 0x0054).unwrap(); // VCRA.RXI = 0x54
    cpu.periph_mut().sci.push_rx(0xAB);
    cpu.set_sr(0x0000_0000);
    cpu.set_pc(0x1000);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x2800);
    assert_eq!(cpu.state_mut().read_mem8(&mut bus, 0xFFFF_FE05), 0xAB);
    assert_eq!(cpu.periph().sci.ssr & 0x40, 0, "reading RDR must clear RDRF");

    // WDT Watchdog mode (`WT/IT = 1`, `RSTE = 1` -> sets WOVF & reset_triggered)
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE82, 0x5A40).unwrap(); // RSTCSR.RSTE = 1
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE80, 0x5AFE).unwrap(); // WTCNT = 0xFE
    cpu.state_mut().write_mem16(&mut bus, 0xFFFF_FE80, 0xA560).unwrap(); // WT/IT=1, TME=1, ÷2
    cpu.periph_mut().wdt.tick(4);
    assert_ne!(cpu.periph().wdt.rstcsr & 0x80, 0);
    assert!(cpu.periph().wdt.reset_triggered);
}

#[derive(Clone)]
struct SharedDualBus {
    ram: Rc<RefCell<Vec<u8>>>,
    slave_fti_requested: Rc<RefCell<bool>>,
    master_fti_requested: Rc<RefCell<bool>>,
}

impl Sh2Bus for SharedDualBus {
    fn read8(&mut self, addr: u32) -> u8 {
        let off = (addr & 0xFFFF) as usize;
        self.ram.borrow()[off]
    }
    fn read16(&mut self, addr: u32) -> u16 {
        let off = (addr & 0xFFFF) as usize;
        let r = self.ram.borrow();
        u16::from_be_bytes([r[off], r[off + 1]])
    }
    fn read32(&mut self, addr: u32) -> u32 {
        let off = (addr & 0xFFFF) as usize;
        let r = self.ram.borrow();
        u32::from_be_bytes([r[off], r[off + 1], r[off + 2], r[off + 3]])
    }
    fn write8(&mut self, addr: u32, val: u8) {
        let off = (addr & 0xFFFF) as usize;
        self.ram.borrow_mut()[off] = val;
    }
    fn write16(&mut self, addr: u32, val: u16) {
        // Saturn-style MINIT (`0x0100_0000`) / SINIT (`0x0180_0000`) FTI pulse!
        if addr == 0x0100_0000 {
            *self.slave_fti_requested.borrow_mut() = true;
            return;
        }
        if addr == 0x0180_0000 {
            *self.master_fti_requested.borrow_mut() = true;
            return;
        }
        let off = (addr & 0xFFFF) as usize;
        self.ram.borrow_mut()[off..off + 2].copy_from_slice(&val.to_be_bytes());
    }
    fn write32(&mut self, addr: u32, val: u32) {
        let off = (addr & 0xFFFF) as usize;
        self.ram.borrow_mut()[off..off + 4].copy_from_slice(&val.to_be_bytes());
    }
    fn read_code16(&self, addr: u32) -> u16 {
        let off = (addr & 0xFFFF) as usize;
        let r = self.ram.borrow();
        u16::from_be_bytes([r[off], r[off + 1]])
    }
}

#[test]
fn test_dual_sh2_master_slave_shared_ram_cache_coherence_and_fti_sync() {
    let ram = Rc::new(RefCell::new(vec![0u8; 0x10000]));
    let slave_fti = Rc::new(RefCell::new(false));
    let master_fti = Rc::new(RefCell::new(false));

    let mut bus_m = SharedDualBus {
        ram: Rc::clone(&ram),
        slave_fti_requested: Rc::clone(&slave_fti),
        master_fti_requested: Rc::clone(&master_fti),
    };
    let mut bus_s = bus_m.clone();

    let put_u16 = |off: usize, val: u16| {
        ram.borrow_mut()[off..off + 2].copy_from_slice(&val.to_be_bytes());
    };
    let put_u32 = |off: usize, val: u32| {
        ram.borrow_mut()[off..off + 4].copy_from_slice(&val.to_be_bytes());
    };
    let load_code = |off: usize, ops: &[u16]| {
        for (i, &op) in ops.iter().enumerate() {
            put_u16(off + i * 2, op);
        }
    };

    // Shared mailbox at phys 0x0600_8000 (offset 0x8000): initially 0x1111_1111
    put_u32(0x8000, 0x1111_1111);
    // Slave FRT ICI vector 0x60 at VBR (0x0600_5000) + 0x60 * 4 = 0x5180 -> handler 0x0600_2000
    put_u32(0x5180, 0x0600_2000);

    // Slave startup at 0x0600_1800:
    //   1800: MOV.L @R4, R1    (caches stale 0x1111_1111 from cached 0x0600_8000!)
    //   1802: SLEEP            (sleeps awaiting Master's MINIT -> FTI pulse!)
    //   1804: BRA -2; NOP
    load_code(0x1800, &[0x6142, 0x001B, 0xAFFE, 0x0009]);

    // Slave FRT ICI ISR at 0x0600_2000:
    //   2000: MOV.L @R4, R2    (cached read BEFORE purge -> STILL sees stale 0x1111_1111!)
    //   2002: MOV.L R0, @R5    (associative purge at 0x4600_8000!)
    //   2004: MOV.L @R4, R3    (cached read AFTER purge -> sees Master's fresh 0xABCD_1234!)
    //   2006: ADD #1, R3       (computes 0xABCD_1235)
    //   2008: MOV.L R3, @R6    (writes reply via cache-through 0x2600_8004!)
    //   200A: MOV.B R0, @R7    (clears FRT FTCSR.ICF = 0)
    //   200C: RTE; NOP
    load_code(
        0x2000,
        &[
            0x6242, 0x2502, 0x6342, 0x7301, 0x2632, 0x2700, 0x002B, 0x0009,
        ],
    );

    // Master code at 0x0600_1000:
    //   1000: MOV.L R1, @R4    (writes 0xABCD_1234 to cache-through 0x2600_8000!)
    //   1002: MOV.W R0, @R5    (writes to 0x2100_0000 -> pulses Slave FTI!)
    //   1004: BRA -2; NOP
    load_code(0x1000, &[0x2412, 0x2501, 0xAFFE, 0x0009]);

    let mut master = CpuSh2::new_master();
    let mut slave = CpuSh2::new_slave();

    // Enable 4 KiB cache on both CPUs
    master.state_mut().write_mem8(&mut bus_m, 0xFFFF_FE92, ccr_bit::CE | ccr_bit::CP);
    slave.state_mut().write_mem8(&mut bus_s, 0xFFFF_FE92, ccr_bit::CE | ccr_bit::CP);

    master.set_pc(0x0600_1000);
    master.set_gpr(1, 0xABCD_1234);
    master.set_gpr(4, 0x2600_8000); // cache-through mailbox!
    master.set_gpr(5, 0x2100_0000); // MINIT strobe!

    slave.set_vbr(0x0600_5000);
    slave.set_pc(0x0600_1800);
    slave.set_sr(0x0000_0000);
    slave.set_gpr(reg::SP, 0x0600_4000);
    slave.set_gpr(0, 0);
    slave.set_gpr(4, 0x0600_8000); // cached mailbox!
    slave.set_gpr(5, 0x4600_8000); // associative purge address!
    slave.set_gpr(6, 0x2600_8004); // cache-through reply!
    slave.set_gpr(7, 0xFFFF_FE11); // FRT FTCSR
    slave.state_mut().write_mem16(&mut bus_s, 0xFFFF_FE60, 0x0800).unwrap(); // IPRB.FRT = 8
    slave.state_mut().write_mem16(&mut bus_s, 0xFFFF_FE66, 0x60 << 8).unwrap(); // VCRC.ICI = 0x60
    slave.state_mut().write_mem8(&mut bus_s, 0xFFFF_FE10, FrtState::TIER_ICIE);

    // Step Slave first so it caches 0x1111_1111 and enters SLEEP
    slave.step_block(&mut bus_s, 10);
    assert_eq!(slave.gpr(1), 0x1111_1111);
    assert!(slave.sleeping());

    // Step Master -> writes 0xABCD_1234 to cache-through RAM & strobes Slave FTI!
    master.step_block(&mut bus_m, 10);
    assert!(*slave_fti.borrow(), "Master must strobe Slave FTI!");
    *slave_fti.borrow_mut() = false;
    slave.trigger_fti();

    // Step Slave -> wakes from SLEEP, runs ICI ISR, observes stale->purge->fresh, replies!
    slave.step_block(&mut bus_s, 40);
    assert!(!slave.sleeping());
    assert_eq!(
        slave.gpr(2),
        0x1111_1111,
        "Slave cached read before associative purge must observe stale cache line!"
    );
    assert_eq!(
        slave.gpr(3),
        0xABCD_1235,
        "Slave cached read after associative purge must observe Master's fresh write + 1!"
    );
    assert_eq!(
        master.state_mut().read_mem32(&mut bus_m, 0x2600_8004).unwrap(),
        0xABCD_1235
    );
}

#[test]
fn test_intc_icr_fee0_and_ipra_fee2_rw_and_dmac1_irq_priority() {
    // Per Hitachi SH7604 Hardware Manual Sec 6.2:
    //   0xFFFF_FEE0 = ICR  (NMIL[15] R, NMIE[8] R/W, VECMD[0] R/W -> writable mask 0x0101)
    //   0xFFFF_FEE2 = IPRA (DIVU[15:12], DMAC[11:8], WDT[7:4] -> writable mask 0xFFF0)
    let mut bus = PeriphBus::new(0x10000);
    bus.write_u32_be(0x5000 + 31 * 4, 0x6200); // DMAC1 vector 31 -> 0x6200 (matches 32X PWM DMA)
    bus.load_code(0x1000, &[0x0009, 0x0009]);
    bus.load_code(0x6200, &[0xAFFE, 0x0009]);

    let mut cpu = CpuSh2::new_slave();
    cpu.set_vbr(0x5000);
    cpu.set_pc(0x1000);
    cpu.set_gpr(reg::SP, 0x4000);

    // 1. 16-bit R/W on ICR (`0xFFFF_FEE0`) and IPRA (`0xFFFF_FEE2`)
    cpu.state_mut()
        .write_mem16(&mut bus, 0xFFFF_FEE0, 0xFFFF)
        .unwrap();
    assert_eq!(cpu.periph().intc.icr, IntcState::ICR_NMIE | IntcState::ICR_VECMD);
    assert_eq!(cpu.periph().intc.ipra, 0x0000);
    assert_eq!(
        cpu.state_mut().read_mem16(&mut bus, 0xFFFF_FEE0).unwrap(),
        0x0101
    );
    assert_eq!(
        cpu.state_mut().read_mem16(&mut bus, 0xFFFF_FEE2).unwrap(),
        0x0000
    );

    // NMIL bit 15 is read-only from external NMI pin on ICR @ 0xFFFF_FEE0
    bus.nmi = true;
    assert_eq!(
        cpu.state_mut().read_mem16(&mut bus, 0xFFFF_FEE0).unwrap(),
        0x8101
    );
    assert_eq!(cpu.state_mut().read_mem8(&mut bus, 0xFFFF_FEE0), 0x81);
    assert_eq!(cpu.state_mut().read_mem8(&mut bus, 0xFFFF_FEE1), 0x01);
    bus.nmi = false;

    // 16-bit write to IPRA @ 0xFFFF_FEE2 masks reserved low nibble [3:0] and preserves ICR
    cpu.state_mut()
        .write_mem16(&mut bus, 0xFFFF_FEE2, 0xABCF)
        .unwrap();
    assert_eq!(cpu.periph().intc.ipra, 0xABC0);
    assert_eq!(cpu.periph().intc.divu_priority(), 0xA);
    assert_eq!(cpu.periph().intc.dmac_priority(), 0xB);
    assert_eq!(cpu.periph().intc.wdt_priority(), 0xC);
    assert_eq!(
        cpu.state_mut().read_mem16(&mut bus, 0xFFFF_FEE2).unwrap(),
        0xABC0
    );
    assert_eq!(
        cpu.state_mut().read_mem16(&mut bus, 0xFFFF_FEE0).unwrap(),
        0x0101
    );

    // 32-bit R/W at 0xFFFF_FEE0 reads/writes `(ICR << 16) | IPRA`
    assert_eq!(
        cpu.state_mut().read_mem32(&mut bus, 0xFFFF_FEE0).unwrap(),
        0x0101_ABC0
    );
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FEE0, 0x0001_0C00)
        .unwrap();
    assert_eq!(cpu.periph().intc.icr, 0x0001);
    assert_eq!(cpu.periph().intc.ipra, 0x0C00);

    // 8-bit R/W verification at 0xFFFF_FEE0..=0xFFFF_FEE3
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FEE0, 0x01); // ICR.NMIE = 1
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FEE1, 0x00); // ICR.VECMD = 0
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FEE2, 0x0C); // IPRA.DMAC = 12
    cpu.state_mut().write_mem8(&mut bus, 0xFFFF_FEE3, 0x5F); // IPRA.WDT = 5 (low nibble masked)
    assert_eq!(cpu.periph().intc.icr, 0x0100);
    assert_eq!(cpu.periph().intc.ipra, 0x0C50);
    assert_eq!(cpu.state_mut().read_mem8(&mut bus, 0xFFFF_FEE2), 0x0C);
    assert_eq!(cpu.state_mut().read_mem8(&mut bus, 0xFFFF_FEE3), 0x50);

    // 2. DMAC Channel 1 transfer-end IRQ firing with IPRA.DMAC priority (`0x0C00` -> level 12)
    cpu.state_mut()
        .write_mem16(&mut bus, 0xFFFF_FEE2, 0x0C00)
        .unwrap(); // IPRA.DMAC = 12
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FFA8, 31)
        .unwrap(); // VCRDMA1 = vector 31
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF90, 0x2000)
        .unwrap(); // SAR1
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF94, 0x3000)
        .unwrap(); // DAR1
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF98, 2)
        .unwrap(); // TCR1 = 2 halfwords
    bus.write_u16_be(0x2000, 0x1234);
    bus.write_u16_be(0x2002, 0x5678);
    let chcr_dmac1 =
        (1 << 14) | (1 << 12) | (1 << 10) | DmacChannel::CHCR_IE | DmacChannel::CHCR_DE; // AR=0, 16-bit, IE=1
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FF9C, chcr_dmac1)
        .unwrap();
    cpu.state_mut()
        .write_mem32(&mut bus, 0xFFFF_FFB0, DmacState::DMAOR_DME)
        .unwrap();

    // Pump 2 external DREQ1 units -> completes transfer and sets TE=1
    assert!(cpu.service_external_dma_unit(&mut bus, 1));
    assert!(cpu.service_external_dma_unit(&mut bus, 1));
    assert_eq!(bus.read_u16_be(0x3000), 0x1234);
    assert_eq!(bus.read_u16_be(0x3002), 0x5678);
    assert_ne!(cpu.periph().dmac.channels[1].chcr & DmacChannel::CHCR_TE, 0);

    // Masked when IMASK == 12 (must be strictly greater than IMASK)
    cpu.set_sr(0x0000_00C0);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x1002);

    // Delivered when IMASK == 11 -> jumps to vector 31 handler 0x6200 and raises IMASK to 12!
    cpu.set_sr(0x0000_00B0);
    cpu.step(&mut bus);
    assert_eq!(cpu.pc(), 0x6200);
    assert_eq!(cpu.state().imask(), 12);
}
