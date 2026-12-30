// SPDX-License-Identifier: MIT
//! Nintendo 64 RSP (Reality Signal Processor @ 62.5 MHz) state, `4 KiB` IMEM / `4 KiB` DMEM,
//! `SP_*` MMIO registers, DMA transfers, and LLE/HLE execution orchestration.

pub mod hle;
pub mod scalar;
pub mod vu;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::emitter::RdpFrame;
use crate::memory::{RcpMemory, RDRAM_ADDR_MASK};
use crate::rdp::Rdp;
#[cfg(feature = "serde")]
use crate::serde_helpers::byte_array_4096;

pub use hle::{AspAudioState, HleResult, MicrocodeFamily, OsTask};
pub use vu::VuState;

/// RSP clock frequency in Hz (`62.5 MHz`).
pub const RSP_CLOCK_HZ: u64 = 62_500_000;
/// RSP DMEM capacity in bytes (`4 KiB`).
pub const RSP_DMEM_BYTES: usize = 4096;
/// RSP IMEM capacity in bytes (`4 KiB`).
pub const RSP_IMEM_BYTES: usize = 4096;

/// `SP_STATUS` read-register bit definitions (`0x0404_0010`).
pub mod sp_status {
    pub const HALT: u32 = 1 << 0;
    pub const BROKE: u32 = 1 << 1;
    pub const DMA_BUSY: u32 = 1 << 2;
    pub const DMA_FULL: u32 = 1 << 3;
    pub const IO_FULL: u32 = 1 << 4;
    pub const SINGLE_STEP: u32 = 1 << 5;
    pub const INTR_ON_BREAK: u32 = 1 << 6;
    pub const SIG0: u32 = 1 << 7;
    pub const SIG1: u32 = 1 << 8;
    pub const SIG2: u32 = 1 << 9;
    pub const SIG3: u32 = 1 << 10;
    pub const SIG4: u32 = 1 << 11;
    pub const SIG5: u32 = 1 << 12;
    pub const SIG6: u32 = 1 << 13;
    pub const SIG7: u32 = 1 << 14;
}

/// `SP_STATUS` write-command bit definitions (`0x0404_0010`).
pub mod sp_status_write {
    pub const CLR_HALT: u32 = 1 << 0;
    pub const SET_HALT: u32 = 1 << 1;
    pub const CLR_BROKE: u32 = 1 << 2;
    pub const CLR_INTR: u32 = 1 << 3;
    pub const SET_INTR: u32 = 1 << 4;
    pub const CLR_SSTEP: u32 = 1 << 5;
    pub const SET_SSTEP: u32 = 1 << 6;
    pub const CLR_INTR_ON_BREAK: u32 = 1 << 7;
    pub const SET_INTR_ON_BREAK: u32 = 1 << 8;
    pub const CLR_SIG0: u32 = 1 << 9;
    pub const SET_SIG0: u32 = 1 << 10;
    pub const CLR_SIG1: u32 = 1 << 11;
    pub const SET_SIG1: u32 = 1 << 12;
    pub const CLR_SIG2: u32 = 1 << 13;
    pub const SET_SIG2: u32 = 1 << 14;
    pub const CLR_SIG3: u32 = 1 << 15;
    pub const SET_SIG3: u32 = 1 << 16;
    pub const CLR_SIG4: u32 = 1 << 17;
    pub const SET_SIG4: u32 = 1 << 18;
    pub const CLR_SIG5: u32 = 1 << 19;
    pub const SET_SIG5: u32 = 1 << 20;
    pub const CLR_SIG6: u32 = 1 << 21;
    pub const SET_SIG6: u32 = 1 << 22;
    pub const CLR_SIG7: u32 = 1 << 23;
    pub const SET_SIG7: u32 = 1 << 24;
}

/// SP MMIO register offsets relative to `0x0404_0000` (plus `SP_PC` at `0x0408_0000`).
pub mod sp_mmio {
    pub const SP_MEM_ADDR: u32 = 0x0404_0000;
    pub const SP_DRAM_ADDR: u32 = 0x0404_0004;
    pub const SP_RD_LEN: u32 = 0x0404_0008;
    pub const SP_WR_LEN: u32 = 0x0404_000C;
    pub const SP_STATUS: u32 = 0x0404_0010;
    pub const SP_DMA_FULL: u32 = 0x0404_0014;
    pub const SP_DMA_BUSY: u32 = 0x0404_0018;
    pub const SP_SEMAPHORE: u32 = 0x0404_001C;
    pub const SP_PC: u32 = 0x0408_0000;
}

/// Execution mode for the RSP (defaults to full cycle-accurate clean-room LLE).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum RspMode {
    /// Full clean-room Low-Level Emulation (LLE) executing IMEM scalar + VU instructions.
    #[default]
    Lle,
    /// Clean-room High-Level Emulation (HLE) intercepting standard `OSTask` microcodes
    /// (`Fast3D`, `F3DEX`, `F3DEX2`, `S2DEX`, `ASP` audio) and falling back to LLE for unknown tasks.
    Hle,
}

/// Complete Nintendo 64 RSP silicon state (fully serializable via `serde`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Rsp {
    /// `4 KiB` Data Memory (`0x0400_0000..0x0400_0FFF`).
    #[cfg_attr(feature = "serde", serde(with = "byte_array_4096"))]
    pub dmem: [u8; RSP_DMEM_BYTES],
    /// `4 KiB` Instruction Memory (`0x0400_1000..0x0400_1FFF`).
    #[cfg_attr(feature = "serde", serde(with = "byte_array_4096"))]
    pub imem: [u8; RSP_IMEM_BYTES],
    /// 32 × 32-bit scalar general-purpose registers (`gpr[0]` is hardwired to `0`).
    pub gpr: [u32; 32],
    /// 12-bit byte program counter (`0x000..0xFFC`).
    pub pc: u16,
    /// Next program counter (implements MIPS branch delay slots).
    pub next_pc: u16,
    /// 128-bit Vector Unit state.
    pub vu: VuState,
    /// `SP_MEM_ADDR` (bit 12 selects IMEM vs DMEM; bits `0..11` 8-byte aligned offset).
    pub mem_addr: u32,
    /// `SP_DRAM_ADDR` (24-bit 8-byte aligned RDRAM address).
    pub dram_addr: u32,
    /// Last `SP_RD_LEN` register value.
    pub rd_len: u32,
    /// Last `SP_WR_LEN` register value.
    pub wr_len: u32,
    /// `SP_STATUS` register (`HALT` set on reset).
    pub status: u32,
    /// `SP_SEMAPHORE` atomic lock bit (`0` or `1`).
    pub semaphore: u32,
    /// Pending MI SP interrupt line (`true` when `BREAK` with `INTR_ON_BREAK` or `SET_INTR`).
    pub sp_irq_pending: bool,
    /// Total executed RSP instructions (diagnostic counter).
    pub total_cycles: u64,
    /// Active RSP execution mode (`Lle` default, or `Hle`).
    pub mode: RspMode,
    /// Persistent ASP audio HLE state (ADPCM loop/codebook/volume registers).
    pub asp: AspAudioState,
}

impl Default for Rsp {
    fn default() -> Self {
        Self::new()
    }
}

impl Rsp {
    /// Creates a new RSP in its hardware reset state (`HALT = 1`, `PC = 0`).
    pub fn new() -> Self {
        Self {
            dmem: [0u8; RSP_DMEM_BYTES],
            imem: [0u8; RSP_IMEM_BYTES],
            gpr: [0u32; 32],
            pc: 0,
            next_pc: 4,
            vu: VuState::new(),
            mem_addr: 0,
            dram_addr: 0,
            rd_len: 0,
            wr_len: 0,
            status: sp_status::HALT,
            semaphore: 0,
            sp_irq_pending: false,
            total_cycles: 0,
            mode: RspMode::Lle,
            asp: AspAudioState::new(),
        }
    }

    /// Resets the RSP back to power-on state while preserving the selected `RspMode`.
    pub fn reset(&mut self) {
        let mode = self.mode;
        *self = Self::new();
        self.mode = mode;
    }

    /// Returns `true` when `SP_STATUS_HALT` is set.
    #[inline]
    pub const fn is_halted(&self) -> bool {
        (self.status & sp_status::HALT) != 0
    }

    /// Writes GPR `idx`, preserving hardwired `$zero` (`gpr[0] == 0`).
    #[inline(always)]
    pub fn set_gpr(&mut self, idx: usize, val: u32) {
        let r = idx & 31;
        if r != 0 {
            self.gpr[r] = val;
        }
    }

    /// Sets `SP_PC` (`0x000..0xFFC`) and aligns `next_pc = (pc + 4) & 0xFFC`.
    #[inline]
    pub fn set_pc(&mut self, pc: u32) {
        self.pc = (pc as u16) & 0x0FFC;
        self.next_pc = self.pc.wrapping_add(4) & 0x0FFC;
    }

    /// Reads big-endian 16-bit halfword from DMEM (byte-wrapping at 4 KiB).
    #[inline(always)]
    pub const fn read_dmem_u16(&self, addr: usize) -> u16 {
        let hi = self.dmem[addr & 0xFFF] as u16;
        let lo = self.dmem[(addr + 1) & 0xFFF] as u16;
        (hi << 8) | lo
    }

    /// Reads big-endian 32-bit word from DMEM (byte-wrapping at 4 KiB).
    #[inline(always)]
    pub const fn read_dmem_u32(&self, addr: usize) -> u32 {
        let b0 = self.dmem[addr & 0xFFF] as u32;
        let b1 = self.dmem[(addr + 1) & 0xFFF] as u32;
        let b2 = self.dmem[(addr + 2) & 0xFFF] as u32;
        let b3 = self.dmem[(addr + 3) & 0xFFF] as u32;
        (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
    }

    /// Writes big-endian 16-bit halfword to DMEM (byte-wrapping at 4 KiB).
    #[inline(always)]
    pub fn write_dmem_u16(&mut self, addr: usize, val: u16) {
        self.dmem[addr & 0xFFF] = (val >> 8) as u8;
        self.dmem[(addr + 1) & 0xFFF] = val as u8;
    }

    /// Writes big-endian 32-bit word to DMEM (byte-wrapping at 4 KiB).
    #[inline(always)]
    pub fn write_dmem_u32(&mut self, addr: usize, val: u32) {
        self.dmem[addr & 0xFFF] = (val >> 24) as u8;
        self.dmem[(addr + 1) & 0xFFF] = (val >> 16) as u8;
        self.dmem[(addr + 2) & 0xFFF] = (val >> 8) as u8;
        self.dmem[(addr + 3) & 0xFFF] = val as u8;
    }

    /// Reads big-endian 32-bit instruction word from IMEM (wrapping at 4 KiB).
    #[inline(always)]
    pub const fn read_imem_u32(&self, addr: usize) -> u32 {
        let a = addr & 0xFFC;
        u32::from_be_bytes([
            self.imem[a],
            self.imem[a + 1],
            self.imem[a + 2],
            self.imem[a + 3],
        ])
    }

    /// Writes big-endian 32-bit instruction word into IMEM (wrapping at 4 KiB).
    #[inline(always)]
    pub fn write_imem_u32(&mut self, addr: usize, val: u32) {
        let a = addr & 0xFFC;
        let b = val.to_be_bytes();
        self.imem[a] = b[0];
        self.imem[a + 1] = b[1];
        self.imem[a + 2] = b[2];
        self.imem[a + 3] = b[3];
    }

    /// Reads `SP_STATUS`.
    #[inline]
    pub const fn read_status(&self) -> u32 {
        self.status
    }

    /// Reads `SP_DMA_FULL` (`0` when idle).
    #[inline]
    pub const fn dma_full_reg(&self) -> u32 {
        if (self.status & sp_status::DMA_FULL) != 0 {
            1
        } else {
            0
        }
    }

    /// Reads `SP_DMA_BUSY` (`0` when idle).
    #[inline]
    pub const fn dma_busy_reg(&self) -> u32 {
        if (self.status & sp_status::DMA_BUSY) != 0 {
            1
        } else {
            0
        }
    }

    /// Reads `SP_SEMAPHORE` (atomic test-and-set: returns previous value and sets lock to `1`).
    #[inline]
    pub fn read_semaphore(&mut self) -> u32 {
        let prev = self.semaphore;
        self.semaphore = 1;
        prev
    }

    /// Writes `SP_SEMAPHORE` (any write clears lock to `0`).
    #[inline]
    pub fn write_semaphore(&mut self, _val: u32) {
        self.semaphore = 0;
    }

    /// Writes `SP_MEM_ADDR` (masked to 13 bits, 8-byte aligned).
    #[inline]
    pub fn write_mem_addr(&mut self, val: u32) {
        self.mem_addr = val & 0x1FF8;
    }

    /// Writes `SP_DRAM_ADDR` (masked to 24 bits, 8-byte aligned).
    #[inline]
    pub fn write_dram_addr(&mut self, val: u32) {
        self.dram_addr = val & 0x00FF_FFF8;
    }

    /// Writes `SP_STATUS` applying hardware set/clear bit pairs (mutually exclusive pairs ignored).
    pub fn write_status(&mut self, val: u32) {
        use sp_status as s;
        use sp_status_write as w;

        match (val & w::CLR_HALT != 0, val & w::SET_HALT != 0) {
            (true, false) => self.status &= !s::HALT,
            (false, true) => self.status |= s::HALT,
            _ => {}
        }
        if (val & w::CLR_BROKE) != 0 {
            self.status &= !s::BROKE;
        }
        match (val & w::CLR_INTR != 0, val & w::SET_INTR != 0) {
            (true, false) => self.sp_irq_pending = false,
            (false, true) => self.sp_irq_pending = true,
            _ => {}
        }
        match (val & w::CLR_SSTEP != 0, val & w::SET_SSTEP != 0) {
            (true, false) => self.status &= !s::SINGLE_STEP,
            (false, true) => self.status |= s::SINGLE_STEP,
            _ => {}
        }
        match (
            val & w::CLR_INTR_ON_BREAK != 0,
            val & w::SET_INTR_ON_BREAK != 0,
        ) {
            (true, false) => self.status &= !s::INTR_ON_BREAK,
            (false, true) => self.status |= s::INTR_ON_BREAK,
            _ => {}
        }

        const SIG_PAIRS: [(u32, u32, u32); 8] = [
            (w::CLR_SIG0, w::SET_SIG0, s::SIG0),
            (w::CLR_SIG1, w::SET_SIG1, s::SIG1),
            (w::CLR_SIG2, w::SET_SIG2, s::SIG2),
            (w::CLR_SIG3, w::SET_SIG3, s::SIG3),
            (w::CLR_SIG4, w::SET_SIG4, s::SIG4),
            (w::CLR_SIG5, w::SET_SIG5, s::SIG5),
            (w::CLR_SIG6, w::SET_SIG6, s::SIG6),
            (w::CLR_SIG7, w::SET_SIG7, s::SIG7),
        ];
        for &(clr, set, bit) in &SIG_PAIRS {
            match (val & clr != 0, val & set != 0) {
                (true, false) => self.status &= !bit,
                (false, true) => self.status |= bit,
                _ => {}
            }
        }
    }

    /// Executes an immediate SP DMA read (`RDRAM -> DMEM/IMEM`) triggered by writing `SP_RD_LEN`.
    pub fn write_rd_len<M: RcpMemory>(&mut self, val: u32, mem: &M) {
        self.dma_read_from_rdram(val, mem);
    }

    /// Executes an immediate SP DMA write (`DMEM/IMEM -> RDRAM`) triggered by writing `SP_WR_LEN`.
    pub fn write_wr_len<M: RcpMemory>(&mut self, val: u32, mem: &mut M) {
        self.dma_write_to_rdram(val, mem);
    }

    /// Transfers `count` rows of `len` bytes from RDRAM into DMEM or IMEM (bit 12 of `mem_addr`).
    pub fn dma_read_from_rdram<M: RcpMemory>(&mut self, len_reg: u32, mem: &M) {
        let len = (((len_reg & 0x0FFF) | 7) + 1) as usize;
        let count = (((len_reg >> 12) & 0xFF) + 1) as usize;
        let skip = (len_reg >> 20) & 0x0FF8;

        let is_imem = (self.mem_addr & 0x1000) != 0;
        let mut sp_off = (self.mem_addr & 0x0FF8) as usize;
        let mut dram = self.dram_addr & 0x00FF_FFF8;

        for row in 0..count {
            let dst = if is_imem {
                &mut self.imem
            } else {
                &mut self.dmem
            };
            for i in 0..len {
                dst[(sp_off + i) & 0xFFF] = mem.read_u8(dram.wrapping_add(i as u32));
            }
            sp_off = (sp_off + len) & 0xFFF;
            dram = dram.wrapping_add(len as u32) & RDRAM_ADDR_MASK;
            if row + 1 < count {
                dram = dram.wrapping_add(skip) & RDRAM_ADDR_MASK;
            }
        }

        self.mem_addr = (if is_imem { 0x1000 } else { 0 }) | (sp_off as u32 & 0x0FF8);
        self.dram_addr = dram & 0x00FF_FFF8;
        self.rd_len = (len_reg & 0xFFF0_0000) | 0x0FF8;
        self.wr_len = self.rd_len;
        self.status &= !(sp_status::DMA_BUSY | sp_status::DMA_FULL);
    }

    /// Transfers `count` rows of `len` bytes from DMEM or IMEM into RDRAM.
    pub fn dma_write_to_rdram<M: RcpMemory>(&mut self, len_reg: u32, mem: &mut M) {
        let len = (((len_reg & 0x0FFF) | 7) + 1) as usize;
        let count = (((len_reg >> 12) & 0xFF) + 1) as usize;
        let skip = (len_reg >> 20) & 0x0FF8;

        let is_imem = (self.mem_addr & 0x1000) != 0;
        let mut sp_off = (self.mem_addr & 0x0FF8) as usize;
        let mut dram = self.dram_addr & 0x00FF_FFF8;

        for row in 0..count {
            let src = if is_imem { &self.imem } else { &self.dmem };
            for i in 0..len {
                mem.write_u8(dram.wrapping_add(i as u32), src[(sp_off + i) & 0xFFF]);
            }
            sp_off = (sp_off + len) & 0xFFF;
            dram = dram.wrapping_add(len as u32) & RDRAM_ADDR_MASK;
            if row + 1 < count {
                dram = dram.wrapping_add(skip) & RDRAM_ADDR_MASK;
            }
        }

        self.mem_addr = (if is_imem { 0x1000 } else { 0 }) | (sp_off as u32 & 0x0FF8);
        self.dram_addr = dram & 0x00FF_FFF8;
        self.wr_len = (len_reg & 0xFFF0_0000) | 0x0FF8;
        self.rd_len = self.wr_len;
        self.status &= !(sp_status::DMA_BUSY | sp_status::DMA_FULL);
    }

    /// MMIO read handler for SP registers (`0x0404_0000..=0x0404_001F` and `0x0408_0000`).
    pub fn mmio_read(&mut self, addr: u32) -> u32 {
        match addr & 0x0FFF_FFFC {
            sp_mmio::SP_MEM_ADDR => self.mem_addr,
            sp_mmio::SP_DRAM_ADDR => self.dram_addr,
            sp_mmio::SP_RD_LEN => self.rd_len,
            sp_mmio::SP_WR_LEN => self.wr_len,
            sp_mmio::SP_STATUS => self.read_status(),
            sp_mmio::SP_DMA_FULL => self.dma_full_reg(),
            sp_mmio::SP_DMA_BUSY => self.dma_busy_reg(),
            sp_mmio::SP_SEMAPHORE => self.read_semaphore(),
            sp_mmio::SP_PC => self.pc as u32,
            _ => 0,
        }
    }

    /// MMIO write handler for SP registers (`0x0404_0000..=0x0404_001F` and `0x0408_0000`).
    pub fn mmio_write<M: RcpMemory>(&mut self, addr: u32, val: u32, mem: &mut M) {
        match addr & 0x0FFF_FFFC {
            sp_mmio::SP_MEM_ADDR => self.write_mem_addr(val),
            sp_mmio::SP_DRAM_ADDR => self.write_dram_addr(val),
            sp_mmio::SP_RD_LEN => self.write_rd_len(val, mem),
            sp_mmio::SP_WR_LEN => self.write_wr_len(val, mem),
            sp_mmio::SP_STATUS => self.write_status(val),
            sp_mmio::SP_SEMAPHORE => self.write_semaphore(val),
            sp_mmio::SP_PC => self.set_pc(val),
            _ => {}
        }
    }

    /// Executes a single LLE instruction if not halted. Returns `true` if one cycle ran.
    #[inline]
    pub fn step<M: RcpMemory>(&mut self, rdp: &mut Rdp, mem: &mut M) -> bool {
        if self.is_halted() {
            return false;
        }
        scalar::step_instruction(self, rdp, mem);
        self.total_cycles = self.total_cycles.wrapping_add(1);
        true
    }

    /// Runs up to `max_cycles` LLE instructions (stopping immediately on `HALT` / `BREAK`).
    pub fn run_lle<M: RcpMemory>(&mut self, rdp: &mut Rdp, mem: &mut M, max_cycles: u32) -> u32 {
        self.run_lle_with_frame(rdp, mem, max_cycles, None)
    }

    /// Runs up to `max_cycles` LLE instructions, forwarding COP0 DP commands into `hle_frame`.
    pub(crate) fn run_lle_with_frame<M: RcpMemory>(
        &mut self,
        rdp: &mut Rdp,
        mem: &mut M,
        max_cycles: u32,
        mut hle_frame: Option<&mut RdpFrame>,
    ) -> u32 {
        let mut ran = 0u32;
        while ran < max_cycles && !self.is_halted() {
            scalar::step_instruction_with_frame(self, rdp, mem, hle_frame.as_deref_mut());
            self.total_cycles = self.total_cycles.wrapping_add(1);
            ran += 1;
        }
        ran
    }
}
