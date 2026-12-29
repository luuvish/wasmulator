// SPDX-License-Identifier: MIT
//! Complete Dual-CPU NDS System Bus (`NdsBus`):
//! - 4 MiB Main RAM (`0x0200_0000..0x023F_FFFF`, mirrored across `0x0200_0000..0x02FF_FFFF`)
//!   with 4 KiB [`FastmemPageTable`] + [`DirtyPageBitset`] (1024 pages) powering BOTH O(1)
//!   cross-CPU/DMA SMC IR block invalidation AND O(dirty) Adaptive Rewind.
//! - 32 KiB ARM9 ITCM + 16 KiB ARM9 DTCM (routed via CP15), 32 KiB Shared WRAM (`WRAMCNT`
//!   4 modes), 64 KiB ARM7 Private WRAM (`0x0380_0000`), optional BYO BIOS9/BIOS7 ROM slots
//!   with clean-room HLE BIOS IRQ stubs.
//! - IPC (`IPCSYNC` + dual 16-word `IPCFIFOCNT`/`IPCFIFOSEND`/`IPCFIFORECV` with IRQs and
//!   immediate coarse-quantum sync wakeup).
//! - 4-ch ARM9 DMA + 4-ch ARM7 DMA (Immediate, VBlank, HBlank, DS Cart, GXFIFO).
//! - 4 ARM9 Timers + 4 ARM7 Timers (prescalers 1/64/256/1024, cascade, IRQ, O(1) idle skip).
//! - ARM9 Hardware Math (`DIVCNT`/`DIV_*`, `SQRTCNT`/`SQRT_*`).
//! - Separate ARM9 & ARM7 Interrupt Controllers (`IME`/`IE`/`IF`).
//! - Keypad (`KEYINPUT`/`KEYCNT`/`EXTKEYIN`: A/B/X/Y/L/R/Start/Select/D-Pad/Pen/Lid).
//! - ARM7 SPI Bus (`SPICNT`/`SPIDATA`): Power Manager, [`FirmwareSpi`], TSC2046 Touchscreen
//!   12-bit ADC + Microphone ADC (live + deterministic synthetic blow).
//! - ARM7 Deterministic Seiko S-3511A RTC (`$0400_0138`).
//! - Gamecard ownership (`EXMEMCNT`), `NdsCartridge`, `NdsVram`, `NdsPpu2d`, `NdsGx3d`,
//!   `NdsAudio`, and `NdsWifiStub`.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{button_bits, mic_flags, pointer_flags, InputFrame};
use wasmulator_cpu_arm::{cpsr, BusArm, Cp15};
use wasmulator_runtime_common::{FastmemPageTable, PAGE_SHIFT};

use crate::audio::{AudioMemoryBus, NdsAudio};
use crate::cartridge::NdsCartridge;
use crate::gx3d::NdsGx3d;
use crate::hle_bios::{
    execute_hle_swi, FirmwareSpi, HleCpuKind, HleMemory, HleSwiOutcome, HleSwiRegs,
};
use crate::ppu2d::NdsPpu2d;
use crate::profile::{
    NDS_ARM7_CYCLES_PER_SCANLINE, NDS_SCREEN_HEIGHT, NDS_SCREEN_WIDTH, NDS_VISIBLE_SCANLINES,
};
use crate::vram::NdsVram;
use crate::wifi::NdsWifiStub;

/// Size of NDS Main RAM (`4 MiB`).
pub const MAIN_RAM_BYTES: usize = 4 * 1024 * 1024;
/// Number of 4 KiB pages covering 4 MiB Main RAM (`1024` pages = `16 × u64` dirty words).
pub const MAIN_RAM_PAGES: usize = MAIN_RAM_BYTES >> PAGE_SHIFT;
/// Size of ARM9 private Instruction TCM (`32 KiB`).
pub const ITCM_BYTES: usize = 32 * 1024;
/// Size of ARM9 private Data TCM (`16 KiB`).
pub const DTCM_BYTES: usize = 16 * 1024;
/// Size of Shared WRAM (`32 KiB`, switchable via `WRAMCNT`).
pub const SH_WRAM_BYTES: usize = 32 * 1024;
/// Size of ARM7 Private WRAM (`64 KiB` at `0x0380_0000`).
pub const ARM7_WRAM_BYTES: usize = 64 * 1024;
/// Expected size of optional BYO ARM9 BIOS (`4 KiB`).
pub const BIOS9_BYTES: usize = 4 * 1024;
/// Expected size of optional BYO ARM7 BIOS (`16 KiB`).
pub const BIOS7_BYTES: usize = 16 * 1024;

/// NDS hardware interrupt flag bit masks (`IE` / `IF`).
pub mod irq_bits {
    pub const VBLANK: u32 = 1 << 0;
    pub const HBLANK: u32 = 1 << 1;
    pub const VCOUNT: u32 = 1 << 2;
    pub const TIMER0: u32 = 1 << 3;
    pub const TIMER1: u32 = 1 << 4;
    pub const TIMER2: u32 = 1 << 5;
    pub const TIMER3: u32 = 1 << 6;
    pub const RTC: u32 = 1 << 7;
    pub const DMA0: u32 = 1 << 8;
    pub const DMA1: u32 = 1 << 9;
    pub const DMA2: u32 = 1 << 10;
    pub const DMA3: u32 = 1 << 11;
    pub const KEYPAD: u32 = 1 << 12;
    pub const GBA_SLOT: u32 = 1 << 13;
    pub const IPC_SYNC: u32 = 1 << 16;
    pub const IPC_SEND_EMPTY: u32 = 1 << 17;
    pub const IPC_RECV_NOT_EMPTY: u32 = 1 << 18;
    pub const GAMECARD_DONE: u32 = 1 << 19;
    pub const GAMECARD_IREQ: u32 = 1 << 20;
    pub const GXFIFO: u32 = 1 << 21;
    pub const HINGE: u32 = 1 << 22;
    pub const SPI: u32 = 1 << 23;
    pub const WIFI: u32 = 1 << 24;
}

/// Clean-room ARM9 HLE BIOS exception vector table (`0xFFFF_0000..0xFFFF_00F7`).
///
/// - Vector `0x08` (SWI) branches to the clean-room SVC-mode `IntrWait`/`VBlankIntrWait` loop
///   (`0xFFFF_0070`), entered only when `handle_hle_swi` defers `SWI 0x04`/`0x05` with an
///   installed user IRQ handler. Uses only `R0..R3` (zero stack writes, preserves `R4..R12`).
/// - Vector `0x18` (IRQ) reads the user IRQ handler pointer from `[dtcm_base + 0x3FFC]` via
///   `MRC p15` and branches with ARM/Thumb interworking (`BXNE`), returning cleanly via
///   `SUBS PC, LR, #4` even if no user handler is installed. Zero proprietary BIOS bytes.
const HLE_BIOS9_WORDS: [u32; 62] = [
    0xEAFF_FFFE, // 0x00: Reset -> B 0xFFFF_0000
    0xE25E_F000, // 0x04: Undef -> SUBS PC, LR, #0
    0xEA00_0018, // 0x08: SWI   -> B 0xFFFF_0070 (HLE SVC IntrWait)
    0xE25E_F004, // 0x0C: PAbt  -> SUBS PC, LR, #4
    0xE25E_F008, // 0x10: DAbt  -> SUBS PC, LR, #8
    0xE1A0_0000, // 0x14: Reserved -> NOP
    0xEA00_0008, // 0x18: IRQ   -> B 0xFFFF_0040
    0xE25E_F004, // 0x1C: FIQ   -> SUBS PC, LR, #4
    0xE1A0_0000, // 0x20: NOP
    0xE1A0_0000, // 0x24: NOP
    0xE1A0_0000, // 0x28: NOP
    0xE1A0_0000, // 0x2C: NOP
    0xE1A0_0000, // 0x30: NOP
    0xE1A0_0000, // 0x34: NOP
    0xE1A0_0000, // 0x38: NOP
    0xE1A0_0000, // 0x3C: NOP
    // IRQ dispatcher (`0xFFFF_0040..0xFFFF_006C`):
    0xE92D_500F, // 0x40: STMFD SP!, {R0-R3, R12, LR}
    0xEE19_0F11, // 0x44: MRC p15, 0, R0, c9, c1, 0  (DTCM reg)
    0xE3C0_0C0F, // 0x48: BIC R0, R0, #0xF00
    0xE3C0_00FF, // 0x4C: BIC R0, R0, #0x0FF
    0xE280_0901, // 0x50: ADD R0, R0, #0x4000        (top of 16 KiB DTCM)
    0xE510_1004, // 0x54: LDR R1, [R0, #-4]          (user IRQ handler ptr)
    0xE351_0000, // 0x58: CMP R1, #0
    0x11A0_E00F, // 0x5C: MOVNE LR, PC               (LR = 0xFFFF_0064)
    0x112F_FF11, // 0x60: BXNE R1
    0xE8BD_500F, // 0x64: LDMFD SP!, {R0-R3, R12, LR}
    0xE25E_F004, // 0x68: SUBS PC, LR, #4
    0xE1A0_0000, // 0x6C: NOP
    // Clean-room SVC IntrWait (`0xFFFF_0070..0xFFFF_00F4`): R0 = discard_old, R1 = mask
    0xEE19_2F11, // 0x70: MRC p15, 0, R2, c9, c1, 0  (DTCM reg)
    0xE3C2_2C0F, // 0x74: BIC R2, R2, #0xF00
    0xE3C2_20FF, // 0x78: BIC R2, R2, #0x0FF
    0xE282_2901, // 0x7C: ADD R2, R2, #0x4000        (dtcm_base + 0x4000)
    0xE242_2008, // 0x80: SUB R2, R2, #8             (R2 = dtcm_base + 0x3FF8 INTR_CHECK)
    0xE3A0_3301, // 0x84: MOV R3, #0x0400_0000       (R3 = I/O base; IME at [R3, #0x208])
    0xE350_0000, // 0x88: CMP R0, #0                 (discard_old == 0?)
    0x0A00_0004, // 0x8C: BEQ 0xFFFF_00A4            (-> wait_loop)
    0xE3A0_0000, // 0x90: MOV R0, #0
    0xE583_0208, // 0x94: STR R0, [R3, #0x208]       (IME = 0)
    0xE592_0000, // 0x98: LDR R0, [R2]               (INTR_CHECK)
    0xE1C0_0001, // 0x9C: BIC R0, R0, R1             (discard old mask bits)
    0xE582_0000, // 0xA0: STR R0, [R2]
    // wait_loop (`0xFFFF_00A4`):
    0xE3A0_0000, // 0xA4: MOV R0, #0
    0xE583_0208, // 0xA8: STR R0, [R3, #0x208]       (IME = 0 — atomic check)
    0xE592_0000, // 0xAC: LDR R0, [R2]               (INTR_CHECK)
    0xE110_0001, // 0xB0: TST R0, R1
    0x1A00_000A, // 0xB4: BNE 0xFFFF_00E4            (-> done)
    0xE3A0_0001, // 0xB8: MOV R0, #1
    0xE583_0208, // 0xBC: STR R0, [R3, #0x208]       (IME = 1)
    0xE3A0_0000, // 0xC0: MOV R0, #0
    0xEE07_0F90, // 0xC4: MCR p15, 0, R0, c7, c0, 4  (CP15 WFI Halt with CPSR.I == 1)
    0xE10F_0000, // 0xC8: MRS R0, CPSR
    0xE3C0_0080, // 0xCC: BIC R0, R0, #0x80          (unmask CPSR.I)
    0xE121_F000, // 0xD0: MSR CPSR_c, R0             (ends block -> pending IRQ fires)
    0xE1A0_0000, // 0xD4: NOP                        (IRQ returns here via SUBS PC, LR, #4)
    0xE380_0080, // 0xD8: ORR R0, R0, #0x80          (re-mask CPSR.I)
    0xE121_F000, // 0xDC: MSR CPSR_c, R0
    0xEAFF_FFEF, // 0xE0: B 0xFFFF_00A4              (-> wait_loop)
    // done (`0xFFFF_00E4`):
    0xE1C0_0001, // 0xE4: BIC R0, R0, R1             (clear matched INTR_CHECK bits)
    0xE582_0000, // 0xE8: STR R0, [R2]
    0xE3A0_0001, // 0xEC: MOV R0, #1
    0xE583_0208, // 0xF0: STR R0, [R3, #0x208]       (IME = 1)
    0xE1B0_F00E, // 0xF4: MOVS PC, LR                (return to caller PC + restore SPSR_svc)
];

/// Clean-room ARM7 HLE BIOS exception vector table (`0x0000_0000..0x0000_00D7`).
///
/// - Vector `0x08` (SWI) branches to the clean-room SVC-mode `IntrWait`/`VBlankIntrWait` loop
///   (`0x0000_0064`), entered only when `handle_hle_swi` defers `SWI 0x04`/`0x05` with an
///   installed user IRQ handler. Uses only `R0..R3` (zero stack writes, preserves `R4..R12`).
/// - Vector `0x18` (IRQ) reads the user IRQ handler pointer from `[0x03FF_FFFC]` (`0x0380_FFFC`)
///   and branches with ARM/Thumb interworking (`BXNE`). Zero proprietary BIOS bytes.
const HLE_BIOS7_WORDS: [u32; 54] = [
    0xEAFF_FFFE, // 0x00: Reset -> B 0x0000_0000
    0xE25E_F000, // 0x04: Undef -> SUBS PC, LR, #0
    0xEA00_0015, // 0x08: SWI   -> B 0x0000_0064 (HLE SVC IntrWait)
    0xE25E_F004, // 0x0C: PAbt  -> SUBS PC, LR, #4
    0xE25E_F008, // 0x10: DAbt  -> SUBS PC, LR, #8
    0xE1A0_0000, // 0x14: Reserved -> NOP
    0xEA00_0008, // 0x18: IRQ   -> B 0x0000_0040
    0xE25E_F004, // 0x1C: FIQ   -> SUBS PC, LR, #4
    0xE1A0_0000, // 0x20: NOP
    0xE1A0_0000, // 0x24: NOP
    0xE1A0_0000, // 0x28: NOP
    0xE1A0_0000, // 0x2C: NOP
    0xE1A0_0000, // 0x30: NOP
    0xE1A0_0000, // 0x34: NOP
    0xE1A0_0000, // 0x38: NOP
    0xE1A0_0000, // 0x3C: NOP
    // IRQ dispatcher (`0x0000_0040..0x0000_0060`):
    0xE92D_500F, // 0x40: STMFD SP!, {R0-R3, R12, LR}
    0xE3A0_0301, // 0x44: MOV R0, #0x0400_0000
    0xE510_1004, // 0x48: LDR R1, [R0, #-4]          (0x03FF_FFFC == 0x0380_FFFC)
    0xE351_0000, // 0x4C: CMP R1, #0
    0x11A0_E00F, // 0x50: MOVNE LR, PC               (LR = 0x0000_0058)
    0x112F_FF11, // 0x54: BXNE R1
    0xE8BD_500F, // 0x58: LDMFD SP!, {R0-R3, R12, LR}
    0xE25E_F004, // 0x5C: SUBS PC, LR, #4
    0xE1A0_0000, // 0x60: NOP
    // Clean-room SVC IntrWait (`0x0000_0064..0x0000_00D4`): R0 = discard_old, R1 = mask
    0xE3A0_3301, // 0x64: MOV R3, #0x0400_0000       (R3 = I/O base; IME at [R3, #0x208])
    0xE243_2008, // 0x68: SUB R2, R3, #8             (R2 = 0x03FF_FFF8 == 0x0380_FFF8 INTR_CHECK)
    0xE350_0000, // 0x6C: CMP R0, #0                 (discard_old == 0?)
    0x0A00_0004, // 0x70: BEQ 0x0000_0088            (-> wait_loop)
    0xE3A0_0000, // 0x74: MOV R0, #0
    0xE583_0208, // 0x78: STR R0, [R3, #0x208]       (IME = 0)
    0xE592_0000, // 0x7C: LDR R0, [R2]               (INTR_CHECK)
    0xE1C0_0001, // 0x80: BIC R0, R0, R1             (discard old mask bits)
    0xE582_0000, // 0x84: STR R0, [R2]
    // wait_loop (`0x0000_0088`):
    0xE3A0_0000, // 0x88: MOV R0, #0
    0xE583_0208, // 0x8C: STR R0, [R3, #0x208]       (IME = 0 — atomic check)
    0xE592_0000, // 0x90: LDR R0, [R2]               (INTR_CHECK)
    0xE110_0001, // 0x94: TST R0, R1
    0x1A00_0009, // 0x98: BNE 0x0000_00C4            (-> done)
    0xE3A0_0001, // 0x9C: MOV R0, #1
    0xE583_0208, // 0xA0: STR R0, [R3, #0x208]       (IME = 1)
    0xEF06_0000, // 0xA4: SWI #0x060000              (HLE Halt; preserves LR_svc/SPSR_svc/R0-R3)
    0xE10F_0000, // 0xA8: MRS R0, CPSR
    0xE3C0_0080, // 0xAC: BIC R0, R0, #0x80          (unmask CPSR.I)
    0xE121_F000, // 0xB0: MSR CPSR_c, R0             (ends block -> pending IRQ fires)
    0xE1A0_0000, // 0xB4: NOP                        (IRQ returns here via SUBS PC, LR, #4)
    0xE380_0080, // 0xB8: ORR R0, R0, #0x80          (re-mask CPSR.I)
    0xE121_F000, // 0xBC: MSR CPSR_c, R0
    0xEAFF_FFF0, // 0xC0: B 0x0000_0088              (-> wait_loop)
    // done (`0x0000_00C4`):
    0xE1C0_0001, // 0xC4: BIC R0, R0, R1             (clear matched INTR_CHECK bits)
    0xE582_0000, // 0xC8: STR R0, [R2]
    0xE3A0_0001, // 0xCC: MOV R0, #1
    0xE583_0208, // 0xD0: STR R0, [R3, #0x208]       (IME = 1)
    0xE1B0_F00E, // 0xD4: MOVS PC, LR                (return to caller PC + restore SPSR_svc)
];

/// Fixed-capacity 16-word IPC hardware FIFO (zero heap allocations).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IpcFifo {
    buf: [u32; 16],
    head: u8,
    len: u8,
    last_read: u32,
}

impl IpcFifo {
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn is_full(&self) -> bool {
        self.len >= 16
    }

    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Pushes `word` into the 16-word FIFO. Returns `true` on success, `false` if full.
    #[inline]
    pub fn push(&mut self, word: u32) -> bool {
        if self.len >= 16 {
            return false;
        }
        let tail = ((self.head as usize) + (self.len as usize)) & 15;
        self.buf[tail] = word;
        self.len += 1;
        true
    }

    /// Pops the oldest word from the FIFO. Returns `Err(last_read)` if empty.
    #[inline]
    pub fn pop(&mut self) -> Result<u32, u32> {
        if self.len == 0 {
            return Err(self.last_read);
        }
        let val = self.buf[self.head as usize];
        self.head = (self.head + 1) & 15;
        self.len -= 1;
        self.last_read = val;
        Ok(val)
    }

    #[inline]
    pub const fn last_read(&self) -> u32 {
        self.last_read
    }
}

/// Hardware state for one NDS DMA channel (4 channels on ARM9, 4 on ARM7).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NdsDmaChannel {
    pub sad: u32,
    pub dad: u32,
    pub cnt: u32,
    pub fill: u32,
    pub cur_src: u32,
    pub cur_dst: u32,
    pub cur_len: u32,
}

impl NdsDmaChannel {
    #[inline]
    pub const fn enabled(&self) -> bool {
        (self.cnt & (1 << 31)) != 0
    }

    #[inline]
    pub const fn irq_enabled(&self) -> bool {
        (self.cnt & (1 << 30)) != 0
    }

    #[inline]
    pub const fn word32(&self) -> bool {
        (self.cnt & (1 << 26)) != 0
    }

    #[inline]
    pub const fn repeat(&self) -> bool {
        (self.cnt & (1 << 25)) != 0
    }

    #[inline]
    pub const fn src_ctrl(&self) -> u8 {
        ((self.cnt >> 23) & 3) as u8
    }

    #[inline]
    pub const fn dst_ctrl(&self) -> u8 {
        ((self.cnt >> 21) & 3) as u8
    }

    /// ARM9 start timing (bits 27..29: 0=Imm, 1=VBlank, 2=HBlank, 3=DispStart, 4=MainMem, 5=Cart, 6=GBA, 7=GXFIFO).
    #[inline]
    pub const fn arm9_timing(&self) -> u8 {
        ((self.cnt >> 27) & 7) as u8
    }

    /// ARM7 start timing (bits 28..29: 0=Imm, 1=VBlank, 2=Cart, 3=Wifi/GBA).
    #[inline]
    pub const fn arm7_timing(&self) -> u8 {
        ((self.cnt >> 28) & 3) as u8
    }
}

/// Hardware state for one NDS 16-bit timer (4 channels on ARM9, 4 on ARM7; clocked at 33.51 MHz).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NdsTimer {
    pub reload: u16,
    pub counter: u16,
    pub cnt: u16,
    /// Sub-tick ARM7 cycle remainder toward the next prescaled tick.
    pub sub_cycles: u32,
}

impl NdsTimer {
    #[inline]
    pub const fn enabled(&self) -> bool {
        (self.cnt & (1 << 7)) != 0
    }

    #[inline]
    pub const fn irq_enabled(&self) -> bool {
        (self.cnt & (1 << 6)) != 0
    }

    #[inline]
    pub const fn cascade(&self) -> bool {
        (self.cnt & (1 << 2)) != 0
    }

    #[inline]
    pub const fn prescaler_shift(&self) -> u32 {
        match self.cnt & 3 {
            0 => 0,  // /1
            1 => 6,  // /64
            2 => 8,  // /256
            _ => 10, // /1024
        }
    }

    #[inline]
    pub fn write_cnt(&mut self, val: u16) {
        let was_on = self.enabled();
        self.cnt = val & 0x00C7;
        if !was_on && self.enabled() {
            self.counter = self.reload;
            self.sub_cycles = 0;
        }
    }

    /// Returns exact ARM7 cycles until the next overflow if enabled and non-cascading.
    #[inline]
    pub fn cycles_until_overflow(&self) -> Option<u32> {
        if !self.enabled() || self.cascade() {
            return None;
        }
        let shift = self.prescaler_shift();
        let period = 1u32 << shift;
        let ticks_left = 0x1_0000u32 - u32::from(self.counter);
        let total = ticks_left
            .saturating_mul(period)
            .saturating_sub(self.sub_cycles);
        Some(total.max(1))
    }

    /// Advances this timer by `ticks` prescaled ticks, returning the number of overflows.
    #[inline]
    fn apply_ticks(&mut self, mut ticks: u32) -> u32 {
        if ticks == 0 {
            return 0;
        }
        let mut overflows = 0u32;
        let first_to_ovf = 0x1_0000u32 - u32::from(self.counter);
        if ticks < first_to_ovf {
            self.counter = self.counter.wrapping_add(ticks as u16);
            return 0;
        }
        ticks -= first_to_ovf;
        overflows += 1;
        let period = (0x1_0000u32 - u32::from(self.reload)).max(1);
        let extra = ticks / period;
        overflows += extra;
        let rem = ticks % period;
        self.counter = self.reload.wrapping_add(rem as u16);
        overflows
    }
}

/// Ticks a 4-channel NDS timer bank by `arm7_cycles` (33.51 MHz), returning the OR'd IRQ mask
/// (`irq_bits::TIMER0..=TIMER3`) for any channels that overflowed with IRQ enabled.
pub fn tick_timers(timers: &mut [NdsTimer; 4], arm7_cycles: u32) -> u32 {
    if arm7_cycles == 0 {
        return 0;
    }
    let mut irq_mask = 0u32;
    let mut prev_overflows = 0u32;
    for (ch, timer) in timers.iter_mut().enumerate() {
        if !timer.enabled() {
            prev_overflows = 0;
            continue;
        }
        let overflows = if ch > 0 && timer.cascade() {
            timer.apply_ticks(prev_overflows)
        } else {
            let shift = timer.prescaler_shift();
            let total_sub = timer.sub_cycles.saturating_add(arm7_cycles);
            let ticks = total_sub >> shift;
            timer.sub_cycles = total_sub & ((1u32 << shift) - 1);
            timer.apply_ticks(ticks)
        };
        if overflows > 0 && timer.irq_enabled() {
            irq_mask |= irq_bits::TIMER0 << ch;
        }
        prev_overflows = overflows;
    }
    irq_mask
}

/// ARM9 Hardware Divider & Square Root coprocessor (`$0400_0280..$0400_02BF`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Arm9Math {
    pub divcnt: u16,
    pub div_numer: i64,
    pub div_denom: i64,
    pub div_result: i64,
    pub divrem_result: i64,
    pub sqrtcnt: u16,
    pub sqrt_param: u64,
    pub sqrt_result: u32,
}

impl Arm9Math {
    pub fn recompute_div(&mut self) {
        let mode = self.divcnt & 3;
        self.divcnt &= !(1 << 14);
        match mode {
            // 0: 32 / 32 signed
            0 => {
                let n = self.div_numer as i32;
                let d = self.div_denom as i32;
                if d == 0 {
                    self.divcnt |= 1 << 14;
                    self.div_result = if n < 0 {
                        (-1i64 << 32) | 1
                    } else {
                        (1i64 << 32) | 0xFFFF_FFFF
                    };
                    self.divrem_result = i64::from(n);
                } else if n == i32::MIN && d == -1 {
                    self.div_result = 0x0000_0000_8000_0000u64 as i64;
                    self.divrem_result = 0;
                } else {
                    self.div_result = i64::from(n / d);
                    self.divrem_result = i64::from(n % d);
                }
            }
            // 1: 64 / 32 signed
            1 => {
                let n = self.div_numer;
                let d = i64::from(self.div_denom as i32);
                if d == 0 {
                    self.divcnt |= 1 << 14;
                    self.div_result = if n < 0 { 1 } else { -1 };
                    self.divrem_result = n;
                } else if n == i64::MIN && d == -1 {
                    self.div_result = i64::MIN;
                    self.divrem_result = 0;
                } else {
                    self.div_result = n / d;
                    self.divrem_result = n % d;
                }
            }
            // 2 or 3: 64 / 64 signed
            _ => {
                let n = self.div_numer;
                let d = self.div_denom;
                if d == 0 {
                    self.divcnt |= 1 << 14;
                    self.div_result = if n < 0 { 1 } else { -1 };
                    self.divrem_result = n;
                } else if n == i64::MIN && d == -1 {
                    self.div_result = i64::MIN;
                    self.divrem_result = 0;
                } else {
                    self.div_result = n / d;
                    self.divrem_result = n % d;
                }
            }
        }
    }

    pub fn recompute_sqrt(&mut self) {
        if (self.sqrtcnt & 1) == 0 {
            self.sqrt_result = isqrt_u64(u64::from(self.sqrt_param as u32));
        } else {
            self.sqrt_result = isqrt_u64(self.sqrt_param);
        }
    }
}

/// Exact integer square root `floor(sqrt(x))` for 64-bit unsigned inputs (zero float drift).
#[inline]
pub const fn isqrt_u64(x: u64) -> u32 {
    let mut rem = x;
    let mut root = 0u64;
    let mut bit = 1u64 << 62;
    while bit > rem {
        bit >>= 2;
    }
    while bit != 0 {
        if rem >= root + bit {
            rem -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root as u32
}

/// ARM7 Power Management IC SPI device (`SPICNT` device 0).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PowerManagerSpi {
    pub regs: [u8; 8],
    pub cmd_pending: bool,
    pub cur_reg: u8,
    pub is_read: bool,
}

impl Default for PowerManagerSpi {
    fn default() -> Self {
        Self::new()
    }
}

impl PowerManagerSpi {
    pub fn new() -> Self {
        let mut regs = [0u8; 8];
        // Backlight + sound amp enabled, battery full
        regs[0] = 0x0D;
        regs[1] = 0x00;
        regs[2] = 0x00;
        regs[3] = 0x00;
        regs[4] = 0x03;
        Self {
            regs,
            cmd_pending: true,
            cur_reg: 0,
            is_read: false,
        }
    }

    pub fn release_cs(&mut self) {
        self.cmd_pending = true;
    }

    pub fn transfer_byte(&mut self, tx: u8, hold_cs: bool) -> u8 {
        let rx = if self.cmd_pending {
            self.cmd_pending = false;
            self.is_read = (tx & 0x80) != 0;
            self.cur_reg = tx & 0x07;
            0x00
        } else if self.is_read {
            self.regs[(self.cur_reg & 7) as usize]
        } else {
            let idx = (self.cur_reg & 7) as usize;
            if idx != 1 {
                self.regs[idx] = tx;
            }
            0x00
        };
        if !hold_cs {
            self.release_cs();
        }
        rx
    }
}

/// ARM7 TSC2046 Touchscreen & Microphone 12-bit SPI ADC (`SPICNT` device 2).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TouchMicSpi {
    /// Current latched 12-bit ADC sample (`0..=0x0FFF`).
    pub latched_sample: u16,
    /// Shift byte stage (`0` = idle, `1` = emit bits 11..5, `2` = emit bits 4..0).
    pub byte_stage: u8,
    /// 8-bit conversion mode flag from TSC2046 command bit 3.
    pub mode_8bit: bool,
}

impl TouchMicSpi {
    pub fn release_cs(&mut self) {
        self.byte_stage = 0;
    }

    /// Transfers one SPI byte (`MOSI -> MISO`) with pipelined TSC2046 command support.
    pub fn transfer_byte(
        &mut self,
        tx: u8,
        hold_cs: bool,
        pen_down: bool,
        touch_x: u16,
        touch_y: u16,
        mic_sample: u16,
    ) -> u8 {
        // Compute MISO byte from any currently active conversion first (handles pipelined commands!).
        let rx = match self.byte_stage {
            1 => {
                self.byte_stage = 2;
                ((self.latched_sample >> 5) & 0x7F) as u8
            }
            2 => {
                self.byte_stage = 0;
                if self.mode_8bit {
                    0x00
                } else {
                    ((self.latched_sample << 3) & 0xF8) as u8
                }
            }
            _ => 0x00,
        };

        // Start bit (bit 7) initiates a new 12-bit (or 8-bit) ADC conversion.
        if (tx & 0x80) != 0 {
            let channel = (tx >> 4) & 7;
            self.mode_8bit = (tx & 0x08) != 0;
            // Exact 1:1 linear mapping matching `hle_bios::generate_virtual_firmware()`:
            // X: 0..255 -> 0x0000..0x0FF0 (x << 4); Y: 0..191 -> 0x0000..0x0BF0 (y << 4).
            self.latched_sample = match channel {
                0 => 0x0700, // Temp0
                1 => {
                    if pen_down {
                        (touch_y.min(NDS_SCREEN_HEIGHT - 1) << 4) & 0x0FFF
                    } else {
                        0x0FFF
                    }
                }
                2 => 0x0FFF, // Battery
                3 => {
                    if pen_down {
                        0x0100
                    } else {
                        0x0000
                    }
                }
                4 => {
                    if pen_down {
                        0x0800
                    } else {
                        0x0FFF
                    }
                }
                5 => {
                    if pen_down {
                        (touch_x.min(NDS_SCREEN_WIDTH - 1) << 4) & 0x0FFF
                    } else {
                        0x0000
                    }
                }
                6 => mic_sample & 0x0FFF, // AUX / Microphone ADC
                _ => 0x0800,              // Temp1
            };
            self.byte_stage = 1;
        }

        if !hold_cs {
            self.release_cs();
        }
        rx
    }
}

/// Deterministic clean-room Seiko S-3511A 3-wire Serial RTC (`$0400_0138`).
///
/// Advances strictly from emulated frames (zero host wall-clock reads) so SaveStates,
/// Rewind, and `.wmov` replays are 100% bit-exact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NdsRtc {
    pub reg: u8,
    pub status1: u8,
    pub status2: u8,
    pub int1: [u8; 3],
    pub int2: [u8; 3],
    pub clock_adj: u8,
    pub free_reg: u8,
    /// Deterministic guest elapsed seconds since `2026-01-01 12:00:00`.
    pub guest_seconds: u64,
    /// Sub-second frame accumulator (`0..60`).
    pub sub_frames: u8,
    // Serial shift state
    cs_high: bool,
    sck_high: bool,
    bit_count: u8,
    cur_byte: u8,
    cmd: u8,
    data_idx: u8,
    data_len: u8,
    reading: bool,
    data_buf: [u8; 8],
}

impl Default for NdsRtc {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsRtc {
    pub fn new() -> Self {
        Self {
            reg: 0,
            status1: 0x02, // 24-hour mode enabled
            status2: 0x00,
            int1: [0; 3],
            int2: [0; 3],
            clock_adj: 0,
            free_reg: 0,
            guest_seconds: 0,
            sub_frames: 0,
            cs_high: false,
            sck_high: false,
            bit_count: 0,
            cur_byte: 0,
            cmd: 0,
            data_idx: 0,
            data_len: 0,
            reading: false,
            data_buf: [0; 8],
        }
    }

    /// Advances the deterministic guest clock by 1 emulated frame (~60 frames/sec).
    #[inline]
    pub fn tick_frame(&mut self) {
        self.sub_frames += 1;
        if self.sub_frames >= 60 {
            self.sub_frames = 0;
            self.guest_seconds = self.guest_seconds.wrapping_add(1);
        }
    }

    #[inline]
    fn to_bcd(v: u8) -> u8 {
        ((v / 10) << 4) | (v % 10)
    }

    /// Formats deterministic guest date/time as 7 BCD bytes: `[YY, MM, DD, DOW, HH, MM, SS]`.
    pub fn datetime_bcd(&self) -> [u8; 7] {
        // Base epoch: 2026-01-01 (Thursday = 4) 12:00:00
        let total = 12 * 3600 + self.guest_seconds;
        let sec = (total % 60) as u8;
        let min = ((total / 60) % 60) as u8;
        let hour = ((total / 3600) % 24) as u8;
        let days = total / 86_400;
        let dow = ((4 + days) % 7) as u8;
        let day = (1 + (days % 28)) as u8;
        let month = (1 + ((days / 28) % 12)) as u8;
        let year = (26 + ((days / 336) % 74)) as u8;
        let hour_reg = if (self.status1 & 0x02) != 0 {
            Self::to_bcd(hour) | if hour >= 12 { 0x40 } else { 0 }
        } else {
            let h12 = if hour.is_multiple_of(12) {
                12
            } else {
                hour % 12
            };
            Self::to_bcd(h12) | if hour >= 12 { 0x40 } else { 0 }
        };
        [
            Self::to_bcd(year),
            Self::to_bcd(month),
            Self::to_bcd(day),
            dow,
            hour_reg,
            Self::to_bcd(min),
            Self::to_bcd(sec),
        ]
    }

    #[inline]
    pub const fn read(&self) -> u8 {
        self.reg
    }

    pub fn write(&mut self, val: u8) {
        let cs = (val & 0x04) != 0;
        let sck = (val & 0x02) != 0;
        let sio_out = (val & 0x10) != 0;
        let sio_bit = val & 0x01;

        if !cs {
            self.cs_high = false;
            self.sck_high = sck;
            self.bit_count = 0;
            self.cmd = 0;
            self.data_idx = 0;
            self.data_len = 0;
            self.reading = false;
            self.reg = val & 0x7F;
            return;
        }

        if !self.cs_high {
            // CS rising edge starts a new serial command transaction.
            self.cs_high = true;
            self.sck_high = sck;
            self.bit_count = 0;
            self.cur_byte = 0;
            self.cmd = 0;
            self.data_idx = 0;
            self.data_len = 0;
            self.reading = false;
            self.reg = val & 0x7F;
            return;
        }

        // Clock edge detection (falling edge shifts output on read; rising edge latches input).
        let sck_rising = !self.sck_high && sck;
        self.sck_high = sck;

        if sck_rising {
            if self.cmd == 0 {
                // Command byte is clocked MSB-first or LSB-first depending on standard `0x60` prefix.
                if sio_out {
                    self.cur_byte |= sio_bit << self.bit_count;
                    self.bit_count += 1;
                    if self.bit_count == 8 {
                        let raw = self.cur_byte;
                        // S-3511A commands have fixed prefix `0110` in bits 7..4 (or bit-reversed `0x06` LSB-first).
                        let decoded = if (raw & 0xF0) == 0x60 {
                            raw
                        } else {
                            raw.reverse_bits()
                        };
                        self.start_command(decoded);
                        self.bit_count = 0;
                        self.cur_byte = 0;
                    }
                }
            } else if self.reading {
                // Emit LSB-first bit from `data_buf[data_idx]`.
                let byte = self
                    .data_buf
                    .get(self.data_idx as usize)
                    .copied()
                    .unwrap_or(0);
                let out_bit = (byte >> self.bit_count) & 1;
                self.reg = (val & 0x7E) | out_bit;
                self.bit_count += 1;
                if self.bit_count == 8 {
                    self.bit_count = 0;
                    self.data_idx = self.data_idx.saturating_add(1);
                }
                return;
            } else if sio_out && self.data_idx < self.data_len {
                self.cur_byte |= sio_bit << self.bit_count;
                self.bit_count += 1;
                if self.bit_count == 8 {
                    self.data_buf[self.data_idx as usize] = self.cur_byte;
                    self.data_idx += 1;
                    self.bit_count = 0;
                    self.cur_byte = 0;
                    if self.data_idx >= self.data_len {
                        self.finish_write_command();
                    }
                }
            }
        }

        self.reg = val & 0x7F;
    }

    fn start_command(&mut self, cmd: u8) {
        self.cmd = cmd;
        self.reading = (cmd & 1) != 0;
        self.data_idx = 0;
        let reg_id = (cmd >> 1) & 7;
        match reg_id {
            // STATUS1
            0 => {
                self.data_len = 1;
                self.data_buf[0] = self.status1;
            }
            // STATUS2
            1 => {
                self.data_len = 1;
                self.data_buf[0] = self.status2;
            }
            // DATETIME (7 bytes)
            2 => {
                self.data_len = 7;
                let dt = self.datetime_bcd();
                self.data_buf[..7].copy_from_slice(&dt);
            }
            // TIME (3 bytes: HH, MM, SS)
            3 => {
                self.data_len = 3;
                let dt = self.datetime_bcd();
                self.data_buf[0..3].copy_from_slice(&dt[4..7]);
            }
            // INT1
            4 => {
                self.data_len = 3;
                self.data_buf[0..3].copy_from_slice(&self.int1);
            }
            // INT2
            5 => {
                self.data_len = 3;
                self.data_buf[0..3].copy_from_slice(&self.int2);
            }
            // CLOCK_ADJ
            6 => {
                self.data_len = 1;
                self.data_buf[0] = self.clock_adj;
            }
            // FREE
            _ => {
                self.data_len = 1;
                self.data_buf[0] = self.free_reg;
            }
        }
    }

    fn finish_write_command(&mut self) {
        let reg_id = (self.cmd >> 1) & 7;
        match reg_id {
            0 => {
                if (self.data_buf[0] & 0x01) != 0 {
                    self.status1 = 0x02;
                    self.status2 = 0x00;
                } else {
                    self.status1 = self.data_buf[0] & 0x0E;
                }
            }
            1 => self.status2 = self.data_buf[0],
            4 => self.int1.copy_from_slice(&self.data_buf[0..3]),
            5 => self.int2.copy_from_slice(&self.data_buf[0..3]),
            6 => self.clock_adj = self.data_buf[0],
            7 => self.free_reg = self.data_buf[0],
            _ => {}
        }
    }
}

/// Guest-only serializable IPC, DMA, Timers, Interrupts, Math, SPI, and RTC snapshot (`BUS_IPC`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BusIpcSnapshot {
    pub wramcnt: u8,
    pub exmemcnt: u16,
    pub exmemstat7: u16,
    pub postflg9: u8,
    pub postflg7: u8,
    pub powcnt2: u16,
    pub dispstat9: u16,
    pub dispstat7: u16,
    pub keycnt9: u16,
    pub keycnt7: u16,
    pub ime9: u32,
    pub ie9: u32,
    pub if9: u32,
    pub ime7: u32,
    pub ie7: u32,
    pub if7: u32,
    pub ipcsync9: u16,
    pub ipcsync7: u16,
    pub ipcfifocnt9: u16,
    pub ipcfifocnt7: u16,
    pub fifo_9to7: IpcFifo,
    pub fifo_7to9: IpcFifo,
    pub dma9: [NdsDmaChannel; 4],
    pub dma7: [NdsDmaChannel; 4],
    pub timers9: [NdsTimer; 4],
    pub timers7: [NdsTimer; 4],
    pub math: Arm9Math,
    pub spicnt: u16,
    pub spidata: u8,
    pub power_mgr: PowerManagerSpi,
    pub touch_mic: TouchMicSpi,
    pub firmware_spi: FirmwareSpi,
    pub rtc: NdsRtc,
    pub arm9_intr_wait_mask: u32,
    pub arm7_intr_wait_mask: u32,
    pub cp15_shadow: Cp15,
}

/// Complete Dual-CPU NDS System Bus state shared by ARM946E-S and ARM7TDMI.
pub struct NdsBus {
    // Guest memories
    pub main_ram: Vec<u8>,
    pub itcm: Vec<u8>,
    pub dtcm: Vec<u8>,
    pub sh_wram: Vec<u8>,
    pub arm7_wram: Vec<u8>,

    /// 4 KiB Fastmem page table & `DirtyPageBitset` tracking all 1024 pages of 4 MiB Main RAM.
    pub fastmem: FastmemPageTable,

    // Cross-CPU / DMA Self-Modifying-Code (SMC) 4 KiB Main RAM dirty page bitsets
    pub arm9_smc_pages: [u64; 16],
    pub arm7_smc_pages: [u64; 16],
    pub arm9_smc_any: bool,
    pub arm7_smc_any: bool,
    pub arm9_full_icache_dirty: bool,
    pub arm7_full_icache_dirty: bool,

    // Optional BYO BIOS ROM slots (zero Nintendo BIOS bytes shipped; HLE used when None)
    pub bios9: Option<Vec<u8>>,
    pub bios7: Option<Vec<u8>>,
    pub byo_firmware: Option<Vec<u8>>,

    // Shadow copy of ARM9 CP15 kept in lockstep for zero-overhead ITCM/DTCM routing
    pub cp15_shadow: Cp15,

    // Hardware subsystems
    pub vram: NdsVram,
    pub ppu2d: NdsPpu2d,
    pub gx3d: NdsGx3d,
    pub audio: NdsAudio,
    pub wifi: NdsWifiStub,
    pub cart: Option<NdsCartridge>,

    // Shared memory / boot / power / display control registers
    pub wramcnt: u8,
    pub exmemcnt: u16,
    pub exmemstat7: u16,
    pub postflg9: u8,
    pub postflg7: u8,
    pub powcnt2: u16,
    pub dispstat9: u16,
    pub dispstat7: u16,
    pub keycnt9: u16,
    pub keycnt7: u16,

    // Separate Interrupt Controllers
    pub ime9: u32,
    pub ie9: u32,
    pub if9: u32,
    pub ime7: u32,
    pub ie7: u32,
    pub if7: u32,
    /// Last IRQ line level pushed into `Arm946Es::set_irq_line` (runtime-only, triggers
    /// `should_yield()` immediately on `IME`/`IE`/`IF` assertion changes within a quantum).
    pub arm9_irq_line_shadow: bool,
    /// Last IRQ line level pushed into `Arm7Tdmi::set_irq_line` (runtime-only).
    pub arm7_irq_line_shadow: bool,

    // IPC
    pub ipcsync9: u16,
    pub ipcsync7: u16,
    pub ipcfifocnt9: u16,
    pub ipcfifocnt7: u16,
    pub fifo_9to7: IpcFifo,
    pub fifo_7to9: IpcFifo,
    /// Set immediately on IPC writes so coarse-quantum dual-CPU execution hands off right away.
    pub ipc_sync_wakeup: bool,

    // DMAs, Timers, Math
    pub dma9: [NdsDmaChannel; 4],
    pub dma7: [NdsDmaChannel; 4],
    pub timers9: [NdsTimer; 4],
    pub timers7: [NdsTimer; 4],
    pub math: Arm9Math,

    // ARM7 SPI Bus + RTC
    pub spicnt: u16,
    pub spidata: u8,
    pub power_mgr: PowerManagerSpi,
    pub touch_mic: TouchMicSpi,
    pub firmware_spi: FirmwareSpi,
    pub rtc: NdsRtc,

    // HLE IntrWait / SoftReset / Halt / WaitByLoop coordination
    pub arm9_intr_wait_mask: u32,
    pub arm7_intr_wait_mask: u32,
    pub arm9_soft_reset_req: bool,
    pub arm7_soft_reset_req: bool,
    pub arm7_halt_req: bool,
    /// Extra CPU cycles requested by the most recent ARM9 HLE `SWI` (e.g. `SWI 0x03 WaitByLoop`).
    pub arm9_swi_extra_cycles: u32,
    /// Extra CPU cycles requested by the most recent ARM7 HLE `SWI` (e.g. `SWI 0x03 WaitByLoop`).
    pub arm7_swi_extra_cycles: u32,

    // Live per-frame input latches (deterministic, serialized in SCHEDULER)
    pub keyinput: u16,
    pub extkeyin: u16,
    pub pen_down: bool,
    pub touch_x: u16,
    pub touch_y: u16,
    pub mic_level: u8,
    pub mic_flags: u8,
    pub mic_lfsr: u16,
    pub lid_closed: bool,

    // Scanline & timing state (serialized in SCHEDULER)
    pub scanline: u16,
    pub line_arm7_cycle: u32,
    pub in_hblank: bool,
    pub arm7_total_cycles: u64,
    pub frame_begun: bool,
    pub frame_complete: bool,
    pub audio_samples: Vec<f32>,

    // Debug memory access tracking (inactive during Tier 1 `run_frame`)
    pub track_mem_access: bool,
    pub last_mem_access: Option<(u8, u32, u32, bool)>,
}

impl Default for NdsBus {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsBus {
    pub fn new() -> Self {
        let mut fastmem = FastmemPageTable::new(MAIN_RAM_PAGES, MAIN_RAM_PAGES);
        for p in 0..MAIN_RAM_PAGES {
            fastmem.map_ram_page(p, p << PAGE_SHIFT, p);
        }
        Self {
            main_ram: vec![0u8; MAIN_RAM_BYTES],
            itcm: vec![0u8; ITCM_BYTES],
            dtcm: vec![0u8; DTCM_BYTES],
            sh_wram: vec![0u8; SH_WRAM_BYTES],
            arm7_wram: vec![0u8; ARM7_WRAM_BYTES],
            fastmem,
            arm9_smc_pages: [0; 16],
            arm7_smc_pages: [0; 16],
            arm9_smc_any: false,
            arm7_smc_any: false,
            arm9_full_icache_dirty: false,
            arm7_full_icache_dirty: false,
            bios9: None,
            bios7: None,
            byo_firmware: None,
            cp15_shadow: Cp15::new(),
            vram: NdsVram::new(),
            ppu2d: NdsPpu2d::new(),
            gx3d: NdsGx3d::new(),
            audio: NdsAudio::new(),
            wifi: NdsWifiStub::new(),
            cart: None,
            wramcnt: 3,
            exmemcnt: 0,
            exmemstat7: 0,
            postflg9: 1,
            postflg7: 1,
            powcnt2: 0x0001,
            dispstat9: 0,
            dispstat7: 0,
            keycnt9: 0,
            keycnt7: 0,
            ime9: 0,
            ie9: 0,
            if9: 0,
            ime7: 0,
            ie7: 0,
            if7: 0,
            arm9_irq_line_shadow: false,
            arm7_irq_line_shadow: false,
            ipcsync9: 0,
            ipcsync7: 0,
            ipcfifocnt9: 0,
            ipcfifocnt7: 0,
            fifo_9to7: IpcFifo::default(),
            fifo_7to9: IpcFifo::default(),
            ipc_sync_wakeup: false,
            dma9: [NdsDmaChannel::default(); 4],
            dma7: [NdsDmaChannel::default(); 4],
            timers9: [NdsTimer::default(); 4],
            timers7: [NdsTimer::default(); 4],
            math: Arm9Math::default(),
            spicnt: 0,
            spidata: 0,
            power_mgr: PowerManagerSpi::new(),
            touch_mic: TouchMicSpi::default(),
            firmware_spi: FirmwareSpi::new_virtual(),
            rtc: NdsRtc::new(),
            arm9_intr_wait_mask: 0,
            arm7_intr_wait_mask: 0,
            arm9_soft_reset_req: false,
            arm7_soft_reset_req: false,
            arm7_halt_req: false,
            arm9_swi_extra_cycles: 0,
            arm7_swi_extra_cycles: 0,
            keyinput: 0x03FF,
            extkeyin: 0x007F,
            pen_down: false,
            touch_x: 0,
            touch_y: 0,
            mic_level: 0,
            mic_flags: 0,
            mic_lfsr: 0xACE1,
            lid_closed: false,
            scanline: 0,
            line_arm7_cycle: 0,
            in_hblank: false,
            arm7_total_cycles: 0,
            frame_begun: false,
            frame_complete: false,
            audio_samples: Vec::with_capacity(2048),
            track_mem_access: false,
            last_mem_access: None,
        }
    }

    /// Resets all hardware state while preserving mounted cartridge, BYO BIOS, and BYO firmware.
    pub fn reset(&mut self, hard: bool) {
        if hard {
            self.main_ram.fill(0);
            self.itcm.fill(0);
            self.dtcm.fill(0);
            self.sh_wram.fill(0);
            self.arm7_wram.fill(0);
            self.rtc = NdsRtc::new();
        }
        self.vram.reset();
        self.ppu2d.reset();
        self.gx3d.reset();
        self.audio.reset();
        self.wifi.reset();
        self.wramcnt = 3;
        self.exmemcnt = 0;
        self.exmemstat7 = 0;
        self.postflg9 = 1;
        self.postflg7 = 1;
        self.powcnt2 = 0x0001;
        self.dispstat9 = 0;
        self.dispstat7 = 0;
        self.keycnt9 = 0;
        self.keycnt7 = 0;
        self.ime9 = 0;
        self.ie9 = 0;
        self.if9 = 0;
        self.ime7 = 0;
        self.ie7 = 0;
        self.if7 = 0;
        self.arm9_irq_line_shadow = false;
        self.arm7_irq_line_shadow = false;
        self.ipcsync9 = 0;
        self.ipcsync7 = 0;
        self.ipcfifocnt9 = 0;
        self.ipcfifocnt7 = 0;
        self.fifo_9to7.clear();
        self.fifo_7to9.clear();
        self.ipc_sync_wakeup = false;
        self.dma9 = [NdsDmaChannel::default(); 4];
        self.dma7 = [NdsDmaChannel::default(); 4];
        self.timers9 = [NdsTimer::default(); 4];
        self.timers7 = [NdsTimer::default(); 4];
        self.math = Arm9Math::default();
        self.spicnt = 0;
        self.spidata = 0;
        self.power_mgr = PowerManagerSpi::new();
        self.touch_mic = TouchMicSpi::default();
        self.firmware_spi = match &self.byo_firmware {
            Some(bytes) => FirmwareSpi::from_bytes(bytes.clone()),
            None => FirmwareSpi::new_virtual(),
        };
        self.arm9_intr_wait_mask = 0;
        self.arm7_intr_wait_mask = 0;
        self.arm9_soft_reset_req = false;
        self.arm7_soft_reset_req = false;
        self.arm7_halt_req = false;
        self.arm9_swi_extra_cycles = 0;
        self.arm7_swi_extra_cycles = 0;
        self.scanline = 0;
        self.line_arm7_cycle = 0;
        self.in_hblank = false;
        self.arm7_total_cycles = 0;
        self.frame_begun = false;
        self.frame_complete = false;
        self.audio_samples.clear();
        self.fastmem.dirty_bitset_mut().mark_all_dirty();
        self.arm9_smc_pages = [0; 16];
        self.arm7_smc_pages = [0; 16];
        self.arm9_smc_any = false;
        self.arm7_smc_any = false;
        self.arm9_full_icache_dirty = true;
        self.arm7_full_icache_dirty = true;
    }

    pub fn snapshot_bus_ipc(&self) -> BusIpcSnapshot {
        BusIpcSnapshot {
            wramcnt: self.wramcnt,
            exmemcnt: self.exmemcnt,
            exmemstat7: self.exmemstat7,
            postflg9: self.postflg9,
            postflg7: self.postflg7,
            powcnt2: self.powcnt2,
            dispstat9: self.dispstat9,
            dispstat7: self.dispstat7,
            keycnt9: self.keycnt9,
            keycnt7: self.keycnt7,
            ime9: self.ime9,
            ie9: self.ie9,
            if9: self.if9,
            ime7: self.ime7,
            ie7: self.ie7,
            if7: self.if7,
            ipcsync9: self.ipcsync9,
            ipcsync7: self.ipcsync7,
            ipcfifocnt9: self.ipcfifocnt9,
            ipcfifocnt7: self.ipcfifocnt7,
            fifo_9to7: self.fifo_9to7.clone(),
            fifo_7to9: self.fifo_7to9.clone(),
            dma9: self.dma9,
            dma7: self.dma7,
            timers9: self.timers9,
            timers7: self.timers7,
            math: self.math,
            spicnt: self.spicnt,
            spidata: self.spidata,
            power_mgr: self.power_mgr.clone(),
            touch_mic: self.touch_mic.clone(),
            firmware_spi: self.firmware_spi.clone(),
            rtc: self.rtc.clone(),
            arm9_intr_wait_mask: self.arm9_intr_wait_mask,
            arm7_intr_wait_mask: self.arm7_intr_wait_mask,
            cp15_shadow: self.cp15_shadow.clone(),
        }
    }

    pub fn restore_bus_ipc(&mut self, snap: BusIpcSnapshot) {
        self.wramcnt = snap.wramcnt & 3;
        self.exmemcnt = snap.exmemcnt;
        self.exmemstat7 = snap.exmemstat7;
        self.postflg9 = snap.postflg9;
        self.postflg7 = snap.postflg7;
        self.powcnt2 = snap.powcnt2;
        self.dispstat9 = snap.dispstat9;
        self.dispstat7 = snap.dispstat7;
        self.keycnt9 = snap.keycnt9;
        self.keycnt7 = snap.keycnt7;
        self.ime9 = snap.ime9;
        self.ie9 = snap.ie9;
        self.if9 = snap.if9;
        self.ime7 = snap.ime7;
        self.ie7 = snap.ie7;
        self.if7 = snap.if7;
        self.ipcsync9 = snap.ipcsync9;
        self.ipcsync7 = snap.ipcsync7;
        self.ipcfifocnt9 = snap.ipcfifocnt9;
        self.ipcfifocnt7 = snap.ipcfifocnt7;
        self.fifo_9to7 = snap.fifo_9to7;
        self.fifo_7to9 = snap.fifo_7to9;
        self.dma9 = snap.dma9;
        self.dma7 = snap.dma7;
        self.timers9 = snap.timers9;
        self.timers7 = snap.timers7;
        self.math = snap.math;
        self.spicnt = snap.spicnt;
        self.spidata = snap.spidata;
        self.power_mgr = snap.power_mgr;
        self.touch_mic = snap.touch_mic;
        self.firmware_spi = snap.firmware_spi;
        self.rtc = snap.rtc;
        self.arm9_intr_wait_mask = snap.arm9_intr_wait_mask;
        self.arm7_intr_wait_mask = snap.arm7_intr_wait_mask;
        self.cp15_shadow = snap.cp15_shadow;
        self.ipc_sync_wakeup = false;
        self.arm9_irq_line_shadow = false;
        self.arm7_irq_line_shadow = false;
        self.arm9_soft_reset_req = false;
        self.arm7_soft_reset_req = false;
        self.arm7_halt_req = false;
        self.arm9_swi_extra_cycles = 0;
        self.arm7_swi_extra_cycles = 0;
    }

    // ---- Input Latches ----

    /// Updates NDS keypad (`KEYINPUT`, `EXTKEYIN`), touchscreen (Display 1), lid hinge IRQ,
    /// and microphone ADC state from the current [`InputFrame`].
    pub fn update_input(&mut self, input: &InputFrame) {
        let p = input.pad_buttons[0];
        let mut ki: u16 = 0x03FF;
        if (p & button_bits::A) != 0 {
            ki &= !(1 << 0);
        }
        if (p & button_bits::B) != 0 {
            ki &= !(1 << 1);
        }
        if (p & button_bits::SELECT) != 0 {
            ki &= !(1 << 2);
        }
        if (p & button_bits::START) != 0 {
            ki &= !(1 << 3);
        }
        if (p & button_bits::RIGHT) != 0 {
            ki &= !(1 << 4);
        }
        if (p & button_bits::LEFT) != 0 {
            ki &= !(1 << 5);
        }
        if (p & button_bits::UP) != 0 {
            ki &= !(1 << 6);
        }
        if (p & button_bits::DOWN) != 0 {
            ki &= !(1 << 7);
        }
        if (p & button_bits::R) != 0 {
            ki &= !(1 << 8);
        }
        if (p & button_bits::L) != 0 {
            ki &= !(1 << 9);
        }
        self.keyinput = ki;

        // Touch screen: Display 1 (Bottom Screen) absolute 0..255 x 0..191
        let active_touch = (input.pointer_flags & pointer_flags::ACTIVE) != 0
            && (input.pointer_flags & pointer_flags::RELATIVE) == 0
            && input.pointer_display_id() == 1;
        self.pen_down = active_touch;
        if active_touch {
            self.touch_x = input.pointer_x.clamp(0, (NDS_SCREEN_WIDTH - 1) as i16) as u16;
            self.touch_y = input.pointer_y.clamp(0, (NDS_SCREEN_HEIGHT - 1) as i16) as u16;
        }

        // External keys (ARM7 `EXTKEYIN`): X (bit 0), Y (bit 1), Pen Down (bit 6, active-low),
        // Lid Closed (bit 7, active-high = 1 when closed).
        let was_lid_closed = self.lid_closed;
        let lid_now = (p & button_bits::LID) != 0;
        self.lid_closed = lid_now;
        if was_lid_closed && !lid_now {
            // Opening the NDS hinge raises ARM7 IRQ bit 22 (`HINGE`).
            self.if7 |= irq_bits::HINGE;
        }

        let mut ext: u16 = 0x007F;
        if (p & button_bits::X) != 0 {
            ext &= !(1 << 0);
        }
        if (p & button_bits::Y) != 0 {
            ext &= !(1 << 1);
        }
        if self.pen_down {
            ext &= !(1 << 6);
        }
        if lid_now {
            ext |= 1 << 7;
        }
        self.extkeyin = ext;

        // Microphone ADC state
        self.mic_level = input.mic_level;
        self.mic_flags = input.mic_flags;

        // Evaluate KEYCNT IRQs on both CPUs
        self.check_keypad_irq();
    }

    fn check_keypad_irq(&mut self) {
        let pressed_mask = (!self.keyinput) & 0x03FF;
        if check_keycnt_match(self.keycnt9, pressed_mask) {
            self.if9 |= irq_bits::KEYPAD;
        }
        if check_keycnt_match(self.keycnt7, pressed_mask) {
            self.if7 |= irq_bits::KEYPAD;
        }
    }

    /// Generates the next deterministic 12-bit Microphone ADC sample (`0..=0x0FFF`).
    #[inline]
    pub fn sample_mic_adc(&mut self) -> u16 {
        if (self.mic_flags & mic_flags::LIVE_MIC) != 0 {
            (u16::from(self.mic_level) << 4) & 0x0FFF
        } else if (self.mic_flags & mic_flags::SYNTHETIC_BLOW) != 0 {
            // Deterministic 16-bit Galois LFSR scaled by mic_level (default loud blow if 0).
            let bit = self.mic_lfsr & 1;
            self.mic_lfsr >>= 1;
            if bit != 0 {
                self.mic_lfsr ^= 0xB400;
            }
            let amp = i32::from(if self.mic_level == 0 {
                224
            } else {
                self.mic_level
            });
            let signed = ((self.mic_lfsr & 0xFF) as i32) - 128;
            let sample = 0x0800 + ((signed * amp) >> 4);
            sample.clamp(0, 0x0FFF) as u16
        } else {
            0x0800
        }
    }

    // ---- Interrupt & Dirty-Page / SMC Tracking Helpers ----

    /// Keeps ARM9 `IF` bit 21 (`GXFIFO`) level-asserted while the `GXSTAT` FIFO IRQ condition holds.
    #[inline]
    pub fn sync_gx_fifo_irq(&mut self) {
        if self.gx3d.gx_fifo_irq_active() {
            self.if9 |= irq_bits::GXFIFO;
        }
    }

    #[inline]
    pub const fn arm9_irq_pending(&self) -> bool {
        (self.ie9 & self.if9) != 0
    }

    #[inline]
    pub const fn arm9_irq_asserted(&self) -> bool {
        (self.ime9 & 1) != 0 && self.arm9_irq_pending()
    }

    #[inline]
    pub const fn arm7_irq_pending(&self) -> bool {
        (self.ie7 & self.if7) != 0
    }

    #[inline]
    pub const fn arm7_irq_asserted(&self) -> bool {
        (self.ime7 & 1) != 0 && self.arm7_irq_pending()
    }

    /// Marks Main RAM 4 KiB page `page_idx` dirty in `fastmem` and flags cross-CPU SMC invalidation.
    #[inline(always)]
    pub fn mark_main_ram_dirty(&mut self, page_idx: usize, inv_arm9: bool, inv_arm7: bool) {
        self.fastmem.dirty_bitset_mut().mark_dirty(page_idx);
        let word = page_idx >> 6;
        let bit = 1u64 << (page_idx & 63);
        if inv_arm9 {
            self.arm9_smc_pages[word] |= bit;
            self.arm9_smc_any = true;
        }
        if inv_arm7 {
            self.arm7_smc_pages[word] |= bit;
            self.arm7_smc_any = true;
        }
    }

    /// Helper to read `u32` from Main RAM at raw offset `off` (wraps within 4 MiB).
    #[inline(always)]
    pub fn read_main_ram_u32(&self, off: usize) -> u32 {
        let a = off & (MAIN_RAM_BYTES - 1) & !3;
        u32::from_le_bytes([
            self.main_ram[a],
            self.main_ram[a + 1],
            self.main_ram[a + 2],
            self.main_ram[a + 3],
        ])
    }

    /// Helper to write `u32` into Main RAM at raw offset `off` (marks Fastmem dirty & both CPUs' SMC).
    #[inline(always)]
    pub fn write_main_ram_u32_both_smc(&mut self, off: usize, val: u32) {
        let a = off & (MAIN_RAM_BYTES - 1) & !3;
        self.main_ram[a..a + 4].copy_from_slice(&val.to_le_bytes());
        self.mark_main_ram_dirty(a >> PAGE_SHIFT, true, true);
    }

    // ---- Shared WRAM Address Translation ----

    #[inline(always)]
    fn map_arm9_sh_wram(&self, addr: u32) -> Option<usize> {
        let off = addr as usize;
        match self.wramcnt & 3 {
            0 => Some(off & 0x7FFF),
            1 => Some(0x4000 | (off & 0x3FFF)),
            2 => Some(off & 0x3FFF),
            _ => None,
        }
    }

    #[inline(always)]
    fn map_arm7_wram(&self, addr: u32) -> (bool, usize) {
        // Returns (is_arm7_private, offset)
        let off = addr as usize;
        if (addr & 0x0080_0000) != 0 {
            return (true, off & (ARM7_WRAM_BYTES - 1));
        }
        match self.wramcnt & 3 {
            0 => (true, off & (ARM7_WRAM_BYTES - 1)),
            1 => (false, off & 0x3FFF),
            2 => (false, 0x4000 | (off & 0x3FFF)),
            _ => (false, off & 0x7FFF),
        }
    }

    // ---- BIOS Helpers ----

    #[inline]
    fn read_bios9_u32(&self, addr: u32) -> u32 {
        let off = (addr as usize) & (BIOS9_BYTES - 1) & !3;
        if let Some(rom) = &self.bios9 {
            if off + 4 <= rom.len() {
                return u32::from_le_bytes([rom[off], rom[off + 1], rom[off + 2], rom[off + 3]]);
            }
        }
        let word_idx = off >> 2;
        HLE_BIOS9_WORDS
            .get(word_idx)
            .copied()
            .unwrap_or(0xE1A0_0000)
    }

    #[inline]
    fn read_bios7_u32(&self, addr: u32) -> u32 {
        let off = (addr as usize) & (BIOS7_BYTES - 1) & !3;
        if let Some(rom) = &self.bios7 {
            if off + 4 <= rom.len() {
                return u32::from_le_bytes([rom[off], rom[off + 1], rom[off + 2], rom[off + 3]]);
            }
        }
        let word_idx = off >> 2;
        HLE_BIOS7_WORDS
            .get(word_idx)
            .copied()
            .unwrap_or(0xE1A0_0000)
    }

    // ---- Gamecard Ownership ----

    #[inline]
    pub const fn arm7_owns_gamecard(&self) -> bool {
        (self.exmemcnt & (1 << 11)) != 0
    }

    // ---- Side-Effect-Free Peeks (for Block Cache Decode & Debugger) ----

    pub fn arm9_peek32(&self, addr: u32) -> u32 {
        let a = addr & !3;
        // Instruction/debugger peek checks ITCM (when enabled & not load-only)
        if self.cp15_shadow.contains_itcm(a) && !self.cp15_shadow.itcm_load_mode() {
            let off = (a as usize) & (ITCM_BYTES - 1);
            return u32::from_le_bytes([
                self.itcm[off],
                self.itcm[off + 1],
                self.itcm[off + 2],
                self.itcm[off + 3],
            ]);
        }
        if a >= 0xFFFF_0000 {
            return self.read_bios9_u32(a);
        }
        match a >> 24 {
            0x02 => self.read_main_ram_u32(a as usize),
            0x03 => {
                if let Some(off) = self.map_arm9_sh_wram(a) {
                    u32::from_le_bytes([
                        self.sh_wram[off],
                        self.sh_wram[off + 1],
                        self.sh_wram[off + 2],
                        self.sh_wram[off + 3],
                    ])
                } else {
                    0
                }
            }
            0x05 => self.vram.read_palette_u32(a as usize),
            0x06 => self.vram.arm9_read32(a),
            0x07 => self.vram.read_oam_u32(a as usize),
            0x08 | 0x09 => 0xFFFF_FFFF,
            _ => 0,
        }
    }

    /// Data-aware side-effect-free peek for ARM9 debugger (`ARM9_BUS` memory region).
    pub fn arm9_peek8_data(&self, addr: u32) -> u8 {
        if self.cp15_shadow.contains_dtcm(addr) && !self.cp15_shadow.dtcm_load_mode() {
            let off = (addr.wrapping_sub(self.cp15_shadow.dtcm_base()) as usize) & (DTCM_BYTES - 1);
            return self.dtcm[off];
        }
        if self.cp15_shadow.contains_itcm(addr) && !self.cp15_shadow.itcm_load_mode() {
            return self.itcm[(addr as usize) & (ITCM_BYTES - 1)];
        }
        let word = self.arm9_peek32(addr & !3);
        (word >> ((addr & 3) * 8)) as u8
    }

    pub fn arm7_peek32(&self, addr: u32) -> u32 {
        let a = addr & !3;
        match a >> 24 {
            0x00 if a < BIOS7_BYTES as u32 => self.read_bios7_u32(a),
            0x02 => self.read_main_ram_u32(a as usize),
            0x03 => {
                let (is_priv, off) = self.map_arm7_wram(a);
                let src = if is_priv {
                    &self.arm7_wram
                } else {
                    &self.sh_wram
                };
                u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
            }
            0x06 => self.vram.arm7_read32(a),
            0x08 | 0x09 => 0xFFFF_FFFF,
            _ => 0,
        }
    }

    pub fn arm7_peek8(&self, addr: u32) -> u8 {
        let word = self.arm7_peek32(addr & !3);
        (word >> ((addr & 3) * 8)) as u8
    }

    // ---- ARM9 Memory & I/O Accessors ----

    #[inline(always)]
    const fn arm9_main_ram_data_cycles(&self) -> u32 {
        if self.cp15_shadow.dcache_enabled() {
            1
        } else {
            2
        }
    }

    #[inline(always)]
    const fn arm9_main_ram_fetch_cycles(&self) -> u32 {
        if self.cp15_shadow.icache_enabled() {
            1
        } else {
            2
        }
    }

    #[inline]
    pub fn arm9_read8(&mut self, addr: u32) -> (u8, u32) {
        if self.track_mem_access {
            self.last_mem_access = Some((0, addr, 0, false));
        }
        if self.cp15_shadow.contains_dtcm(addr) && !self.cp15_shadow.dtcm_load_mode() {
            let off = (addr.wrapping_sub(self.cp15_shadow.dtcm_base()) as usize) & (DTCM_BYTES - 1);
            return (self.dtcm[off], 1);
        }
        if self.cp15_shadow.contains_itcm(addr) && !self.cp15_shadow.itcm_load_mode() {
            return (self.itcm[(addr as usize) & (ITCM_BYTES - 1)], 1);
        }
        if addr >= 0xFFFF_0000 {
            let w = self.read_bios9_u32(addr);
            return ((w >> ((addr & 3) * 8)) as u8, 1);
        }
        match addr >> 24 {
            0x02 => (
                self.main_ram[(addr as usize) & (MAIN_RAM_BYTES - 1)],
                self.arm9_main_ram_data_cycles(),
            ),
            0x03 => {
                let v = self
                    .map_arm9_sh_wram(addr)
                    .map_or(0, |off| self.sh_wram[off]);
                (v, 1)
            }
            0x04 => (self.arm9_read_io8(addr), 1),
            0x05 => (self.vram.read_palette_u8(addr as usize), 1),
            0x06 => (self.vram.arm9_read8(addr), 1),
            0x07 => (self.vram.read_oam_u8(addr as usize), 1),
            0x08..=0x0A => (0xFF, 2),
            _ => (0, 1),
        }
    }

    #[inline]
    pub fn arm9_read16(&mut self, addr: u32) -> (u16, u32) {
        let a = addr & !1;
        if self.track_mem_access {
            self.last_mem_access = Some((0, a, 0, false));
        }
        if self.cp15_shadow.contains_dtcm(a) && !self.cp15_shadow.dtcm_load_mode() {
            let off = (a.wrapping_sub(self.cp15_shadow.dtcm_base()) as usize) & (DTCM_BYTES - 1);
            return (u16::from_le_bytes([self.dtcm[off], self.dtcm[off + 1]]), 1);
        }
        if self.cp15_shadow.contains_itcm(a) && !self.cp15_shadow.itcm_load_mode() {
            let off = (a as usize) & (ITCM_BYTES - 1);
            return (u16::from_le_bytes([self.itcm[off], self.itcm[off + 1]]), 1);
        }
        if a >= 0xFFFF_0000 {
            let w = self.read_bios9_u32(a);
            return ((w >> ((a & 2) * 8)) as u16, 1);
        }
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                (
                    u16::from_le_bytes([self.main_ram[off], self.main_ram[off + 1]]),
                    self.arm9_main_ram_data_cycles(),
                )
            }
            0x03 => {
                let v = self.map_arm9_sh_wram(a).map_or(0, |off| {
                    u16::from_le_bytes([self.sh_wram[off], self.sh_wram[off + 1]])
                });
                (v, 1)
            }
            0x04 => (self.arm9_read_io16(a), 1),
            0x05 => (self.vram.read_palette_u16(a as usize), 1),
            0x06 => (self.vram.arm9_read16(a), 1),
            0x07 => (self.vram.read_oam_u16(a as usize), 1),
            0x08..=0x0A => (0xFFFF, 2),
            _ => (0, 1),
        }
    }

    #[inline]
    pub fn arm9_read32(&mut self, addr: u32) -> (u32, u32) {
        let a = addr & !3;
        if self.track_mem_access {
            self.last_mem_access = Some((0, a, 0, false));
        }
        if self.cp15_shadow.contains_dtcm(a) && !self.cp15_shadow.dtcm_load_mode() {
            let off = (a.wrapping_sub(self.cp15_shadow.dtcm_base()) as usize) & (DTCM_BYTES - 1);
            return (
                u32::from_le_bytes([
                    self.dtcm[off],
                    self.dtcm[off + 1],
                    self.dtcm[off + 2],
                    self.dtcm[off + 3],
                ]),
                1,
            );
        }
        if self.cp15_shadow.contains_itcm(a) && !self.cp15_shadow.itcm_load_mode() {
            let off = (a as usize) & (ITCM_BYTES - 1);
            return (
                u32::from_le_bytes([
                    self.itcm[off],
                    self.itcm[off + 1],
                    self.itcm[off + 2],
                    self.itcm[off + 3],
                ]),
                1,
            );
        }
        if a >= 0xFFFF_0000 {
            return (self.read_bios9_u32(a), 1);
        }
        match a >> 24 {
            0x02 => (
                self.read_main_ram_u32(a as usize),
                self.arm9_main_ram_data_cycles(),
            ),
            0x03 => {
                let v = self.map_arm9_sh_wram(a).map_or(0, |off| {
                    u32::from_le_bytes([
                        self.sh_wram[off],
                        self.sh_wram[off + 1],
                        self.sh_wram[off + 2],
                        self.sh_wram[off + 3],
                    ])
                });
                (v, 1)
            }
            0x04 => (self.arm9_read_io32(a), 1),
            0x05 => (self.vram.read_palette_u32(a as usize), 1),
            0x06 => (self.vram.arm9_read32(a), 1),
            0x07 => (self.vram.read_oam_u32(a as usize), 1),
            0x08..=0x0A => (0xFFFF_FFFF, 2),
            _ => (0, 1),
        }
    }

    #[inline]
    pub fn arm9_write8(&mut self, addr: u32, val: u8) -> u32 {
        if self.track_mem_access {
            self.last_mem_access = Some((0, addr, u32::from(val), true));
        }
        if self.cp15_shadow.contains_dtcm(addr) {
            let off = (addr.wrapping_sub(self.cp15_shadow.dtcm_base()) as usize) & (DTCM_BYTES - 1);
            self.dtcm[off] = val;
            return 1;
        }
        if self.cp15_shadow.contains_itcm(addr) {
            self.itcm[(addr as usize) & (ITCM_BYTES - 1)] = val;
            return 1;
        }
        match addr >> 24 {
            0x02 => {
                let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram[off] = val;
                self.mark_main_ram_dirty(off >> PAGE_SHIFT, false, true);
                self.arm9_main_ram_data_cycles()
            }
            0x03 => {
                if let Some(off) = self.map_arm9_sh_wram(addr) {
                    self.sh_wram[off] = val;
                }
                1
            }
            0x04 => {
                self.arm9_write_io8(addr, val);
                1
            }
            // Hardware ignores 8-bit writes to Palette RAM, VRAM, and OAM on ARM9.
            0x05..=0x07 => 1,
            _ => 1,
        }
    }

    #[inline]
    pub fn arm9_write16(&mut self, addr: u32, val: u16) -> u32 {
        let a = addr & !1;
        if self.track_mem_access {
            self.last_mem_access = Some((0, a, u32::from(val), true));
        }
        if self.cp15_shadow.contains_dtcm(a) {
            let off = (a.wrapping_sub(self.cp15_shadow.dtcm_base()) as usize) & (DTCM_BYTES - 1);
            let le = val.to_le_bytes();
            self.dtcm[off] = le[0];
            self.dtcm[off + 1] = le[1];
            return 1;
        }
        if self.cp15_shadow.contains_itcm(a) {
            let off = (a as usize) & (ITCM_BYTES - 1);
            let le = val.to_le_bytes();
            self.itcm[off] = le[0];
            self.itcm[off + 1] = le[1];
            return 1;
        }
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                let le = val.to_le_bytes();
                self.main_ram[off] = le[0];
                self.main_ram[off + 1] = le[1];
                self.mark_main_ram_dirty(off >> PAGE_SHIFT, false, true);
                self.arm9_main_ram_data_cycles()
            }
            0x03 => {
                if let Some(off) = self.map_arm9_sh_wram(a) {
                    let le = val.to_le_bytes();
                    self.sh_wram[off] = le[0];
                    self.sh_wram[off + 1] = le[1];
                }
                1
            }
            0x04 => {
                self.arm9_write_io16(a, val);
                1
            }
            0x05 => {
                self.vram.write_palette_u16(a as usize, val);
                1
            }
            0x06 => {
                self.vram.arm9_write16(a, val);
                1
            }
            0x07 => {
                self.vram.write_oam_u16(a as usize, val);
                1
            }
            _ => 1,
        }
    }

    #[inline]
    pub fn arm9_write32(&mut self, addr: u32, val: u32) -> u32 {
        let a = addr & !3;
        if self.track_mem_access {
            self.last_mem_access = Some((0, a, val, true));
        }
        if self.cp15_shadow.contains_dtcm(a) {
            let off = (a.wrapping_sub(self.cp15_shadow.dtcm_base()) as usize) & (DTCM_BYTES - 1);
            self.dtcm[off..off + 4].copy_from_slice(&val.to_le_bytes());
            return 1;
        }
        if self.cp15_shadow.contains_itcm(a) {
            let off = (a as usize) & (ITCM_BYTES - 1);
            self.itcm[off..off + 4].copy_from_slice(&val.to_le_bytes());
            return 1;
        }
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                self.mark_main_ram_dirty(off >> PAGE_SHIFT, false, true);
                self.arm9_main_ram_data_cycles()
            }
            0x03 => {
                if let Some(off) = self.map_arm9_sh_wram(a) {
                    self.sh_wram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                1
            }
            0x04 => {
                self.arm9_write_io32(a, val);
                1
            }
            0x05 => {
                self.vram.write_palette_u32(a as usize, val);
                1
            }
            0x06 => {
                self.vram.arm9_write32(a, val);
                1
            }
            0x07 => {
                self.vram.write_oam_u32(a as usize, val);
                1
            }
            _ => 1,
        }
    }

    // ---- ARM9 I/O Registers (`$0400_0000..$0410_FFFF`) ----

    fn read_dispstat(&self, is_arm7: bool) -> u16 {
        let raw = if is_arm7 {
            self.dispstat7
        } else {
            self.dispstat9
        };
        let lyc = ((raw >> 8) & 0xFF) | (((raw >> 7) & 1) << 8);
        let mut status = raw & 0xFFB8;
        if (NDS_VISIBLE_SCANLINES..262).contains(&self.scanline) {
            status |= 1 << 0; // VBlank
        }
        if self.in_hblank {
            status |= 1 << 1; // HBlank
        }
        if self.scanline == lyc {
            status |= 1 << 2; // VCount match
        }
        status
    }

    fn read_ipcfifocnt(&self, is_arm7: bool) -> u16 {
        let (cnt, send_fifo, recv_fifo) = if is_arm7 {
            (self.ipcfifocnt7, &self.fifo_7to9, &self.fifo_9to7)
        } else {
            (self.ipcfifocnt9, &self.fifo_9to7, &self.fifo_7to9)
        };
        let mut out = cnt & 0xC404;
        if send_fifo.is_empty() {
            out |= 1 << 0;
        }
        if send_fifo.is_full() {
            out |= 1 << 1;
        }
        if recv_fifo.is_empty() {
            out |= 1 << 8;
        }
        if recv_fifo.is_full() {
            out |= 1 << 9;
        }
        out
    }

    fn write_ipcfifocnt(&mut self, is_arm7: bool, val: u16) {
        let prev = if is_arm7 {
            self.ipcfifocnt7
        } else {
            self.ipcfifocnt9
        };
        let mut next = (prev & 0x4000) | (val & 0x8404);
        if (val & (1 << 14)) != 0 {
            next &= !0x4000; // Write 1 clears error flag
        }
        if (val & (1 << 3)) != 0 {
            if is_arm7 {
                self.fifo_7to9.clear();
            } else {
                self.fifo_9to7.clear();
            }
        }
        let (send_empty, recv_not_empty) = if is_arm7 {
            self.ipcfifocnt7 = next;
            (self.fifo_7to9.is_empty(), !self.fifo_9to7.is_empty())
        } else {
            self.ipcfifocnt9 = next;
            (self.fifo_9to7.is_empty(), !self.fifo_7to9.is_empty())
        };

        // Rising edge of Send-Empty IRQ enable while empty, or Recv-Not-Empty while non-empty
        let irq_target = if is_arm7 {
            &mut self.if7
        } else {
            &mut self.if9
        };
        if (prev & (1 << 2)) == 0 && (next & (1 << 2)) != 0 && send_empty {
            *irq_target |= irq_bits::IPC_SEND_EMPTY;
        }
        if (prev & (1 << 10)) == 0 && (next & (1 << 10)) != 0 && recv_not_empty {
            *irq_target |= irq_bits::IPC_RECV_NOT_EMPTY;
        }
        self.ipc_sync_wakeup = true;
    }

    fn write_ipcfifosend(&mut self, is_arm7: bool, word: u32) {
        let enabled = if is_arm7 {
            (self.ipcfifocnt7 & (1 << 15)) != 0
        } else {
            (self.ipcfifocnt9 & (1 << 15)) != 0
        };
        if !enabled {
            return;
        }
        let was_empty = if is_arm7 {
            self.fifo_7to9.is_empty()
        } else {
            self.fifo_9to7.is_empty()
        };
        let pushed = if is_arm7 {
            self.fifo_7to9.push(word)
        } else {
            self.fifo_9to7.push(word)
        };
        if !pushed {
            if is_arm7 {
                self.ipcfifocnt7 |= 1 << 14;
            } else {
                self.ipcfifocnt9 |= 1 << 14;
            }
        } else if was_empty {
            if is_arm7 {
                if (self.ipcfifocnt9 & (1 << 10)) != 0 {
                    self.if9 |= irq_bits::IPC_RECV_NOT_EMPTY;
                }
            } else if (self.ipcfifocnt7 & (1 << 10)) != 0 {
                self.if7 |= irq_bits::IPC_RECV_NOT_EMPTY;
            }
        }
        self.ipc_sync_wakeup = true;
    }

    fn read_ipcfiforecv(&mut self, is_arm7: bool) -> u32 {
        let enabled = if is_arm7 {
            (self.ipcfifocnt7 & (1 << 15)) != 0
        } else {
            (self.ipcfifocnt9 & (1 << 15)) != 0
        };
        if !enabled {
            return if is_arm7 {
                self.fifo_9to7.last_read()
            } else {
                self.fifo_7to9.last_read()
            };
        }
        let popped = if is_arm7 {
            self.fifo_9to7.pop()
        } else {
            self.fifo_7to9.pop()
        };
        match popped {
            Ok(word) => {
                let now_empty = if is_arm7 {
                    self.fifo_9to7.is_empty()
                } else {
                    self.fifo_7to9.is_empty()
                };
                if now_empty {
                    if is_arm7 {
                        if (self.ipcfifocnt9 & (1 << 2)) != 0 {
                            self.if9 |= irq_bits::IPC_SEND_EMPTY;
                        }
                    } else if (self.ipcfifocnt7 & (1 << 2)) != 0 {
                        self.if7 |= irq_bits::IPC_SEND_EMPTY;
                    }
                }
                self.ipc_sync_wakeup = true;
                word
            }
            Err(last) => {
                if is_arm7 {
                    self.ipcfifocnt7 |= 1 << 14;
                } else {
                    self.ipcfifocnt9 |= 1 << 14;
                }
                last
            }
        }
    }

    fn arm9_read_io8(&mut self, addr: u32) -> u8 {
        if (0x0400_0240..=0x0400_0249).contains(&addr) {
            return match addr & 0xFFF {
                0x240 => self.vram.read_vramcnt(0),
                0x241 => self.vram.read_vramcnt(1),
                0x242 => self.vram.read_vramcnt(2),
                0x243 => self.vram.read_vramcnt(3),
                0x244 => self.vram.read_vramcnt(4),
                0x245 => self.vram.read_vramcnt(5),
                0x246 => self.vram.read_vramcnt(6),
                0x247 => self.wramcnt & 3,
                0x248 => self.vram.read_vramcnt(7),
                0x249 => self.vram.read_vramcnt(8),
                _ => 0,
            };
        }
        if addr == 0x0400_0300 {
            return self.postflg9;
        }
        if (0x0400_01A8..=0x0400_01AF).contains(&addr) && !self.arm7_owns_gamecard() {
            return self
                .cart
                .as_ref()
                .map_or(0, |c| c.read_cmd_byte((addr - 0x0400_01A8) as usize));
        }
        if addr == 0x0400_01A2 && !self.arm7_owns_gamecard() {
            return self
                .cart
                .as_ref()
                .map_or(0xFF, NdsCartridge::read_auxspidata);
        }
        let w = self.arm9_read_io32(addr & !3);
        (w >> ((addr & 3) * 8)) as u8
    }

    fn arm9_read_io16(&mut self, addr: u32) -> u16 {
        let a = addr & !1;
        if a == 0x0400_0004 {
            return self.read_dispstat(false);
        }
        if a == 0x0400_0006 {
            return self.scanline;
        }
        if a == 0x0400_0060 {
            return self.gx3d.disp3dcnt;
        }
        if (0x0400_0000..=0x0400_006E).contains(&a) {
            return self.ppu2d.engine_a.read_reg16(a - 0x0400_0000);
        }
        if (0x0400_1000..=0x0400_106E).contains(&a) {
            return self.ppu2d.engine_b.read_reg16(a - 0x0400_1000);
        }
        if (0x0400_0100..=0x0400_010E).contains(&a) {
            let ch = ((a - 0x0400_0100) >> 2) as usize;
            return if (a & 2) == 0 {
                self.timers9[ch].counter
            } else {
                self.timers9[ch].cnt
            };
        }
        match a {
            0x0400_0130 => self.keyinput,
            0x0400_0132 => self.keycnt9,
            0x0400_0180 => self.ipcsync9,
            0x0400_0184 => self.read_ipcfifocnt(false),
            0x0400_01A0 if !self.arm7_owns_gamecard() => {
                self.cart.as_ref().map_or(0, NdsCartridge::read_auxspicnt)
            }
            0x0400_01A2 if !self.arm7_owns_gamecard() => self
                .cart
                .as_ref()
                .map_or(0xFF, |c| u16::from(c.read_auxspidata())),
            0x0400_0204 => self.exmemcnt,
            0x0400_0208 => (self.ime9 & 1) as u16,
            0x0400_0240..=0x0400_0248 => {
                let lo = u16::from(self.arm9_read_io8(a));
                let hi = u16::from(self.arm9_read_io8(a + 1));
                lo | (hi << 8)
            }
            0x0400_0280 => self.math.divcnt,
            0x0400_02B0 => self.math.sqrtcnt,
            0x0400_0300 => u16::from(self.postflg9),
            0x0400_0304 => self.ppu2d.powcnt1,
            _ => {
                let w = self.arm9_read_io32(a & !3);
                (w >> ((a & 2) * 8)) as u16
            }
        }
    }

    fn arm9_read_io32(&mut self, addr: u32) -> u32 {
        let a = addr & !3;
        if a == 0x0410_0000 {
            return self.read_ipcfiforecv(false);
        }
        if a == 0x0410_0010 && !self.arm7_owns_gamecard() {
            if let Some(cart) = self.cart.as_mut() {
                let (w, irq) = cart.read_gamecard_data();
                if irq {
                    self.if9 |= irq_bits::GAMECARD_DONE;
                }
                return w;
            }
            return 0xFFFF_FFFF;
        }
        if (0x0400_0000..=0x0400_006C).contains(&a) {
            if a == 0x0400_0000 {
                return self.ppu2d.engine_a.dispcnt;
            }
            if a == 0x0400_0004 {
                return u32::from(self.read_dispstat(false)) | (u32::from(self.scanline) << 16);
            }
            if a == 0x0400_0060 {
                return u32::from(self.gx3d.disp3dcnt);
            }
            if a == 0x0400_0064 {
                return self.ppu2d.dispcapcnt;
            }
            let off = a - 0x0400_0000;
            let lo = u32::from(self.ppu2d.engine_a.read_reg16(off));
            let hi = u32::from(self.ppu2d.engine_a.read_reg16(off + 2));
            return lo | (hi << 16);
        }
        if (0x0400_1000..=0x0400_106C).contains(&a) {
            if a == 0x0400_1000 {
                return self.ppu2d.engine_b.dispcnt;
            }
            let off = a - 0x0400_1000;
            let lo = u32::from(self.ppu2d.engine_b.read_reg16(off));
            let hi = u32::from(self.ppu2d.engine_b.read_reg16(off + 2));
            return lo | (hi << 16);
        }
        if (0x0400_0240..=0x0400_0248).contains(&a) {
            let b0 = u32::from(self.arm9_read_io8(a));
            let b1 = u32::from(self.arm9_read_io8(a + 1));
            let b2 = u32::from(self.arm9_read_io8(a + 2));
            let b3 = u32::from(self.arm9_read_io8(a + 3));
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (0x0400_00B0..0x0400_00E0).contains(&a) {
            let off = a - 0x0400_00B0;
            let ch = (off / 12) as usize;
            return match off % 12 {
                0 => self.dma9[ch].sad,
                4 => self.dma9[ch].dad,
                _ => self.dma9[ch].cnt,
            };
        }
        if (0x0400_00E0..0x0400_00F0).contains(&a) {
            return self.dma9[((a - 0x0400_00E0) >> 2) as usize].fill;
        }
        if (0x0400_0100..0x0400_0110).contains(&a) {
            let ch = ((a - 0x0400_0100) >> 2) as usize;
            return u32::from(self.timers9[ch].counter) | (u32::from(self.timers9[ch].cnt) << 16);
        }
        if (0x0400_0600..=0x0400_06A4).contains(&a) {
            return self.gx3d.read_mmio32(a - 0x0400_0000);
        }
        match a {
            0x0400_0130 => u32::from(self.keyinput) | (u32::from(self.keycnt9) << 16),
            0x0400_0180 => u32::from(self.ipcsync9),
            0x0400_0184 => u32::from(self.read_ipcfifocnt(false)),
            0x0400_01A0 if !self.arm7_owns_gamecard() => {
                let lo = self.cart.as_ref().map_or(0, NdsCartridge::read_auxspicnt);
                let hi = self
                    .cart
                    .as_ref()
                    .map_or(0xFF, |c| u16::from(c.read_auxspidata()));
                u32::from(lo) | (u32::from(hi) << 16)
            }
            0x0400_01A4 if !self.arm7_owns_gamecard() => {
                self.cart.as_ref().map_or(0, NdsCartridge::read_romctrl)
            }
            0x0400_0204 => u32::from(self.exmemcnt),
            0x0400_0208 => self.ime9 & 1,
            0x0400_0210 => self.ie9,
            0x0400_0214 => self.if9,
            0x0400_0280 => u32::from(self.math.divcnt),
            0x0400_0290 => self.math.div_numer as u32,
            0x0400_0294 => (self.math.div_numer as u64 >> 32) as u32,
            0x0400_0298 => self.math.div_denom as u32,
            0x0400_029C => (self.math.div_denom as u64 >> 32) as u32,
            0x0400_02A0 => self.math.div_result as u32,
            0x0400_02A4 => (self.math.div_result as u64 >> 32) as u32,
            0x0400_02A8 => self.math.divrem_result as u32,
            0x0400_02AC => (self.math.divrem_result as u64 >> 32) as u32,
            0x0400_02B0 => u32::from(self.math.sqrtcnt),
            0x0400_02B4 => self.math.sqrt_result,
            0x0400_02B8 => self.math.sqrt_param as u32,
            0x0400_02BC => (self.math.sqrt_param >> 32) as u32,
            0x0400_0300 => u32::from(self.postflg9),
            0x0400_0304 => u32::from(self.ppu2d.powcnt1),
            _ => 0,
        }
    }

    fn arm9_write_io8(&mut self, addr: u32, val: u8) {
        if (0x0400_0240..=0x0400_0249).contains(&addr) {
            let io_off = addr & 0xFFF;
            if io_off == 0x247 {
                self.wramcnt = val & 3;
                self.arm9_full_icache_dirty = true;
                self.arm7_full_icache_dirty = true;
            } else {
                self.vram.write_vramcnt_io(io_off, val);
            }
            return;
        }
        if addr == 0x0400_0300 {
            self.postflg9 = (self.postflg9 & 1) | (val & 3);
            return;
        }
        if (0x0400_01A8..=0x0400_01AF).contains(&addr) && !self.arm7_owns_gamecard() {
            if let Some(cart) = self.cart.as_mut() {
                cart.write_cmd_byte((addr - 0x0400_01A8) as usize, val);
            }
            return;
        }
        if addr == 0x0400_01A2 && !self.arm7_owns_gamecard() {
            if let Some(cart) = self.cart.as_mut() {
                cart.write_auxspidata(val);
            }
            return;
        }
        if (0x0400_0214..=0x0400_0217).contains(&addr) {
            let shift = (addr - 0x0400_0214) * 8;
            self.if9 &= !(u32::from(val) << shift);
            self.sync_gx_fifo_irq();
            return;
        }
        if (0x0400_0600..=0x0400_0603).contains(&addr) {
            match addr {
                0x0400_0601 => self.gx3d.write_gxstat_lo(u16::from(val) << 8),
                0x0400_0603 => {
                    self.gx3d.write_gxstat_hi(u16::from(val) << 8);
                    self.sync_gx_fifo_irq();
                }
                _ => {}
            }
            return;
        }
        if addr == 0x0400_0340 {
            self.gx3d.alpha_test_ref = val & 0x1F;
            return;
        }
        if (0x0400_0360..0x0400_0380).contains(&addr) {
            self.gx3d.fog_table[(addr - 0x0400_0360) as usize] = val & 0x7F;
            return;
        }
        let aligned = addr & !1;
        let cur = self.arm9_read_io16(aligned);
        let merged = if (addr & 1) != 0 {
            (cur & 0x00FF) | (u16::from(val) << 8)
        } else {
            (cur & 0xFF00) | u16::from(val)
        };
        self.arm9_write_io16(aligned, merged);
    }

    fn arm9_write_io16(&mut self, addr: u32, val: u16) {
        let a = addr & !1;
        if a == 0x0400_0004 {
            self.dispstat9 = val & 0xFFB8;
            return;
        }
        if a == 0x0400_0060 {
            self.gx3d.disp3dcnt = val;
            return;
        }
        if a == 0x0400_0064 {
            self.ppu2d.dispcapcnt = (self.ppu2d.dispcapcnt & 0xFFFF_0000) | u32::from(val);
            return;
        }
        if a == 0x0400_0066 {
            self.ppu2d.dispcapcnt = (self.ppu2d.dispcapcnt & 0x0000_FFFF) | (u32::from(val) << 16);
            return;
        }
        if (0x0400_0000..=0x0400_006E).contains(&a) {
            self.ppu2d.engine_a.write_reg16(a - 0x0400_0000, val);
            return;
        }
        if (0x0400_1000..=0x0400_106E).contains(&a) {
            self.ppu2d.engine_b.write_reg16(a - 0x0400_1000, val);
            return;
        }
        if (0x0400_00B0..0x0400_00E0).contains(&a) {
            let off = a - 0x0400_00B0;
            let ch = (off / 12) as usize;
            let sub = off % 12;
            match sub {
                0 => self.dma9[ch].sad = (self.dma9[ch].sad & 0xFFFF_0000) | u32::from(val),
                2 => self.dma9[ch].sad = (self.dma9[ch].sad & 0x0000_FFFF) | (u32::from(val) << 16),
                4 => self.dma9[ch].dad = (self.dma9[ch].dad & 0xFFFF_0000) | u32::from(val),
                6 => self.dma9[ch].dad = (self.dma9[ch].dad & 0x0000_FFFF) | (u32::from(val) << 16),
                8 => self.dma9[ch].cnt = (self.dma9[ch].cnt & 0xFFFF_0000) | u32::from(val),
                10 => {
                    let next = (self.dma9[ch].cnt & 0x0000_FFFF) | (u32::from(val) << 16);
                    self.write_arm9_dmacnt(ch, next);
                }
                _ => {}
            }
            return;
        }
        if (0x0400_00E0..0x0400_00F0).contains(&a) {
            let ch = ((a - 0x0400_00E0) >> 2) as usize;
            if (a & 2) == 0 {
                self.dma9[ch].fill = (self.dma9[ch].fill & 0xFFFF_0000) | u32::from(val);
            } else {
                self.dma9[ch].fill = (self.dma9[ch].fill & 0x0000_FFFF) | (u32::from(val) << 16);
            }
            return;
        }
        if (0x0400_0100..=0x0400_010E).contains(&a) {
            let ch = ((a - 0x0400_0100) >> 2) as usize;
            if (a & 2) == 0 {
                self.timers9[ch].reload = val;
            } else {
                self.timers9[ch].write_cnt(val);
            }
            return;
        }
        if (0x0400_0240..=0x0400_0248).contains(&a) {
            self.arm9_write_io8(a, (val & 0xFF) as u8);
            self.arm9_write_io8(a + 1, (val >> 8) as u8);
            return;
        }
        if (0x0400_0330..=0x0400_03BE).contains(&a) {
            self.gx3d.write_mmio16(a - 0x0400_0000, val);
            return;
        }
        match a {
            0x0400_0132 => {
                self.keycnt9 = val & 0xC3FF;
                self.check_keypad_irq();
            }
            0x0400_0180 => {
                self.ipcsync9 = (self.ipcsync9 & 0x000F) | (val & 0x4F00);
                self.ipcsync7 = (self.ipcsync7 & !0x000F) | ((val >> 8) & 0x000F);
                if (val & (1 << 13)) != 0 && (self.ipcsync7 & (1 << 14)) != 0 {
                    self.if7 |= irq_bits::IPC_SYNC;
                }
                self.ipc_sync_wakeup = true;
            }
            0x0400_0184 => self.write_ipcfifocnt(false, val),
            0x0400_01A0 if !self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_auxspicnt(val);
                }
            }
            0x0400_01A2 if !self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_auxspidata((val & 0xFF) as u8);
                }
            }
            0x0400_01A8..=0x0400_01AE if !self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    let i = (a - 0x0400_01A8) as usize;
                    cart.write_cmd_byte(i, (val & 0xFF) as u8);
                    cart.write_cmd_byte(i + 1, (val >> 8) as u8);
                }
            }
            0x0400_0204 => {
                self.exmemcnt = val;
                self.exmemstat7 = (self.exmemstat7 & 0x007F) | (val & 0xFF80);
            }
            0x0400_0208 => self.ime9 = u32::from(val & 1),
            0x0400_0210 => self.ie9 = (self.ie9 & 0xFFFF_0000) | u32::from(val),
            0x0400_0212 => self.ie9 = (self.ie9 & 0x0000_FFFF) | (u32::from(val) << 16),
            0x0400_0214 => {
                self.if9 &= !u32::from(val);
                self.sync_gx_fifo_irq();
            }
            0x0400_0216 => {
                self.if9 &= !(u32::from(val) << 16);
                self.sync_gx_fifo_irq();
            }
            0x0400_0280 => {
                self.math.divcnt = (self.math.divcnt & 0x4000) | (val & 3);
                self.math.recompute_div();
            }
            0x0400_02B0 => {
                self.math.sqrtcnt = val & 1;
                self.math.recompute_sqrt();
            }
            0x0400_0300 => self.postflg9 = (self.postflg9 & 1) | ((val & 3) as u8),
            0x0400_0304 => self.ppu2d.powcnt1 = val & 0x820F,
            0x0400_0600 => self.gx3d.write_gxstat_lo(val),
            0x0400_0602 => {
                self.gx3d.write_gxstat_hi(val);
                self.sync_gx_fifo_irq();
            }
            _ => {}
        }
    }

    fn arm9_write_io32(&mut self, addr: u32, val: u32) {
        let a = addr & !3;
        if a == 0x0400_0000 {
            self.ppu2d.engine_a.write_reg32(0x00, val);
            return;
        }
        if a == 0x0400_1000 {
            self.ppu2d.engine_b.write_reg32(0x00, val);
            return;
        }
        if a == 0x0400_0064 {
            self.ppu2d.dispcapcnt = val;
            return;
        }
        if (0x0400_0028..=0x0400_003C).contains(&a) {
            self.ppu2d.engine_a.write_reg32(a - 0x0400_0000, val);
            return;
        }
        if (0x0400_1028..=0x0400_103C).contains(&a) {
            self.ppu2d.engine_b.write_reg32(a - 0x0400_1000, val);
            return;
        }
        if (0x0400_00B0..0x0400_00E0).contains(&a) {
            let off = a - 0x0400_00B0;
            let ch = (off / 12) as usize;
            match off % 12 {
                0 => self.dma9[ch].sad = val & 0x0FFF_FFFF,
                4 => self.dma9[ch].dad = val & 0x0FFF_FFFF,
                _ => self.write_arm9_dmacnt(ch, val),
            }
            return;
        }
        if (0x0400_00E0..0x0400_00F0).contains(&a) {
            self.dma9[((a - 0x0400_00E0) >> 2) as usize].fill = val;
            return;
        }
        if (0x0400_0330..=0x0400_0600).contains(&a) {
            self.gx3d.write_mmio32(a - 0x0400_0000, val);
            if a == 0x0400_0600 {
                self.sync_gx_fifo_irq();
            }
            return;
        }
        match a {
            0x0400_0188 => self.write_ipcfifosend(false, val),
            0x0400_01A4 if !self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    let done_irq = cart.write_romctrl(val);
                    if done_irq {
                        self.if9 |= irq_bits::GAMECARD_DONE;
                    }
                    if cart.data_ready() {
                        self.trigger_arm9_dma_timing(5);
                    }
                }
            }
            0x0400_01A8 if !self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_cmd_lo(val);
                }
            }
            0x0400_01AC if !self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_cmd_hi(val);
                }
            }
            0x0400_0208 => self.ime9 = val & 1,
            0x0400_0210 => self.ie9 = val,
            0x0400_0214 => {
                self.if9 &= !val;
                self.sync_gx_fifo_irq();
            }
            0x0400_0290 => {
                self.math.div_numer =
                    ((self.math.div_numer as u64 & 0xFFFF_FFFF_0000_0000) | u64::from(val)) as i64;
                self.math.recompute_div();
            }
            0x0400_0294 => {
                self.math.div_numer = ((self.math.div_numer as u64 & 0x0000_0000_FFFF_FFFF)
                    | (u64::from(val) << 32)) as i64;
                self.math.recompute_div();
            }
            0x0400_0298 => {
                self.math.div_denom =
                    ((self.math.div_denom as u64 & 0xFFFF_FFFF_0000_0000) | u64::from(val)) as i64;
                self.math.recompute_div();
            }
            0x0400_029C => {
                self.math.div_denom = ((self.math.div_denom as u64 & 0x0000_0000_FFFF_FFFF)
                    | (u64::from(val) << 32)) as i64;
                self.math.recompute_div();
            }
            0x0400_02B8 => {
                self.math.sqrt_param =
                    (self.math.sqrt_param & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                self.math.recompute_sqrt();
            }
            0x0400_02BC => {
                self.math.sqrt_param =
                    (self.math.sqrt_param & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                self.math.recompute_sqrt();
            }
            _ => {
                self.arm9_write_io16(a, (val & 0xFFFF) as u16);
                self.arm9_write_io16(a + 2, ((val >> 16) & 0xFFFF) as u16);
            }
        }
    }

    // ---- ARM7 Memory & I/O Accessors ----

    #[inline]
    pub fn arm7_read8(&mut self, addr: u32) -> (u8, u32) {
        if self.track_mem_access {
            self.last_mem_access = Some((1, addr, 0, false));
        }
        match addr >> 24 {
            0x00 if addr < BIOS7_BYTES as u32 => {
                let w = self.read_bios7_u32(addr);
                ((w >> ((addr & 3) * 8)) as u8, 1)
            }
            0x02 => (self.main_ram[(addr as usize) & (MAIN_RAM_BYTES - 1)], 2),
            0x03 => {
                let (is_priv, off) = self.map_arm7_wram(addr);
                let v = if is_priv {
                    self.arm7_wram[off]
                } else {
                    self.sh_wram[off]
                };
                (v, 1)
            }
            0x04 => (self.arm7_read_io8(addr), 1),
            0x06 => (self.vram.arm7_read8(addr), 1),
            0x08..=0x0A => (0xFF, 2),
            _ => (0, 1),
        }
    }

    #[inline]
    pub fn arm7_read16(&mut self, addr: u32) -> (u16, u32) {
        let a = addr & !1;
        if self.track_mem_access {
            self.last_mem_access = Some((1, a, 0, false));
        }
        match a >> 24 {
            0x00 if a < BIOS7_BYTES as u32 => {
                let w = self.read_bios7_u32(a);
                ((w >> ((a & 2) * 8)) as u16, 1)
            }
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                (
                    u16::from_le_bytes([self.main_ram[off], self.main_ram[off + 1]]),
                    2,
                )
            }
            0x03 => {
                let (is_priv, off) = self.map_arm7_wram(a);
                let src = if is_priv {
                    &self.arm7_wram
                } else {
                    &self.sh_wram
                };
                (u16::from_le_bytes([src[off], src[off + 1]]), 1)
            }
            0x04 => (self.arm7_read_io16(a), 1),
            0x06 => (self.vram.arm7_read16(a), 1),
            0x08..=0x0A => (0xFFFF, 2),
            _ => (0, 1),
        }
    }

    #[inline]
    pub fn arm7_read32(&mut self, addr: u32) -> (u32, u32) {
        let a = addr & !3;
        if self.track_mem_access {
            self.last_mem_access = Some((1, a, 0, false));
        }
        match a >> 24 {
            0x00 if a < BIOS7_BYTES as u32 => (self.read_bios7_u32(a), 1),
            0x02 => (self.read_main_ram_u32(a as usize), 2),
            0x03 => {
                let (is_priv, off) = self.map_arm7_wram(a);
                let src = if is_priv {
                    &self.arm7_wram
                } else {
                    &self.sh_wram
                };
                (
                    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]),
                    1,
                )
            }
            0x04 => (self.arm7_read_io32(a), 1),
            0x06 => (self.vram.arm7_read32(a), 1),
            0x08..=0x0A => (0xFFFF_FFFF, 2),
            _ => (0, 1),
        }
    }

    #[inline]
    pub fn arm7_write8(&mut self, addr: u32, val: u8) -> u32 {
        if self.track_mem_access {
            self.last_mem_access = Some((1, addr, u32::from(val), true));
        }
        match addr >> 24 {
            0x02 => {
                let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram[off] = val;
                self.mark_main_ram_dirty(off >> PAGE_SHIFT, true, false);
                2
            }
            0x03 => {
                let (is_priv, off) = self.map_arm7_wram(addr);
                if is_priv {
                    self.arm7_wram[off] = val;
                } else {
                    self.sh_wram[off] = val;
                }
                1
            }
            0x04 => {
                self.arm7_write_io8(addr, val);
                1
            }
            0x06 => {
                self.vram.arm7_write8(addr, val);
                1
            }
            _ => 1,
        }
    }

    #[inline]
    pub fn arm7_write16(&mut self, addr: u32, val: u16) -> u32 {
        let a = addr & !1;
        if self.track_mem_access {
            self.last_mem_access = Some((1, a, u32::from(val), true));
        }
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                let le = val.to_le_bytes();
                self.main_ram[off] = le[0];
                self.main_ram[off + 1] = le[1];
                self.mark_main_ram_dirty(off >> PAGE_SHIFT, true, false);
                2
            }
            0x03 => {
                let (is_priv, off) = self.map_arm7_wram(a);
                let le = val.to_le_bytes();
                if is_priv {
                    self.arm7_wram[off] = le[0];
                    self.arm7_wram[off + 1] = le[1];
                } else {
                    self.sh_wram[off] = le[0];
                    self.sh_wram[off + 1] = le[1];
                }
                1
            }
            0x04 => {
                self.arm7_write_io16(a, val);
                1
            }
            0x06 => {
                self.vram.arm7_write16(a, val);
                1
            }
            _ => 1,
        }
    }

    #[inline]
    pub fn arm7_write32(&mut self, addr: u32, val: u32) -> u32 {
        let a = addr & !3;
        if self.track_mem_access {
            self.last_mem_access = Some((1, a, val, true));
        }
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                self.mark_main_ram_dirty(off >> PAGE_SHIFT, true, false);
                2
            }
            0x03 => {
                let (is_priv, off) = self.map_arm7_wram(a);
                if is_priv {
                    self.arm7_wram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                } else {
                    self.sh_wram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
                1
            }
            0x04 => {
                self.arm7_write_io32(a, val);
                1
            }
            0x06 => {
                self.vram.arm7_write32(a, val);
                1
            }
            _ => 1,
        }
    }

    // ---- ARM7 I/O Registers (`$0400_0000..$0480_FFFF`) ----

    fn arm7_spi_transfer(&mut self, tx: u8) {
        if (self.spicnt & (1 << 15)) == 0 {
            self.spidata = 0;
            return;
        }
        let hold_cs = (self.spicnt & (1 << 11)) != 0;
        let device = (self.spicnt >> 8) & 3;
        self.spidata = match device {
            0 => self.power_mgr.transfer_byte(tx, hold_cs),
            1 => self.firmware_spi.transfer_byte(tx, hold_cs),
            2 => {
                let mic = self.sample_mic_adc();
                self.touch_mic.transfer_byte(
                    tx,
                    hold_cs,
                    self.pen_down,
                    self.touch_x,
                    self.touch_y,
                    mic,
                )
            }
            _ => 0,
        };
        if (self.spicnt & (1 << 14)) != 0 {
            self.if7 |= irq_bits::SPI;
        }
    }

    fn arm7_read_io8(&mut self, addr: u32) -> u8 {
        if (0x0480_0000..0x0481_0000).contains(&addr) {
            let w = self.wifi.read16(addr & 0xFFFE);
            return (w >> ((addr & 1) * 8)) as u8;
        }
        if (0x0400_0400..0x0400_0520).contains(&addr) {
            return self.audio.read_reg8(addr - 0x0400_0000);
        }
        match addr {
            0x0400_0138 => self.rtc.read(),
            0x0400_01A2 if self.arm7_owns_gamecard() => self
                .cart
                .as_ref()
                .map_or(0xFF, NdsCartridge::read_auxspidata),
            0x0400_01A8..=0x0400_01AF if self.arm7_owns_gamecard() => self
                .cart
                .as_ref()
                .map_or(0, |c| c.read_cmd_byte((addr - 0x0400_01A8) as usize)),
            0x0400_01C2 => self.spidata,
            0x0400_0240 => self.vram.read_vramstat(),
            0x0400_0241 => self.wramcnt & 3,
            0x0400_0300 => self.postflg7,
            0x0400_0301 => 0,
            _ => {
                let w = self.arm7_read_io32(addr & !3);
                (w >> ((addr & 3) * 8)) as u8
            }
        }
    }

    fn arm7_read_io16(&mut self, addr: u32) -> u16 {
        let a = addr & !1;
        if (0x0480_0000..0x0481_0000).contains(&a) {
            return self.wifi.read16(a & 0xFFFF);
        }
        if (0x0400_0400..0x0400_0520).contains(&a) {
            return self.audio.read_reg16(a - 0x0400_0000);
        }
        if (0x0400_0100..=0x0400_010E).contains(&a) {
            let ch = ((a - 0x0400_0100) >> 2) as usize;
            return if (a & 2) == 0 {
                self.timers7[ch].counter
            } else {
                self.timers7[ch].cnt
            };
        }
        match a {
            0x0400_0004 => self.read_dispstat(true),
            0x0400_0006 => self.scanline,
            0x0400_0130 => self.keyinput,
            0x0400_0132 => self.keycnt7,
            0x0400_0136 => self.extkeyin,
            0x0400_0138 => u16::from(self.rtc.read()),
            0x0400_0180 => self.ipcsync7,
            0x0400_0184 => self.read_ipcfifocnt(true),
            0x0400_01A0 if self.arm7_owns_gamecard() => {
                self.cart.as_ref().map_or(0, NdsCartridge::read_auxspicnt)
            }
            0x0400_01A2 if self.arm7_owns_gamecard() => self
                .cart
                .as_ref()
                .map_or(0xFF, |c| u16::from(c.read_auxspidata())),
            0x0400_01C0 => self.spicnt & !(1 << 7),
            0x0400_01C2 => u16::from(self.spidata),
            0x0400_0204 => self.exmemstat7,
            0x0400_0208 => (self.ime7 & 1) as u16,
            0x0400_0240 => {
                u16::from(self.vram.read_vramstat()) | (u16::from(self.wramcnt & 3) << 8)
            }
            0x0400_0300 => u16::from(self.postflg7),
            0x0400_0304 => self.powcnt2,
            _ => {
                let w = self.arm7_read_io32(a & !3);
                (w >> ((a & 2) * 8)) as u16
            }
        }
    }

    fn arm7_read_io32(&mut self, addr: u32) -> u32 {
        let a = addr & !3;
        if (0x0480_0000..0x0481_0000).contains(&a) {
            return self.wifi.read32(a & 0xFFFF);
        }
        if a == 0x0410_0000 {
            return self.read_ipcfiforecv(true);
        }
        if a == 0x0410_0010 && self.arm7_owns_gamecard() {
            if let Some(cart) = self.cart.as_mut() {
                let (w, irq) = cart.read_gamecard_data();
                if irq {
                    self.if7 |= irq_bits::GAMECARD_DONE;
                }
                return w;
            }
            return 0xFFFF_FFFF;
        }
        if (0x0400_0400..0x0400_0520).contains(&a) {
            return self.audio.read_reg32(a - 0x0400_0000);
        }
        if (0x0400_00B0..0x0400_00E0).contains(&a) {
            let off = a - 0x0400_00B0;
            let ch = (off / 12) as usize;
            return match off % 12 {
                0 => self.dma7[ch].sad,
                4 => self.dma7[ch].dad,
                _ => self.dma7[ch].cnt,
            };
        }
        if (0x0400_0100..0x0400_0110).contains(&a) {
            let ch = ((a - 0x0400_0100) >> 2) as usize;
            return u32::from(self.timers7[ch].counter) | (u32::from(self.timers7[ch].cnt) << 16);
        }
        match a {
            0x0400_0004 => u32::from(self.read_dispstat(true)) | (u32::from(self.scanline) << 16),
            0x0400_0130 => u32::from(self.keyinput) | (u32::from(self.keycnt7) << 16),
            0x0400_0134 => u32::from(self.extkeyin) << 16,
            0x0400_0138 => u32::from(self.rtc.read()),
            0x0400_0180 => u32::from(self.ipcsync7),
            0x0400_0184 => u32::from(self.read_ipcfifocnt(true)),
            0x0400_01A4 if self.arm7_owns_gamecard() => {
                self.cart.as_ref().map_or(0, NdsCartridge::read_romctrl)
            }
            0x0400_01C0 => u32::from(self.spicnt & !(1 << 7)) | (u32::from(self.spidata) << 16),
            0x0400_0204 => u32::from(self.exmemstat7),
            0x0400_0208 => self.ime7 & 1,
            0x0400_0210 => self.ie7,
            0x0400_0214 => self.if7,
            0x0400_0240 => {
                u32::from(self.vram.read_vramstat()) | (u32::from(self.wramcnt & 3) << 8)
            }
            0x0400_0300 => u32::from(self.postflg7),
            0x0400_0304 => u32::from(self.powcnt2),
            _ => 0,
        }
    }

    fn arm7_write_io8(&mut self, addr: u32, val: u8) {
        if (0x0480_0000..0x0481_0000).contains(&addr) {
            let aligned = addr & 0xFFFE;
            let cur = self.wifi.read16(aligned);
            let merged = if (addr & 1) != 0 {
                (cur & 0x00FF) | (u16::from(val) << 8)
            } else {
                (cur & 0xFF00) | u16::from(val)
            };
            self.wifi.write16(aligned, merged);
            if self.wifi.pending_irq() {
                self.if7 |= irq_bits::WIFI;
            }
            return;
        }
        if (0x0400_0400..0x0400_0520).contains(&addr) {
            self.audio.write_reg8(addr - 0x0400_0000, val);
            return;
        }
        match addr {
            0x0400_0138 => self.rtc.write(val),
            0x0400_01A2 if self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_auxspidata(val);
                }
            }
            0x0400_01A8..=0x0400_01AF if self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_cmd_byte((addr - 0x0400_01A8) as usize, val);
                }
            }
            0x0400_01C2 => self.arm7_spi_transfer(val),
            0x0400_0300 => self.postflg7 |= val & 1,
            0x0400_0301 => {
                // ARM7 HALTCNT: 0x80 = Halt, 0xC0 = Sleep
                if (val & 0xC0) == 0x80 || (val & 0xC0) == 0xC0 {
                    self.arm7_halt_req = true;
                }
            }
            _ => {
                let aligned = addr & !1;
                let cur = self.arm7_read_io16(aligned);
                let merged = if (addr & 1) != 0 {
                    (cur & 0x00FF) | (u16::from(val) << 8)
                } else {
                    (cur & 0xFF00) | u16::from(val)
                };
                self.arm7_write_io16(aligned, merged);
            }
        }
    }

    fn arm7_write_io16(&mut self, addr: u32, val: u16) {
        let a = addr & !1;
        if (0x0480_0000..0x0481_0000).contains(&a) {
            self.wifi.write16(a & 0xFFFF, val);
            if self.wifi.pending_irq() {
                self.if7 |= irq_bits::WIFI;
            }
            return;
        }
        if (0x0400_0400..0x0400_0520).contains(&a) {
            self.audio.write_reg16(a - 0x0400_0000, val);
            return;
        }
        if (0x0400_00B0..0x0400_00E0).contains(&a) {
            let off = a - 0x0400_00B0;
            let ch = (off / 12) as usize;
            match off % 12 {
                0 => self.dma7[ch].sad = (self.dma7[ch].sad & 0xFFFF_0000) | u32::from(val),
                2 => self.dma7[ch].sad = (self.dma7[ch].sad & 0x0000_FFFF) | (u32::from(val) << 16),
                4 => self.dma7[ch].dad = (self.dma7[ch].dad & 0xFFFF_0000) | u32::from(val),
                6 => self.dma7[ch].dad = (self.dma7[ch].dad & 0x0000_FFFF) | (u32::from(val) << 16),
                8 => self.dma7[ch].cnt = (self.dma7[ch].cnt & 0xFFFF_0000) | u32::from(val),
                10 => {
                    let next = (self.dma7[ch].cnt & 0x0000_FFFF) | (u32::from(val) << 16);
                    self.write_arm7_dmacnt(ch, next);
                }
                _ => {}
            }
            return;
        }
        if (0x0400_0100..=0x0400_010E).contains(&a) {
            let ch = ((a - 0x0400_0100) >> 2) as usize;
            if (a & 2) == 0 {
                self.timers7[ch].reload = val;
            } else {
                self.timers7[ch].write_cnt(val);
            }
            return;
        }
        match a {
            0x0400_0004 => self.dispstat7 = val & 0xFFB8,
            0x0400_0132 => {
                self.keycnt7 = val & 0xC3FF;
                self.check_keypad_irq();
            }
            0x0400_0138 => self.rtc.write((val & 0xFF) as u8),
            0x0400_0180 => {
                self.ipcsync7 = (self.ipcsync7 & 0x000F) | (val & 0x4F00);
                self.ipcsync9 = (self.ipcsync9 & !0x000F) | ((val >> 8) & 0x000F);
                if (val & (1 << 13)) != 0 && (self.ipcsync9 & (1 << 14)) != 0 {
                    self.if9 |= irq_bits::IPC_SYNC;
                }
                self.ipc_sync_wakeup = true;
            }
            0x0400_0184 => self.write_ipcfifocnt(true, val),
            0x0400_01A0 if self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_auxspicnt(val);
                }
            }
            0x0400_01A2 if self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_auxspidata((val & 0xFF) as u8);
                }
            }
            0x0400_01A8..=0x0400_01AE if self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    let i = (a - 0x0400_01A8) as usize;
                    cart.write_cmd_byte(i, (val & 0xFF) as u8);
                    cart.write_cmd_byte(i + 1, (val >> 8) as u8);
                }
            }
            0x0400_01C0 => {
                let was_en = (self.spicnt & (1 << 15)) != 0;
                let prev_dev = (self.spicnt >> 8) & 3;
                self.spicnt = val & 0xCF03;
                let now_en = (self.spicnt & (1 << 15)) != 0;
                let now_dev = (self.spicnt >> 8) & 3;
                if was_en && (!now_en || prev_dev != now_dev) {
                    self.power_mgr.release_cs();
                    self.firmware_spi.release_cs();
                    self.touch_mic.release_cs();
                }
            }
            0x0400_01C2 => self.arm7_spi_transfer((val & 0xFF) as u8),
            0x0400_0204 => {
                // ARM7 can only modify lower 7 bits of EXMEMSTAT (upper bits controlled by ARM9).
                self.exmemstat7 = (self.exmemstat7 & 0xFF80) | (val & 0x007F);
            }
            0x0400_0208 => self.ime7 = u32::from(val & 1),
            0x0400_0210 => self.ie7 = (self.ie7 & 0xFFFF_0000) | u32::from(val),
            0x0400_0212 => self.ie7 = (self.ie7 & 0x0000_FFFF) | (u32::from(val) << 16),
            0x0400_0214 => self.if7 &= !u32::from(val),
            0x0400_0216 => self.if7 &= !(u32::from(val) << 16),
            0x0400_0300 => {
                self.postflg7 |= (val & 1) as u8;
                let halt = (val >> 8) as u8;
                if (halt & 0xC0) == 0x80 || (halt & 0xC0) == 0xC0 {
                    self.arm7_halt_req = true;
                }
            }
            0x0400_0304 => self.powcnt2 = val & 0x0003,
            _ => {}
        }
    }

    fn arm7_write_io32(&mut self, addr: u32, val: u32) {
        let a = addr & !3;
        if (0x0480_0000..0x0481_0000).contains(&a) {
            self.wifi.write32(a & 0xFFFF, val);
            if self.wifi.pending_irq() {
                self.if7 |= irq_bits::WIFI;
            }
            return;
        }
        if (0x0400_0400..0x0400_0520).contains(&a) {
            self.audio.write_reg32(a - 0x0400_0000, val);
            return;
        }
        if (0x0400_00B0..0x0400_00E0).contains(&a) {
            let off = a - 0x0400_00B0;
            let ch = (off / 12) as usize;
            match off % 12 {
                0 => self.dma7[ch].sad = val & 0x0FFF_FFFF,
                4 => self.dma7[ch].dad = val & 0x0FFF_FFFF,
                _ => self.write_arm7_dmacnt(ch, val),
            }
            return;
        }
        match a {
            0x0400_0188 => self.write_ipcfifosend(true, val),
            0x0400_01A4 if self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    let done_irq = cart.write_romctrl(val);
                    if done_irq {
                        self.if7 |= irq_bits::GAMECARD_DONE;
                    }
                    if cart.data_ready() {
                        self.trigger_arm7_dma_timing(2);
                    }
                }
            }
            0x0400_01A8 if self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_cmd_lo(val);
                }
            }
            0x0400_01AC if self.arm7_owns_gamecard() => {
                if let Some(cart) = self.cart.as_mut() {
                    cart.write_cmd_hi(val);
                }
            }
            0x0400_0208 => self.ime7 = val & 1,
            0x0400_0210 => self.ie7 = val,
            0x0400_0214 => self.if7 &= !val,
            _ => {
                self.arm7_write_io16(a, (val & 0xFFFF) as u16);
                self.arm7_write_io16(a + 2, ((val >> 16) & 0xFFFF) as u16);
            }
        }
    }

    // ---- ARM9 & ARM7 DMA Execution ----

    /// External AHB-only 16-bit read for ARM9 DMA (bypasses private ITCM/DTCM).
    #[inline]
    fn arm9_dma_read16(&mut self, addr: u32) -> u16 {
        let a = addr & !1;
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                u16::from_le_bytes([self.main_ram[off], self.main_ram[off + 1]])
            }
            0x03 => self.map_arm9_sh_wram(a).map_or(0, |off| {
                u16::from_le_bytes([self.sh_wram[off], self.sh_wram[off + 1]])
            }),
            0x04 => self.arm9_read_io16(a),
            0x05 => self.vram.read_palette_u16(a as usize),
            0x06 => self.vram.arm9_read16(a),
            0x07 => self.vram.read_oam_u16(a as usize),
            0x08..=0x0A => 0xFFFF,
            _ => 0,
        }
    }

    /// External AHB-only 32-bit read for ARM9 DMA (bypasses private ITCM/DTCM).
    #[inline]
    fn arm9_dma_read32(&mut self, addr: u32) -> u32 {
        let a = addr & !3;
        match a >> 24 {
            0x02 => self.read_main_ram_u32(a as usize),
            0x03 => self.map_arm9_sh_wram(a).map_or(0, |off| {
                u32::from_le_bytes([
                    self.sh_wram[off],
                    self.sh_wram[off + 1],
                    self.sh_wram[off + 2],
                    self.sh_wram[off + 3],
                ])
            }),
            0x04 => self.arm9_read_io32(a),
            0x05 => self.vram.read_palette_u32(a as usize),
            0x06 => self.vram.arm9_read32(a),
            0x07 => self.vram.read_oam_u32(a as usize),
            0x08..=0x0A => 0xFFFF_FFFF,
            _ => 0,
        }
    }

    /// External AHB-only 16-bit write for ARM9 DMA (bypasses private ITCM/DTCM; writes to
    /// `0x0000_0000` and other unmapped regions are ignored on the external AHB bus).
    #[inline]
    fn arm9_dma_write16(&mut self, addr: u32, val: u16) {
        let a = addr & !1;
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                let le = val.to_le_bytes();
                self.main_ram[off] = le[0];
                self.main_ram[off + 1] = le[1];
                self.mark_main_ram_dirty(off >> PAGE_SHIFT, true, true);
            }
            0x03 => {
                if let Some(off) = self.map_arm9_sh_wram(a) {
                    let le = val.to_le_bytes();
                    self.sh_wram[off] = le[0];
                    self.sh_wram[off + 1] = le[1];
                }
            }
            0x04 => self.arm9_write_io16(a, val),
            0x05 => self.vram.write_palette_u16(a as usize, val),
            0x06 => self.vram.arm9_write16(a, val),
            0x07 => self.vram.write_oam_u16(a as usize, val),
            _ => {}
        }
    }

    /// External AHB-only 32-bit write for ARM9 DMA (bypasses private ITCM/DTCM; writes to
    /// `0x0000_0000` and other unmapped regions are ignored on the external AHB bus).
    #[inline]
    fn arm9_dma_write32(&mut self, addr: u32, val: u32) {
        let a = addr & !3;
        match a >> 24 {
            0x02 => {
                let off = (a as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                self.mark_main_ram_dirty(off >> PAGE_SHIFT, true, true);
            }
            0x03 => {
                if let Some(off) = self.map_arm9_sh_wram(a) {
                    self.sh_wram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            0x04 => self.arm9_write_io32(a, val),
            0x05 => self.vram.write_palette_u32(a as usize, val),
            0x06 => self.vram.arm9_write32(a, val),
            0x07 => self.vram.write_oam_u32(a as usize, val),
            _ => {}
        }
    }

    fn write_arm9_dmacnt(&mut self, ch: usize, val: u32) {
        let was_on = self.dma9[ch].enabled();
        self.dma9[ch].cnt = val;
        if !was_on && self.dma9[ch].enabled() {
            let raw_len = val & 0x001F_FFFF;
            self.dma9[ch].cur_src = self.dma9[ch].sad;
            self.dma9[ch].cur_dst = self.dma9[ch].dad;
            self.dma9[ch].cur_len = if raw_len == 0 { 0x0020_0000 } else { raw_len };
            let timing = self.dma9[ch].arm9_timing();
            // Timing 0 = Immediate; Timing 7 = GXFIFO (FIFO always < half full -> immediate)
            if timing == 0
                || timing == 7
                || (timing == 5
                    && !self.arm7_owns_gamecard()
                    && self.cart.as_ref().is_some_and(NdsCartridge::data_ready))
            {
                self.execute_arm9_dma(ch);
            }
        }
    }

    pub fn trigger_arm9_dma_timing(&mut self, timing: u8) {
        for ch in 0..4 {
            if self.dma9[ch].enabled() && self.dma9[ch].arm9_timing() == timing {
                self.execute_arm9_dma(ch);
            }
        }
    }

    fn execute_arm9_dma(&mut self, ch: usize) {
        let dma = self.dma9[ch];
        let timing = dma.arm9_timing();
        let word32 = dma.word32() || timing == 5 || timing == 7;
        let step: u32 = if word32 { 4 } else { 2 };
        let align_mask = if word32 { !3 } else { !1 };
        let src_ctrl = dma.src_ctrl();
        let dst_ctrl = dma.dst_ctrl();
        let mut src = dma.cur_src & align_mask;
        let mut dst = dma.cur_dst & align_mask;
        let mut count = dma.cur_len;
        let raw_len = dma.cnt & 0x001F_FFFF;
        let reload_len = if raw_len == 0 { 0x0020_0000 } else { raw_len };
        let repeat_cart = timing == 5 && dma.repeat() && !self.arm7_owns_gamecard();

        // Avoid recursive track_mem_access overhead during DMA bursts
        let prev_track = self.track_mem_access;
        self.track_mem_access = false;

        loop {
            let cart_pos_before = if repeat_cart {
                self.cart.as_ref().map_or(0, NdsCartridge::transfer_pos)
            } else {
                0
            };

            for _ in 0..count {
                if timing == 5 && !self.cart.as_ref().is_some_and(NdsCartridge::data_ready) {
                    break;
                }
                if word32 {
                    let v = self.arm9_dma_read32(src);
                    self.arm9_dma_write32(dst, v);
                } else {
                    let v = self.arm9_dma_read16(src);
                    self.arm9_dma_write16(dst, v);
                }
                match src_ctrl {
                    0 => src = src.wrapping_add(step),
                    1 => src = src.wrapping_sub(step),
                    _ => {}
                }
                match dst_ctrl {
                    0 | 3 => dst = dst.wrapping_add(step),
                    1 => dst = dst.wrapping_sub(step),
                    _ => {}
                }
            }

            if dst_ctrl == 3 {
                dst = dma.dad & align_mask;
            }

            if !repeat_cart {
                break;
            }
            // DS Cartridge DMA with `repeat = 1` (e.g. NitroSDK `CARD_ReadRomAsync` `count = 1`):
            // loop bursts while DRQ stays asserted AND `transfer_pos` advances (guarding against
            // non-`0x0410_0010` source addresses causing an infinite loop).
            if !self.cart.as_ref().is_some_and(NdsCartridge::data_ready) {
                break;
            }
            let cart_pos_after = self.cart.as_ref().map_or(0, NdsCartridge::transfer_pos);
            if cart_pos_after == cart_pos_before {
                break;
            }
            count = reload_len;
        }

        self.track_mem_access = prev_track;
        self.dma9[ch].cur_src = src;
        if dst_ctrl == 3 {
            self.dma9[ch].cur_dst = self.dma9[ch].dad;
        } else {
            self.dma9[ch].cur_dst = dst;
        }

        if dma.repeat() && timing != 0 && timing != 7 {
            self.dma9[ch].cur_len = reload_len;
        } else {
            self.dma9[ch].cnt &= !(1 << 31);
        }

        if dma.irq_enabled() {
            self.if9 |= irq_bits::DMA0 << ch;
        }
    }

    fn write_arm7_dmacnt(&mut self, ch: usize, val: u32) {
        let was_on = self.dma7[ch].enabled();
        self.dma7[ch].cnt = val;
        if !was_on && self.dma7[ch].enabled() {
            let mask = if ch == 3 { 0xFFFF } else { 0x3FFF };
            let raw_len = val & mask;
            self.dma7[ch].cur_src = self.dma7[ch].sad;
            self.dma7[ch].cur_dst = self.dma7[ch].dad;
            self.dma7[ch].cur_len = if raw_len == 0 { mask + 1 } else { raw_len };
            let timing = self.dma7[ch].arm7_timing();
            if timing == 0
                || (timing == 2
                    && self.arm7_owns_gamecard()
                    && self.cart.as_ref().is_some_and(NdsCartridge::data_ready))
            {
                self.execute_arm7_dma(ch);
            }
        }
    }

    pub fn trigger_arm7_dma_timing(&mut self, timing: u8) {
        for ch in 0..4 {
            if self.dma7[ch].enabled() && self.dma7[ch].arm7_timing() == timing {
                self.execute_arm7_dma(ch);
            }
        }
    }

    fn execute_arm7_dma(&mut self, ch: usize) {
        let dma = self.dma7[ch];
        let timing = dma.arm7_timing();
        let word32 = dma.word32() || timing == 2;
        let step: u32 = if word32 { 4 } else { 2 };
        let align_mask = if word32 { !3 } else { !1 };
        let src_ctrl = dma.src_ctrl();
        let dst_ctrl = dma.dst_ctrl();
        let mut src = dma.cur_src & align_mask;
        let mut dst = dma.cur_dst & align_mask;
        let mut count = dma.cur_len;
        let mask = if ch == 3 { 0xFFFF } else { 0x3FFF };
        let raw_len = dma.cnt & mask;
        let reload_len = if raw_len == 0 { mask + 1 } else { raw_len };
        let repeat_cart = timing == 2 && dma.repeat() && self.arm7_owns_gamecard();

        let prev_track = self.track_mem_access;
        self.track_mem_access = false;

        loop {
            let cart_pos_before = if repeat_cart {
                self.cart.as_ref().map_or(0, NdsCartridge::transfer_pos)
            } else {
                0
            };

            for _ in 0..count {
                if timing == 2 && !self.cart.as_ref().is_some_and(NdsCartridge::data_ready) {
                    break;
                }
                if word32 {
                    let (v, _) = self.arm7_read32(src);
                    self.arm7_write32(dst, v);
                    if (dst >> 24) == 0x02 {
                        self.mark_main_ram_dirty(
                            ((dst as usize) & (MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT,
                            true,
                            true,
                        );
                    }
                } else {
                    let (v, _) = self.arm7_read16(src);
                    self.arm7_write16(dst, v);
                    if (dst >> 24) == 0x02 {
                        self.mark_main_ram_dirty(
                            ((dst as usize) & (MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT,
                            true,
                            true,
                        );
                    }
                }
                match src_ctrl {
                    0 => src = src.wrapping_add(step),
                    1 => src = src.wrapping_sub(step),
                    _ => {}
                }
                match dst_ctrl {
                    0 | 3 => dst = dst.wrapping_add(step),
                    1 => dst = dst.wrapping_sub(step),
                    _ => {}
                }
            }

            if dst_ctrl == 3 {
                dst = dma.dad & align_mask;
            }

            if !repeat_cart {
                break;
            }
            if !self.cart.as_ref().is_some_and(NdsCartridge::data_ready) {
                break;
            }
            let cart_pos_after = self.cart.as_ref().map_or(0, NdsCartridge::transfer_pos);
            if cart_pos_after == cart_pos_before {
                break;
            }
            count = reload_len;
        }

        self.track_mem_access = prev_track;
        self.dma7[ch].cur_src = src;
        if dst_ctrl == 3 {
            self.dma7[ch].cur_dst = self.dma7[ch].dad;
        } else {
            self.dma7[ch].cur_dst = dst;
        }

        if dma.repeat() && timing != 0 {
            self.dma7[ch].cur_len = reload_len;
        } else {
            self.dma7[ch].cnt &= !(1 << 31);
        }

        if dma.irq_enabled() {
            self.if7 |= irq_bits::DMA0 << ch;
        }
    }

    // ---- Audio Stepping (Zero-Alloc Static Dispatch) ----

    /// Advances the 16-channel ARM7 sound engine by `arm7_cycles` and appends native 32,768 Hz
    /// stereo `f32` samples to `self.audio_samples`.
    pub fn step_audio(&mut self, arm7_cycles: u32) {
        if arm7_cycles == 0 {
            return;
        }
        let mut stack_buf = [0.0f32; 128];
        let mut view = AudioBusView {
            main_ram: &mut self.main_ram,
            sh_wram: &mut self.sh_wram,
            arm7_wram: &mut self.arm7_wram,
            vram: &mut self.vram,
            dirty: self.fastmem.dirty_bitset_mut(),
            wramcnt: self.wramcnt,
        };
        let frames = self
            .audio
            .step_cycles(&mut view, arm7_cycles, &mut stack_buf);
        if frames > 0 {
            self.audio_samples
                .extend_from_slice(&stack_buf[..frames * 2]);
        }
    }

    /// Computes maximum ARM7 cycles both CPUs can safely idle-skip until the next timer overflow
    /// or scanline phase boundary (HBlank / scanline end).
    pub fn next_idle_skip_arm7_cycles(&self, remaining_phase_cycles: u32) -> u32 {
        let mut limit = remaining_phase_cycles;
        for t in &self.timers9 {
            if let Some(cyc) = t.cycles_until_overflow() {
                limit = limit.min(cyc);
            }
        }
        for t in &self.timers7 {
            if let Some(cyc) = t.cycles_until_overflow() {
                limit = limit.min(cyc);
            }
        }
        limit.max(1)
    }

    /// Reads the BIOS `INTR_CHECK` flags word for ARM9 (`[dtcm_base + 0x3FF8]`) or ARM7 (`[0x0380_FFF8]`).
    pub fn read_intr_check(&self, is_arm7: bool) -> u32 {
        if is_arm7 {
            let off = 0xFFF8;
            u32::from_le_bytes([
                self.arm7_wram[off],
                self.arm7_wram[off + 1],
                self.arm7_wram[off + 2],
                self.arm7_wram[off + 3],
            ])
        } else {
            let off = 0x3FF8;
            u32::from_le_bytes([
                self.dtcm[off],
                self.dtcm[off + 1],
                self.dtcm[off + 2],
                self.dtcm[off + 3],
            ])
        }
    }

    /// Writes the BIOS `INTR_CHECK` flags word for ARM9 (`[dtcm_base + 0x3FF8]`) or ARM7 (`[0x0380_FFF8]`).
    pub fn write_intr_check(&mut self, is_arm7: bool, val: u32) {
        if is_arm7 {
            let off = 0xFFF8;
            self.arm7_wram[off..off + 4].copy_from_slice(&val.to_le_bytes());
        } else {
            let off = 0x3FF8;
            self.dtcm[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    /// Reads the BIOS user IRQ handler pointer (`[dtcm_base + 0x3FFC]` or `[0x0380_FFFC]`).
    pub fn read_irq_handler_ptr(&self, is_arm7: bool) -> u32 {
        if is_arm7 {
            let off = 0xFFFC;
            u32::from_le_bytes([
                self.arm7_wram[off],
                self.arm7_wram[off + 1],
                self.arm7_wram[off + 2],
                self.arm7_wram[off + 3],
            ])
        } else {
            let off = 0x3FFC;
            u32::from_le_bytes([
                self.dtcm[off],
                self.dtcm[off + 1],
                self.dtcm[off + 2],
                self.dtcm[off + 3],
            ])
        }
    }

    /// Current approximate PPU dot clock within the active scanline (`0..354`).
    #[inline]
    pub const fn current_dot(&self) -> u16 {
        let cyc = if self.line_arm7_cycle < NDS_ARM7_CYCLES_PER_SCANLINE {
            self.line_arm7_cycle
        } else {
            NDS_ARM7_CYCLES_PER_SCANLINE
        };
        (cyc / 6) as u16
    }

    // ---- HLE BIOS SWI Dispatcher ----

    fn handle_hle_swi(
        &mut self,
        is_arm7: bool,
        comment: u32,
        regs: &mut [u32; 16],
        cpsr_val: &mut u32,
        halted: &mut bool,
    ) -> bool {
        // When user mounts BYO BIOS for this CPU, let the real hardware SWI vector execute.
        if (is_arm7 && self.bios7.is_some()) || (!is_arm7 && self.bios9.is_some()) {
            return false;
        }

        let swi_num = if (*cpsr_val & cpsr::T) != 0 {
            (comment & 0xFF) as u8
        } else if (comment >> 16) != 0 {
            ((comment >> 16) & 0xFF) as u8
        } else {
            (comment & 0xFF) as u8
        };

        let mut swi_regs = HleSwiRegs {
            r: [regs[0], regs[1], regs[2], regs[3]],
        };
        let cpu_kind = if is_arm7 {
            HleCpuKind::Arm7
        } else {
            HleCpuKind::Arm9
        };

        if is_arm7 {
            self.arm7_swi_extra_cycles = 0;
        } else {
            self.arm9_swi_extra_cycles = 0;
        }

        let outcome = {
            let mut mem = HleBusMemView { bus: self, is_arm7 };
            execute_hle_swi(cpu_kind, swi_num, &mut swi_regs, &mut mem)
        };

        regs[0..4].copy_from_slice(&swi_regs.r);

        match outcome {
            HleSwiOutcome::Completed => true,
            HleSwiOutcome::WaitCycles(cycles) => {
                if is_arm7 {
                    self.arm7_swi_extra_cycles = cycles;
                } else {
                    self.arm9_swi_extra_cycles = cycles;
                }
                true
            }
            HleSwiOutcome::SoftReset => {
                if is_arm7 {
                    self.arm7_soft_reset_req = true;
                } else {
                    self.arm9_soft_reset_req = true;
                }
                true
            }
            HleSwiOutcome::Halt => {
                *halted = true;
                true
            }
            HleSwiOutcome::IntrWait { discard_old, mask } => {
                let handler = self.read_irq_handler_ptr(is_arm7);
                let can_use_svc_bios = is_arm7 || self.cp15_shadow.high_vectors();
                if handler != 0 && can_use_svc_bios {
                    // Normalize `R0`/`R1` so both `SWI 0x04` (`IntrWait`) and `SWI 0x05`
                    // (`VBlankIntrWait`) share the clean-room SVC wait loop at `0xFFFF_0008`
                    // (ARM9) / `0x0000_0008` (ARM7). Returning `false` lets `cpu-arm` enter
                    // Supervisor mode with exact `LR_svc` and `SPSR_svc` (preserving caller
                    // mode and ARM/Thumb state) so non-matching IRQs never leak guest cycles.
                    regs[0] = u32::from(discard_old);
                    regs[1] = mask;
                    if is_arm7 {
                        self.arm7_intr_wait_mask = 0;
                    } else {
                        self.arm9_intr_wait_mask = 0;
                    }
                    return false;
                }

                // Fallback for minimal synthetic unit tests without an installed IRQ handler.
                if is_arm7 {
                    self.ime7 = 1;
                } else {
                    self.ime9 = 1;
                }
                *cpsr_val &= !cpsr::I;

                let cur = self.read_intr_check(is_arm7);
                if discard_old {
                    self.write_intr_check(is_arm7, cur & !mask);
                } else if (cur & mask) != 0 {
                    self.write_intr_check(is_arm7, cur & !mask);
                    return true;
                }
                if is_arm7 {
                    self.arm7_intr_wait_mask = mask;
                } else {
                    self.arm9_intr_wait_mask = mask;
                }
                *halted = true;
                true
            }
            HleSwiOutcome::Unhandled(_) => true,
        }
    }
}

#[inline]
const fn check_keycnt_match(keycnt: u16, pressed_mask: u16) -> bool {
    if (keycnt & (1 << 14)) == 0 {
        return false;
    }
    let want = keycnt & 0x03FF;
    if want == 0 {
        return false;
    }
    if (keycnt & (1 << 15)) != 0 {
        // AND mode
        (pressed_mask & want) == want
    } else {
        // OR mode
        (pressed_mask & want) != 0
    }
}

/// Static-dispatch [`AudioMemoryBus`] view avoiding borrows of `NdsAudio` during sample stepping.
struct AudioBusView<'a> {
    main_ram: &'a mut [u8],
    sh_wram: &'a mut [u8],
    arm7_wram: &'a mut [u8],
    vram: &'a mut NdsVram,
    dirty: &'a mut wasmulator_runtime_common::DirtyPageBitset,
    wramcnt: u8,
}

impl AudioMemoryBus for AudioBusView<'_> {
    #[inline]
    fn read_u8(&self, addr: u32) -> u8 {
        match addr >> 24 {
            0x02 => self.main_ram[(addr as usize) & (MAIN_RAM_BYTES - 1)],
            0x03 => {
                if (addr & 0x0080_0000) != 0 || (self.wramcnt & 3) == 0 {
                    self.arm7_wram[(addr as usize) & (ARM7_WRAM_BYTES - 1)]
                } else {
                    let off = match self.wramcnt & 3 {
                        1 => (addr as usize) & 0x3FFF,
                        2 => 0x4000 | ((addr as usize) & 0x3FFF),
                        _ => (addr as usize) & 0x7FFF,
                    };
                    self.sh_wram[off]
                }
            }
            0x06 => self.vram.arm7_read8(addr),
            _ => 0,
        }
    }

    #[inline]
    fn write_u8(&mut self, addr: u32, val: u8) {
        match addr >> 24 {
            0x02 => {
                let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
                self.main_ram[off] = val;
                self.dirty.mark_dirty(off >> PAGE_SHIFT);
            }
            0x03 => {
                if (addr & 0x0080_0000) != 0 || (self.wramcnt & 3) == 0 {
                    self.arm7_wram[(addr as usize) & (ARM7_WRAM_BYTES - 1)] = val;
                } else {
                    let off = match self.wramcnt & 3 {
                        1 => (addr as usize) & 0x3FFF,
                        2 => 0x4000 | ((addr as usize) & 0x3FFF),
                        _ => (addr as usize) & 0x7FFF,
                    };
                    self.sh_wram[off] = val;
                }
            }
            0x06 => self.vram.arm7_write8(addr, val),
            _ => {}
        }
    }
}

/// Static-dispatch [`HleMemory`] view used by clean-room HLE BIOS SWIs (`CpuSet`, `LZ77`, etc.).
struct HleBusMemView<'a> {
    bus: &'a mut NdsBus,
    is_arm7: bool,
}

impl HleMemory for HleBusMemView<'_> {
    #[inline]
    fn read_u8(&self, addr: u32) -> u8 {
        if self.is_arm7 {
            self.bus.arm7_peek8(addr)
        } else {
            self.bus.arm9_peek8_data(addr)
        }
    }

    #[inline]
    fn read_u16(&self, addr: u32) -> u16 {
        let a = addr & !1;
        u16::from_le_bytes([self.read_u8(a), self.read_u8(a.wrapping_add(1))])
    }

    #[inline]
    fn read_u32(&self, addr: u32) -> u32 {
        let a = addr & !3;
        u32::from_le_bytes([
            self.read_u8(a),
            self.read_u8(a.wrapping_add(1)),
            self.read_u8(a.wrapping_add(2)),
            self.read_u8(a.wrapping_add(3)),
        ])
    }

    #[inline]
    fn write_u8(&mut self, addr: u32, val: u8) {
        if self.is_arm7 {
            let _ = self.bus.arm7_write8(addr, val);
        } else {
            let _ = self.bus.arm9_write8(addr, val);
        }
        if (addr >> 24) == 0x02 {
            self.bus.mark_main_ram_dirty(
                ((addr as usize) & (MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT,
                true,
                true,
            );
        }
    }

    #[inline]
    fn write_u16(&mut self, addr: u32, val: u16) {
        if self.is_arm7 {
            let _ = self.bus.arm7_write16(addr, val);
        } else {
            let _ = self.bus.arm9_write16(addr, val);
        }
        if (addr >> 24) == 0x02 {
            self.bus.mark_main_ram_dirty(
                ((addr as usize) & (MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT,
                true,
                true,
            );
        }
    }

    #[inline]
    fn write_u32(&mut self, addr: u32, val: u32) {
        if self.is_arm7 {
            let _ = self.bus.arm7_write32(addr, val);
        } else {
            let _ = self.bus.arm9_write32(addr, val);
        }
        if (addr >> 24) == 0x02 {
            self.bus.mark_main_ram_dirty(
                ((addr as usize) & (MAIN_RAM_BYTES - 1)) >> PAGE_SHIFT,
                true,
                true,
            );
        }
    }
}

/// Zero-overhead static-dispatch [`BusArm`] adapter for the ARM946E-S CPU.
pub struct Arm9BusView<'a> {
    pub bus: &'a mut NdsBus,
}

impl BusArm for Arm9BusView<'_> {
    #[inline(always)]
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        self.bus.arm9_read8(addr)
    }

    #[inline(always)]
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        self.bus.arm9_read16(addr)
    }

    #[inline(always)]
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        self.bus.arm9_read32(addr)
    }

    #[inline(always)]
    fn write8(&mut self, addr: u32, val: u8) -> u32 {
        self.bus.arm9_write8(addr, val)
    }

    #[inline(always)]
    fn write16(&mut self, addr: u32, val: u16) -> u32 {
        self.bus.arm9_write16(addr, val)
    }

    #[inline(always)]
    fn write32(&mut self, addr: u32, val: u32) -> u32 {
        self.bus.arm9_write32(addr, val)
    }

    #[inline(always)]
    fn peek32(&self, addr: u32) -> u32 {
        self.bus.arm9_peek32(addr)
    }

    #[inline(always)]
    fn fetch32(&mut self, addr: u32) -> (u32, u32) {
        let a = addr & !3;
        // Instruction fetches consult ITCM (never DTCM!)
        if self.bus.cp15_shadow.contains_itcm(a) && !self.bus.cp15_shadow.itcm_load_mode() {
            let off = (a as usize) & (ITCM_BYTES - 1);
            return (
                u32::from_le_bytes([
                    self.bus.itcm[off],
                    self.bus.itcm[off + 1],
                    self.bus.itcm[off + 2],
                    self.bus.itcm[off + 3],
                ]),
                1,
            );
        }
        if a >= 0xFFFF_0000 {
            return (self.bus.read_bios9_u32(a), 1);
        }
        (
            self.bus.arm9_peek32(a),
            if (a >> 24) == 0x02 {
                self.bus.arm9_main_ram_fetch_cycles()
            } else {
                1
            },
        )
    }

    #[inline(always)]
    fn fetch16(&mut self, addr: u32) -> (u16, u32) {
        let a = addr & !1;
        let (w, cyc) = self.fetch32(a & !3);
        ((w >> ((a & 2) * 8)) as u16, cyc)
    }

    #[inline(always)]
    fn fetch_cycles(&mut self, addr: u32, _thumb: bool) -> u32 {
        if (addr >> 24) == 0x02 {
            self.bus.arm9_main_ram_fetch_cycles()
        } else {
            1
        }
    }

    #[inline]
    fn on_swi_with_state(
        &mut self,
        comment: u32,
        regs: &mut [u32; 16],
        cpsr_val: &mut u32,
        halted: &mut bool,
    ) -> bool {
        self.bus
            .handle_hle_swi(false, comment, regs, cpsr_val, halted)
    }

    #[inline(always)]
    fn should_yield(&self) -> bool {
        self.bus.ipc_sync_wakeup || self.bus.arm9_irq_asserted() != self.bus.arm9_irq_line_shadow
    }

    #[inline(always)]
    fn take_swi_extra_cycles(&mut self) -> u32 {
        core::mem::take(&mut self.bus.arm9_swi_extra_cycles)
    }

    #[inline]
    fn on_cp15_write(&mut self, crn: u8, crm: u8, opc2: u8, val: u32) -> bool {
        let _ = self.bus.cp15_shadow.write(crn, crm, opc2, val);
        false
    }
}

/// Zero-overhead static-dispatch [`BusArm`] adapter for the ARM7TDMI CPU.
pub struct Arm7BusView<'a> {
    pub bus: &'a mut NdsBus,
}

impl BusArm for Arm7BusView<'_> {
    #[inline(always)]
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        self.bus.arm7_read8(addr)
    }

    #[inline(always)]
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        self.bus.arm7_read16(addr)
    }

    #[inline(always)]
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        self.bus.arm7_read32(addr)
    }

    #[inline(always)]
    fn write8(&mut self, addr: u32, val: u8) -> u32 {
        self.bus.arm7_write8(addr, val)
    }

    #[inline(always)]
    fn write16(&mut self, addr: u32, val: u16) -> u32 {
        self.bus.arm7_write16(addr, val)
    }

    #[inline(always)]
    fn write32(&mut self, addr: u32, val: u32) -> u32 {
        self.bus.arm7_write32(addr, val)
    }

    #[inline(always)]
    fn peek32(&self, addr: u32) -> u32 {
        self.bus.arm7_peek32(addr)
    }

    #[inline(always)]
    fn fetch_cycles(&mut self, addr: u32, _thumb: bool) -> u32 {
        if (addr >> 24) == 0x02 {
            2
        } else {
            1
        }
    }

    #[inline]
    fn on_swi_with_state(
        &mut self,
        comment: u32,
        regs: &mut [u32; 16],
        cpsr_val: &mut u32,
        halted: &mut bool,
    ) -> bool {
        self.bus
            .handle_hle_swi(true, comment, regs, cpsr_val, halted)
    }

    #[inline(always)]
    fn should_yield(&self) -> bool {
        self.bus.ipc_sync_wakeup
            || self.bus.arm7_halt_req
            || self.bus.arm7_irq_asserted() != self.bus.arm7_irq_line_shadow
    }

    #[inline(always)]
    fn take_swi_extra_cycles(&mut self) -> u32 {
        core::mem::take(&mut self.bus.arm7_swi_extra_cycles)
    }
}

/// Read-only side-effect-free [`BusArm`] view used by `DebugInspector::disassemble`.
pub struct Arm9PeekBus<'a> {
    pub bus: &'a NdsBus,
}

impl BusArm for Arm9PeekBus<'_> {
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        (self.peek8(addr), 1)
    }
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        (self.peek16(addr), 1)
    }
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        (self.peek32(addr), 1)
    }
    fn write8(&mut self, _: u32, _: u8) -> u32 {
        1
    }
    fn write16(&mut self, _: u32, _: u16) -> u32 {
        1
    }
    fn write32(&mut self, _: u32, _: u32) -> u32 {
        1
    }
    fn peek32(&self, addr: u32) -> u32 {
        self.bus.arm9_peek32(addr)
    }
}

/// Read-only side-effect-free [`BusArm`] view used by `DebugInspector::disassemble` for ARM7.
pub struct Arm7PeekBus<'a> {
    pub bus: &'a NdsBus,
}

impl BusArm for Arm7PeekBus<'_> {
    fn read8(&mut self, addr: u32) -> (u8, u32) {
        (self.peek8(addr), 1)
    }
    fn read16(&mut self, addr: u32) -> (u16, u32) {
        (self.peek16(addr), 1)
    }
    fn read32(&mut self, addr: u32) -> (u32, u32) {
        (self.peek32(addr), 1)
    }
    fn write8(&mut self, _: u32, _: u8) -> u32 {
        1
    }
    fn write16(&mut self, _: u32, _: u16) -> u32 {
        1
    }
    fn write32(&mut self, _: u32, _: u32) -> u32 {
        1
    }
    fn peek32(&self, addr: u32) -> u32 {
        self.bus.arm7_peek32(addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bus_math_ipc_timers_wramcnt_spi_rtc_and_dirty_pages() {
        let mut bus = NdsBus::new();

        // 1. Main RAM mirroring & 4 KiB dirty page tracking
        bus.arm9_write32(0x0200_1004, 0xDEAD_BEEF);
        assert_eq!(bus.arm7_read32(0x0240_1004).0, 0xDEAD_BEEF);
        assert!(bus.fastmem.dirty_bitset().is_dirty(1));
        assert!(bus.arm7_smc_any);

        // 2. WRAMCNT 4 mapping modes
        bus.arm9_write_io8(0x0400_0247, 0); // All 32 KiB to ARM9
        bus.arm9_write32(0x0300_0000, 0x1111_2222);
        bus.arm9_write32(0x0300_4000, 0x3333_4444);
        bus.arm9_write_io8(0x0400_0247, 1); // First 16 KiB to ARM7, second 16 KiB to ARM9
        assert_eq!(bus.arm7_read32(0x0300_0000).0, 0x1111_2222);
        assert_eq!(bus.arm9_read32(0x0300_0000).0, 0x3333_4444);
        bus.arm9_write_io8(0x0400_0247, 2); // First 16 KiB to ARM9, second 16 KiB to ARM7
        assert_eq!(bus.arm9_read32(0x0300_0000).0, 0x1111_2222);
        assert_eq!(bus.arm7_read32(0x0300_0000).0, 0x3333_4444);
        bus.arm9_write_io8(0x0400_0247, 3); // All 32 KiB to ARM7
        assert_eq!(bus.arm9_read32(0x0300_0000).0, 0);
        assert_eq!(bus.arm7_read32(0x0300_4000).0, 0x3333_4444);

        // 3. ARM9 Hardware Div (32/32, 64/32, div-by-0) & Sqrt (32-bit, 64-bit)
        bus.arm9_write_io16(0x0400_0280, 0); // 32/32
        bus.arm9_write_io32(0x0400_0290, (-100i32) as u32);
        bus.arm9_write_io32(0x0400_0298, 7);
        assert_eq!(bus.arm9_read_io32(0x0400_02A0) as i32, -14);
        assert_eq!(bus.arm9_read_io32(0x0400_02A8) as i32, -2);
        assert_eq!(bus.arm9_read_io16(0x0400_0280) & (1 << 14), 0);

        bus.arm9_write_io32(0x0400_0298, 0); // div by 0
        assert_ne!(bus.arm9_read_io16(0x0400_0280) & (1 << 14), 0);

        bus.arm9_write_io16(0x0400_02B0, 1); // 64-bit sqrt
        let big: u64 = 1_000_000_000_000; // sqrt = 1_000_000
        bus.arm9_write_io32(0x0400_02B8, big as u32);
        bus.arm9_write_io32(0x0400_02BC, (big >> 32) as u32);
        assert_eq!(bus.arm9_read_io32(0x0400_02B4), 1_000_000);

        // 4. IPC Sync & 16-word FIFO both directions with IRQs
        bus.arm7_write_io16(0x0400_0180, 1 << 14); // ARM7 enable IPC Sync IRQ
        bus.arm9_write_io16(0x0400_0180, (1 << 13) | (0xA << 8)); // ARM9 sends 0xA + IRQ
        assert_eq!(bus.arm7_read_io16(0x0400_0180) & 0xF, 0xA);
        assert_ne!(bus.if7 & irq_bits::IPC_SYNC, 0);

        bus.arm9_write_io16(0x0400_0184, (1 << 15) | (1 << 2) | (1 << 10));
        bus.arm7_write_io16(0x0400_0184, (1 << 15) | (1 << 2) | (1 << 10));
        bus.arm9_write_io32(0x0400_0188, 0xCAFE_1234);
        assert_ne!(bus.if7 & irq_bits::IPC_RECV_NOT_EMPTY, 0);
        assert_eq!(bus.arm7_read_io32(0x0410_0000), 0xCAFE_1234);
        assert_ne!(bus.if9 & irq_bits::IPC_SEND_EMPTY, 0);

        // 5. Timers with cascade & IRQ
        bus.timers9[0].reload = 0xFFFC;
        bus.timers9[0].write_cnt(0x00C0); // Enable + IRQ, /1
        bus.timers9[1].reload = 0xFFFE;
        bus.timers9[1].write_cnt(0x00C4); // Enable + IRQ + Cascade from T0
        let irq_t = tick_timers(&mut bus.timers9, 8);
        assert_ne!(irq_t & irq_bits::TIMER0, 0);
        assert_ne!(irq_t & irq_bits::TIMER1, 0);

        // 6. Touchscreen TSC2046 ADC & Mic ADC via ARM7 SPI
        let mut inp = InputFrame::neutral();
        inp.pointer_x = 128;
        inp.pointer_y = 64;
        inp.pointer_flags = pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT);
        inp.mic_level = 200;
        inp.mic_flags = mic_flags::LIVE_MIC;
        bus.update_input(&inp);
        assert_eq!(bus.extkeyin & (1 << 6), 0); // Pen down (active-low)

        // Select Device 2 (Touchscreen), hold CS
        bus.arm7_write_io16(0x0400_01C0, (1 << 15) | (1 << 11) | (2 << 8));
        bus.arm7_write_io8(0x0400_01C2, 0xD0); // Channel 5 = Touch X (12-bit)
        bus.arm7_write_io8(0x0400_01C2, 0x00);
        let hi = u16::from(bus.arm7_read_io8(0x0400_01C2));
        bus.arm7_write_io16(0x0400_01C0, (1 << 15) | (2 << 8)); // release CS on last byte
        bus.arm7_write_io8(0x0400_01C2, 0x00);
        let lo = u16::from(bus.arm7_read_io8(0x0400_01C2));
        let adc_x = ((hi & 0x7F) << 5) | ((lo >> 3) & 0x1F);
        assert_eq!(adc_x, 128 << 4);

        // Read Channel 6 = Mic ADC
        bus.arm7_write_io16(0x0400_01C0, (1 << 15) | (1 << 11) | (2 << 8));
        bus.arm7_write_io8(0x0400_01C2, 0xE4); // Channel 6 = AUX/Mic
        bus.arm7_write_io8(0x0400_01C2, 0x00);
        let mhi = u16::from(bus.arm7_read_io8(0x0400_01C2));
        bus.arm7_write_io16(0x0400_01C0, (1 << 15) | (2 << 8));
        bus.arm7_write_io8(0x0400_01C2, 0x00);
        let mlo = u16::from(bus.arm7_read_io8(0x0400_01C2));
        let mic_adc = ((mhi & 0x7F) << 5) | ((mlo >> 3) & 0x1F);
        assert_eq!(mic_adc, 200 << 4);

        // 7. Deterministic RTC
        let dt0 = bus.rtc.datetime_bcd();
        for _ in 0..60 {
            bus.rtc.tick_frame();
        }
        let dt1 = bus.rtc.datetime_bcd();
        assert_eq!(dt0[6], 0x00);
        assert_eq!(dt1[6], 0x01);
    }

    fn make_pattern_cart(size: usize) -> NdsCartridge {
        let mut rom = vec![0u8; size];
        rom[0x000..0x008].copy_from_slice(b"DMATEST!");
        rom[0x020..0x024].copy_from_slice(&0x8000u32.to_le_bytes());
        rom[0x024..0x028].copy_from_slice(&0x0200_0000u32.to_le_bytes());
        rom[0x028..0x02C].copy_from_slice(&0x0200_0000u32.to_le_bytes());
        rom[0x02C..0x030].copy_from_slice(&0x0400u32.to_le_bytes());
        rom[0x030..0x034].copy_from_slice(&0x9000u32.to_le_bytes());
        rom[0x034..0x038].copy_from_slice(&0x0238_0000u32.to_le_bytes());
        rom[0x038..0x03C].copy_from_slice(&0x0238_0000u32.to_le_bytes());
        rom[0x03C..0x040].copy_from_slice(&0x0400u32.to_le_bytes());
        let crc = crate::cartridge::crc16_nds(0xFFFF, &rom[0x000..0x15E]);
        rom[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());
        // Deterministic unique 32-bit words at 0x0000_A000..0x0000_AC00 (3 × 512 B)
        for i in 0..(0xC00 / 4) {
            let off = 0xA000 + i * 4;
            let word = 0x5A00_0000u32 | (i as u32);
            rom[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        NdsCartridge::from_bytes(rom).unwrap()
    }

    #[test]
    fn ds_cart_dma_multi_burst_drains_512b_for_arm9_and_arm7_and_guards_non_cart_src() {
        let mut bus = NdsBus::new();
        bus.cart = Some(make_pattern_cart(0x10000));

        // --- ARM9 DS Cart DMA (timing = 5, repeat = 1, count = 1, src fixed = 0x0410_0010) ---
        bus.arm9_write_io16(0x0400_0204, 0x0000); // EXMEMCNT bit 11 = 0 -> ARM9 owns Gamecard
        bus.arm9_write_io16(0x0400_01A0, (1 << 15) | (1 << 14)); // AUXSPICNT: Slot + IRQ enable

        // Configure ARM9 DMA2: SAD=0x0410_0010, DAD=0x0210_0000, timing=5, 32bit, repeat=1, src fixed, dst inc, len=1
        bus.arm9_write_io32(0x0400_00C8, 0x0410_0010);
        bus.arm9_write_io32(0x0400_00CC, 0x0210_0000);
        let dma9_cnt = (1 << 31) | (5 << 27) | (1 << 26) | (1 << 25) | (2 << 23) | 1;
        bus.arm9_write_io32(0x0400_00D0, dma9_cnt);

        // Issue 0xB7 read of 512 B at ROM offset 0x0000_A000
        bus.arm9_write_io32(0x0400_01A8, u32::from_le_bytes([0xB7, 0x00, 0x00, 0xA0]));
        bus.arm9_write_io32(0x0400_01AC, u32::from_le_bytes([0x00, 0x00, 0x00, 0x00]));
        bus.arm9_write_io32(0x0400_01A4, (1 << 31) | (1 << 24)); // 512 B transfer

        // All 128 words (512 B) must be drained and GAMECARD_DONE IRQ bit 19 must fire!
        assert!(!bus.cart.as_ref().unwrap().data_ready());
        assert_eq!(bus.cart.as_ref().unwrap().read_romctrl() & (1 << 31), 0);
        assert_ne!(bus.if9 & irq_bits::GAMECARD_DONE, 0);
        assert!(bus.dma9[2].enabled());
        assert_eq!(bus.dma9[2].cur_dst, 0x0210_0200);
        assert_eq!(bus.dma9[2].cur_len, 1);
        for i in 0..128u32 {
            assert_eq!(
                bus.read_main_ram_u32(0x0010_0000 + (i as usize) * 4),
                0x5A00_0000 | i
            );
        }

        // Second consecutive 512 B block without reconfiguring DMA2 continues at 0x0210_0200!
        bus.if9 = 0;
        bus.arm9_write_io32(0x0400_01A8, u32::from_le_bytes([0xB7, 0x00, 0x00, 0xA2]));
        bus.arm9_write_io32(0x0400_01AC, 0);
        bus.arm9_write_io32(0x0400_01A4, (1 << 31) | (1 << 24));
        assert!(!bus.cart.as_ref().unwrap().data_ready());
        assert_ne!(bus.if9 & irq_bits::GAMECARD_DONE, 0);
        assert_eq!(bus.dma9[2].cur_dst, 0x0210_0400);
        for i in 0..128u32 {
            assert_eq!(
                bus.read_main_ram_u32(0x0010_0200 + (i as usize) * 4),
                0x5A00_0000 | (128 + i)
            );
        }

        // Guard against non-0x0410_0010 infinite loop when repeat = 1 & timing = 5
        bus.arm9_write_io32(0x0400_00D0, 0); // disable DMA2

        // Also verify `dst_ctrl == 3` (Increment/Reload) reloads `dad` on each burst!
        bus.if9 = 0;
        bus.arm9_write_io32(0x0400_00C8, 0x0410_0010);
        bus.arm9_write_io32(0x0400_00CC, 0x0210_0800);
        let dma9_reload_cnt =
            (1 << 31) | (5 << 27) | (1 << 26) | (1 << 25) | (2 << 23) | (3 << 21) | 1;
        bus.arm9_write_io32(0x0400_00D0, dma9_reload_cnt);
        bus.arm9_write_io32(0x0400_01A8, u32::from_le_bytes([0xB7, 0x00, 0x00, 0xA0]));
        bus.arm9_write_io32(0x0400_01AC, 0);
        bus.arm9_write_io32(0x0400_01A4, (1 << 31) | (1 << 24));
        assert!(!bus.cart.as_ref().unwrap().data_ready());
        assert_ne!(bus.if9 & irq_bits::GAMECARD_DONE, 0);
        assert_eq!(bus.dma9[2].cur_dst, 0x0210_0800);
        // Every burst wrote to `dad`, leaving the final (127th) word at `0x0210_0800`!
        assert_eq!(bus.read_main_ram_u32(0x0010_0800), 0x5A00_007F);
        bus.arm9_write_io32(0x0400_00D0, 0);

        bus.arm9_write_io32(0x0400_00C8, 0x0210_0000); // non-GAMECARD_DATA source
        bus.arm9_write_io32(0x0400_00CC, 0x0210_1000);
        bus.arm9_write_io32(0x0400_00D0, dma9_cnt);
        bus.arm9_write_io32(0x0400_01A8, u32::from_le_bytes([0xB7, 0x00, 0x00, 0xA0]));
        bus.arm9_write_io32(0x0400_01AC, 0);
        bus.arm9_write_io32(0x0400_01A4, (1 << 31) | (1 << 24));
        // Must have stopped after 1 burst instead of looping infinitely!
        assert!(bus.cart.as_ref().unwrap().data_ready());
        assert_eq!(bus.cart.as_ref().unwrap().transfer_pos(), 0);
        assert_eq!(bus.read_main_ram_u32(0x0010_1000), 0x5A00_0000);
        bus.arm9_write_io32(0x0400_00D0, 0);

        // --- ARM7 DS Cart DMA (timing = 2, repeat = 1, count = 1) ---
        bus.cart = Some(make_pattern_cart(0x10000));
        bus.arm9_write_io16(0x0400_0204, 1 << 11); // EXMEMCNT bit 11 = 1 -> ARM7 owns Gamecard
        bus.arm7_write_io16(0x0400_01A0, (1 << 15) | (1 << 14));
        bus.arm7_write_io32(0x0400_00BC, 0x0410_0010); // DMA1SAD
        bus.arm7_write_io32(0x0400_00C0, 0x0212_0000); // DMA1DAD
        let dma7_cnt = (1 << 31) | (2 << 28) | (1 << 26) | (1 << 25) | (2 << 23) | 1;
        bus.arm7_write_io32(0x0400_00C4, dma7_cnt);

        bus.arm7_write_io32(0x0400_01A8, u32::from_le_bytes([0xB7, 0x00, 0x00, 0xA0]));
        bus.arm7_write_io32(0x0400_01AC, 0);
        bus.arm7_write_io32(0x0400_01A4, (1 << 31) | (1 << 24));

        assert!(!bus.cart.as_ref().unwrap().data_ready());
        assert_ne!(bus.if7 & irq_bits::GAMECARD_DONE, 0);
        assert_eq!(bus.dma7[1].cur_dst, 0x0212_0200);
        for i in 0..128u32 {
            assert_eq!(
                bus.read_main_ram_u32(0x0012_0000 + (i as usize) * 4),
                0x5A00_0000 | i
            );
        }
    }

    #[test]
    fn arm9_dma_bypasses_itcm_dtcm_and_16bit_dmafill_works() {
        let mut bus = NdsBus::new();
        // Enable ITCM (base 0x0000_0000, 32 MiB mirror region) & DTCM (base 0x027C_0000, 16 KiB)
        bus.cp15_shadow.write(1, 0, 0, (1 << 18) | (1 << 16));
        bus.cp15_shadow.write(9, 1, 1, 0x0000_0020); // ITCM 32 MiB
        bus.cp15_shadow.write(9, 1, 0, 0x027C_000A); // DTCM 16 KiB at 0x027C_0000
        assert!(bus.cp15_shadow.contains_itcm(0x0000_0000));
        assert!(bus.cp15_shadow.contains_itcm(0x01FF_8000));
        assert!(bus.cp15_shadow.contains_dtcm(0x027C_0000));

        // Seed ITCM and DTCM with sentinel words via CPU writes, and Main RAM source with 0x7FFF_7FFF
        for i in 0..16u32 {
            bus.arm9_write32(i * 4, 0xE1A0_0000 | i);
            bus.arm9_write32(0x027C_0000 + i * 4, 0xCAFE_0000 | i);
            bus.arm9_write32(0x0220_0000 + i * 4, 0x7FFF_7FFF);
        }

        // 1. DMA3 write to 0x0000_0000 (Wish Room / Hotel Dusk case) must NOT touch ITCM!
        bus.arm9_write_io32(0x0400_00D4, 0x0220_0000);
        bus.arm9_write_io32(0x0400_00D8, 0x0000_0000);
        bus.arm9_write_io32(0x0400_00DC, (1 << 31) | (1 << 26) | 16);
        for i in 0..16u32 {
            assert_eq!(bus.arm9_read32(i * 4).0, 0xE1A0_0000 | i);
        }

        // 2. DMA3 write to ITCM mirror 0x01FF_8000 must also NOT touch ITCM!
        bus.arm9_write_io32(0x0400_00D4, 0x0220_0000);
        bus.arm9_write_io32(0x0400_00D8, 0x01FF_8000);
        bus.arm9_write_io32(0x0400_00DC, (1 << 31) | (1 << 26) | 16);
        for i in 0..16u32 {
            assert_eq!(bus.arm9_read32(i * 4).0, 0xE1A0_0000 | i);
        }

        // 3. DMA3 write to DTCM base 0x027C_0000 must NOT touch DTCM, and hits AHB Main RAM mirror!
        bus.arm9_write_io32(0x0400_00D4, 0x0220_0000);
        bus.arm9_write_io32(0x0400_00D8, 0x027C_0000);
        bus.arm9_write_io32(0x0400_00DC, (1 << 31) | (1 << 26) | 16);
        for i in 0..16u32 {
            assert_eq!(bus.arm9_read32(0x027C_0000 + i * 4).0, 0xCAFE_0000 | i);
            assert_eq!(
                bus.read_main_ram_u32(0x003C_0000 + (i as usize) * 4),
                0x7FFF_7FFF
            );
        }

        // 4. DMA3 read from ITCM 0x0000_0000 bypasses ITCM and returns 0 on external AHB
        bus.arm9_write32(0x0221_0000, 0xDEAD_BEEF);
        bus.arm9_write_io32(0x0400_00D4, 0x0000_0000);
        bus.arm9_write_io32(0x0400_00D8, 0x0221_0000);
        bus.arm9_write_io32(0x0400_00DC, (1 << 31) | (1 << 26) | 1);
        assert_eq!(bus.read_main_ram_u32(0x0021_0000), 0);

        // 5. 16-bit writes to DMAxFILL (`0x0400_00E0..=0x0400_00EE`) & DMA fill copy
        bus.arm9_write_io16(0x0400_00EC, 0x1234); // DMA3FILL low halfword
        bus.arm9_write_io16(0x0400_00EE, 0xABCD); // DMA3FILL high halfword
        assert_eq!(bus.arm9_read_io32(0x0400_00EC), 0xABCD_1234);
        assert_eq!(bus.arm9_read_io16(0x0400_00EC), 0x1234);
        assert_eq!(bus.arm9_read_io16(0x0400_00EE), 0xABCD);

        // Use DMA3 with SAD = DMA3FILL (fixed) to fill Main RAM (both 16-bit & 32-bit)
        bus.arm9_write_io32(0x0400_00D4, 0x0400_00EC);
        bus.arm9_write_io32(0x0400_00D8, 0x0222_0000);
        bus.arm9_write_io32(0x0400_00DC, (1 << 31) | (1 << 26) | (2 << 23) | 4);
        for i in 0..4usize {
            assert_eq!(bus.read_main_ram_u32(0x0022_0000 + i * 4), 0xABCD_1234);
        }
    }

    #[test]
    fn arm9_cp15_icache_dcache_drops_main_ram_cycles_to_one() {
        let mut bus = NdsBus::new();
        let addr = 0x0200_0100;

        // Hardware reset state: both CP15 I-Cache and D-Cache disabled -> Main RAM takes 2 cycles.
        assert!(!bus.cp15_shadow.icache_enabled());
        assert!(!bus.cp15_shadow.dcache_enabled());
        assert_eq!(bus.arm9_read8(addr).1, 2);
        assert_eq!(bus.arm9_read16(addr).1, 2);
        assert_eq!(bus.arm9_read32(addr).1, 2);
        assert_eq!(bus.arm9_write8(addr, 0x11), 2);
        assert_eq!(bus.arm9_write16(addr, 0x2233), 2);
        assert_eq!(bus.arm9_write32(addr, 0x4455_6677), 2);
        {
            let mut view9 = Arm9BusView { bus: &mut bus };
            assert_eq!(view9.fetch32(addr).1, 2);
            assert_eq!(view9.fetch16(addr).1, 2);
            assert_eq!(view9.fetch_cycles(addr, false), 2);
            assert_eq!(view9.fetch_cycles(addr, true), 2);
        }

        // Enable ONLY CP15 I-Cache (CR1 bit 12): Main RAM fetches drop to 1, data stays 2.
        {
            let mut view9 = Arm9BusView { bus: &mut bus };
            view9.on_cp15_write(1, 0, 0, 1 << 12);
            assert!(view9.bus.cp15_shadow.icache_enabled());
            assert!(!view9.bus.cp15_shadow.dcache_enabled());
            assert_eq!(view9.fetch32(addr).1, 1);
            assert_eq!(view9.fetch16(addr).1, 1);
            assert_eq!(view9.fetch_cycles(addr, false), 1);
            assert_eq!(view9.fetch_cycles(addr, true), 1);
        }
        assert_eq!(bus.arm9_read8(addr).1, 2);
        assert_eq!(bus.arm9_read16(addr).1, 2);
        assert_eq!(bus.arm9_read32(addr).1, 2);
        assert_eq!(bus.arm9_write8(addr, 0xAA), 2);
        assert_eq!(bus.arm9_write16(addr, 0xBBCC), 2);
        assert_eq!(bus.arm9_write32(addr, 0xDDEE_FF00), 2);

        // Enable ONLY CP15 D-Cache (CR1 bit 2): Main RAM data drops to 1, fetches stay 2.
        {
            let mut view9 = Arm9BusView { bus: &mut bus };
            view9.on_cp15_write(1, 0, 0, 1 << 2);
            assert!(!view9.bus.cp15_shadow.icache_enabled());
            assert!(view9.bus.cp15_shadow.dcache_enabled());
            assert_eq!(view9.fetch32(addr).1, 2);
            assert_eq!(view9.fetch16(addr).1, 2);
            assert_eq!(view9.fetch_cycles(addr, false), 2);
            assert_eq!(view9.fetch_cycles(addr, true), 2);
        }
        assert_eq!(bus.arm9_read8(addr).1, 1);
        assert_eq!(bus.arm9_read16(addr).1, 1);
        assert_eq!(bus.arm9_read32(addr).1, 1);
        assert_eq!(bus.arm9_write8(addr, 0x12), 1);
        assert_eq!(bus.arm9_write16(addr, 0x3456), 1);
        assert_eq!(bus.arm9_write32(addr, 0x789A_BCDE), 1);

        // Enable BOTH I-Cache & D-Cache: all ARM9 Main RAM fetches and data accesses take 1 cycle,
        // while ARM7TDMI Main RAM timing remains 2 cycles.
        {
            let mut view9 = Arm9BusView { bus: &mut bus };
            view9.on_cp15_write(1, 0, 0, (1 << 12) | (1 << 2));
            assert_eq!(view9.fetch32(addr).1, 1);
            assert_eq!(view9.fetch16(addr).1, 1);
            assert_eq!(view9.fetch_cycles(addr, false), 1);
            assert_eq!(view9.fetch_cycles(addr, true), 1);
        }
        assert_eq!(bus.arm9_read8(addr).1, 1);
        assert_eq!(bus.arm9_read16(addr).1, 1);
        assert_eq!(bus.arm9_read32(addr).1, 1);
        assert_eq!(bus.arm9_write8(addr, 0x01), 1);
        assert_eq!(bus.arm9_write16(addr, 0x0203), 1);
        assert_eq!(bus.arm9_write32(addr, 0x0405_0607), 1);

        assert_eq!(bus.arm7_read32(addr).1, 2);
        assert_eq!(bus.arm7_write32(addr, 0x0809_0A0B), 2);
        {
            let mut view7 = Arm7BusView { bus: &mut bus };
            assert_eq!(view7.fetch_cycles(addr, false), 2);
            assert_eq!(view7.fetch_cycles(addr, true), 2);
        }
    }

    #[test]
    fn arm9_gx_fifo_irq_is_level_triggered_across_if_and_gxstat_widths() {
        let mut bus = NdsBus::new();

        // Test both active GXSTAT IRQ modes: 1 (< half full) and 2 (empty).
        for mode in [1u32, 2u32] {
            bus.arm9_write_io32(0x0400_0600, mode << 30);
            assert_eq!(bus.gx3d.gxstat_irq_mode, mode as u8);
            assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);

            // Seed unrelated IRQ bits to verify they still clear normally alongside GXFIFO.
            bus.if9 |= irq_bits::VBLANK | irq_bits::GAMECARD_DONE;

            // 32-bit IF9 write clearing VBLANK + GAMECARD_DONE + GXFIFO must keep GXFIFO asserted.
            bus.arm9_write_io32(
                0x0400_0214,
                irq_bits::VBLANK | irq_bits::GAMECARD_DONE | irq_bits::GXFIFO,
            );
            assert_eq!(bus.if9 & irq_bits::VBLANK, 0);
            assert_eq!(bus.if9 & irq_bits::GAMECARD_DONE, 0);
            assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);

            // 16-bit IF9 write to 0x0400_0216 (bit 5 == IRQ 21) must keep GXFIFO asserted.
            bus.arm9_write_io16(0x0400_0216, 1 << 5);
            assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);

            // 8-bit IF9 write to 0x0400_0216 (bit 5 == IRQ 21) must keep GXFIFO asserted.
            bus.if9 |= irq_bits::GAMECARD_DONE;
            bus.arm9_write_io8(0x0400_0216, 1 << 5);
            assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);
            assert_ne!(bus.if9 & irq_bits::GAMECARD_DONE, 0);

            // Writing 0 to adjacent IF9 byte 0x0400_0217 must NOT accidentally clear byte 2 bits.
            bus.arm9_write_io8(0x0400_0217, 0);
            assert_ne!(bus.if9 & irq_bits::GAMECARD_DONE, 0);
            assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);
            bus.arm9_write_io8(0x0400_0216, 1 << 3); // clear GAMECARD_DONE (bit 19)
            assert_eq!(bus.if9 & irq_bits::GAMECARD_DONE, 0);
            assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);

            // Switching GXSTAT IRQ mode back to 0 or 3 preserves latched GXFIFO bit until IF9 write.
            let inactive_mode = if mode == 1 { 0u32 } else { 3u32 };
            bus.arm9_write_io32(0x0400_0600, inactive_mode << 30);
            assert_eq!(bus.gx3d.gxstat_irq_mode, inactive_mode as u8);
            assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);

            // Subsequent IF9 write now clears GXFIFO cleanly.
            bus.arm9_write_io32(0x0400_0214, irq_bits::GXFIFO);
            assert_eq!(bus.if9 & irq_bits::GXFIFO, 0);
        }
    }

    #[test]
    fn arm9_gxstat_16bit_and_8bit_accesses_preserve_halves() {
        let mut bus = NdsBus::new();

        // 16-bit write to 0x0400_0602 sets gxstat_irq_mode = 2 (bits 14..15) and asserts GXFIFO.
        bus.arm9_write_io16(0x0400_0602, 2 << 14);
        assert_eq!(bus.gx3d.gxstat_irq_mode, 2);
        assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);

        // Push onto projection and position stacks to verify stack pointers reset on bit 15 write.
        bus.arm9_write_io32(0x0400_0440, 0); // MTX_MODE = Projection
        bus.arm9_write_io32(0x0400_0444, 0); // MTX_PUSH -> proj_stack_ptr = 1
        bus.arm9_write_io32(0x0400_0440, 1); // MTX_MODE = Position
        bus.arm9_write_io32(0x0400_0444, 0); // MTX_PUSH -> pos_stack_ptr = 1

        // Verify 16-bit reads of GXSTAT return the exact low/high halves of read_gxstat().
        bus.gx3d.mtx_stack_error = true;
        bus.gx3d.box_test_inside = true;
        let full = bus.gx3d.read_gxstat();
        assert_eq!((full >> 8) & 0x1F, 1);
        assert_ne!(full & (1 << 13), 0);
        assert_eq!(bus.arm9_read_io16(0x0400_0600), full as u16);
        assert_eq!(bus.arm9_read_io16(0x0400_0602), (full >> 16) as u16);

        // 8-bit write to read-only byte 0 (0x0400_0600) must NOT clear mtx_stack_error.
        bus.arm9_write_io8(0x0400_0600, 0xFF);
        assert!(bus.gx3d.mtx_stack_error);
        assert_eq!(bus.gx3d.gxstat_irq_mode, 2);

        // 16-bit write to 0x0400_0600 (bit 15) clears mtx_stack_error & stack pointers without clobbering mode.
        bus.arm9_write_io16(0x0400_0600, 1 << 15);
        assert!(!bus.gx3d.mtx_stack_error);
        assert_eq!(bus.arm9_read_io16(0x0400_0600) & 0xBF00, 0);
        assert_eq!(bus.gx3d.gxstat_irq_mode, 2);
        assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);

        // 8-bit write to byte 1 (0x0400_0601, bit 7 == bit 15) clears mtx_stack_error without clobbering mode.
        bus.gx3d.mtx_stack_error = true;
        bus.arm9_write_io8(0x0400_0601, 1 << 7);
        assert!(!bus.gx3d.mtx_stack_error);
        assert_eq!(bus.gx3d.gxstat_irq_mode, 2);

        // 8-bit write to byte 3 (0x0400_0603, bits 6..7 == bits 30..31) sets mode 0 (latched) then mode 1.
        bus.arm9_write_io8(0x0400_0603, 0);
        assert_eq!(bus.gx3d.gxstat_irq_mode, 0);
        assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);
        bus.arm9_write_io16(0x0400_0216, 1 << 5);
        assert_eq!(bus.if9 & irq_bits::GXFIFO, 0);

        bus.arm9_write_io8(0x0400_0603, 1 << 6);
        assert_eq!(bus.gx3d.gxstat_irq_mode, 1);
        assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);
    }

    #[test]
    fn arm9_nitro_send_gx_command_async_fast_pattern_does_not_deadlock() {
        let mut bus = NdsBus::new();

        // Simulate NitroSDK MI_SendGXCommandAsyncFast multi-chunk transfer:
        // 1. Enable IME, set GXSTAT.30..31 = 01 (< half full), enable IE.21 (GXFIFO).
        bus.arm9_write_io32(0x0400_0208, 1);
        bus.arm9_write_io32(0x0400_0600, 1 << 30);
        bus.arm9_write_io32(0x0400_0210, irq_bits::GXFIFO);
        assert!(bus.arm9_irq_pending());
        assert!(bus.arm9_irq_asserted());

        // 2. Chunk 1 ends by calling OS_ResetRequestIrqMask(1 << 21) -> writes IF9 = GXFIFO.
        //    Because GXSTAT mode 1 is still active and FIFO < half full, IRQ 21 MUST remain pending!
        bus.arm9_write_io32(0x0400_0214, irq_bits::GXFIFO);
        assert_ne!(bus.if9 & irq_bits::GXFIFO, 0);
        assert!(bus.arm9_irq_pending());
        assert!(bus.arm9_irq_asserted());

        // 3. Final chunk completes: handler restores GXSTAT mode 0 and acknowledges IF9 = GXFIFO.
        bus.arm9_write_io32(0x0400_0600, 0);
        assert_ne!(bus.if9 & irq_bits::GXFIFO, 0); // latched until acknowledged
        bus.arm9_write_io32(0x0400_0214, irq_bits::GXFIFO);
        assert_eq!(bus.if9 & irq_bits::GXFIFO, 0);
        assert!(!bus.arm9_irq_pending());
        assert!(!bus.arm9_irq_asserted());
    }

    #[test]
    fn hle_bios_vectors_disassemble_and_encode_exact_svc_intrwait_opcodes() {
        use wasmulator_cpu_arm::disassemble_arm_word;

        let expected_bios9: [&str; 62] = [
            "B 0xFFFF0000",                // 0x00: Reset
            "SUBS PC, LR, #0x0",           // 0x04: Undef
            "B 0xFFFF0070",                // 0x08: SWI -> HLE SVC IntrWait
            "SUBS PC, LR, #0x4",           // 0x0C: PAbt
            "SUBS PC, LR, #0x8",           // 0x10: DAbt
            "MOV R0, R0",                  // 0x14: Reserved (NOP)
            "B 0xFFFF0040",                // 0x18: IRQ
            "SUBS PC, LR, #0x4",           // 0x1C: FIQ
            "MOV R0, R0",                  // 0x20
            "MOV R0, R0",                  // 0x24
            "MOV R0, R0",                  // 0x28
            "MOV R0, R0",                  // 0x2C
            "MOV R0, R0",                  // 0x30
            "MOV R0, R0",                  // 0x34
            "MOV R0, R0",                  // 0x38
            "MOV R0, R0",                  // 0x3C
            "STMDB SP!, {R0-R3, R12, LR}", // 0x40: IRQ wrapper
            "MRC p15, 0, R0, c9, c1, 0",   // 0x44
            "BIC R0, R0, #0xF00",          // 0x48
            "BIC R0, R0, #0xFF",           // 0x4C
            "ADD R0, R0, #0x4000",         // 0x50
            "LDR R1, [R0, #-0x4]",         // 0x54
            "CMP R1, #0x0",                // 0x58
            "MOVNE LR, PC",                // 0x5C
            "BXNE R1",                     // 0x60
            "LDMIA SP!, {R0-R3, R12, LR}", // 0x64
            "SUBS PC, LR, #0x4",           // 0x68
            "MOV R0, R0",                  // 0x6C
            "MRC p15, 0, R2, c9, c1, 0",   // 0x70: SVC IntrWait start
            "BIC R2, R2, #0xF00",          // 0x74
            "BIC R2, R2, #0xFF",           // 0x78
            "ADD R2, R2, #0x4000",         // 0x7C
            "SUB R2, R2, #0x8",            // 0x80
            "MOV R3, #0x4000000",          // 0x84
            "CMP R0, #0x0",                // 0x88
            "BEQ 0xFFFF00A4",              // 0x8C: -> wait_loop
            "MOV R0, #0x0",                // 0x90
            "STR R0, [R3, #0x208]",        // 0x94
            "LDR R0, [R2]",                // 0x98
            "BIC R0, R0, R1",              // 0x9C
            "STR R0, [R2]",                // 0xA0
            "MOV R0, #0x0",                // 0xA4: wait_loop
            "STR R0, [R3, #0x208]",        // 0xA8
            "LDR R0, [R2]",                // 0xAC
            "TST R0, R1",                  // 0xB0
            "BNE 0xFFFF00E4",              // 0xB4: -> done
            "MOV R0, #0x1",                // 0xB8
            "STR R0, [R3, #0x208]",        // 0xBC
            "MOV R0, #0x0",                // 0xC0
            "MCR p15, 0, R0, c7, c0, 4",   // 0xC4: WFI Halt
            "MRS R0, CPSR",                // 0xC8
            "BIC R0, R0, #0x80",           // 0xCC
            "MSR CPSR_c, R0",              // 0xD0
            "MOV R0, R0",                  // 0xD4: NOP (IRQ returns here)
            "ORR R0, R0, #0x80",           // 0xD8
            "MSR CPSR_c, R0",              // 0xDC
            "B 0xFFFF00A4",                // 0xE0: -> wait_loop
            "BIC R0, R0, R1",              // 0xE4: done
            "STR R0, [R2]",                // 0xE8
            "MOV R0, #0x1",                // 0xEC
            "STR R0, [R3, #0x208]",        // 0xF0
            "MOVS PC, LR",                 // 0xF4
        ];

        assert_eq!(HLE_BIOS9_WORDS.len(), expected_bios9.len());
        for (i, (&word, &want)) in HLE_BIOS9_WORDS
            .iter()
            .zip(expected_bios9.iter())
            .enumerate()
        {
            let addr = 0xFFFF_0000u32 + (i as u32) * 4;
            let got = disassemble_arm_word(addr, word, true).to_string();
            assert_eq!(
                got, want,
                "HLE_BIOS9_WORDS[{i}] @ {addr:#010X} ({word:#010X})"
            );
        }

        let expected_bios7: [&str; 54] = [
            "B 0x00000000",                // 0x00: Reset
            "SUBS PC, LR, #0x0",           // 0x04: Undef
            "B 0x00000064",                // 0x08: SWI -> HLE SVC IntrWait
            "SUBS PC, LR, #0x4",           // 0x0C: PAbt
            "SUBS PC, LR, #0x8",           // 0x10: DAbt
            "MOV R0, R0",                  // 0x14: Reserved (NOP)
            "B 0x00000040",                // 0x18: IRQ
            "SUBS PC, LR, #0x4",           // 0x1C: FIQ
            "MOV R0, R0",                  // 0x20
            "MOV R0, R0",                  // 0x24
            "MOV R0, R0",                  // 0x28
            "MOV R0, R0",                  // 0x2C
            "MOV R0, R0",                  // 0x30
            "MOV R0, R0",                  // 0x34
            "MOV R0, R0",                  // 0x38
            "MOV R0, R0",                  // 0x3C
            "STMDB SP!, {R0-R3, R12, LR}", // 0x40: IRQ wrapper
            "MOV R0, #0x4000000",          // 0x44
            "LDR R1, [R0, #-0x4]",         // 0x48
            "CMP R1, #0x0",                // 0x4C
            "MOVNE LR, PC",                // 0x50
            "BXNE R1",                     // 0x54
            "LDMIA SP!, {R0-R3, R12, LR}", // 0x58
            "SUBS PC, LR, #0x4",           // 0x5C
            "MOV R0, R0",                  // 0x60
            "MOV R3, #0x4000000",          // 0x64: SVC IntrWait start
            "SUB R2, R3, #0x8",            // 0x68
            "CMP R0, #0x0",                // 0x6C
            "BEQ 0x00000088",              // 0x70: -> wait_loop
            "MOV R0, #0x0",                // 0x74
            "STR R0, [R3, #0x208]",        // 0x78
            "LDR R0, [R2]",                // 0x7C
            "BIC R0, R0, R1",              // 0x80
            "STR R0, [R2]",                // 0x84
            "MOV R0, #0x0",                // 0x88: wait_loop
            "STR R0, [R3, #0x208]",        // 0x8C
            "LDR R0, [R2]",                // 0x90
            "TST R0, R1",                  // 0x94
            "BNE 0x000000C4",              // 0x98: -> done
            "MOV R0, #0x1",                // 0x9C
            "STR R0, [R3, #0x208]",        // 0xA0
            "SWI 0x60000",                 // 0xA4: HLE Halt
            "MRS R0, CPSR",                // 0xA8
            "BIC R0, R0, #0x80",           // 0xAC
            "MSR CPSR_c, R0",              // 0xB0
            "MOV R0, R0",                  // 0xB4: NOP (IRQ returns here)
            "ORR R0, R0, #0x80",           // 0xB8
            "MSR CPSR_c, R0",              // 0xBC
            "B 0x00000088",                // 0xC0: -> wait_loop
            "BIC R0, R0, R1",              // 0xC4: done
            "STR R0, [R2]",                // 0xC8
            "MOV R0, #0x1",                // 0xCC
            "STR R0, [R3, #0x208]",        // 0xD0
            "MOVS PC, LR",                 // 0xD4
        ];

        assert_eq!(HLE_BIOS7_WORDS.len(), expected_bios7.len());
        for (i, (&word, &want)) in HLE_BIOS7_WORDS
            .iter()
            .zip(expected_bios7.iter())
            .enumerate()
        {
            let addr = (i as u32) * 4;
            let got = disassemble_arm_word(addr, word, false).to_string();
            assert_eq!(
                got, want,
                "HLE_BIOS7_WORDS[{i}] @ {addr:#010X} ({word:#010X})"
            );
        }
    }
}
