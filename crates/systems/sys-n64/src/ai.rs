// SPDX-License-Identifier: MIT
//! Nintendo 64 Audio Interface (`AI`, `0x0450_0000..=0x0450_0017`):
//! - 2-deep hardware DMA FIFO (`AI_DRAM_ADDR`, `AI_LEN`, `AI_CONTROL`, `AI_STATUS`,
//!   `AI_DACRATE`, `AI_BITRATE`)
//! - Pulls 16-bit signed big-endian stereo PCM frames directly from RDRAM at the exact
//!   `VI_CLOCK / (AI_DACRATE + 1)` DAC sample rate, raising `MI_INTR_AI` on FIFO slot shift.

use serde::{Deserialize, Serialize};

use crate::profile::{N64_CPU_CLOCK_HZ, N64_VI_CLOCK_NTSC, N64_VI_CLOCK_PAL};

/// `AI_STATUS` read bit masks (`0x0450_000C`).
pub mod ai_status {
    pub const FIFO_FULL: u32 = 1 << 31;
    pub const DMA_BUSY: u32 = 1 << 30;
    pub const DMA_ENABLE: u32 = 1 << 25;
}

/// One queued AI DMA transfer descriptor inside the 2-deep hardware FIFO.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiDmaSlot {
    pub dram_addr: u32,
    pub remaining_bytes: u32,
}

/// Complete Nintendo 64 Audio Interface (`AI`) state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInterface {
    pub dram_addr: u32,
    pub control: u32,
    pub dacrate: u32,
    pub bitrate: u32,
    /// 2-deep hardware DMA FIFO (`fifo[0]` is currently draining, `fifo[1]` is queued).
    pub fifo: [AiDmaSlot; 2],
    pub fifo_count: u8,
    /// Pending MI AI interrupt line (`MI_INTR` bit 2).
    pub ai_irq_pending: bool,
    /// Sub-sample cycle remainder accumulator for deterministic timing.
    pub cycle_acc: u64,
}

impl Default for AudioInterface {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioInterface {
    pub const fn new() -> Self {
        Self {
            dram_addr: 0,
            control: 0,
            // Default to ~44.1 kHz (`48_681_812 / 1104 ≈ 44_096 Hz`) before software writes AI_DACRATE.
            dacrate: 1103,
            bitrate: 15,
            fifo: [AiDmaSlot {
                dram_addr: 0,
                remaining_bytes: 0,
            }; 2],
            fifo_count: 0,
            ai_irq_pending: false,
            cycle_acc: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Computes active hardware DAC sample rate in Hz (`VI_CLOCK / (dacrate + 1)`),
    /// clamped safely to `[8_000, 96_000]`.
    #[inline]
    pub const fn sample_rate_hz(&self, is_pal: bool) -> u32 {
        let vi_clk = if is_pal {
            N64_VI_CLOCK_PAL
        } else {
            N64_VI_CLOCK_NTSC
        };
        let div = (self.dacrate & 0x3FFF) + 1;
        let rate = vi_clk / div;
        if rate < 8_000 {
            8_000
        } else if rate > 96_000 {
            96_000
        } else {
            rate
        }
    }

    /// Reads one 32-bit AI MMIO register (`0x0450_0000..=0x0450_0017`).
    #[inline]
    pub fn mmio_read(&self, phys_addr: u32) -> u32 {
        match phys_addr & 0x1C {
            // Hardware quirk: AI_LEN (`0x04`) returns remaining bytes in active DMA buffer.
            0x04 => {
                if self.fifo_count > 0 {
                    self.fifo[0].remaining_bytes & 0x0003_FFF8
                } else {
                    0
                }
            }
            0x0C => {
                let mut st = 0u32;
                if self.fifo_count >= 2 {
                    st |= ai_status::FIFO_FULL | 1;
                }
                if self.fifo_count >= 1 {
                    st |= ai_status::DMA_BUSY;
                }
                if (self.control & 1) != 0 {
                    st |= ai_status::DMA_ENABLE;
                }
                st
            }
            _ => 0,
        }
    }

    /// Writes one 32-bit AI MMIO register (`0x0450_0000..=0x0450_0017`).
    pub fn mmio_write(&mut self, phys_addr: u32, val: u32) {
        match phys_addr & 0x1C {
            0x00 => {
                self.dram_addr = val & 0x00FF_FFF8;
            }
            0x04 => {
                let len = val & 0x0003_FFF8;
                if len > 0 && self.fifo_count < 2 {
                    let idx = self.fifo_count as usize;
                    self.fifo[idx] = AiDmaSlot {
                        dram_addr: self.dram_addr,
                        remaining_bytes: len,
                    };
                    self.fifo_count += 1;
                    // On hardware, latching the first buffer from idle raises AI IRQ once
                    // transfer begins (or on FIFO shift when active).
                    if self.fifo_count == 1 {
                        self.ai_irq_pending = true;
                    }
                }
            }
            0x08 => {
                self.control = val & 1;
            }
            0x0C => {
                // Any write to AI_STATUS acknowledges / clears MI_INTR_AI!
                self.ai_irq_pending = false;
            }
            0x10 => {
                self.dacrate = val & 0x3FFF;
            }
            0x14 => {
                self.bitrate = val & 0x0F;
            }
            _ => {}
        }
    }

    /// Returns the number of VR4300i CPU cycles strictly before the current active AI DMA FIFO
    /// slot finishes draining (which changes `AI_STATUS` / raises `MI_INTR_AI`), or `None` when
    /// AI DMA is idle or disabled.
    #[inline]
    pub fn cycles_until_fifo_event(&self, is_pal: bool) -> Option<u32> {
        if (self.control & 1) == 0 || self.fifo_count == 0 {
            return None;
        }
        let needed_samples = u64::from((self.fifo[0].remaining_bytes >> 2).max(1));
        let cpu_hz = u64::from(N64_CPU_CLOCK_HZ);
        let rate = u64::from(self.sample_rate_hz(is_pal));
        let needed_acc = needed_samples.saturating_mul(cpu_hz);
        let rem_acc = needed_acc.saturating_sub(self.cycle_acc);
        let cycles = rem_acc / rate;
        Some(cycles.min(u64::from(u32::MAX)) as u32)
    }

    /// Advances AI DMA by `cpu_cycles` VR4300i PClock cycles, appending interleaved stereo `f32`
    /// samples (`[L, R, ...]`) into `out_stereo`. Returns `true` if `MI_INTR_AI` was asserted.
    pub fn step_cycles(
        &mut self,
        cpu_cycles: u32,
        is_pal: bool,
        rdram: &[u8],
        out_stereo: &mut Vec<f32>,
    ) -> bool {
        let rate = u64::from(self.sample_rate_hz(is_pal));
        let cpu_hz = u64::from(N64_CPU_CLOCK_HZ);
        self.cycle_acc = self
            .cycle_acc
            .saturating_add(u64::from(cpu_cycles).saturating_mul(rate));
        let samples = (self.cycle_acc / cpu_hz) as usize;
        self.cycle_acc %= cpu_hz;
        if samples == 0 {
            return false;
        }

        let dma_enabled = (self.control & 1) != 0;
        if !dma_enabled || self.fifo_count == 0 {
            out_stereo.resize(out_stereo.len() + samples * 2, 0.0);
            return false;
        }

        const INV_32768: f32 = 1.0 / 32768.0;
        let mut irq_fired = false;
        out_stereo.reserve(samples * 2);

        for _ in 0..samples {
            if self.fifo_count > 0 && self.fifo[0].remaining_bytes >= 4 {
                let addr = (self.fifo[0].dram_addr & 0x00FF_FFFF) as usize;
                let (l, r) = if addr + 3 < rdram.len() {
                    let li = i16::from_be_bytes([rdram[addr], rdram[addr + 1]]);
                    let ri = i16::from_be_bytes([rdram[addr + 2], rdram[addr + 3]]);
                    (f32::from(li) * INV_32768, f32::from(ri) * INV_32768)
                } else {
                    (0.0, 0.0)
                };
                out_stereo.push(l);
                out_stereo.push(r);

                self.fifo[0].dram_addr = self.fifo[0].dram_addr.wrapping_add(4) & 0x00FF_FFFF;
                self.fifo[0].remaining_bytes -= 4;

                if self.fifo[0].remaining_bytes == 0 {
                    if self.fifo_count == 2 {
                        self.fifo[0] = self.fifo[1];
                        self.fifo[1] = AiDmaSlot::default();
                        self.fifo_count = 1;
                        self.ai_irq_pending = true;
                        irq_fired = true;
                    } else {
                        self.fifo[0] = AiDmaSlot::default();
                        self.fifo_count = 0;
                    }
                }
            } else {
                out_stereo.push(0.0);
                out_stereo.push(0.0);
            }
        }

        irq_fired
    }
}
