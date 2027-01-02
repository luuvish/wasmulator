// SPDX-License-Identifier: MIT
//! Clean-room Atari Lynx **Mikey** Peripheral SoC (`$FD00..=$FDFF`):
//! - 8× 8-bit cascadable countdown timers (`TIM0`–`TIM7`, `$FD00..=$FD1F`) with exact reload,
//!   borrow-in/borrow-out chaining (`TIM0 -> TIM2 -> TIM4`, `TIM1 -> TIM3 -> TIM5 -> TIM7 ->
//!   AUD0 -> AUD1 -> AUD2 -> AUD3 -> TIM1`), programmable `50/60/75 Hz` LCD refresh, and
//!   interrupt controller (`INTRST` `$FD80`, `INTSET` `$FD81`).
//! - ComLynx UART single-wire loopback/idle stub (`SERCTL` `$FD8C`, `SERDAT` `$FD8D`) clocked
//!   by `TIM4` baud borrows.
//! - System control & GPIO (`SYSCTL1` `$FD87`, `MIKEYHREV` `$FD88 = 0x01`, `IODIR` `$FD8A`,
//!   `IODAT` `$FD8B` wiring Cart Address Data bit 1 & `AUDIN`/EEPROM bit 4).
//! - `160 × 102` 12-bit RGB444 LCD controller (`DISPCTL` `$FD92`, `DISPADR` `$FD94/$FD95`,
//!   `GREEN0..15` `$FDA0..=$FDAF`, `BLUERED0..15` `$FDB0..=$FDBF`) with scanline-accurate
//!   `TIM0` HBlank DMA (supporting mid-frame palette splits >16 colors/frame), `DISPCTL` 180°
//!   flip, `LynxColorLut` calibration, subtle deterministic LCD dot-grid, and dynamic
//!   `Normal` (`160×102`) / `Left-90` (`102×160`) / `Right-90` (`102×160`) TATE presentation.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};

use crate::audio::{LynxAudio, LynxAudioState};
use crate::profile::{
    LynxColorLut, LynxConfig, LynxEffectiveOrientation, LynxModel, LYNX_ACTIVE_LINES,
    LYNX_DEFAULT_TIM0_BKUP, LYNX_DEFAULT_TIM2_BKUP, LYNX_DISPLAY_HEIGHT, LYNX_DISPLAY_WIDTH,
    LYNX_RAM_BYTES, LYNX_TATE_DISPLAY_HEIGHT, LYNX_TATE_DISPLAY_WIDTH,
};

/// Native RGBA8888 framebuffer byte length (`160 × 102 × 4 = 65,280` bytes).
pub const LYNX_FB_BYTES: usize = (LYNX_DISPLAY_WIDTH as usize) * (LYNX_DISPLAY_HEIGHT as usize) * 4;

/// Hardware revision returned by `$FD88` (`MIKEYHREV`).
pub const MIKEY_HW_REV: u8 = 0x01;
/// Software revision returned by `$FD89` (`MIKEYSREV`).
pub const MIKEY_SW_REV: u8 = 0x00;

/// CPU-cycle prescaler periods for Mikey general timer clock sources `0..=6` (`1 MHz`..`15.625 kHz`).
const TIMER_DIV_CPU_CYCLES: [u32; 7] = [4, 8, 16, 32, 64, 128, 256];

/// Mikey register offsets (`$FD00 + offset`).
pub mod reg {
    pub const TIM_BASE: u8 = 0x00; // $FD00..=$FD1F (8 timers × 4 bytes)
    pub const AUD_BASE: u8 = 0x20; // $FD20..=$FD3F (4 audio ch × 8 bytes)
    pub const ATTEN_A: u8 = 0x40;
    pub const ATTEN_B: u8 = 0x41;
    pub const ATTEN_C: u8 = 0x42;
    pub const ATTEN_D: u8 = 0x43;
    pub const MPAN: u8 = 0x44;
    pub const MSTEREO: u8 = 0x50;

    pub const INTRST: u8 = 0x80;
    pub const INTSET: u8 = 0x81;
    pub const MAGRDY0: u8 = 0x84;
    pub const MAGRDY1: u8 = 0x85;
    pub const AUDIN: u8 = 0x86;
    pub const SYSCTL1: u8 = 0x87;
    pub const MIKEYHREV: u8 = 0x88;
    pub const MIKEYSREV: u8 = 0x89;
    pub const IODIR: u8 = 0x8A;
    pub const IODAT: u8 = 0x8B;
    pub const SERCTL: u8 = 0x8C;
    pub const SERDAT: u8 = 0x8D;
    pub const SDONEACK: u8 = 0x90;
    pub const CPUSLEEP: u8 = 0x91;
    pub const DISPCTL: u8 = 0x92;
    pub const PBKUP: u8 = 0x93;
    pub const DISPADRL: u8 = 0x94;
    pub const DISPADRH: u8 = 0x95;
    pub const MTEST0: u8 = 0x9C;
    pub const MTEST1: u8 = 0x9D;
    pub const MTEST2: u8 = 0x9E;
    pub const GREEN_BASE: u8 = 0xA0; // $FDA0..=$FDAF
    pub const BLUERED_BASE: u8 = 0xB0; // $FDB0..=$FDBF
}

/// Single Mikey 8-bit cascadable countdown timer (`TIM0`–`TIM7`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MikeyTimer {
    /// `+0`: 8-bit reload/backup value.
    pub backup: u8,
    /// `+1`: Control A (`2:0` clock src, `3` enable count, `4` enable reload, `7` enable IRQ).
    pub ctla: u8,
    /// `+2`: Current 8-bit counter value.
    pub count: u8,
    /// `+3`: Status flags (`timer_done`, `borrow_out`, `borrow_in`, `last_clock`).
    pub timer_done: bool,
    pub borrow_out: bool,
    pub borrow_in: bool,
    pub last_clock: bool,
    /// Prescaler cycle accumulator in `4 MHz` CPU cycles.
    pub prescale_accum: u32,
}

impl MikeyTimer {
    #[inline]
    pub const fn clock_source(&self) -> u8 {
        self.ctla & 0x07
    }

    #[inline]
    pub const fn is_linked(&self) -> bool {
        (self.ctla & 0x07) == 7
    }

    #[inline]
    pub const fn count_enabled(&self) -> bool {
        (self.ctla & 0x08) != 0
    }

    #[inline]
    pub const fn reload_enabled(&self) -> bool {
        (self.ctla & 0x10) != 0
    }

    #[inline]
    pub const fn irq_enabled(&self) -> bool {
        (self.ctla & 0x80) != 0
    }

    #[inline]
    pub fn read_reg(&self, offset: u8) -> u8 {
        match offset & 3 {
            0 => self.backup,
            1 => self.ctla,
            2 => self.count,
            3 => {
                (u8::from(self.timer_done) << 3)
                    | (u8::from(self.borrow_out) << 2)
                    | (u8::from(self.borrow_in) << 1)
                    | u8::from(self.last_clock)
            }
            _ => 0,
        }
    }

    #[inline]
    pub fn write_reg(&mut self, offset: u8, val: u8) {
        match offset & 3 {
            0 => self.backup = val,
            1 => {
                if (val & 0x40) != 0 {
                    self.timer_done = false;
                }
                self.ctla = val & !0x40;
            }
            2 => self.count = val,
            3 => {
                self.timer_done = (val & 0x08) != 0;
                self.borrow_out = (val & 0x04) != 0;
                self.borrow_in = (val & 0x02) != 0;
                self.last_clock = (val & 0x01) != 0;
            }
            _ => {}
        }
    }

    /// Clocks this timer once. Returns `true` if a borrow-out occurred.
    #[inline]
    pub fn clock_once(&mut self, from_borrow_in: bool) -> bool {
        self.borrow_in = from_borrow_in;
        self.last_clock = !self.last_clock;
        if !self.count_enabled() {
            self.borrow_out = false;
            return false;
        }
        if self.count > 0 {
            self.count -= 1;
            self.borrow_out = false;
            false
        } else {
            // Borrow at 0 -> underflow!
            if self.reload_enabled() {
                self.count = self.backup;
                self.borrow_out = true;
                self.timer_done = true;
                true
            } else if !self.timer_done {
                self.borrow_out = true;
                self.timer_done = true;
                true
            } else {
                // One-shot timer already expired until reloaded or reset.
                self.borrow_out = false;
                false
            }
        }
    }
}

/// Exact number of `TIM4` borrows per 11-bit ComLynx serial frame (`8` borrows/bit × `11` bits).
pub const UART_FRAME_TIM4_BORROWS: u8 = 88;

/// ComLynx UART local single-wire loopback state (`$FD8C` `SERCTL`, `$FD8D` `SERDAT`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComLynxUart {
    /// Written control flags (`7: TXINTEN, 6: RXINTEN, 4: PAREN, 2: TXOPEN, 1: TXBRK, 0: PAREVEN`).
    pub serctl_write: u8,
    pub tx_data: u8,
    pub rx_data: u8,
    pub tx_pending: bool,
    pub rx_ready: bool,
    pub baud_div: u8,
    pub tx_count: u32,
    pub par_err: bool,
    pub overrun_err: bool,
    pub fram_err: bool,
    pub rx_brk: bool,
    pub par_bit: bool,
}

impl ComLynxUart {
    pub fn reset(&mut self) {
        self.serctl_write = 0;
        self.tx_data = 0;
        self.rx_data = 0;
        self.tx_pending = false;
        self.rx_ready = false;
        self.baud_div = 0;
        self.tx_count = 0;
        self.par_err = false;
        self.overrun_err = false;
        self.fram_err = false;
        self.rx_brk = false;
        self.par_bit = false;
    }

    #[inline]
    pub fn read_serctl(&self) -> u8 {
        let tx_rdy = u8::from(!self.tx_pending) << 7;
        let rx_rdy = u8::from(self.rx_ready) << 6;
        let tx_empty = u8::from(!self.tx_pending) << 5;
        let par_err = u8::from(self.par_err) << 4;
        let overrun = u8::from(self.overrun_err) << 3;
        let fram_err = u8::from(self.fram_err) << 2;
        let rx_brk = u8::from(self.rx_brk) << 1;
        let par_bit = u8::from(self.par_bit);
        tx_rdy | rx_rdy | tx_empty | par_err | overrun | fram_err | rx_brk | par_bit
    }

    /// Returns `true` when Mikey UART interrupt (bit 4) is currently demanded by level enables.
    #[inline]
    pub const fn irq_wanted(&self) -> bool {
        ((self.serctl_write & 0x80) != 0 && !self.tx_pending)
            || ((self.serctl_write & 0x40) != 0 && self.rx_ready)
    }

    #[inline]
    pub fn write_serctl(&mut self, val: u8) {
        self.serctl_write = val & !0x08;
        if (val & 0x08) != 0 {
            // Bit 3 (`RESETERR`) clears latched parity, overrun, and framing error flags.
            self.par_err = false;
            self.overrun_err = false;
            self.fram_err = false;
        }
        // Single-wire ComLynx loopback: asserting `TXBRK` (bit 1) pulls the wire low -> `RXBRK`.
        self.rx_brk = (val & 0x02) != 0;
    }

    /// Writes `SERDAT` (`$FD8D`): schedules 11-bit (`88` `TIM4` borrows) local single-wire
    /// ComLynx loopback delivery.
    #[inline]
    pub fn write_serdat(&mut self, val: u8) {
        self.tx_data = val;
        self.tx_pending = true;
        self.baud_div = UART_FRAME_TIM4_BORROWS;
        self.tx_count = self.tx_count.wrapping_add(1);
    }

    /// Reads `SERDAT` (`$FD8D`) and clears `RXRDY`.
    #[inline]
    pub fn read_serdat(&mut self) -> u8 {
        self.rx_ready = false;
        self.rx_data
    }

    /// Called when `TIM4` borrows (8 borrows per serial bit, 88 borrows per 11-bit frame).
    /// Returns `true` if a Serial UART IRQ (Mikey interrupt bit 4) should be asserted.
    #[inline]
    pub fn on_tim4_borrow(&mut self) -> bool {
        if self.tx_pending {
            self.baud_div = self.baud_div.saturating_sub(1);
            if self.baud_div == 0 {
                self.tx_pending = false;
                if self.rx_ready {
                    self.overrun_err = true;
                }
                let par_en = (self.serctl_write & 0x10) != 0;
                let par_even = (self.serctl_write & 0x01) != 0;
                self.par_bit = if par_en {
                    let odd_ones = (self.tx_data.count_ones() & 1) != 0;
                    if par_even {
                        odd_ones
                    } else {
                        !odd_ones
                    }
                } else {
                    par_even
                };
                // Lynx single-wire ComLynx naturally loops back transmitted bytes to RX!
                self.rx_data = self.tx_data;
                self.rx_ready = true;
            }
        }
        self.irq_wanted()
    }
}

/// RLE-encodes `framebuffer` (`160 × 102` RGBA8888) for compact, bit-exact mid-frame SaveStates.
fn encode_fb_rle(fb: &[u8; LYNX_FB_BYTES]) -> Vec<(u16, [u8; 4])> {
    let mut out = Vec::with_capacity(512);
    let mut chunks = fb.chunks_exact(4);
    if let Some(first) = chunks.next() {
        let mut cur = [first[0], first[1], first[2], first[3]];
        let mut run = 1u16;
        for px in chunks {
            let p = [px[0], px[1], px[2], px[3]];
            if p == cur && run < u16::MAX {
                run += 1;
            } else {
                out.push((run, cur));
                cur = p;
                run = 1;
            }
        }
        out.push((run, cur));
    }
    out
}

/// Decodes RLE-encoded RGBA8888 pixels back into `framebuffer`.
fn decode_fb_rle(rle: &[(u16, [u8; 4])], fb: &mut [u8; LYNX_FB_BYTES]) {
    let mut off = 0usize;
    for &(run, px) in rle {
        for _ in 0..run {
            if off + 4 > LYNX_FB_BYTES {
                return;
            }
            fb[off..off + 4].copy_from_slice(&px);
            off += 4;
        }
    }
    if off < LYNX_FB_BYTES {
        fb[off..].fill(0);
    }
}

/// Serializable guest-only SaveState snapshot of [`Mikey`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MikeyState {
    pub timers: [MikeyTimer; 8],
    pub intr_pending: u8,
    pub sysctl1: u8,
    pub iodir: u8,
    pub iodat: u8,
    pub uart: ComLynxUart,
    pub dispctl: u8,
    pub pbkup: u8,
    pub dispadr: u16,
    pub dispadr_latched: u16,
    pub palette_green: [u8; 16],
    pub palette_bluered: [u8; 16],
    pub scanline_y: u16,
    pub frame_complete: bool,
    pub suzy_done: bool,
    pub cpu_sleep: bool,
    pub cpu_sleep_saved: bool,
    pub irq_wakeup_pending: bool,
    pub irq_wakeup_in_isr: bool,
    pub audio: LynxAudioState,
    pub framebuffer_rle: Vec<(u16, [u8; 4])>,
}

/// Complete Atari Lynx **Mikey** peripheral chip (timers, interrupts, UART, GPIO, LCD, audio).
pub struct Mikey {
    pub timers: [MikeyTimer; 8],
    /// Pending Mikey interrupt bits (`$FD80` `INTRST` / `$FD81` `INTSET`).
    /// Bit 4 is ComLynx UART; bits `0..3, 5..7` are `TIM0..3, TIM5..7`.
    pub intr_pending: u8,
    pub sysctl1: u8,
    pub iodir: u8,
    pub iodat: u8,
    pub uart: ComLynxUart,

    // Video / LCD state (`$FD92..=$FDBF`)
    pub dispctl: u8,
    pub pbkup: u8,
    pub dispadr: u16,
    /// `DISPADR` latched at VBlank line `1` (`TIM2 == 103`) to prevent mid-frame double-buffer tearing.
    pub dispadr_latched: u16,
    /// `$FDA0..=$FDAF` (low nibble = Green 0..15).
    pub palette_green: [u8; 16],
    /// `$FDB0..=$FDBF` (high nibble = Blue 0..15, low nibble = Red 0..15).
    pub palette_bluered: [u8; 16],

    /// Frame scanline tracker (`0..105`: `0..3` are VBlank lines, `3..105` are active LCD rows `0..102`).
    pub scanline_y: u16,
    /// Set to `true` when `TIM2` borrows (end of frame); cleared by `Machine::run_frame`.
    pub frame_complete: bool,

    // Suzy<->Mikey bus arbitration latches (`$FD90 SDONEACK` / `$FD91 CPUSLEEP`)
    pub suzy_done: bool,
    pub cpu_sleep: bool,
    pub cpu_sleep_saved: bool,
    pub irq_wakeup_pending: bool,
    pub irq_wakeup_in_isr: bool,

    /// 4-channel LFSR/PCM stereo audio engine + 48 kHz SIMD Sinc DRC resampler.
    pub audio: LynxAudio,

    /// Native `160 × 102` RGBA8888 rendered LCD framebuffer (zero hot-loop allocs).
    pub framebuffer: Box<[u8; LYNX_FB_BYTES]>,
    color_lut: LynxColorLut,
}

impl Default for Mikey {
    fn default() -> Self {
        Self::new(LynxModel::Lynx2)
    }
}

impl Mikey {
    pub fn new(model: LynxModel) -> Self {
        let mut m = Self {
            timers: [MikeyTimer::default(); 8],
            intr_pending: 0,
            sysctl1: 0x02,
            iodir: 0x00,
            iodat: 0x00,
            uart: ComLynxUart::default(),
            dispctl: 0x0D,
            pbkup: 0x29,
            dispadr: 0xA000,
            dispadr_latched: 0xA000,
            palette_green: [0; 16],
            palette_bluered: [0; 16],
            scanline_y: 0,
            frame_complete: false,
            suzy_done: false,
            cpu_sleep: false,
            cpu_sleep_saved: false,
            irq_wakeup_pending: false,
            irq_wakeup_in_isr: false,
            audio: LynxAudio::new(model),
            framebuffer: vec![0u8; LYNX_FB_BYTES]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            color_lut: LynxColorLut::new(),
        };
        m.reset(true);
        m
    }

    pub fn reset(&mut self, hle_post_boot: bool) {
        self.timers = [MikeyTimer::default(); 8];
        self.intr_pending = 0;
        self.sysctl1 = if hle_post_boot { 0x02 } else { 0x00 };
        // Authentic Lynx Boot ROM post-boot GPIO state (`IODIR = 0x0A`, `IODAT = 0x08`:
        // EXT_POWER input, CartAddrData/SWVCC output low to power cart, AUDIN input).
        self.iodir = if hle_post_boot { 0x0A } else { 0x00 };
        self.iodat = if hle_post_boot { 0x08 } else { 0x00 };
        self.uart.reset();
        self.dispctl = if hle_post_boot { 0x0D } else { 0x00 };
        self.pbkup = 0x29;
        self.dispadr = 0xA000;
        self.dispadr_latched = 0xA000;
        self.palette_green = [0; 16];
        self.palette_bluered = [0; 16];
        self.scanline_y = 0;
        self.frame_complete = false;
        self.suzy_done = false;
        self.cpu_sleep = false;
        self.cpu_sleep_saved = false;
        self.irq_wakeup_pending = false;
        self.irq_wakeup_in_isr = false;
        self.audio.reset();
        self.framebuffer.fill(0);

        // Configure standard 60 Hz LCD refresh timers (`TIM0` = 159 µs @ 1 MHz, `TIM2` = 105 lines linked).
        if hle_post_boot {
            // TIM0: HBlank 1 MHz (src=0), enable count (0x08), enable reload (0x10)
            self.timers[0].backup = LYNX_DEFAULT_TIM0_BKUP;
            self.timers[0].count = LYNX_DEFAULT_TIM0_BKUP;
            self.timers[0].ctla = 0x18;
            // TIM2: VBlank linked to TIM0 (src=7), enable count (0x08), enable reload (0x10)
            self.timers[2].backup = LYNX_DEFAULT_TIM2_BKUP;
            self.timers[2].count = LYNX_DEFAULT_TIM2_BKUP;
            self.timers[2].ctla = 0x1F;
        }
    }

    /// Returns `true` when any unmasked Mikey interrupt bit is pending (drives 65SC02 `IRQ`).
    #[inline]
    pub const fn irq_asserted(&self) -> bool {
        self.intr_pending != 0
    }

    /// Returns the 12-bit RGB444 color (`0x0RGB`) for palette index `pen` (`0..16`).
    #[inline]
    pub const fn palette_rgb444(&self, pen: usize) -> u16 {
        let g = (self.palette_green[pen & 0x0F] & 0x0F) as u16;
        let br = self.palette_bluered[pen & 0x0F];
        let b = ((br >> 4) & 0x0F) as u16;
        let r = (br & 0x0F) as u16;
        (r << 8) | (g << 4) | b
    }

    /// Returns all 16 active palette entries packed as `0xAABBGGRR` u32 for `DebugInspector`.
    pub fn packed_palette_u32(&self, color_correction: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(16);
        for pen in 0..16 {
            let rgba = self
                .color_lut
                .lookup(self.palette_rgb444(pen), color_correction);
            out.push(u32::from_le_bytes(rgba));
        }
        out
    }

    /// Computes the exact number of CPU cycles until the next Mikey timer borrow, audio channel
    /// borrow (`AUD0`–`AUD3`, so `AUD3 -> TIM1` cascades with 1-cycle accuracy), or `62.5 kHz`
    /// audio sample boundary (minimum `1`, maximum `64`).
    #[inline]
    pub fn cycles_until_next_event(&self) -> u32 {
        let mut min_cyc = crate::audio::LYNX_AUDIO_SAMPLE_DIVIDER
            .saturating_sub(self.audio.sample_accum)
            .max(1);
        for t in &self.timers {
            let src = t.clock_source();
            if src < 7 && t.count_enabled() && (t.reload_enabled() || !t.timer_done) {
                let div = TIMER_DIV_CPU_CYCLES[usize::from(src)];
                let rem = (u32::from(t.count) + 1)
                    .saturating_mul(div)
                    .saturating_sub(t.prescale_accum)
                    .max(1);
                if rem < min_cyc {
                    min_cyc = rem;
                }
            }
        }
        for ch in &self.audio.channels {
            let src = ch.clock_source();
            if src < 7 && ch.count_enabled() && (ch.reload_enabled() || !ch.timer_done) {
                let div = TIMER_DIV_CPU_CYCLES[usize::from(src)];
                let rem = (u32::from(ch.count) + 1)
                    .saturating_mul(div)
                    .saturating_sub(ch.prescale_accum)
                    .max(1);
                if rem < min_cyc {
                    min_cyc = rem;
                }
            }
        }
        min_cyc
    }

    /// Latches `self.dispadr` into `self.dispadr_latched` (occurs on real hardware at `TIM2 == 103`).
    #[inline]
    pub fn latch_dispadr(&mut self) {
        self.dispadr_latched = self.dispadr;
    }

    /// Estimates the exact CPU cycles per frame for the live `TIM0`/`TIM2` configuration
    /// (supports programmable 50/60/75 Hz refresh rates, clamped safely to `[10_000, 200_000]`).
    pub fn estimated_cycles_per_frame(&self) -> u32 {
        let t0 = &self.timers[0];
        let t2 = &self.timers[2];
        if !t0.count_enabled() || t0.is_linked() || !t2.count_enabled() {
            return 66_780;
        }
        let t0_div = TIMER_DIV_CPU_CYCLES[usize::from(t0.clock_source().min(6))];
        let line_cycles = (u32::from(t0.backup) + 1).saturating_mul(t0_div);
        let lines = if t2.is_linked() {
            u32::from(t2.backup) + 1
        } else {
            105
        };
        line_cycles.saturating_mul(lines).clamp(10_000, 200_000)
    }

    /// Reads a Mikey register (`offset = addr & 0xFF`).
    pub fn read_reg(&mut self, offset: u8, eeprom_out_bit: bool) -> u8 {
        match offset {
            0x00..=0x1F => {
                let idx = usize::from(offset >> 2);
                self.timers[idx].read_reg(offset & 3)
            }
            0x20..=0x44 | 0x50 => self.audio.read_reg(offset),
            reg::INTRST | reg::INTSET => self.intr_pending,
            reg::MAGRDY0 | reg::MAGRDY1 => 0x00,
            reg::AUDIN => {
                // Real Mikey `$FD86` reports the `AUDIN` pin level in bit 7 (`0x80`), reflecting
                // `IODAT.4` when driven as output (`IODIR.4 == 1`) or external EEPROM `DO` otherwise.
                let audin_level = if (self.iodir & 0x10) != 0 {
                    (self.iodat & 0x10) != 0
                } else {
                    eeprom_out_bit
                };
                u8::from(audin_level) << 7
            }
            reg::SYSCTL1 => self.sysctl1,
            reg::MIKEYHREV => MIKEY_HW_REV,
            reg::MIKEYSREV => MIKEY_SW_REV,
            reg::IODIR => self.iodir,
            reg::IODAT => {
                // Input pins read external levels (bit 0 = ExtPower=1, bit 2 = NoExp=1, bit 4 = AUDIN/EEPROM DO).
                let ext_in = 0x05u8 | (u8::from(eeprom_out_bit) << 4);
                (self.iodat & self.iodir) | (ext_in & !self.iodir)
            }
            reg::SERCTL => self.uart.read_serctl(),
            reg::SERDAT => self.uart.read_serdat(),
            reg::DISPCTL => self.dispctl,
            reg::PBKUP => self.pbkup,
            reg::DISPADRL => self.dispadr as u8,
            reg::DISPADRH => (self.dispadr >> 8) as u8,
            0xA0..=0xAF => self.palette_green[usize::from(offset - reg::GREEN_BASE)] & 0x0F,
            0xB0..=0xBF => self.palette_bluered[usize::from(offset - reg::BLUERED_BASE)],
            _ => 0xFF,
        }
    }

    /// Side-effect-free peek of a Mikey register (`offset = addr & 0xFF`).
    pub fn peek_reg(&self, offset: u8, eeprom_out_bit: bool) -> u8 {
        match offset {
            0x00..=0x1F => {
                let idx = usize::from(offset >> 2);
                self.timers[idx].read_reg(offset & 3)
            }
            0x20..=0x44 | 0x50 => self.audio.read_reg(offset),
            reg::INTRST | reg::INTSET => self.intr_pending,
            reg::MAGRDY0 | reg::MAGRDY1 => 0x00,
            reg::AUDIN => {
                // Real Mikey `$FD86` reports the `AUDIN` pin level in bit 7 (`0x80`), reflecting
                // `IODAT.4` when driven as output (`IODIR.4 == 1`) or external EEPROM `DO` otherwise.
                let audin_level = if (self.iodir & 0x10) != 0 {
                    (self.iodat & 0x10) != 0
                } else {
                    eeprom_out_bit
                };
                u8::from(audin_level) << 7
            }
            reg::SYSCTL1 => self.sysctl1,
            reg::MIKEYHREV => MIKEY_HW_REV,
            reg::MIKEYSREV => MIKEY_SW_REV,
            reg::IODIR => self.iodir,
            reg::IODAT => {
                let ext_in = 0x05u8 | (u8::from(eeprom_out_bit) << 4);
                (self.iodat & self.iodir) | (ext_in & !self.iodir)
            }
            reg::SERCTL => self.uart.read_serctl(),
            reg::SERDAT => self.uart.rx_data,
            reg::DISPCTL => self.dispctl,
            reg::PBKUP => self.pbkup,
            reg::DISPADRL => self.dispadr as u8,
            reg::DISPADRH => (self.dispadr >> 8) as u8,
            0xA0..=0xAF => self.palette_green[usize::from(offset - reg::GREEN_BASE)] & 0x0F,
            0xB0..=0xBF => self.palette_bluered[usize::from(offset - reg::BLUERED_BASE)],
            _ => 0xFF,
        }
    }

    /// Writes a Mikey register (`offset = addr & 0xFF`).
    pub fn write_reg(&mut self, offset: u8, val: u8) {
        match offset {
            0x00..=0x1F => {
                let idx = usize::from(offset >> 2);
                self.timers[idx].write_reg(offset & 3, val);
            }
            0x20..=0x44 | 0x50 => self.audio.write_reg(offset, val),
            reg::INTRST => {
                // Writing 1 bits clears pending interrupt flags.
                self.intr_pending &= !val;
            }
            reg::INTSET => {
                // Writing 1 bits forces pending interrupt flags.
                self.intr_pending |= val;
            }
            reg::SYSCTL1 => self.sysctl1 = val,
            reg::IODIR => self.iodir = val,
            reg::IODAT => self.iodat = val,
            reg::SERCTL => {
                self.uart.write_serctl(val);
                if self.uart.irq_wanted() {
                    self.intr_pending |= 1u8 << 4;
                }
            }
            reg::SERDAT => self.uart.write_serdat(val),
            reg::SDONEACK => {
                // Clears Mikey's Suzy-Done flip-flop so the next `CPUSLEEP` may grant the bus.
                self.suzy_done = false;
            }
            reg::CPUSLEEP | reg::MTEST0 | reg::MTEST1 | reg::MTEST2 => {}
            reg::DISPCTL => self.dispctl = val,
            reg::PBKUP => self.pbkup = val,
            reg::DISPADRL => self.dispadr = (self.dispadr & 0xFF00) | u16::from(val & 0xFC),
            reg::DISPADRH => self.dispadr = (self.dispadr & 0x00FF) | (u16::from(val) << 8),
            0xA0..=0xAF => {
                self.palette_green[usize::from(offset - reg::GREEN_BASE)] = val & 0x0F;
            }
            0xB0..=0xBF => {
                self.palette_bluered[usize::from(offset - reg::BLUERED_BASE)] = val;
            }
            _ => {}
        }
    }

    /// Triggers a single borrow event on timer `idx`, propagating Mikey IRQs, scanline LCD DMA,
    /// and cascaded links (`0->2->4`, `1->3->5->7->AUD0..3->1`).
    fn handle_timer_borrow(
        &mut self,
        idx: usize,
        ram: &[u8; LYNX_RAM_BYTES],
        config: LynxConfig,
        present_video: bool,
    ) {
        if idx != 4 && self.timers[idx].irq_enabled() {
            self.intr_pending |= 1u8 << idx;
        }

        match idx {
            0 => {
                // Real Mikey frame layout after TIM2 borrow (`0 -> 104`):
                //   scanline_y == 0 (TIM2 == 104): VBlank line 0 (REST drops)
                //   scanline_y == 1 (TIM2 == 103): VBlank line 1 -> latch `DISPADR` for frame
                //   scanline_y == 2 (TIM2 == 102): VBlank line 2 (3rd HBlank ISR sets row 0 palette)
                //   scanline_y == 3..=104 (TIM2 == 101..=0): visible active rows 0..=101
                if self.scanline_y == 1 {
                    self.dispadr_latched = self.dispadr;
                } else if self.scanline_y >= 3
                    && self.scanline_y < 3 + LYNX_ACTIVE_LINES
                    && present_video
                {
                    self.render_scanline(self.scanline_y - 3, ram, config);
                }
                self.scanline_y = self.scanline_y.wrapping_add(1);

                // Cascade TIM0 borrow -> TIM2 (if linked).
                if self.timers[2].is_linked() && self.timers[2].clock_once(true) {
                    self.handle_timer_borrow(2, ram, config, present_video);
                } else if !self.timers[2].is_linked() && self.scanline_y >= 3 + LYNX_ACTIVE_LINES {
                    self.scanline_y = 0;
                    self.frame_complete = true;
                }
            }
            2 => {
                // TIM2 (VBlank / end of LCD frame).
                self.scanline_y = 0;
                self.frame_complete = true;
                if self.timers[4].is_linked() && self.timers[4].clock_once(true) {
                    self.handle_timer_borrow(4, ram, config, present_video);
                }
            }
            4 => {
                // TIM4 (ComLynx UART baud generator).
                if self.uart.on_tim4_borrow() {
                    self.intr_pending |= 1u8 << 4;
                }
            }
            1 => {
                if self.timers[3].is_linked() && self.timers[3].clock_once(true) {
                    self.handle_timer_borrow(3, ram, config, present_video);
                }
            }
            3 => {
                if self.timers[5].is_linked() && self.timers[5].clock_once(true) {
                    self.handle_timer_borrow(5, ram, config, present_video);
                }
            }
            5 => {
                if self.timers[7].is_linked() && self.timers[7].clock_once(true) {
                    self.handle_timer_borrow(7, ram, config, present_video);
                }
            }
            7 if self.audio.clock_linked_from_tim7()
                && self.timers[1].is_linked()
                && self.timers[1].clock_once(true) =>
            {
                // TIM7 cascades into AUD0 -> AUD1 -> AUD2 -> AUD3 -> TIM1.
                self.handle_timer_borrow(1, ram, config, present_video);
            }
            _ => {}
        }
    }

    /// Advances Mikey timers (`TIM0`–`TIM7`), ComLynx UART, scanline LCD DMA, and 4-ch audio by
    /// `cpu_cycles` (`4 MHz` CPU cycles).
    pub fn step_cpu_cycles(
        &mut self,
        cpu_cycles: u32,
        ram: &[u8; LYNX_RAM_BYTES],
        config: LynxConfig,
        present_video: bool,
    ) {
        if cpu_cycles == 0 {
            return;
        }

        // Advance all non-linked general timers (`TIM0`..`TIM7`).
        for idx in 0..8 {
            let src = self.timers[idx].clock_source();
            if src < 7 {
                let div = TIMER_DIV_CPU_CYCLES[usize::from(src)];
                let acc = self.timers[idx].prescale_accum.wrapping_add(cpu_cycles);
                let ticks = acc / div;
                self.timers[idx].prescale_accum = acc % div;

                if ticks > 0 && self.timers[idx].count_enabled() {
                    for _ in 0..ticks {
                        if self.timers[idx].clock_once(false) {
                            self.handle_timer_borrow(idx, ram, config, present_video);
                        }
                    }
                }
            }
        }

        // Advance Mikey 4-channel LFSR/PCM audio timers & stereo sampler (`62,500 Hz`),
        // cascading any AUD3 borrow pulses into linked TIM1.
        let aud3_borrows = self.audio.step_cpu_cycles(cpu_cycles);
        if aud3_borrows > 0 && self.timers[1].is_linked() {
            for _ in 0..aud3_borrows {
                if self.timers[1].clock_once(true) {
                    self.handle_timer_borrow(1, ram, config, present_video);
                }
            }
        }
    }

    /// Renders a single visible scanline (`y in 0..102`) from RAM at `dispadr_latched` using the
    /// live 16-entry RGB444 palette and authentic Mikey `DISPCTL` (`$FD92`) bit layout:
    /// - bit 0 (`$01`): Video DMA Enable (`0` -> fill scanline with `palette[0]`)
    /// - bit 1 (`$02`): 180° Flip (reads backward from `(dispadr_latched | 0x0003) - y * stride`)
    /// - bit 2 (`$04`): Four-bit mode (`1` = 4bpp 80 B/line, `0` = 2bpp 40 B/line)
    /// - bit 3 (`$08`): Color (`1` = color RGB444, `0` = monochrome luminance)
    pub fn render_scanline(&mut self, y: u16, ram: &[u8; LYNX_RAM_BYTES], config: LynxConfig) {
        if y >= LYNX_ACTIVE_LINES {
            return;
        }
        let row_dst = usize::from(y) * (LYNX_DISPLAY_WIDTH as usize) * 4;
        let dma_enabled = (self.dispctl & 0x01) != 0;
        let flip_180 = (self.dispctl & 0x02) != 0;
        let fourbit = (self.dispctl & 0x04) != 0;
        let color_enabled = (self.dispctl & 0x08) != 0;

        // Pre-resolve the 16 active RGB444 palette entries for this scanline.
        let mut pal_rgba = [[0u8; 4]; 16];
        for (pen, slot) in pal_rgba.iter_mut().enumerate() {
            let rgb444 = self.palette_rgb444(pen);
            let mut c = self.color_lut.lookup(rgb444, config.lcd_color_correction);
            if !color_enabled {
                // Monochrome LCD fallback when DISPCTL bit 3 = 0.
                let luma = ((u16::from(c[0]) * 77 + u16::from(c[1]) * 150 + u16::from(c[2]) * 29)
                    >> 8) as u8;
                c = [luma, luma, luma, 0xFF];
            }
            *slot = c;
        }

        let grid_active = config.lcd_grid;
        let row_scale: u16 = if grid_active && (y & 1) != 0 { 236 } else { 256 };

        if !dma_enabled {
            // Real Mikey with Video DMA off (`DISPCTL` bit 0 == 0) outputs palette entry `0`.
            let p0 = pal_rgba[0];
            if grid_active {
                let s0 = row_scale;
                let s1 = (row_scale * 246) >> 8;
                let c0 = [
                    ((u16::from(p0[0]) * s0) >> 8) as u8,
                    ((u16::from(p0[1]) * s0) >> 8) as u8,
                    ((u16::from(p0[2]) * s0) >> 8) as u8,
                    0xFF,
                ];
                let c1 = [
                    ((u16::from(p0[0]) * s1) >> 8) as u8,
                    ((u16::from(p0[1]) * s1) >> 8) as u8,
                    ((u16::from(p0[2]) * s1) >> 8) as u8,
                    0xFF,
                ];
                for bx in 0..80usize {
                    let d0 = row_dst + bx * 8;
                    self.framebuffer[d0..d0 + 4].copy_from_slice(&c0);
                    self.framebuffer[d0 + 4..d0 + 8].copy_from_slice(&c1);
                }
            } else {
                for x in 0..LYNX_DISPLAY_WIDTH as usize {
                    let d = row_dst + x * 4;
                    self.framebuffer[d..d + 4].copy_from_slice(&p0);
                }
            }
            return;
        }

        let write_pixel_pair =
            |fb: &mut [u8; LYNX_FB_BYTES], d0: usize, p0: [u8; 4], p1: [u8; 4]| {
                if grid_active {
                    let s0 = row_scale;
                    let s1 = (row_scale * 246) >> 8;
                    fb[d0] = ((u16::from(p0[0]) * s0) >> 8) as u8;
                    fb[d0 + 1] = ((u16::from(p0[1]) * s0) >> 8) as u8;
                    fb[d0 + 2] = ((u16::from(p0[2]) * s0) >> 8) as u8;
                    fb[d0 + 3] = 0xFF;

                    fb[d0 + 4] = ((u16::from(p1[0]) * s1) >> 8) as u8;
                    fb[d0 + 5] = ((u16::from(p1[1]) * s1) >> 8) as u8;
                    fb[d0 + 6] = ((u16::from(p1[2]) * s1) >> 8) as u8;
                    fb[d0 + 7] = 0xFF;
                } else {
                    fb[d0..d0 + 4].copy_from_slice(&p0);
                    fb[d0 + 4..d0 + 8].copy_from_slice(&p1);
                }
            };

        if fourbit {
            if !flip_180 {
                let line_base = self.dispadr_latched.wrapping_add(y.wrapping_mul(80));
                for bx in 0..80u16 {
                    let byte = ram[usize::from(line_base.wrapping_add(bx))];
                    let p0 = pal_rgba[usize::from((byte >> 4) & 0x0F)];
                    let p1 = pal_rgba[usize::from(byte & 0x0F)];
                    let d0 = row_dst + usize::from(bx) * 8;
                    write_pixel_pair(&mut self.framebuffer, d0, p0, p1);
                }
            } else {
                // Hardware 180° Video Flip (`DISPCTL` bit 1): Mikey reads backward starting at
                // `(DISPADR & 0xFFFC) | 0x03` (low nibble then high nibble).
                let line_end = (self.dispadr_latched | 0x0003).wrapping_sub(y.wrapping_mul(80));
                for bx in 0..80u16 {
                    let byte = ram[usize::from(line_end.wrapping_sub(bx))];
                    let p0 = pal_rgba[usize::from(byte & 0x0F)];
                    let p1 = pal_rgba[usize::from((byte >> 4) & 0x0F)];
                    let d0 = row_dst + usize::from(bx) * 8;
                    write_pixel_pair(&mut self.framebuffer, d0, p0, p1);
                }
            }
        } else if !flip_180 {
            // 2-bit LCD DMA mode (`DISPCTL` bit 2 == 0): 40 bytes/line, 4 pixels/byte (pens 0..=3).
            let line_base = self.dispadr_latched.wrapping_add(y.wrapping_mul(40));
            for bx in 0..40u16 {
                let byte = ram[usize::from(line_base.wrapping_add(bx))];
                let p0 = pal_rgba[usize::from((byte >> 6) & 0x03)];
                let p1 = pal_rgba[usize::from((byte >> 4) & 0x03)];
                let p2 = pal_rgba[usize::from((byte >> 2) & 0x03)];
                let p3 = pal_rgba[usize::from(byte & 0x03)];
                let d0 = row_dst + usize::from(bx) * 16;
                write_pixel_pair(&mut self.framebuffer, d0, p0, p1);
                write_pixel_pair(&mut self.framebuffer, d0 + 8, p2, p3);
            }
        } else {
            let line_end = (self.dispadr_latched | 0x0003).wrapping_sub(y.wrapping_mul(40));
            for bx in 0..40u16 {
                let byte = ram[usize::from(line_end.wrapping_sub(bx))];
                let p0 = pal_rgba[usize::from(byte & 0x03)];
                let p1 = pal_rgba[usize::from((byte >> 2) & 0x03)];
                let p2 = pal_rgba[usize::from((byte >> 4) & 0x03)];
                let p3 = pal_rgba[usize::from((byte >> 6) & 0x03)];
                let d0 = row_dst + usize::from(bx) * 16;
                write_pixel_pair(&mut self.framebuffer, d0, p0, p1);
                write_pixel_pair(&mut self.framebuffer, d0 + 8, p2, p3);
            }
        }
    }

    /// Ensures any scanlines not yet scanned this frame (e.g. if guest disabled `TIM0`) are
    /// refreshed cleanly before presentation.
    pub fn render_full_frame_fallback(&mut self, ram: &[u8; LYNX_RAM_BYTES], config: LynxConfig) {
        self.dispadr_latched = self.dispadr;
        for y in 0..LYNX_ACTIVE_LINES {
            self.render_scanline(y, ram, config);
        }
    }

    /// Presents the rendered `160 × 102` LCD framebuffer to `sink` with dynamic TATE rotation:
    /// - `Normal`: `160 × 102` direct copy.
    /// - `Left90` (`90°` CCW): `102 × 160`, `(x, y) -> (y, 159 - x)`.
    /// - `Right90` (`90°` CW): `102 × 160`, `(x, y) -> (101 - y, x)`.
    pub fn present_to_sink(
        &self,
        sink: &mut dyn VideoSink,
        orientation: LynxEffectiveOrientation,
    ) {
        let src_w = LYNX_DISPLAY_WIDTH as usize;
        let src_h = LYNX_DISPLAY_HEIGHT as usize;

        match orientation {
            LynxEffectiveOrientation::Normal => {
                if let Some(mut surf) = sink.surface_mut(
                    0,
                    LYNX_DISPLAY_WIDTH,
                    LYNX_DISPLAY_HEIGHT,
                    PixelFormat::Rgba8888,
                ) {
                    let row_bytes = src_w * 4;
                    for y in 0..LYNX_DISPLAY_HEIGHT {
                        if let Some(dst_row) = surf.row_mut(y) {
                            let src_off = usize::from(y) * row_bytes;
                            dst_row.copy_from_slice(&self.framebuffer[src_off..src_off + row_bytes]);
                        }
                    }
                }
                sink.present(
                    0,
                    LYNX_DISPLAY_WIDTH,
                    LYNX_DISPLAY_HEIGHT,
                    PixelFormat::Rgba8888,
                    InterlaceField::Progressive,
                );
            }
            LynxEffectiveOrientation::Left90 => {
                if let Some(surf) = sink.surface_mut(
                    0,
                    LYNX_TATE_DISPLAY_WIDTH,
                    LYNX_TATE_DISPLAY_HEIGHT,
                    PixelFormat::Rgba8888,
                ) {
                    let stride = surf.stride_bytes as usize;
                    for y in 0..src_h {
                        let src_row = y * src_w * 4;
                        let dst_x_off = y * 4;
                        for x in 0..src_w {
                            let src_idx = src_row + x * 4;
                            let dst_y = (src_w - 1) - x; // 159 - x
                            let dst_idx = dst_y * stride + dst_x_off;
                            if let Some(dst) = surf.pixels.get_mut(dst_idx..dst_idx + 4) {
                                dst.copy_from_slice(&self.framebuffer[src_idx..src_idx + 4]);
                            }
                        }
                    }
                }
                sink.present(
                    0,
                    LYNX_TATE_DISPLAY_WIDTH,
                    LYNX_TATE_DISPLAY_HEIGHT,
                    PixelFormat::Rgba8888,
                    InterlaceField::Progressive,
                );
            }
            LynxEffectiveOrientation::Right90 => {
                if let Some(surf) = sink.surface_mut(
                    0,
                    LYNX_TATE_DISPLAY_WIDTH,
                    LYNX_TATE_DISPLAY_HEIGHT,
                    PixelFormat::Rgba8888,
                ) {
                    let stride = surf.stride_bytes as usize;
                    for y in 0..src_h {
                        let src_row = y * src_w * 4;
                        let dst_x_off = ((src_h - 1) - y) * 4; // 101 - y
                        for x in 0..src_w {
                            let src_idx = src_row + x * 4;
                            let dst_y = x;
                            let dst_idx = dst_y * stride + dst_x_off;
                            if let Some(dst) = surf.pixels.get_mut(dst_idx..dst_idx + 4) {
                                dst.copy_from_slice(&self.framebuffer[src_idx..src_idx + 4]);
                            }
                        }
                    }
                }
                sink.present(
                    0,
                    LYNX_TATE_DISPLAY_WIDTH,
                    LYNX_TATE_DISPLAY_HEIGHT,
                    PixelFormat::Rgba8888,
                    InterlaceField::Progressive,
                );
            }
        }
    }

    pub fn save_state(&self) -> MikeyState {
        MikeyState {
            timers: self.timers,
            intr_pending: self.intr_pending,
            sysctl1: self.sysctl1,
            iodir: self.iodir,
            iodat: self.iodat,
            uart: self.uart,
            dispctl: self.dispctl,
            pbkup: self.pbkup,
            dispadr: self.dispadr,
            dispadr_latched: self.dispadr_latched,
            palette_green: self.palette_green,
            palette_bluered: self.palette_bluered,
            scanline_y: self.scanline_y,
            frame_complete: self.frame_complete,
            suzy_done: self.suzy_done,
            cpu_sleep: self.cpu_sleep,
            cpu_sleep_saved: self.cpu_sleep_saved,
            irq_wakeup_pending: self.irq_wakeup_pending,
            irq_wakeup_in_isr: self.irq_wakeup_in_isr,
            audio: self.audio.save_state(),
            framebuffer_rle: encode_fb_rle(&self.framebuffer),
        }
    }

    pub fn load_state(&mut self, st: &MikeyState) {
        self.timers = st.timers;
        self.intr_pending = st.intr_pending;
        self.sysctl1 = st.sysctl1;
        self.iodir = st.iodir;
        self.iodat = st.iodat;
        self.uart = st.uart;
        self.dispctl = st.dispctl;
        self.pbkup = st.pbkup;
        self.dispadr = st.dispadr;
        self.dispadr_latched = st.dispadr_latched;
        self.palette_green = st.palette_green;
        self.palette_bluered = st.palette_bluered;
        self.scanline_y = st.scanline_y;
        self.frame_complete = st.frame_complete;
        self.suzy_done = st.suzy_done;
        self.cpu_sleep = st.cpu_sleep;
        self.cpu_sleep_saved = st.cpu_sleep_saved;
        self.irq_wakeup_pending = st.irq_wakeup_pending;
        self.irq_wakeup_in_isr = st.irq_wakeup_in_isr;
        self.audio.load_state(&st.audio);
        decode_fb_rle(&st.framebuffer_rle, &mut self.framebuffer);
    }
}
