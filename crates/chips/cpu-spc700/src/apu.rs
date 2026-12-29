// SPDX-License-Identifier: MIT
//! Unified SNES Audio Processing Unit (`SnesApu`): Sony SPC700 + S-DSP + 64 KiB ARAM
//! + 3 hardware timers + `$F0..=$FF` I/O & 4-byte latch ports + clean-room 64-byte IPL.

use crate::disasm::{disassemble_at, DisassembledInstruction};
use crate::sdsp::SDsp;
use crate::spc700::{BusSpc700, Spc700, Spc700Trace};

/// Sony SPC700 master clock frequency in Hz (`1.024 MHz`).
pub const SPC700_CLOCK_HZ: u32 = 1_024_000;

/// S-DSP output sample rate in Hz (`32 kHz`, 1 stereo sample every 32 SPC700 cycles).
pub const SDSP_SAMPLE_RATE_HZ: u32 = crate::sdsp::SDSP_SAMPLE_RATE_HZ;

/// Clean-room 64-byte SPC700 IPL boot routine mapped at `$FFC0..=$FFFF` when `CONTROL` bit 7 is set.
///
/// Authored cleanly from the public SNES CPU<->APU IPL protocol specification:
/// 1. Clears direct page (`P = 0`), sets `SP = $EF`, and zeroes ARAM `$0000..=$00EF`.
/// 2. Signals readiness on APU->CPU ports: `$F4 = $AA`, `$F5 = $BB`.
/// 3. Waits for host kick `$CC` on CPU->APU port `$F4`.
/// 4. Latches 16-bit target/entry address from `$F6/$F7` into `$00/$01`, reads `$F5` command
///    (`$00` = execute, non-zero = upload block), and echoes `$F4` back to `$F4`.
/// 5. If `$F5 == 0`, executes `JMP [$0000+X]` (with `X == 0`).
/// 6. Otherwise waits for byte index `0` on `$F4`, transfers sequential bytes from `$F5` into
///    `[$00]+Y` (incrementing `$01` on `Y` wrap), echoes each index `Y` on `$F4`, and exits back
///    to step 4 when the host sends a termination kick (`(Y - $F4) < 0` in signed 8-bit arithmetic).
/// 7. Places the hardware reset vector `$FFC0` at `$FFFE..=$FFFF`.
#[rustfmt::skip]
pub const IPL_ROM: [u8; 64] = [
    // $FFC0: CLRP; MOV X, #$EF; MOV SP, X; MOV A, #$00
    0x20, 0xCD, 0xEF, 0xBD, 0xE8, 0x00,
    // $FFC6: clear_loop: MOV (X), A; DEC X; BNE $FFC6; MOV (X), A
    0xC6, 0x1D, 0xD0, 0xFC, 0xC6,
    // $FFCB: MOV $F4, #$AA; MOV $F5, #$BB
    0x8F, 0xAA, 0xF4, 0x8F, 0xBB, 0xF5,
    // $FFD1: wait_cc: CMP $F4, #$CC; BNE $FFD1
    0x78, 0xCC, 0xF4, 0xD0, 0xFB,
    // $FFD6: block_cmd: MOVW YA, $F6; MOVW $00, YA; MOV A, $F4; MOV Y, $F5; MOV $F4, A; BEQ $FFFB
    0xBA, 0xF6, 0xDA, 0x00, 0xE4, 0xF4, 0xEB, 0xF5, 0xC4, 0xF4, 0xF0, 0x19,
    // $FFE2: wait_zero: MOV A, $F4; BNE $FFE2; MOV Y, #$00
    0xE4, 0xF4, 0xD0, 0xFC, 0x8D, 0x00,
    // $FFE8: store_byte: MOV A, $F5; MOV [$00]+Y, A; MOV $F4, Y; INC Y; BNE $FFF3; INC $01
    0xE4, 0xF5, 0xD7, 0x00, 0xCB, 0xF4, 0xFC, 0xD0, 0x02, 0xAB, 0x01,
    // $FFF3: wait_next: CMP Y, $F4; BEQ $FFE8; BPL $FFF3; BRA $FFD6
    0x7E, 0xF4, 0xF0, 0xF1, 0x10, 0xFA, 0x2F, 0xDB,
    // $FFFB: exec_jump: JMP [$0000+X]
    0x1F, 0x00, 0x00,
    // $FFFE: Reset vector -> $FFC0
    0xC0, 0xFF,
];

/// State of one of the three S-SMP hardware timers (T0/T1 @ 8 kHz, T2 @ 64 kHz).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SmpTimer {
    /// Whether this timer is enabled via `CONTROL` (`$F1` bits 0..2).
    pub enabled: bool,
    /// 8-bit Stage-2 divider target (`$FA..=$FC`; `0` represents `256` ticks).
    pub target: u8,
    /// 8-bit Stage-2 internal counter.
    pub stage2: u8,
    /// 4-bit Stage-3 output counter (`$FD..=$FF`, `0..=15`, cleared on SPC700 read).
    pub counter: u8,
}

impl SmpTimer {
    /// Construct a disabled timer in hardware reset state.
    pub const fn new() -> Self {
        Self {
            enabled: false,
            target: 0,
            stage2: 0,
            counter: 0,
        }
    }

    /// Advance Stage-2 divider by one Stage-1 tick when enabled.
    #[inline]
    fn tick(&mut self) {
        if !self.enabled {
            return;
        }
        self.stage2 = self.stage2.wrapping_add(1);
        if self.stage2 == self.target {
            self.stage2 = 0;
            self.counter = (self.counter + 1) & 0x0F;
        }
    }
}

/// Complete serializable snapshot of the `SPC700` SaveState section (CPU + S-SMP I/O & timers).
///
/// Paired with [`SDsp`] (`SDSP` section) and [`AramSnapshot`] (`ARAM` section), this allows
/// `sys-snes` to store `SPC700`, `SDSP`, and `ARAM` as three separate WMLT SaveState sections
/// with 100% bit-exact determinism.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Spc700SectionSnapshot {
    pub cpu: Spc700,
    pub test_reg: u8,
    pub control: u8,
    pub dsp_addr: u8,
    pub cpu_to_apu: [u8; 4],
    pub apu_to_cpu: [u8; 4],
    pub aux_f8: u8,
    pub aux_f9: u8,
    pub timers: [SmpTimer; 3],
    pub timer_prescaler_8k: u8,
    pub timer_prescaler_64k: u8,
    pub dsp_cycle_accum: u8,
    pub cycle_budget: i32,
    pub total_cycles: u64,
}

/// Serializable 64 KiB ARAM snapshot for the WMLT `ARAM` SaveState section.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AramSnapshot {
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_arrays"))]
    pub data: [u8; 65536],
}

impl Default for AramSnapshot {
    fn default() -> Self {
        Self { data: [0; 65536] }
    }
}

/// Internal S-SMP register/timer/scheduler state separated from `Spc700` so an internal
/// [`BusSpc700`] wrapper can borrow it cleanly while `Spc700::step` executes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct SmpIoState {
    test_reg: u8,
    control: u8,
    dsp_addr: u8,
    cpu_to_apu: [u8; 4],
    apu_to_cpu: [u8; 4],
    aux_f8: u8,
    aux_f9: u8,
    timers: [SmpTimer; 3],
    timer_prescaler_8k: u8,
    timer_prescaler_64k: u8,
    dsp_cycle_accum: u8,
    cycle_budget: i32,
    total_cycles: u64,
}

impl SmpIoState {
    const fn new() -> Self {
        Self {
            test_reg: 0x0A, // Timers enabled (bit 3) + ARAM write enabled (bit 1)
            control: 0xB0,  // IPL ROM enabled (bit 7), timers off
            dsp_addr: 0,
            cpu_to_apu: [0; 4],
            apu_to_cpu: [0; 4],
            aux_f8: 0,
            aux_f9: 0,
            timers: [SmpTimer::new(); 3],
            timer_prescaler_8k: 0,
            timer_prescaler_64k: 0,
            dsp_cycle_accum: 0,
            cycle_budget: 0,
            total_cycles: 0,
        }
    }

    #[inline]
    const fn ipl_enabled(&self) -> bool {
        (self.control & 0x80) != 0
    }

    #[inline]
    const fn timers_globally_enabled(&self) -> bool {
        (self.test_reg & 0x08) != 0 && (self.test_reg & 0x01) == 0
    }

    #[inline]
    const fn ram_write_enabled(&self) -> bool {
        (self.test_reg & 0x02) != 0
    }

    #[inline]
    fn tick_timers_1_cycle(&mut self) {
        self.total_cycles = self.total_cycles.wrapping_add(1);
        let global_en = self.timers_globally_enabled();

        // Timer 2 Stage-1 clock: 64 kHz = every 16 SPC700 cycles.
        self.timer_prescaler_64k += 1;
        if self.timer_prescaler_64k >= 16 {
            self.timer_prescaler_64k = 0;
            if global_en {
                self.timers[2].tick();
            }
        }

        // Timer 0 & Timer 1 Stage-1 clock: 8 kHz = every 128 SPC700 cycles.
        self.timer_prescaler_8k += 1;
        if self.timer_prescaler_8k >= 128 {
            self.timer_prescaler_8k = 0;
            if global_en {
                self.timers[0].tick();
                self.timers[1].tick();
            }
        }
    }

    fn write_control(&mut self, val: u8) {
        for i in 0..3 {
            let new_en = (val & (1u8 << i)) != 0;
            if new_en && !self.timers[i].enabled {
                // 0 -> 1 transition resets Stage-2 divider and Stage-3 counter.
                self.timers[i].stage2 = 0;
                self.timers[i].counter = 0;
            }
            self.timers[i].enabled = new_en;
        }
        if (val & 0x10) != 0 {
            self.cpu_to_apu[0] = 0;
            self.cpu_to_apu[1] = 0;
        }
        if (val & 0x20) != 0 {
            self.cpu_to_apu[2] = 0;
            self.cpu_to_apu[3] = 0;
        }
        self.control = val;
    }

    fn peek_mem(&self, dsp: &SDsp, aram: &[u8; 65536], addr: u16) -> u8 {
        match addr {
            0x00F0 | 0x00F1 | 0x00FA..=0x00FC => 0x00,
            0x00F2 => self.dsp_addr,
            0x00F3 => dsp.read_reg(self.dsp_addr & 0x7F),
            0x00F4..=0x00F7 => self.cpu_to_apu[(addr - 0x00F4) as usize],
            0x00F8 => self.aux_f8,
            0x00F9 => self.aux_f9,
            0x00FD..=0x00FF => self.timers[(addr - 0x00FD) as usize].counter & 0x0F,
            0xFFC0..=0xFFFF if self.ipl_enabled() => IPL_ROM[(addr - 0xFFC0) as usize],
            _ => aram[addr as usize],
        }
    }
}

/// Zero-cost monomorphized bus adapter tying `Spc700::step` directly to `SnesApu` internals.
struct ApuBus<'a, F: FnMut(f32, f32)> {
    io: &'a mut SmpIoState,
    dsp: &'a mut SDsp,
    aram: &'a mut [u8; 65536],
    on_sample: &'a mut F,
}

impl<F: FnMut(f32, f32)> ApuBus<'_, F> {
    #[inline]
    fn tick_1_cycle(&mut self) {
        self.io.tick_timers_1_cycle();
        self.io.dsp_cycle_accum += 1;
        if self.io.dsp_cycle_accum >= 32 {
            self.io.dsp_cycle_accum = 0;
            let (l, r) = self.dsp.step_sample_f32(self.aram);
            (self.on_sample)(l, r);
        }
    }
}

impl<F: FnMut(f32, f32)> BusSpc700 for ApuBus<'_, F> {
    #[inline]
    fn read(&mut self, addr: u16) -> u8 {
        self.tick_1_cycle();
        match addr {
            0x00F0 | 0x00F1 | 0x00FA..=0x00FC => 0x00,
            0x00F2 => self.io.dsp_addr,
            0x00F3 => self.dsp.read_reg(self.io.dsp_addr & 0x7F),
            0x00F4..=0x00F7 => self.io.cpu_to_apu[(addr - 0x00F4) as usize],
            0x00F8 => self.io.aux_f8,
            0x00F9 => self.io.aux_f9,
            0x00FD..=0x00FF => {
                let timer = &mut self.io.timers[(addr - 0x00FD) as usize];
                let out = timer.counter & 0x0F;
                timer.counter = 0;
                out
            }
            0xFFC0..=0xFFFF if self.io.ipl_enabled() => IPL_ROM[(addr - 0xFFC0) as usize],
            _ => self.aram[addr as usize],
        }
    }

    #[inline]
    fn write(&mut self, addr: u16, val: u8) {
        self.tick_1_cycle();
        // Hardware writes to $00F0..=$00FF also write through to underlying ARAM (when RAM write enabled).
        if self.io.ram_write_enabled() {
            self.aram[addr as usize] = val;
        }
        match addr {
            0x00F0 => self.io.test_reg = val,
            0x00F1 => self.io.write_control(val),
            0x00F2 => self.io.dsp_addr = val,
            0x00F3 => self.dsp.write_reg(self.io.dsp_addr, val),
            0x00F4..=0x00F7 => self.io.apu_to_cpu[(addr - 0x00F4) as usize] = val,
            0x00F8 => self.io.aux_f8 = val,
            0x00F9 => self.io.aux_f9 = val,
            0x00FA..=0x00FC => {
                self.io.timers[(addr - 0x00FA) as usize].target = val;
            }
            _ => {}
        }
    }

    #[inline]
    fn peek(&self, addr: u16) -> u8 {
        self.io.peek_mem(self.dsp, self.aram, addr)
    }

    #[inline]
    fn idle(&mut self) {
        self.tick_1_cycle();
    }
}

/// Read-only peek bus wrapper for side-effect-free tracing and disassembly on [`SnesApu`].
struct ApuPeekBus<'a> {
    io: &'a SmpIoState,
    dsp: &'a SDsp,
    aram: &'a [u8; 65536],
}

impl BusSpc700 for ApuPeekBus<'_> {
    fn read(&mut self, addr: u16) -> u8 {
        self.peek(addr)
    }

    fn write(&mut self, _addr: u16, _val: u8) {}

    fn peek(&self, addr: u16) -> u8 {
        self.io.peek_mem(self.dsp, self.aram, addr)
    }
}

/// Unified SNES Audio Processing Unit (S-SMP + S-DSP + 64 KiB ARAM + Clean-Room IPL).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SnesApu {
    /// Sony SPC700 audio CPU core.
    pub cpu: Spc700,
    /// Sony S-DSP 8-channel 32 kHz audio synthesizer.
    pub dsp: SDsp,
    /// 64 KiB dedicated audio RAM.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_arrays"))]
    pub aram: [u8; 65536],
    /// S-SMP I/O registers, 3 timers, port latches, and cycle catch-up state.
    io: SmpIoState,
}

impl Default for SnesApu {
    fn default() -> Self {
        Self::new()
    }
}

impl SnesApu {
    /// Construct a new [`SnesApu`] in deterministic hardware reset state (`PC = $FFC0`, IPL mapped).
    pub const fn new() -> Self {
        Self {
            cpu: Spc700::new(),
            dsp: SDsp::new(),
            aram: [0; 65536],
            io: SmpIoState::new(),
        }
    }

    /// Construct a heap-allocated [`SnesApu`] (avoids placing 64 KiB ARAM on the call stack).
    #[cfg(feature = "alloc")]
    pub fn new_boxed() -> alloc::boxed::Box<Self> {
        let mut boxed = alloc::boxed::Box::new(Self::new());
        boxed.reset();
        boxed
    }

    /// Hard reset: resets SPC700, S-DSP, S-SMP timers/I/O, clears ARAM, and loads `PC` from IPL `$FFFE`.
    pub fn reset(&mut self) {
        self.aram.fill(0);
        self.dsp.reset();
        self.io = SmpIoState::new();
        let mut noop = |_l: f32, _r: f32| {};
        let mut bus = ApuBus {
            io: &mut self.io,
            dsp: &mut self.dsp,
            aram: &mut self.aram,
            on_sample: &mut noop,
        };
        self.cpu.reset(&mut bus);
        self.cpu.cycles = 0;
    }

    /// SNES Main CPU read of APU I/O port `$2140..=$2143` (`port & 3`).
    ///
    /// Returns the byte last written by the SPC700 to `$00F4..=$00F7`.
    #[inline]
    pub const fn read_port(&self, port: u8) -> u8 {
        self.io.apu_to_cpu[(port & 3) as usize]
    }

    /// SNES Main CPU write to APU I/O port `$2140..=$2143` (`port & 3`).
    ///
    /// Latches the byte visible to the SPC700 when reading `$00F4..=$00F7`.
    #[inline]
    pub fn write_port(&mut self, port: u8, val: u8) {
        self.io.cpu_to_apu[(port & 3) as usize] = val;
    }

    /// Inspect the current CPU->APU input port latches (`$2140..=$2143` writes).
    #[inline]
    pub const fn cpu_to_apu_ports(&self) -> [u8; 4] {
        self.io.cpu_to_apu
    }

    /// Inspect the current APU->CPU output port latches (`$2140..=$2143` reads).
    #[inline]
    pub const fn apu_to_cpu_ports(&self) -> [u8; 4] {
        self.io.apu_to_cpu
    }

    /// Query whether the 64-byte IPL boot routine is currently mapped at `$FFC0..=$FFFF`.
    #[inline]
    pub const fn ipl_enabled(&self) -> bool {
        self.io.ipl_enabled()
    }

    /// Inspect the 3 S-SMP hardware timers.
    #[inline]
    pub const fn timers(&self) -> &[SmpTimer; 3] {
        &self.io.timers
    }

    /// Total elapsed SPC700 clock cycles tracked by the APU.
    #[inline]
    pub const fn total_cycles(&self) -> u64 {
        self.io.total_cycles
    }

    /// Borrow the 64 KiB ARAM byte slice.
    #[inline]
    pub const fn aram(&self) -> &[u8; 65536] {
        &self.aram
    }

    /// Mutably borrow the 64 KiB ARAM byte slice.
    #[inline]
    pub fn aram_mut(&mut self) -> &mut [u8; 65536] {
        &mut self.aram
    }

    /// Side-effect-free memory peek across the full 64 KiB SPC700 address space.
    #[inline]
    pub fn peek_mem(&self, addr: u16) -> u8 {
        self.io.peek_mem(&self.dsp, &self.aram, addr)
    }

    /// Capture a side-effect-free trace snapshot of the current SPC700 instruction.
    pub fn trace_snapshot(&self) -> Spc700Trace {
        let peek_bus = ApuPeekBus {
            io: &self.io,
            dsp: &self.dsp,
            aram: &self.aram,
        };
        self.cpu.trace_snapshot(&peek_bus)
    }

    /// Side-effect-free disassembly of the SPC700 instruction at `addr`.
    pub fn disassemble_at(&self, addr: u16) -> DisassembledInstruction {
        let peek_bus = ApuPeekBus {
            io: &self.io,
            dsp: &self.dsp,
            aram: &self.aram,
        };
        disassemble_at(&peek_bus, addr)
    }

    /// Execute exactly one SPC700 instruction, advancing timers and S-DSP cycle-accurately.
    ///
    /// Returns the number of SPC700 cycles consumed by the instruction.
    pub fn step_instruction(&mut self, out_samples: &mut impl FnMut(f32, f32)) -> u8 {
        let mut bus = ApuBus {
            io: &mut self.io,
            dsp: &mut self.dsp,
            aram: &mut self.aram,
            on_sample: out_samples,
        };
        self.cpu.step(&mut bus)
    }

    /// Catch-up execution: advance the APU by `spc_cycles` SPC700 clock cycles (accounting
    /// for fractional instruction overshoot across calls with zero cumulative drift), invoking
    /// `out_samples(left, right)` at 32 kHz (once every 32 SPC700 cycles).
    ///
    /// Zero heap allocations and zero dynamic dispatch; callers can push directly into
    /// `DrcResampler::push_stereo`. Returns the actual number of SPC700 cycles executed.
    pub fn step_cycles(&mut self, spc_cycles: u32, out_samples: &mut impl FnMut(f32, f32)) -> u32 {
        self.io.cycle_budget = self.io.cycle_budget.saturating_add(spc_cycles as i32);
        let mut executed = 0u32;
        let mut bus = ApuBus {
            io: &mut self.io,
            dsp: &mut self.dsp,
            aram: &mut self.aram,
            on_sample: out_samples,
        };
        while bus.io.cycle_budget > 0 {
            let cyc = self.cpu.step(&mut bus);
            bus.io.cycle_budget -= i32::from(cyc);
            executed += u32::from(cyc);
        }
        executed
    }

    /// Zero-allocation slice-based catch-up: advances by `spc_cycles` and writes interleaved
    /// stereo `f32` samples (`[L0, R0, L1, R1, ...]`) into `out_interleaved`.
    ///
    /// Returns `(spc_cycles_executed, stereo_frames_written)`. Extra samples beyond
    /// `out_interleaved.len() / 2` are safely dropped without panicking.
    pub fn step_cycles_into_slice(
        &mut self,
        spc_cycles: u32,
        out_interleaved: &mut [f32],
    ) -> (u32, usize) {
        let max_frames = out_interleaved.len() / 2;
        let mut frames = 0usize;
        let mut sink = |l: f32, r: f32| {
            if frames < max_frames {
                out_interleaved[frames * 2] = l;
                out_interleaved[frames * 2 + 1] = r;
                frames += 1;
            }
        };
        let ran = self.step_cycles(spc_cycles, &mut sink);
        (ran, frames)
    }

    // ---- Separate WMLT SaveState section helpers (`SPC700`, `SDSP`, `ARAM`) ----

    /// Capture the `SPC700` SaveState section (CPU + S-SMP I/O, timers, ports, cycle state).
    pub fn spc700_snapshot(&self) -> Spc700SectionSnapshot {
        Spc700SectionSnapshot {
            cpu: self.cpu.clone(),
            test_reg: self.io.test_reg,
            control: self.io.control,
            dsp_addr: self.io.dsp_addr,
            cpu_to_apu: self.io.cpu_to_apu,
            apu_to_cpu: self.io.apu_to_cpu,
            aux_f8: self.io.aux_f8,
            aux_f9: self.io.aux_f9,
            timers: self.io.timers,
            timer_prescaler_8k: self.io.timer_prescaler_8k,
            timer_prescaler_64k: self.io.timer_prescaler_64k,
            dsp_cycle_accum: self.io.dsp_cycle_accum,
            cycle_budget: self.io.cycle_budget,
            total_cycles: self.io.total_cycles,
        }
    }

    /// Restore the `SPC700` SaveState section.
    pub fn restore_spc700_snapshot(&mut self, snap: Spc700SectionSnapshot) {
        self.cpu = snap.cpu;
        self.io = SmpIoState {
            test_reg: snap.test_reg,
            control: snap.control,
            dsp_addr: snap.dsp_addr,
            cpu_to_apu: snap.cpu_to_apu,
            apu_to_cpu: snap.apu_to_cpu,
            aux_f8: snap.aux_f8,
            aux_f9: snap.aux_f9,
            timers: snap.timers,
            timer_prescaler_8k: snap.timer_prescaler_8k,
            timer_prescaler_64k: snap.timer_prescaler_64k,
            dsp_cycle_accum: snap.dsp_cycle_accum,
            cycle_budget: snap.cycle_budget,
            total_cycles: snap.total_cycles,
        };
    }

    /// Capture the `SDSP` SaveState section.
    pub fn sdsp_snapshot(&self) -> SDsp {
        self.dsp.clone()
    }

    /// Restore the `SDSP` SaveState section.
    pub fn restore_sdsp_snapshot(&mut self, snap: SDsp) {
        self.dsp = snap;
    }

    /// Capture the `ARAM` SaveState section (64 KiB audio RAM).
    pub fn aram_snapshot(&self) -> AramSnapshot {
        AramSnapshot { data: self.aram }
    }

    /// Restore the `ARAM` SaveState section.
    pub fn restore_aram_snapshot(&mut self, snap: &AramSnapshot) {
        self.aram = snap.data;
    }
}
