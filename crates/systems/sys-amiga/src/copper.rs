// SPDX-License-Identifier: MIT
//! Clean-room Agnus / Alice Copper Display-List Coprocessor (`COPCON`, `COP1LC`, `COP2LC`,
//! `COPJMP1`, `COPJMP2`) with exact raster-position `WAIT`, `MOVE`, and `SKIP` execution,
//! `CDANG` danger protection, Blitter-Finished-Disable (`BFD`), and Copper disassembler
//! for [`wasmulator_core_api::DebugInspector`].

use serde::{Deserialize, Serialize};

/// Serializable state of the Agnus / Alice Copper coprocessor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmigaCopper {
    /// `COPCON` (`$02E`): bit 1 (`CDANG`) permits MOVE to registers `$040..$07E`.
    pub copcon: u16,
    /// `COP1LC` (`$080/$082`): Copper list 1 base address in Chip RAM.
    pub cop1lc: u32,
    /// `COP2LC` (`$084/$086`): Copper list 2 base address in Chip RAM.
    pub cop2lc: u32,
    /// Current Copper program counter in Chip RAM.
    pub pc: u32,
    /// Active Copper state: halted (danger violation) vs waiting vs running.
    pub halted: bool,
    pub waiting: bool,
    /// Latched WAIT instruction words (`ir1`, `ir2`) when `waiting == true`.
    pub wait_ir1: u16,
    pub wait_ir2: u16,
    /// Set when a `SKIP` instruction satisfied its condition and skips the next instruction.
    pub skip_next: bool,
    /// Diagnostic counter of Copper `MOVE` writes executed (resets on VBlank).
    pub moves_this_frame: u32,
    /// Total Copper instructions executed (telemetry).
    pub total_instrs: u64,
}

impl Default for AmigaCopper {
    fn default() -> Self {
        Self::new()
    }
}

impl AmigaCopper {
    pub fn new() -> Self {
        Self {
            copcon: 0,
            cop1lc: 0,
            cop2lc: 0,
            pc: 0,
            halted: true,
            waiting: false,
            wait_ir1: 0xFFFF,
            wait_ir2: 0xFFFE,
            skip_next: false,
            moves_this_frame: 0,
            total_instrs: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub const fn cdang(&self) -> bool {
        (self.copcon & 0x0002) != 0
    }

    /// Returns the lowest custom register offset accessible by Copper `MOVE` given `CDANG` and
    /// whether the chipset is ECS/AGA (`$0000` when `CDANG=1` on ECS/AGA, `$0040` on OCS, `$0080`
    /// when `CDANG=0`).
    #[inline]
    pub const fn danger_limit(&self, ecs_or_aga: bool) -> u16 {
        if !self.cdang() {
            0x0080
        } else if ecs_or_aga {
            0x0000
        } else {
            0x0040
        }
    }

    /// Triggers `COPJMP1` (`$088`) or VBlank automatic reload of `COP1LC`.
    pub fn strobe_jmp1(&mut self, chip_mask: u32) {
        self.pc = self.cop1lc & chip_mask & !1;
        self.halted = false;
        self.waiting = false;
        self.skip_next = false;
    }

    /// Triggers `COPJMP2` (`$08A`) reloading `COP2LC`.
    pub fn strobe_jmp2(&mut self, chip_mask: u32) {
        self.pc = self.cop2lc & chip_mask & !1;
        self.halted = false;
        self.waiting = false;
        self.skip_next = false;
    }

    /// Called at start of VBlank (line 0): automatically reloads `COP1LC`.
    pub fn on_vblank_start(&mut self, chip_mask: u32) {
        self.moves_this_frame = 0;
        self.strobe_jmp1(chip_mask);
    }

    /// Evaluates Amiga Copper beam-position + `BFD` comparison for `WAIT` and `SKIP`.
    ///
    /// - `vpos`: current scanline (`0..=312`), compared against low 8 bits `vp`
    /// - `hpos`: current horizontal color-clock position (`0..=226`), even bits `hp`
    /// - `blitter_busy`: live Agnus/Alice Blitter `BBUSY` state
    #[inline]
    pub const fn beam_matches(
        ir1: u16,
        ir2: u16,
        vpos: u16,
        hpos: u16,
        blitter_busy: bool,
    ) -> bool {
        // Bit 15 of IR2 is BFD (Blitter Finished Disable). When BFD == 0, wait until Blitter finishes.
        let bfd = (ir2 & 0x8000) != 0;
        if !bfd && blitter_busy {
            return false;
        }
        let vp = (ir1 >> 8) as u8;
        let hp = (ir1 & 0x00FE) as u8;
        // Bit 7 of vertical mask is always forced to 1 in Copper hardware (only bits 6..0 maskable).
        let vm = (((ir2 >> 8) as u8) & 0x7F) | 0x80;
        let hm = (ir2 & 0x00FE) as u8;

        let cur_v = (vpos & 0xFF) as u8;
        let cur_h = (hpos & 0xFE) as u8;

        let mv_cur = cur_v & vm;
        let mv_tgt = vp & vm;
        if mv_cur > mv_tgt {
            true
        } else if mv_cur == mv_tgt {
            (cur_h & hm) >= (hp & hm)
        } else {
            false
        }
    }

    #[inline]
    fn read_chip_word(chip_ram: &[u8], addr: u32) -> u16 {
        let mask = chip_ram.len().saturating_sub(1);
        let a = ((addr as usize) & !1) & mask;
        if a + 1 < chip_ram.len() {
            u16::from_be_bytes([chip_ram[a], chip_ram[a + 1]])
        } else {
            0xFFFF
        }
    }

    /// Executes Copper instructions at raster position `(vpos, hpos)` up to `max_instrs`,
    /// invoking `write_custom(reg, val)` for every executed `MOVE` (OCS `CDANG` semantics).
    ///
    /// Zero `dyn` — monomorphizes directly over the concrete bus closure.
    #[allow(clippy::too_many_arguments)]
    pub fn step_at_raster<F>(
        &mut self,
        vpos: u16,
        hpos: u16,
        dmacon: u16,
        blitter_busy: bool,
        chip_ram: &[u8],
        max_instrs: u32,
        write_custom: F,
    ) where
        F: FnMut(u16, u16),
    {
        self.step_at_raster_ext(
            vpos,
            hpos,
            dmacon,
            blitter_busy,
            false,
            chip_ram,
            max_instrs,
            write_custom,
        );
    }

    /// Executes Copper instructions at raster position `(vpos, hpos)` with explicit OCS vs ECS/AGA
    /// `CDANG` danger protection.
    #[allow(clippy::too_many_arguments)]
    pub fn step_at_raster_ext<F>(
        &mut self,
        vpos: u16,
        hpos: u16,
        dmacon: u16,
        blitter_busy: bool,
        ecs_or_aga: bool,
        chip_ram: &[u8],
        max_instrs: u32,
        mut write_custom: F,
    ) where
        F: FnMut(u16, u16),
    {
        // Requires DMAEN (bit 9) and COPEN (bit 7)
        if self.halted || (dmacon & 0x0280) != 0x0280 || chip_ram.is_empty() {
            return;
        }
        let chip_mask = (chip_ram.len().saturating_sub(1)) as u32 & !1;

        for _ in 0..max_instrs {
            if self.halted {
                break;
            }
            if self.waiting {
                if !Self::beam_matches(self.wait_ir1, self.wait_ir2, vpos, hpos, blitter_busy) {
                    break;
                }
                self.waiting = false;
            }

            let ir1 = Self::read_chip_word(chip_ram, self.pc);
            let ir2 = Self::read_chip_word(chip_ram, self.pc.wrapping_add(2) & chip_mask);
            self.pc = self.pc.wrapping_add(4) & chip_mask;
            self.total_instrs = self.total_instrs.wrapping_add(1);

            let skip = self.skip_next;
            self.skip_next = false;

            if (ir1 & 0x0001) == 0 {
                // Real Agnus hardware: SKIP only inhibits a following MOVE instruction!
                if skip {
                    continue;
                }
                // MOVE: ir1 bits 8..1 = custom register address, ir2 = 16-bit data.
                let reg = ir1 & 0x01FE;
                let danger_limit = self.danger_limit(ecs_or_aga);
                if reg < danger_limit {
                    // Hardware Copper protection: halt until next VBlank or COPJMP.
                    self.halted = true;
                    break;
                }
                self.moves_this_frame = self.moves_this_frame.wrapping_add(1);
                // Handle COPJMP1/COPJMP2 triggered by Copper itself!
                if reg == 0x0088 {
                    self.strobe_jmp1(chip_mask);
                } else if reg == 0x008A {
                    self.strobe_jmp2(chip_mask);
                } else {
                    write_custom(reg, ir2);
                }
            } else if (ir2 & 0x0001) == 0 {
                // WAIT: pause until beam reaches (vp, hp) & optional blitter finish.
                if !Self::beam_matches(ir1, ir2, vpos, hpos, blitter_busy) {
                    self.waiting = true;
                    self.wait_ir1 = ir1;
                    self.wait_ir2 = ir2;
                    break;
                }
            } else {
                // SKIP: if beam already >= (vp, hp), inhibit the next MOVE instruction.
                if Self::beam_matches(ir1, ir2, vpos, hpos, blitter_busy) {
                    self.skip_next = true;
                }
            }
        }
    }

    /// Disassembles up to `count` Copper instructions starting at `base_addr` in Chip RAM
    /// for TUI & Web `DebugInspector` views.
    pub fn disassemble_list(chip_ram: &[u8], base_addr: u32, count: usize) -> Vec<String> {
        let mut out = Vec::with_capacity(count);
        if chip_ram.is_empty() {
            return out;
        }
        let chip_mask = (chip_ram.len().saturating_sub(1)) as u32 & !1;
        let mut addr = base_addr & chip_mask & !1;
        for _ in 0..count {
            let ir1 = Self::read_chip_word(chip_ram, addr);
            let ir2 = Self::read_chip_word(chip_ram, addr.wrapping_add(2) & chip_mask);
            let text = if ir1 == 0xFFFF && ir2 == 0xFFFE {
                format!("${addr:06X}: WAIT END ($FFFF,$FFFE)")
            } else if (ir1 & 1) == 0 {
                let reg = ir1 & 0x01FE;
                format!("${addr:06X}: MOVE #${ir2:04X}, $DFF{reg:03X}")
            } else if (ir2 & 1) == 0 {
                let vp = ir1 >> 8;
                let hp = ir1 & 0xFE;
                let bfd = if (ir2 & 0x8000) != 0 { "BFD" } else { "BLT" };
                format!("${addr:06X}: WAIT V=${vp:02X},H=${hp:02X} ({bfd})")
            } else {
                let vp = ir1 >> 8;
                let hp = ir1 & 0xFE;
                format!("${addr:06X}: SKIP V=${vp:02X},H=${hp:02X}")
            };
            out.push(text);
            if ir1 == 0xFFFF && ir2 == 0xFFFE {
                break;
            }
            addr = addr.wrapping_add(4) & chip_mask;
        }
        out
    }
}
