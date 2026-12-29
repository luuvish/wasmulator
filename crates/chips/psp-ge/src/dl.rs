// SPDX-License-Identifier: MIT
//! Zero-`dyn` PSP GE memory interface (`GeMemory`), display-list control-flow processor
//! (`JUMP`, `BJUMP`, `CALL`, `RET`, `END`, `SIGNAL`, `FINISH`, stall address support, callbacks),
//! `CLOAD`, and `TRXKICK` VRAM/RAM DMA block transfer.

use serde::{Deserialize, Serialize};

use crate::emitter::{GeFrame, VirtualRttTracker};
use crate::regs::{
    cmd, is_edram_addr, normalize_edram_or_ram_addr, GeState, PrimType, GE_CALL_STACK_DEPTH,
    PSP_EDRAM_BASE, PSP_EDRAM_SIZE,
};
use crate::sw_raster::SwRasterizer;
use crate::texture::{execute_cload, TextureCache};
use crate::vertex::{evaluate_bbox, execute_bezier, execute_prim, execute_spline, GeDrawMetrics};

/// Work summary produced by one `step_list` invocation for realistic HLE virtual cycle charging.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GeStepMetrics {
    pub commands: u64,
    pub vertices: u64,
    pub triangles: u64,
    pub est_pixels: u64,
    pub trx_bytes: u64,
    pub drew_geometry: bool,
}

impl GeStepMetrics {
    #[inline]
    fn add_draw(&mut self, d: GeDrawMetrics) {
        self.vertices = self.vertices.saturating_add(d.vertices);
        self.triangles = self.triangles.saturating_add(d.triangles);
        self.est_pixels = self.est_pixels.saturating_add(d.est_pixels);
        if d.vertices > 0 || d.triangles > 0 || d.est_pixels > 0 {
            self.drew_geometry = true;
        }
    }
}

/// Default safety step cap per `step_list` invocation to prevent infinite guest `JUMP` loops.
pub const DEFAULT_MAX_DL_STEPS: usize = 1_000_000;

/// Zero-`dyn` memory bus interface for reading display lists, vertices, indices, textures,
/// and CLUTs, and writing `TRXKICK` / EDRAM targets.
pub trait GeMemory {
    fn read_u8(&self, addr: u32) -> u8;
    fn write_u8(&mut self, addr: u32, val: u8);

    #[inline]
    fn read_u16(&self, addr: u32) -> u16 {
        let lo = self.read_u8(addr) as u16;
        let hi = self.read_u8(addr.wrapping_add(1)) as u16;
        lo | (hi << 8)
    }

    #[inline]
    fn read_u32(&self, addr: u32) -> u32 {
        let b0 = self.read_u8(addr) as u32;
        let b1 = self.read_u8(addr.wrapping_add(1)) as u32;
        let b2 = self.read_u8(addr.wrapping_add(2)) as u32;
        let b3 = self.read_u8(addr.wrapping_add(3)) as u32;
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    #[inline]
    fn write_u16(&mut self, addr: u32, val: u16) {
        self.write_u8(addr, val as u8);
        self.write_u8(addr.wrapping_add(1), (val >> 8) as u8);
    }

    #[inline]
    fn write_u32(&mut self, addr: u32, val: u32) {
        self.write_u8(addr, val as u8);
        self.write_u8(addr.wrapping_add(1), (val >> 8) as u8);
        self.write_u8(addr.wrapping_add(2), (val >> 16) as u8);
        self.write_u8(addr.wrapping_add(3), (val >> 24) as u8);
    }

    #[inline]
    fn read_f32(&self, addr: u32) -> f32 {
        f32::from_bits(self.read_u32(addr))
    }

    #[inline]
    fn read_slice(&self, addr: u32, dst: &mut [u8]) {
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.read_u8(addr.wrapping_add(i as u32));
        }
    }

    #[inline]
    fn write_slice(&mut self, addr: u32, src: &[u8]) {
        for (i, &b) in src.iter().enumerate() {
            self.write_u8(addr.wrapping_add(i as u32), b);
        }
    }
}

/// Self-contained PSP EDRAM + Main RAM memory helper implementing [`GeMemory`] for standalone
/// tests and headless tooling.
#[derive(Clone, Debug)]
pub struct FlatGeMemory {
    /// 2 MiB on-chip EDRAM mapped at `0x0400_0000..0x0420_0000` (mirrored through `0x047F_FFFF`).
    pub edram: Vec<u8>,
    /// Main RAM mapped at `ram_base..ram_base + ram.len()` (default `0x0800_0000`).
    pub ram_base: u32,
    pub ram: Vec<u8>,
}

impl FlatGeMemory {
    /// Allocates 2 MiB EDRAM and `ram_bytes` of Main RAM starting at `0x0800_0000`.
    pub fn new(ram_bytes: usize) -> Self {
        Self {
            edram: vec![0u8; PSP_EDRAM_SIZE as usize],
            ram_base: 0x0800_0000,
            ram: vec![0u8; ram_bytes],
        }
    }

    /// Writes a slice of 32-bit GE display-list words starting at `addr`.
    pub fn write_cmd_list(&mut self, addr: u32, cmds: &[u32]) {
        for (i, &w) in cmds.iter().enumerate() {
            self.write_u32(addr.wrapping_add((i * 4) as u32), w);
        }
    }

    /// Writes a slice of little-endian `f32` values starting at `addr`.
    pub fn write_f32_slice(&mut self, addr: u32, vals: &[f32]) {
        for (i, &v) in vals.iter().enumerate() {
            self.write_u32(addr.wrapping_add((i * 4) as u32), v.to_bits());
        }
    }

    #[inline]
    fn map_addr(&self, addr: u32) -> Option<(bool, usize)> {
        let phys = addr & 0x1FFF_FFFF;
        if (PSP_EDRAM_BASE..PSP_EDRAM_BASE + 0x0080_0000).contains(&phys) {
            Some((true, (phys & (PSP_EDRAM_SIZE - 1)) as usize))
        } else if phys >= self.ram_base {
            let off = (phys - self.ram_base) as usize;
            if off < self.ram.len() {
                Some((false, off))
            } else {
                None
            }
        } else {
            None
        }
    }
}

impl GeMemory for FlatGeMemory {
    #[inline]
    fn read_u8(&self, addr: u32) -> u8 {
        match self.map_addr(addr) {
            Some((true, off)) => self.edram[off],
            Some((false, off)) => self.ram[off],
            None => 0,
        }
    }

    #[inline]
    fn write_u8(&mut self, addr: u32, val: u8) {
        match self.map_addr(addr) {
            Some((true, off)) => self.edram[off] = val,
            Some((false, off)) => self.ram[off] = val,
            None => {}
        }
    }

    #[inline]
    fn read_slice(&self, addr: u32, dst: &mut [u8]) {
        if let Some((is_edram, off)) = self.map_addr(addr) {
            let src = if is_edram { &self.edram } else { &self.ram };
            if off + dst.len() <= src.len() {
                dst.copy_from_slice(&src[off..off + dst.len()]);
                return;
            }
        }
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.read_u8(addr.wrapping_add(i as u32));
        }
    }

    #[inline]
    fn write_slice(&mut self, addr: u32, src: &[u8]) {
        if let Some((is_edram, off)) = self.map_addr(addr) {
            let dst = if is_edram {
                &mut self.edram
            } else {
                &mut self.ram
            };
            if off + src.len() <= dst.len() {
                dst[off..off + src.len()].copy_from_slice(src);
                return;
            }
        }
        for (i, &b) in src.iter().enumerate() {
            self.write_u8(addr.wrapping_add(i as u32), b);
        }
    }
}

/// Static-dispatch GE interrupt/event callback interface (zero `dyn`).
pub trait GeCallback {
    fn on_signal(&mut self, _behavior: u8, _arg: u16, _end_arg: u16, _pc: u32) {}
    fn on_finish(&mut self, _arg: u16, _pc: u32) {}
}

/// Zero-overhead default no-op callback sink.
#[derive(Copy, Clone, Debug, Default)]
pub struct NoopGeCallback;

impl GeCallback for NoopGeCallback {}

/// Observable display-list events recorded during execution for `sceGe_user` HLE dispatch.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeEvent {
    Signal {
        behavior: u8,
        arg: u16,
        end_arg: u16,
        pc: u32,
    },
    Finish {
        arg: u16,
        pc: u32,
    },
    TrxKick {
        src: u32,
        dst: u32,
        width: u16,
        height: u16,
        bpp: u8,
    },
}

/// Execution status of the active display list.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GeListStatus {
    #[default]
    Idle,
    Running,
    Stalled,
    SignalPaused,
    Finished,
    StepLimitReached,
}

/// Saved return frame on the GE `CALL`/`RET` stack.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeCallFrame {
    pub ret_pc: u32,
    pub saved_offset: u32,
}

/// Stateful PSP GE display-list execution engine supporting stall addresses, nested `CALL`/`RET`,
/// `BJUMP`, `SIGNAL`/`FINISH`/`END`, `CLOAD`, and `TRXKICK`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayListProcessor {
    pub pc: u32,
    pub stall_addr: u32,
    pub status: GeListStatus,
    pub call_stack: [GeCallFrame; GE_CALL_STACK_DEPTH],
    pub call_sp: u8,
    pub pending_finish: Option<u16>,
    pub pending_signal: Option<(u8, u16)>,
    pub commands_executed: u64,
    #[serde(skip)]
    events: Vec<GeEvent>,
    #[serde(skip)]
    trx_scratch: Vec<u8>,
    #[serde(skip)]
    last_step_metrics: GeStepMetrics,
}

impl Default for DisplayListProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl DisplayListProcessor {
    pub fn new() -> Self {
        Self {
            pc: 0,
            stall_addr: 0,
            status: GeListStatus::Idle,
            call_stack: [GeCallFrame::default(); GE_CALL_STACK_DEPTH],
            call_sp: 0,
            pending_finish: None,
            pending_signal: None,
            commands_executed: 0,
            events: Vec::with_capacity(16),
            trx_scratch: Vec::with_capacity(4096),
            last_step_metrics: GeStepMetrics::default(),
        }
    }

    /// Returns work metrics recorded during the most recent `step_list*` call.
    #[inline]
    pub const fn last_step_metrics(&self) -> GeStepMetrics {
        self.last_step_metrics
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Loads a new display list starting at `list_addr` with optional `stall_addr` (`0` = none).
    pub fn start_list(&mut self, list_addr: u32, stall_addr: u32) {
        self.pc = list_addr & !3;
        self.stall_addr = stall_addr & !3;
        self.status = GeListStatus::Running;
        self.call_sp = 0;
        self.pending_finish = None;
        self.pending_signal = None;
    }

    /// Updates the display-list stall address (`sceGeListUpdateStallAddr`) and wakes a stalled list.
    pub fn update_stall_addr(&mut self, new_stall_addr: u32) {
        self.stall_addr = new_stall_addr & !3;
        if self.status == GeListStatus::Stalled {
            self.status = GeListStatus::Running;
        }
    }

    /// Resumes execution after a `SignalPaused` or `StepLimitReached` halt.
    pub fn resume(&mut self) {
        if matches!(
            self.status,
            GeListStatus::SignalPaused | GeListStatus::StepLimitReached
        ) {
            self.status = GeListStatus::Running;
        }
    }

    /// Returns recorded display-list events since the last drain.
    #[inline]
    pub fn events(&self) -> &[GeEvent] {
        &self.events
    }

    /// Drains and returns all recorded events.
    pub fn drain_events(&mut self) -> Vec<GeEvent> {
        core::mem::take(&mut self.events)
    }

    #[inline]
    fn is_stalled(&self) -> bool {
        self.stall_addr != 0 && (self.pc & 0x1FFF_FFFC) == (self.stall_addr & 0x1FFF_FFFC)
    }

    #[inline]
    fn push_call(&mut self, ret_pc: u32, saved_offset: u32) {
        let sp = self.call_sp as usize;
        if sp < GE_CALL_STACK_DEPTH {
            self.call_stack[sp] = GeCallFrame {
                ret_pc,
                saved_offset,
            };
            self.call_sp += 1;
        }
    }

    #[inline]
    fn pop_call(&mut self) -> Option<GeCallFrame> {
        if self.call_sp > 0 {
            self.call_sp -= 1;
            Some(self.call_stack[self.call_sp as usize])
        } else {
            None
        }
    }

    /// Steps the active display list until it hits `END`, reaches `stall_addr`, pauses on a
    /// `SIGNAL`, or consumes `max_steps` commands.
    #[allow(clippy::too_many_arguments)]
    pub fn step_list<M: GeMemory, C: GeCallback>(
        &mut self,
        mem: &mut M,
        state: &mut GeState,
        frame: &mut GeFrame,
        tex_cache: &mut TextureCache,
        rtt_tracker: &mut VirtualRttTracker,
        cb: &mut C,
        internal_scale: u8,
        max_steps: usize,
    ) -> GeListStatus {
        self.step_list_with_sw_raster(
            mem,
            state,
            frame,
            tex_cache,
            rtt_tracker,
            None,
            cb,
            internal_scale,
            max_steps,
        )
    }

    /// Steps the active display list with an optional [`SwRasterizer`] used for deterministic
    /// on-demand EDRAM `ZBP` depth-texture readback (e.g. depth-buffer fog) and `TRXKICK`
    /// EDRAM source sync.
    #[allow(clippy::too_many_arguments)]
    pub fn step_list_with_sw_raster<M: GeMemory, C: GeCallback>(
        &mut self,
        mem: &mut M,
        state: &mut GeState,
        frame: &mut GeFrame,
        tex_cache: &mut TextureCache,
        rtt_tracker: &mut VirtualRttTracker,
        mut sw_raster: Option<&mut SwRasterizer>,
        cb: &mut C,
        internal_scale: u8,
        max_steps: usize,
    ) -> GeListStatus {
        self.last_step_metrics = GeStepMetrics::default();
        if self.status != GeListStatus::Running {
            return self.status;
        }

        let limit = max_steps.max(1);
        for _ in 0..limit {
            if self.is_stalled() {
                self.status = GeListStatus::Stalled;
                return self.status;
            }

            let cmd_pc = self.pc;
            let word = mem.read_u32(cmd_pc);
            self.pc = cmd_pc.wrapping_add(4);
            self.commands_executed = self.commands_executed.wrapping_add(1);
            self.last_step_metrics.commands = self.last_step_metrics.commands.saturating_add(1);

            let op = (word >> 24) as u8;
            let arg = word & 0x00FF_FFFF;

            // Update raw register file and decoded state registers.
            state.apply_register_cmd(op, arg, cmd_pc);

            match op {
                cmd::PRIM => {
                    if state.texture_enable
                        && !state.clear_mode
                        && !frame.is_empty()
                        && state.tbp0_overlaps_zbp()
                    {
                        if let Some(sw) = sw_raster.as_deref_mut() {
                            let z_rt = frame
                                .batches
                                .last()
                                .map(|b| b.render_target_id)
                                .unwrap_or(0);
                            sw.render_frame(frame, tex_cache, rtt_tracker);
                            sw.writeback_depth_to_mem(mem, state, z_rt);
                        }
                    }
                    let count = (arg & 0xFFFF) as usize;
                    if let Some(prim) = PrimType::from_u8(((arg >> 16) & 7) as u8) {
                        let m = execute_prim(
                            mem,
                            state,
                            prim,
                            count,
                            frame,
                            tex_cache,
                            rtt_tracker,
                            internal_scale,
                        );
                        self.last_step_metrics.add_draw(m);
                    }
                }
                cmd::BEZIER => {
                    let ucount = (arg & 0xFF) as usize;
                    let vcount = ((arg >> 8) & 0xFF) as usize;
                    let m = execute_bezier(
                        mem,
                        state,
                        ucount,
                        vcount,
                        frame,
                        tex_cache,
                        rtt_tracker,
                        internal_scale,
                    );
                    self.last_step_metrics.add_draw(m);
                }
                cmd::SPLINE => {
                    let ucount = (arg & 0xFF) as usize;
                    let vcount = ((arg >> 8) & 0xFF) as usize;
                    let uedge = ((arg >> 16) & 3) as u8;
                    let vedge = ((arg >> 18) & 3) as u8;
                    let m = execute_spline(
                        mem,
                        state,
                        ucount,
                        vcount,
                        uedge,
                        vedge,
                        frame,
                        tex_cache,
                        rtt_tracker,
                        internal_scale,
                    );
                    self.last_step_metrics.add_draw(m);
                }
                cmd::BBOX => {
                    let count = (arg & 0xFFFF) as usize;
                    state.bbox_result = evaluate_bbox(mem, state, count);
                }
                cmd::JUMP => {
                    self.pc = state.resolve_addr(arg & 0x00FF_FFFC) & !3;
                }
                cmd::BJUMP => {
                    if !state.bbox_result {
                        self.pc = state.resolve_addr(arg & 0x00FF_FFFC) & !3;
                    }
                }
                cmd::CALL => {
                    self.push_call(self.pc, state.offset);
                    self.pc = state.resolve_addr(arg & 0x00FF_FFFC) & !3;
                }
                cmd::RET => {
                    if let Some(saved) = self.pop_call() {
                        self.pc = saved.ret_pc;
                        state.offset = saved.saved_offset;
                    }
                }
                cmd::SIGNAL => {
                    let behavior = ((arg >> 16) & 0xFF) as u8;
                    let sig_val = (arg & 0xFFFF) as u16;
                    self.pending_signal = Some((behavior, sig_val));
                }
                cmd::FINISH => {
                    self.pending_finish = Some((arg & 0xFFFF) as u16);
                }
                cmd::END => {
                    let end_arg = (arg & 0xFFFF) as u16;
                    if let Some((behavior, sig_val)) = self.pending_signal.take() {
                        self.events.push(GeEvent::Signal {
                            behavior,
                            arg: sig_val,
                            end_arg,
                            pc: cmd_pc,
                        });
                        cb.on_signal(behavior, sig_val, end_arg, cmd_pc);

                        let target32 = (((sig_val as u32) << 16) | (end_arg as u32)) & !3;
                        match behavior {
                            // Continue / Sync without ending display list
                            0x02 | 0x10 => {}
                            // Handler Suspend / Pause
                            0x01 | 0x03 => {
                                self.status = GeListStatus::SignalPaused;
                                return self.status;
                            }
                            // Signal Call / Jump / Return extensions
                            0x11 => {
                                self.push_call(self.pc, state.offset);
                                self.pc = target32;
                            }
                            0x12 => {
                                self.pc = target32;
                            }
                            0x13 => {
                                if let Some(saved) = self.pop_call() {
                                    self.pc = saved.ret_pc;
                                    state.offset = saved.saved_offset;
                                }
                            }
                            0x14 => {
                                self.pc = cmd_pc.wrapping_add(target32) & !3;
                            }
                            0x15 => {
                                self.push_call(self.pc, state.offset);
                                self.pc = cmd_pc.wrapping_add(target32) & !3;
                            }
                            0x16 => {
                                self.pc = state.offset.wrapping_add(target32) & !3;
                            }
                            0x17 => {
                                self.push_call(self.pc, state.offset);
                                self.pc = state.offset.wrapping_add(target32) & !3;
                            }
                            _ => {
                                self.status = GeListStatus::SignalPaused;
                                return self.status;
                            }
                        }
                    } else {
                        if let Some(farg) = self.pending_finish.take() {
                            self.events.push(GeEvent::Finish {
                                arg: farg,
                                pc: cmd_pc,
                            });
                            cb.on_finish(farg, cmd_pc);
                        }
                        self.status = GeListStatus::Finished;
                        return self.status;
                    }
                }
                cmd::CLOAD => {
                    execute_cload(mem, state, arg);
                }
                cmd::TFLUSH => {
                    // Texture flush keeps session dedup hashes intact while ensuring re-decode
                    // occurs naturally on next textured draw.
                }
                cmd::TRXKICK => {
                    let src_base = normalize_edram_or_ram_addr(state.trx_sbp, true);
                    if is_edram_addr(src_base) && !frame.is_empty() {
                        if let Some(sw) = sw_raster.as_deref_mut() {
                            sw.render_frame(frame, tex_cache, rtt_tracker);
                            if frame.touches_target(0) {
                                sw.writeback_color_to_mem(
                                    mem,
                                    rtt_tracker.primary_fbp,
                                    state.fbw,
                                    state.fb_psm,
                                    0,
                                );
                            }
                            for slot in rtt_tracker.slots() {
                                if slot.active && frame.touches_target(slot.id) {
                                    sw.writeback_color_to_mem(
                                        mem, slot.fbp, slot.fbw, slot.psm, slot.id,
                                    );
                                }
                            }
                            let z_rt = frame
                                .batches
                                .last()
                                .map(|b| b.render_target_id)
                                .unwrap_or(0);
                            sw.writeback_depth_to_mem(mem, state, z_rt);
                        }
                    }
                    self.execute_trxkick(mem, state, rtt_tracker, arg);
                }
                _ => {}
            }
        }

        self.status = GeListStatus::StepLimitReached;
        self.status
    }

    /// Executes `TRXKICK` (`0xEA`) 2D rectangular VRAM/RAM block DMA transfer.
    fn execute_trxkick<M: GeMemory>(
        &mut self,
        mem: &mut M,
        state: &GeState,
        rtt_tracker: &mut VirtualRttTracker,
        arg: u32,
    ) {
        let bpp: u32 = if (arg & 1) != 0 { 4 } else { 2 };
        let w = state.trx_w as u32;
        let h = state.trx_h as u32;
        if w == 0 || h == 0 {
            return;
        }
        let src_base = normalize_edram_or_ram_addr(state.trx_sbp, true);
        let dst_base = normalize_edram_or_ram_addr(state.trx_dbp, true);
        let src_stride = (state.trx_sbw as u32).max(w);
        let dst_stride = (state.trx_dbw as u32).max(w);
        let row_bytes = (w * bpp) as usize;
        self.last_step_metrics.trx_bytes = self
            .last_step_metrics
            .trx_bytes
            .saturating_add((row_bytes as u64).saturating_mul(h as u64));
        self.trx_scratch.resize(row_bytes, 0);

        for row in 0..h {
            let sy = state.trx_sy as u32 + row;
            let dy = state.trx_dy as u32 + row;
            let s_addr = src_base.wrapping_add((sy * src_stride + state.trx_sx as u32) * bpp);
            let d_addr = dst_base.wrapping_add((dy * dst_stride + state.trx_dx as u32) * bpp);
            mem.read_slice(s_addr, &mut self.trx_scratch);
            mem.write_slice(d_addr, &self.trx_scratch);
        }

        // If the DMA source reads out of an active Virtual EDRAM RTT, request async readback.
        let _ = rtt_tracker.request_cpu_readback(src_base);

        self.events.push(GeEvent::TrxKick {
            src: src_base,
            dst: dst_base,
            width: state.trx_w,
            height: state.trx_h,
            bpp: bpp as u8,
        });
    }
}
