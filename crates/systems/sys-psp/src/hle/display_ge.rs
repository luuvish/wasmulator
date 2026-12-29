// SPDX-License-Identifier: MIT
//! Clean-room HLE `sceDisplay` & `sceGe_user` bridge driving `wasmulator-psp-ge` (`WGP1`
//! `SHADER_PSP_GU`, Virtual EDRAM RTTs, SW3D headless rasterizer) and 2D EDRAM framebuffer
//! presentation (`5650` / `5551` / `4444` / `8888`).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{InterlaceField, PixelFormat, VideoSink};
use wasmulator_psp_ge::{
    unpack_4444, unpack_5551, unpack_5650, unpack_8888, GeCallback, GeListStatus, GeStepMetrics,
    PspGe, DEFAULT_MAX_DL_STEPS,
};

use crate::bus::{PspMemory, EDRAM_BASE, EDRAM_BYTES};
use crate::profile::{PspConfig, PSP_SCREEN_HEIGHT, PSP_SCREEN_WIDTH};

/// PSP display pixel formats (`sceDisplaySetFrameBuf`).
pub const PSP_DISPLAY_PIXEL_FORMAT_565: u32 = 0;
pub const PSP_DISPLAY_PIXEL_FORMAT_5551: u32 = 1;
pub const PSP_DISPLAY_PIXEL_FORMAT_4444: u32 = 2;
pub const PSP_DISPLAY_PIXEL_FORMAT_8888: u32 = 3;

/// Registered `sceGeSetCallback` entry (`PspGeCallbackData`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeCallbackEntry {
    pub id: i32,
    pub signal_func: u32,
    pub signal_arg: u32,
    pub finish_func: u32,
    pub finish_arg: u32,
}

/// One queued display list tracked by `sceGeListEnQueue*` / `sceGeListSync` / `sceGeDrawSync`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeQueueEntry {
    pub qid: i32,
    pub list_addr: u32,
    pub stall_addr: u32,
    pub cbid: i32,
    pub status: GeListStatus,
}

/// Guest-serializable `sceDisplay` & `sceGe_user` HLE state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayGeState {
    pub mode: i32,
    pub width: u32,
    pub height: u32,
    pub fb_top_addr: u32,
    pub fb_stride: u32,
    pub fb_pixel_format: u32,
    pub fb_sync_mode: u32,
    pub vcount: u64,
    pub in_vblank: bool,
    pub ge_queue: Vec<GeQueueEntry>,
    pub next_qid: i32,
    pub ge_callbacks: Vec<GeCallbackEntry>,
    pub next_cbid: i32,
    pub signals_triggered: u64,
    pub finishes_triggered: u64,
    pub drew_ge_this_frame: bool,
}

impl Default for DisplayGeState {
    fn default() -> Self {
        Self::new()
    }
}

impl DisplayGeState {
    pub fn new() -> Self {
        Self {
            mode: 0,
            width: u32::from(PSP_SCREEN_WIDTH),
            height: u32::from(PSP_SCREEN_HEIGHT),
            fb_top_addr: EDRAM_BASE,
            fb_stride: 512,
            fb_pixel_format: PSP_DISPLAY_PIXEL_FORMAT_8888,
            fb_sync_mode: 1,
            vcount: 0,
            in_vblank: false,
            ge_queue: Vec::with_capacity(16),
            next_qid: 1,
            ge_callbacks: Vec::new(),
            next_cbid: 1,
            signals_triggered: 0,
            finishes_triggered: 0,
            drew_ge_this_frame: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// `sceDisplaySetMode(mode, width, height)`.
    pub fn set_mode(&mut self, mode: i32, width: u32, height: u32) -> i32 {
        self.mode = mode;
        self.width = if width == 0 {
            u32::from(PSP_SCREEN_WIDTH)
        } else {
            width.min(u32::from(PSP_SCREEN_WIDTH))
        };
        self.height = if height == 0 {
            u32::from(PSP_SCREEN_HEIGHT)
        } else {
            height.min(u32::from(PSP_SCREEN_HEIGHT))
        };
        0
    }

    /// `sceDisplaySetFrameBuf(topaddr, bufferwidth, pixelformat, sync)`.
    pub fn set_frame_buf(
        &mut self,
        top_addr: u32,
        buffer_width: u32,
        pixel_format: u32,
        sync_mode: u32,
        ge: &mut PspGe,
    ) -> i32 {
        self.fb_top_addr = top_addr;
        self.fb_stride = if buffer_width == 0 { 512 } else { buffer_width };
        self.fb_pixel_format = pixel_format & 3;
        self.fb_sync_mode = sync_mode;
        if top_addr != 0 {
            ge.set_primary_fbp(top_addr);
        }
        0
    }

    /// `sceGeListEnQueue` / `sceGeListEnQueueHead`.
    pub fn ge_enqueue(
        &mut self,
        list_addr: u32,
        stall_addr: u32,
        cbid: i32,
        at_head: bool,
        mem: &mut PspMemory,
        ge: &mut PspGe,
    ) -> i32 {
        let qid = self.next_qid;
        self.next_qid = self.next_qid.saturating_add(1);

        let mut sink = GeCallbackCounters {
            signals: 0,
            finishes: 0,
        };
        let status = ge.execute_list_with_callback(
            mem,
            list_addr,
            stall_addr,
            &mut sink,
            DEFAULT_MAX_DL_STEPS,
        );
        self.signals_triggered = self.signals_triggered.saturating_add(sink.signals);
        self.finishes_triggered = self.finishes_triggered.saturating_add(sink.finishes);
        if !ge.frame.is_empty() {
            self.drew_ge_this_frame = true;
        }

        let entry = GeQueueEntry {
            qid,
            list_addr,
            stall_addr,
            cbid,
            status,
        };
        if at_head {
            self.ge_queue.insert(0, entry);
        } else {
            self.ge_queue.push(entry);
        }
        // Keep queue bounded to last 64 lists.
        if self.ge_queue.len() > 64 {
            let drain = self.ge_queue.len() - 64;
            self.ge_queue.drain(0..drain);
        }
        qid
    }

    /// `sceGeListUpdateStallAddr(qid, stall_addr)`.
    pub fn ge_update_stall(
        &mut self,
        qid: i32,
        new_stall_addr: u32,
        mem: &mut PspMemory,
        ge: &mut PspGe,
    ) -> i32 {
        let Some(entry) = self.ge_queue.iter_mut().find(|e| e.qid == qid) else {
            return -1;
        };
        entry.stall_addr = new_stall_addr;
        let mut sink = GeCallbackCounters {
            signals: 0,
            finishes: 0,
        };
        let status = ge.update_stall_and_step(mem, new_stall_addr, &mut sink, DEFAULT_MAX_DL_STEPS);
        self.signals_triggered = self.signals_triggered.saturating_add(sink.signals);
        self.finishes_triggered = self.finishes_triggered.saturating_add(sink.finishes);
        if !ge.frame.is_empty() {
            self.drew_ge_this_frame = true;
        }
        entry.status = status;
        0
    }

    /// `sceGeListDeQueue(qid)`.
    pub fn ge_dequeue(&mut self, qid: i32) -> i32 {
        if let Some(pos) = self.ge_queue.iter().position(|e| e.qid == qid) {
            self.ge_queue.remove(pos);
            0
        } else {
            -1
        }
    }

    /// `sceGeListSync(qid, sync_type)` -> `0 = completed`, `1 = queued`, `2 = drawing`, `3 = stalled`.
    pub fn ge_list_sync(&self, qid: i32) -> i32 {
        match self.ge_queue.iter().find(|e| e.qid == qid) {
            Some(e) => match e.status {
                GeListStatus::Finished | GeListStatus::Idle => 0,
                GeListStatus::Running => 2,
                GeListStatus::Stalled | GeListStatus::SignalPaused => 3,
                GeListStatus::StepLimitReached => 1,
            },
            None => 0,
        }
    }

    /// `sceGeDrawSync(sync_type)` -> `0 = completed`, `3 = stalled` if any list is stalled.
    pub fn ge_draw_sync(&self) -> i32 {
        if self
            .ge_queue
            .iter()
            .any(|e| matches!(e.status, GeListStatus::Stalled | GeListStatus::SignalPaused))
        {
            3
        } else {
            0
        }
    }

    /// `sceGeSetCallback(cb_data_ptr)`.
    pub fn ge_set_callback(&mut self, cb_data_ptr: u32, mem: &PspMemory) -> i32 {
        if cb_data_ptr == 0 {
            return -1;
        }
        let id = self.next_cbid;
        self.next_cbid = self.next_cbid.saturating_add(1);
        self.ge_callbacks.push(GeCallbackEntry {
            id,
            signal_func: mem.read32(cb_data_ptr),
            signal_arg: mem.read32(cb_data_ptr.wrapping_add(4)),
            finish_func: mem.read32(cb_data_ptr.wrapping_add(8)),
            finish_arg: mem.read32(cb_data_ptr.wrapping_add(12)),
        });
        id
    }

    /// `sceGeUnsetCallback(cbid)`.
    pub fn ge_unset_callback(&mut self, cbid: i32) -> i32 {
        if let Some(pos) = self.ge_callbacks.iter().position(|c| c.id == cbid) {
            self.ge_callbacks.remove(pos);
            0
        } else {
            -1
        }
    }

    /// `sceGeSaveContext(ctx_ptr)`: writes the 256 raw GE command registers into `ctx_ptr`.
    pub fn ge_save_context(&self, ctx_ptr: u32, mem: &mut PspMemory, ge: &PspGe) -> i32 {
        if ctx_ptr == 0 {
            return -1;
        }
        for (i, &word) in ge.state.cmd_regs.iter().enumerate() {
            mem.write32(ctx_ptr.wrapping_add((i * 4) as u32), word);
        }
        0
    }

    /// `sceGeRestoreContext(ctx_ptr)`: restores the 256 raw GE command registers from `ctx_ptr`.
    pub fn ge_restore_context(&self, ctx_ptr: u32, mem: &PspMemory, ge: &mut PspGe) -> i32 {
        if ctx_ptr == 0 {
            return -1;
        }
        for op in 0..256u32 {
            let word = mem.read32(ctx_ptr.wrapping_add(op * 4));
            let arg = word & 0x00FF_FFFF;
            if word != 0 {
                ge.state.apply_register_cmd(op as u8, arg, 0);
            }
        }
        0
    }

    /// Estimates realistic virtual PSP CPU cycles consumed by one synchronous GE display-list
    /// execution step so timing loops (e.g. `GEBENCH`, `GESAMPV`, `MEMBENCH`) advance simulated
    /// time smoothly instead of executing thousands of lists in 0 simulated microseconds.
    #[inline]
    pub fn estimate_ge_cycles(m: GeStepMetrics) -> u64 {
        let base = 200u64;
        let cmd_cycles = m.commands.saturating_mul(4);
        let vtx_cycles = m.vertices.saturating_mul(12);
        let tri_cycles = m.triangles.saturating_mul(16);
        // Realistic PSP EDRAM fillrate (~666 Mpix/s at 333 MHz -> 1 cycle per 2 pixels).
        let pix_cycles = m.est_pixels / 2;
        // Realistic PSP GE TRXKICK DMA throughput (~666 MB/s at 333 MHz -> 1 cycle per 2 bytes).
        let trx_cycles = m.trx_bytes / 2;
        base.saturating_add(cmd_cycles)
            .saturating_add(vtx_cycles)
            .saturating_add(tri_cycles)
            .saturating_add(pix_cycles)
            .saturating_add(trx_cycles)
    }

    /// Presents the current frame (`480 × 272` RGBA8888) into `video`:
    /// - When `config.software_3d_enabled` is true and GE drew geometry this frame, rasterizes
    ///   SW3D via `ge.render_software_3d()` and composites any direct CPU EDRAM pixels.
    /// - Otherwise converts the active EDRAM framebuffer (`fb_top_addr`, `fb_stride`,
    ///   `fb_pixel_format` in `5650`/`5551`/`4444`/`8888`) directly to RGBA8888.
    pub fn present_frame(
        &self,
        video: &mut dyn VideoSink,
        mem: &PspMemory,
        ge: &mut PspGe,
        config: &PspConfig,
    ) {
        let w = PSP_SCREEN_WIDTH;
        let h = PSP_SCREEN_HEIGHT;
        ge.finalize_frame_targets();
        let use_sw_3d = config.software_3d_enabled && ge.frame.has_primary_pass();
        let sw_pixels: Option<&[u8]> = if use_sw_3d {
            Some(ge.render_software_3d())
        } else {
            None
        };

        if let Some(mut surf) = video.surface_mut(0, w, h, PixelFormat::Rgba8888) {
            if let Some(sw) = sw_pixels {
                // Real PSP LCD ignores EDRAM alpha (which stores the 8-bit stencil buffer in
                // PSM8888). Force A=255 on every presented pixel just like the 2D EDRAM path.
                for y in 0..h {
                    let src_off = usize::from(y) * usize::from(w) * 4;
                    if let Some(row) = surf.row_mut(y) {
                        row.copy_from_slice(&sw[src_off..src_off + usize::from(w) * 4]);
                        for px in row.chunks_exact_mut(4) {
                            px[3] = 255;
                        }
                    }
                }
            } else if self.fb_top_addr == 0 {
                surf.clear_rgba8888([0, 0, 0, 255]);
            } else {
                let stride = self.fb_stride.max(u32::from(w)) as usize;
                let phys_base = self.fb_top_addr & 0x1FFF_FFFF;
                let in_edram =
                    phys_base >= EDRAM_BASE && phys_base < EDRAM_BASE.saturating_add(0x0080_0000);
                let base_off = if in_edram {
                    (phys_base as usize) & (EDRAM_BYTES - 1)
                } else {
                    0
                };
                let bpp: usize = if self.fb_pixel_format == PSP_DISPLAY_PIXEL_FORMAT_8888 {
                    4
                } else {
                    2
                };

                for y in 0..h {
                    let Some(row) = surf.row_mut(y) else {
                        continue;
                    };
                    let row_byte_off = (usize::from(y) * stride) * bpp;
                    for x in 0..usize::from(w) {
                        let px_off = row_byte_off + x * bpp;
                        let rgba = if in_edram {
                            let e_off = (base_off + px_off) & (EDRAM_BYTES - 1);
                            decode_edram_pixel(&mem.edram, e_off, self.fb_pixel_format)
                        } else {
                            let addr = self.fb_top_addr.wrapping_add(px_off as u32);
                            decode_mem_pixel(mem, addr, self.fb_pixel_format)
                        };
                        let dst = x * 4;
                        row[dst..dst + 4].copy_from_slice(&rgba);
                    }
                }
            }

            if config.lcd_color_correction {
                for y in 0..h {
                    if let Some(row) = surf.row_mut(y) {
                        for px in row.chunks_exact_mut(4) {
                            px[0] = apply_psp_lcd_gamma(px[0]);
                            px[1] = apply_psp_lcd_gamma(px[1]);
                            px[2] = apply_psp_lcd_gamma(px[2]);
                        }
                    }
                }
            }
        }

        video.present(0, w, h, PixelFormat::Rgba8888, InterlaceField::Progressive);
    }
}

struct GeCallbackCounters {
    signals: u64,
    finishes: u64,
}

impl GeCallback for GeCallbackCounters {
    fn on_signal(&mut self, _behavior: u8, _arg: u16, _end_arg: u16, _pc: u32) {
        self.signals += 1;
    }

    fn on_finish(&mut self, _arg: u16, _pc: u32) {
        self.finishes += 1;
    }
}

#[inline]
fn decode_edram_pixel(edram: &[u8], off: usize, fmt: u32) -> [u8; 4] {
    match fmt {
        PSP_DISPLAY_PIXEL_FORMAT_565 => {
            let v = u16::from_le_bytes([edram[off], edram[(off + 1) & (EDRAM_BYTES - 1)]]);
            let mut c = unpack_5650(v);
            c[3] = 255;
            c
        }
        PSP_DISPLAY_PIXEL_FORMAT_5551 => {
            let v = u16::from_le_bytes([edram[off], edram[(off + 1) & (EDRAM_BYTES - 1)]]);
            let mut c = unpack_5551(v);
            c[3] = 255;
            c
        }
        PSP_DISPLAY_PIXEL_FORMAT_4444 => {
            let v = u16::from_le_bytes([edram[off], edram[(off + 1) & (EDRAM_BYTES - 1)]]);
            let mut c = unpack_4444(v);
            c[3] = 255;
            c
        }
        _ => {
            let v = u32::from_le_bytes([
                edram[off],
                edram[(off + 1) & (EDRAM_BYTES - 1)],
                edram[(off + 2) & (EDRAM_BYTES - 1)],
                edram[(off + 3) & (EDRAM_BYTES - 1)],
            ]);
            let mut c = unpack_8888(v);
            c[3] = 255;
            c
        }
    }
}

#[inline]
fn decode_mem_pixel(mem: &PspMemory, addr: u32, fmt: u32) -> [u8; 4] {
    let mut c = match fmt {
        PSP_DISPLAY_PIXEL_FORMAT_565 => unpack_5650(mem.peek16(addr)),
        PSP_DISPLAY_PIXEL_FORMAT_5551 => unpack_5551(mem.peek16(addr)),
        PSP_DISPLAY_PIXEL_FORMAT_4444 => unpack_4444(mem.peek16(addr)),
        _ => unpack_8888(mem.peek32(addr)),
    };
    c[3] = 255;
    c
}

/// Mild PSP LCD response gamma LUT approximation (pure deterministic integer math).
#[inline]
fn apply_psp_lcd_gamma(c: u8) -> u8 {
    let x = u32::from(c);
    // Blend 75% linear + 25% slight gamma curve for warm handheld contrast.
    let sq = (x * x) / 255;
    ((x * 3 + sq) >> 2).min(255) as u8
}
