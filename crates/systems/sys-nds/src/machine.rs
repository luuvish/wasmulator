// SPDX-License-Identifier: MIT
//! Complete clean-room NDS dual-CPU system engine (`NdsMachine`) implementing
//! [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - ARM946E-S (`67.03 MHz`, ARMv5TE + CP15 + ITCM/DTCM) & ARM7TDMI (`33.51 MHz`, ARMv4T)
//!   executing in coarse quantums with immediate IPC handoff and O(1) idle/halt event skipping.
//! - Clean-room direct-boot loader (rejects encrypted Secure Area without BYO BIOS via
//!   `CoreError::EncryptedMediaUnsupported`).
//! - Dual-screen 2D Engine A & Engine B (`256×192` RGBA8888 × 2), deterministic `WGP1`
//!   `SHADER_NDS_3D` command emission + headless software 3D composite, and 16-ch ARM7 audio
//!   (32,768 Hz) -> 16-tap+ SIMD Sinc 48 kHz `DrcResampler`.
//! - Raw RAM + Action Replay DS (`ArdsCheatDecoder`) per-frame cheats (zero hot-loop cost).
//! - 12-section guest-only `WMLT` SaveState (`ARM9`, `ARM7`, `MAIN_RAM`, `TCM_WRAM`, `VRAM`,
//!   `PPU2D`, `GX3D`, `AUDIO`, `BUS_IPC`, `CART_SAVE`, `WIFI`, `SCHEDULER`) + 4 MiB Main RAM
//!   Dirty-Page bitset for Adaptive Rewind (stride 6).

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{
    AudioSink, BlockStorage, Breakpoint, BreakpointKind, CheatKind, CheatTable, CoreError,
    CpuTraceRecord, DebugInspector, DebugProbe, FrameContext, FrameStats, GpuCommandBuffer,
    Machine, MemoryBlockStorage, ResetKind, SaveStateReader, SaveStateWriter, StepStats,
    SystemDescriptor, SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_arm::{Arm7Tdmi, Arm946Es, Cp15, Mode};
use wasmulator_runtime_common::{DrcConfig, DrcResampler, DrcResamplerSnapshot, PAGE_SHIFT};

use crate::audio::NdsAudio;
use crate::bus::{
    irq_bits, tick_timers, Arm7BusView, Arm9BusView, BusIpcSnapshot, NdsBus, ARM7_WRAM_BYTES,
    BIOS7_BYTES, BIOS9_BYTES, DTCM_BYTES, ITCM_BYTES, MAIN_RAM_BYTES, SH_WRAM_BYTES,
};
use crate::cartridge::{CartridgeState, NdsCartridge};
use crate::gx3d::NdsGx3d;
use crate::hle_bios::{FirmwareSpi, FIRMWARE_USER_SETTINGS_0, VIRTUAL_FIRMWARE_BYTES};
use crate::ppu2d::NdsPpu2d;
use crate::profile::{
    clamp_3d_scale, firmware_ids, media_slots, NdsConfig, NDS_ARM7_CYCLES_PER_SCANLINE,
    NDS_AUDIO_SAMPLE_RATE_HZ_EXACT, NDS_DESCRIPTOR, NDS_SCANLINES_PER_FRAME, NDS_SCREEN_HEIGHT,
    NDS_SCREEN_WIDTH, NDS_VISIBLE_SCANLINES,
};
use crate::vram::{OAM_BYTES, PALETTE_RAM_BYTES, VRAM_BANK_COUNT, VRAM_TOTAL_BYTES};
use crate::wifi::NdsWifiStub;

/// Current WMLT SaveState schema version for `SystemId::Nds`.
pub const NDS_SCHEMA_VERSION: u16 = 1;

/// Active display ARM7 cycles per scanline (`256 dots × 6 = 1536` ARM7 cycles; `3072` ARM9 cycles).
const ACTIVE_ARM7_CYCLES: u32 = 1_536;
/// Coarse dual-CPU execution quantum in ARM7 cycles (`64` ARM7 = `128` ARM9 cycles).
const QUANTUM_ARM7_CYCLES: u32 = 64;

/// Exact raw byte length of the `TCM_WRAM` SaveState section (`144 KiB`).
const TCM_WRAM_SECTION_BYTES: usize = ITCM_BYTES + DTCM_BYTES + SH_WRAM_BYTES + ARM7_WRAM_BYTES;
/// Exact raw byte length of the `VRAM` SaveState section (`9B + 656 KiB + 2 KiB + 2 KiB`).
const VRAM_SECTION_BYTES: usize =
    VRAM_BANK_COUNT + VRAM_TOTAL_BYTES + PALETTE_RAM_BYTES + OAM_BYTES;

/// Serializable scheduler, timing, input latch, and resampler snapshot (`SCHEDULER` section).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NdsSchedulerState {
    pub config: NdsConfig,
    pub frame_number: u64,
    pub scanline: u16,
    pub line_arm7_cycle: u32,
    pub in_hblank: bool,
    pub arm7_total_cycles: u64,
    pub arm9_cycle_overshoot: u32,
    pub arm7_cycle_overshoot: u32,
    pub frame_begun: bool,
    pub frame_complete: bool,
    pub keyinput: u16,
    pub extkeyin: u16,
    pub pen_down: bool,
    pub touch_x: u16,
    pub touch_y: u16,
    pub mic_level: u8,
    pub mic_flags: u8,
    pub mic_lfsr: u16,
    pub lid_closed: bool,
    pub resampler: DrcResamplerSnapshot,
    pub pending_audio_samples: Vec<f32>,
}

/// Zero-allocation wrapper counting stereo output frames written by `DrcResampler`.
struct CountingAudioSink<'a> {
    inner: &'a mut dyn AudioSink,
    frames_written: u32,
}

impl AudioSink for CountingAudioSink<'_> {
    #[inline]
    fn sample_rate_hz(&self) -> u32 {
        self.inner.sample_rate_hz()
    }

    #[inline]
    fn push_stereo_f32(&mut self, interleaved: &[f32]) {
        self.frames_written = self
            .frames_written
            .saturating_add((interleaved.len() / 2) as u32);
        self.inner.push_stereo_f32(interleaved);
    }

    #[inline]
    fn buffer_fill_ratio(&self) -> f32 {
        self.inner.buffer_fill_ratio()
    }
}

/// Complete clean-room Nintendo DS system engine implementing [`Machine`] and [`DebugInspector`].
pub struct NdsMachine {
    pub(crate) config: NdsConfig,
    pub(crate) arm9: Arm946Es,
    pub(crate) arm7: Arm7Tdmi,
    pub(crate) bus: NdsBus,
    resampler: DrcResampler,
    save_storage: Option<Box<dyn BlockStorage>>,
    pub(crate) frame_number: u64,
    arm9_cycle_overshoot: u32,
    arm7_cycle_overshoot: u32,
    pub(crate) last_gpu_cmd_count: u32,
    pub(crate) last_gpu_cmd_bytes: u32,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for NdsMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl NdsMachine {
    /// Creates a new NDS machine with default configuration (1× 3D scale, clean-room HLE BIOS).
    pub fn new() -> Self {
        Self::with_config(NdsConfig::default())
    }

    /// Creates a new NDS machine with explicit [`NdsConfig`].
    pub fn with_config(config: NdsConfig) -> Self {
        let mut machine = Self {
            config,
            arm9: Arm946Es::new(),
            arm7: Arm7Tdmi::new(),
            bus: NdsBus::new(),
            resampler: DrcResampler::new(DrcConfig::new(
                NDS_AUDIO_SAMPLE_RATE_HZ_EXACT,
                CANONICAL_SAMPLE_RATE_HZ as f64,
            )),
            save_storage: None,
            frame_number: 0,
            arm9_cycle_overshoot: 0,
            arm7_cycle_overshoot: 0,
            last_gpu_cmd_count: 0,
            last_gpu_cmd_bytes: 0,
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };
        machine.reset(ResetKind::Hard);
        machine
    }

    #[inline]
    pub const fn config(&self) -> NdsConfig {
        self.config
    }

    #[inline]
    pub const fn arm9(&self) -> &Arm946Es {
        &self.arm9
    }

    #[inline]
    pub fn arm9_mut(&mut self) -> &mut Arm946Es {
        &mut self.arm9
    }

    #[inline]
    pub const fn arm7(&self) -> &Arm7Tdmi {
        &self.arm7
    }

    #[inline]
    pub fn arm7_mut(&mut self) -> &mut Arm7Tdmi {
        &mut self.arm7
    }

    #[inline]
    pub const fn bus(&self) -> &NdsBus {
        &self.bus
    }

    #[inline]
    pub fn bus_mut(&mut self) -> &mut NdsBus {
        &mut self.bus
    }

    /// Updates internal hardware 3D resolution scale (`1..=4`).
    #[inline]
    pub fn set_internal_3d_scale(&mut self, scale: u8) {
        self.config.internal_3d_scale = clamp_3d_scale(scale);
    }

    /// Enables or disables NDS LCD gamma/color correction LUT.
    #[inline]
    pub fn set_lcd_color_correction(&mut self, enabled: bool) {
        self.config.lcd_color_correction = enabled;
    }

    /// Enables or disables user Top/Bottom screen swap.
    #[inline]
    pub fn set_swap_screens(&mut self, swapped: bool) {
        self.config.swap_screens = swapped;
    }

    /// Sets debug visible layer mask (`layer_mask::BG0..OBJ`) for Engine A (`false`) or B (`true`).
    #[inline]
    pub fn set_ppu_layer_mask(&mut self, engine_b: bool, mask: u8) {
        if engine_b {
            self.bus.ppu2d.engine_b.set_debug_layer_mask(mask);
        } else {
            self.bus.ppu2d.engine_a.set_debug_layer_mask(mask);
        }
    }

    /// Returns debug visible layer mask (`layer_mask::BG0..OBJ`) for Engine A (`false`) or B (`true`).
    #[inline]
    pub const fn ppu_layer_mask(&self, engine_b: bool) -> u8 {
        if engine_b {
            self.bus.ppu2d.engine_b.debug_layer_mask()
        } else {
            self.bus.ppu2d.engine_a.debug_layer_mask()
        }
    }

    /// Convenience helper to mount raw `.nds`/`.srl`/`.ids` ROM bytes into Slot 0.
    pub fn load_rom_bytes(&mut self, bytes: Vec<u8>) -> Result<(), CoreError> {
        self.mount_media(
            media_slots::GAME_CARD,
            Box::new(MemoryBlockStorage::new_read_only(bytes)),
        )
    }

    /// Injects an async 1-frame-delayed host GPU `DISPCAPCNT` readback (`RGBA8888`, native `1×`
    /// or `2×–4×` upscaled) into VRAM Bank `0..=3` (`A..D`) without stalling `run_frame()`.
    pub fn set_readback_framebuffer(&mut self, rtt_id: u32, rgba: &[u8]) {
        let bank_idx = rtt_id as usize;
        if bank_idx >= 4 || rgba.len() < 4 {
            return;
        }
        let native_pixels = (NDS_SCREEN_WIDTH as usize) * (NDS_SCREEN_HEIGHT as usize);
        let native_bytes = native_pixels * 4;
        let write_off = if self.bus.ppu2d.last_capture.bank as usize == bank_idx {
            self.bus.ppu2d.last_capture.write_offset_bytes as usize
        } else {
            0
        };

        let mut rgb555 = Vec::with_capacity(native_pixels);
        if rgba.len() == native_bytes {
            for px in rgba.chunks_exact(4) {
                rgb555.push(rgba8888_to_nds_rgb555(px));
            }
        } else {
            // Check integer upscaled scale factor s in 2..=4 (`s² * 256 * 192 * 4`).
            let mut downsampled = false;
            for s in 2usize..=4 {
                if rgba.len() == native_bytes * s * s {
                    let src_w = (NDS_SCREEN_WIDTH as usize) * s;
                    for y in 0..NDS_SCREEN_HEIGHT as usize {
                        let sy = y * s;
                        for x in 0..NDS_SCREEN_WIDTH as usize {
                            let sx = x * s;
                            let idx = (sy * src_w + sx) * 4;
                            rgb555.push(rgba8888_to_nds_rgb555(&rgba[idx..idx + 4]));
                        }
                    }
                    downsampled = true;
                    break;
                }
            }
            if !downsampled {
                let count = (rgba.len() / 4).min(native_pixels);
                for px in rgba[..count * 4].chunks_exact(4) {
                    rgb555.push(rgba8888_to_nds_rgb555(px));
                }
            }
        }

        self.bus
            .vram
            .inject_capture_readback(bank_idx, write_off, &rgb555);
    }

    /// Exports raw bytes for a writable media slot (Slot 1 = SPI Save Backup `.sav`).
    pub fn export_media_bytes(&mut self, slot_id: u8) -> Vec<u8> {
        if slot_id != media_slots::SAVE_BACKUP {
            return Vec::new();
        }
        self.bus
            .cart
            .as_ref()
            .map_or_else(Vec::new, NdsCartridge::export_save)
    }

    /// Unmounts and clears an optional BYO BIOS/firmware slot, reverting cleanly to HLE.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::BIOS7 => {
                self.bus.bios7 = None;
                self.arm7.invalidate_all();
            }
            firmware_ids::BIOS9 => {
                self.bus.bios9 = None;
                self.arm9.invalidate_all();
            }
            firmware_ids::FIRMWARE => {
                self.bus.byo_firmware = None;
                self.bus.firmware_spi = FirmwareSpi::new_virtual();
            }
            other => {
                return Err(CoreError::InvalidState(format!(
                    "unknown NDS firmware slot '{other}'"
                )));
            }
        }
        Ok(())
    }

    // ---- Clean-Room Direct-Boot Loader ----

    fn boot_loaded_cartridge(&mut self) {
        let Some(mut cart) = self.bus.cart.take() else {
            self.arm9.reset();
            self.arm7.reset();
            self.arm9.set_halted(true);
            self.arm7.set_halted(true);
            self.bus.cp15_shadow = self.arm9.cp15().clone();
            return;
        };

        let hdr = cart.header().clone();
        let chip_id = cart.chip_id();

        // Configure ARM946E-S CP15 direct-boot defaults before loading binaries into RAM/TCM.
        self.arm9.reset();
        let direct_cp15 = Cp15::new_nds_direct_boot();
        *self.arm9.cp15_mut() = direct_cp15.clone();
        self.bus.cp15_shadow = direct_cp15;

        self.arm7.reset();
        self.bus.wramcnt = 3; // All 32 KiB Shared WRAM routed to ARM7 on direct boot
        self.bus.postflg9 = 1;
        self.bus.postflg7 = 1;

        // Stream ARM9 binary into target address in 16 KiB chunks (zero large allocations).
        let mut chunk = [0u8; 16 * 1024];
        {
            let mut rem = hdr.arm9_size as usize;
            let mut rom_off = u64::from(hdr.arm9_rom_offset);
            let mut dst_addr = hdr.arm9_ram_addr;
            while rem > 0 {
                let n = rem.min(chunk.len());
                if cart.read_rom_bytes(rom_off, &mut chunk[..n]).is_err() {
                    break;
                }
                for &b in &chunk[..n] {
                    let _ = self.bus.arm9_write8(dst_addr, b);
                    dst_addr = dst_addr.wrapping_add(1);
                }
                rom_off += n as u64;
                rem -= n;
            }
        }

        // Stream ARM7 binary into target address (Main RAM / ARM7 WRAM / Shared WRAM).
        {
            let mut rem = hdr.arm7_size as usize;
            let mut rom_off = u64::from(hdr.arm7_rom_offset);
            let mut dst_addr = hdr.arm7_ram_addr;
            while rem > 0 {
                let n = rem.min(chunk.len());
                if cart.read_rom_bytes(rom_off, &mut chunk[..n]).is_err() {
                    break;
                }
                for &b in &chunk[..n] {
                    let _ = self.bus.arm7_write8(dst_addr, b);
                    dst_addr = dst_addr.wrapping_add(1);
                }
                rom_off += n as u64;
                rem -= n;
            }
        }

        // Write documented NDS boot header mirrors into Main RAM (`0x027F_F800`, `0x027F_FC00`,
        // `0x027F_FC80` User Settings, and `0x027F_FE00` ROM header copy).
        let mut raw_hdr = [0u8; 0x170];
        let _ = cart.read_rom_bytes(0, &mut raw_hdr);
        self.bus.cart = Some(cart);

        // `0x027F_F800` & `0x027F_FC00` boot metadata blocks
        for base in [0x003F_F800usize, 0x003F_FC00usize] {
            self.bus.write_main_ram_u32_both_smc(base, chip_id);
            self.bus.write_main_ram_u32_both_smc(base + 0x04, chip_id);
            let crcs = u32::from(hdr.header_crc16) | (u32::from(hdr.secure_area_crc) << 16);
            self.bus.write_main_ram_u32_both_smc(base + 0x08, crcs);
        }
        // Boot indicators (`1` = normal Gamecard boot)
        self.bus.main_ram[0x003F_F864..0x003F_F866].copy_from_slice(&1u16.to_le_bytes());
        self.bus.main_ram[0x003F_FC40..0x003F_FC42].copy_from_slice(&1u16.to_le_bytes());

        // Copy active Firmware User Settings (`0x74` bytes) to `0x027F_FC80`
        let fw_data = self.bus.firmware_spi.data();
        if fw_data.len() >= FIRMWARE_USER_SETTINGS_0 + 0x74 {
            self.bus.main_ram[0x003F_FC80..0x003F_FC80 + 0x74].copy_from_slice(
                &fw_data[FIRMWARE_USER_SETTINGS_0..FIRMWARE_USER_SETTINGS_0 + 0x74],
            );
        }

        // Copy `0x170`-byte cartridge header to `0x027F_FE00`
        self.bus.main_ram[0x003F_FE00..0x003F_FE00 + 0x170].copy_from_slice(&raw_hdr);

        // Initialize ARM946E-S registers & DTCM stack pointers
        self.arm9.set_cpsr(Mode::System.bits());
        self.arm9
            .set_banked_sp_lr(Mode::Supervisor, [0x027C_3FC0, 0]);
        self.arm9.set_banked_sp_lr(Mode::Irq, [0x027C_3FA0, 0]);
        self.arm9
            .set_banked_sp_lr(Mode::System, [0x027C_3EC0, hdr.arm9_entry]);
        self.arm9.set_reg(12, hdr.arm9_entry);
        self.arm9.set_lr(hdr.arm9_entry);
        if (hdr.arm9_entry & 1) != 0 {
            self.arm9.set_thumb(true);
            self.arm9.set_pc(hdr.arm9_entry & !1);
        } else {
            self.arm9.set_thumb(false);
            self.arm9.set_pc(hdr.arm9_entry & !3);
        }

        // Initialize ARM7TDMI registers & ARM7 Private WRAM stack pointers
        self.arm7.set_cpsr(Mode::System.bits());
        self.arm7
            .set_banked_sp_lr(Mode::Supervisor, [0x0380_FFC0, 0]);
        self.arm7.set_banked_sp_lr(Mode::Irq, [0x0380_FF80, 0]);
        self.arm7
            .set_banked_sp_lr(Mode::System, [0x0380_FD80, hdr.arm7_entry]);
        self.arm7.set_reg(12, hdr.arm7_entry);
        self.arm7.set_lr(hdr.arm7_entry);
        if (hdr.arm7_entry & 1) != 0 {
            self.arm7.set_thumb(true);
            self.arm7.set_pc(hdr.arm7_entry & !1);
        } else {
            self.arm7.set_thumb(false);
            self.arm7.set_pc(hdr.arm7_entry & !3);
        }

        self.arm9.invalidate_all();
        self.arm7.invalidate_all();
        self.bus.fastmem.dirty_bitset_mut().mark_all_dirty();
        self.bus.arm9_smc_pages = [0; 16];
        self.bus.arm7_smc_pages = [0; 16];
        self.bus.arm9_smc_any = false;
        self.bus.arm7_smc_any = false;
        self.bus.arm9_full_icache_dirty = false;
        self.bus.arm7_full_icache_dirty = false;
    }

    // ---- Dual-CPU SMC, IntrWait, IRQ, and Coarse Quantum Scheduler ----

    #[inline(always)]
    fn flush_smc_invalidations(&mut self) {
        if self.bus.arm9_full_icache_dirty {
            self.arm9.invalidate_all();
            self.bus.arm9_full_icache_dirty = false;
            self.bus.arm9_smc_any = false;
            self.bus.arm9_smc_pages = [0; 16];
        } else if self.bus.arm9_smc_any {
            for (word_idx, word) in self.bus.arm9_smc_pages.iter_mut().enumerate() {
                let mut w = *word;
                if w == 0 {
                    continue;
                }
                *word = 0;
                let base_page = word_idx << 6;
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let page_off = ((base_page + tz) as u32) << PAGE_SHIFT;
                    self.arm9.invalidate_page(0x0200_0000 | page_off);
                    self.arm9.invalidate_page(0x0240_0000 | page_off);
                }
            }
            self.bus.arm9_smc_any = false;
        }

        if self.bus.arm7_full_icache_dirty {
            self.arm7.invalidate_all();
            self.bus.arm7_full_icache_dirty = false;
            self.bus.arm7_smc_any = false;
            self.bus.arm7_smc_pages = [0; 16];
        } else if self.bus.arm7_smc_any {
            for (word_idx, word) in self.bus.arm7_smc_pages.iter_mut().enumerate() {
                let mut w = *word;
                if w == 0 {
                    continue;
                }
                *word = 0;
                let base_page = word_idx << 6;
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let page_off = ((base_page + tz) as u32) << PAGE_SHIFT;
                    self.arm7.invalidate_page(0x0200_0000 | page_off);
                    self.arm7.invalidate_page(0x0240_0000 | page_off);
                }
            }
            self.bus.arm7_smc_any = false;
        }
    }

    #[inline(always)]
    fn sync_cpu_interrupts_and_intrwait(&mut self) {
        // Resolve HLE IntrWait / VBlankIntrWait completion when CPU is outside IRQ mode.
        if self.bus.arm9_intr_wait_mask != 0 && self.arm9.mode() != Mode::Irq {
            let mask = self.bus.arm9_intr_wait_mask;
            let intr_check = self.bus.read_intr_check(false);
            let handler = self.bus.read_irq_handler_ptr(false);
            if (intr_check & mask) != 0 {
                self.bus.write_intr_check(false, intr_check & !mask);
                self.bus.arm9_intr_wait_mask = 0;
                self.arm9.set_halted(false);
            } else if handler == 0 && (self.bus.if9 & mask) != 0 {
                self.bus.if9 &= !mask;
                self.bus.sync_gx_fifo_irq();
                self.bus.arm9_intr_wait_mask = 0;
                self.arm9.set_halted(false);
            } else if !self.bus.arm9_irq_asserted() {
                self.arm9.set_halted(true);
            }
        }

        if self.bus.arm7_intr_wait_mask != 0 && self.arm7.mode() != Mode::Irq {
            let mask = self.bus.arm7_intr_wait_mask;
            let intr_check = self.bus.read_intr_check(true);
            let handler = self.bus.read_irq_handler_ptr(true);
            if (intr_check & mask) != 0 {
                self.bus.write_intr_check(true, intr_check & !mask);
                self.bus.arm7_intr_wait_mask = 0;
                self.arm7.set_halted(false);
            } else if handler == 0 && (self.bus.if7 & mask) != 0 {
                self.bus.if7 &= !mask;
                self.bus.arm7_intr_wait_mask = 0;
                self.arm7.set_halted(false);
            } else if !self.bus.arm7_irq_asserted() {
                self.arm7.set_halted(true);
            }
        }

        // Hardware Halt / WFI wakes whenever `(IE & IF) != 0`, even if `IME == 0`.
        if self.bus.arm9_irq_pending() {
            self.arm9.set_halted(false);
        }
        let irq9 = self.bus.arm9_irq_asserted();
        self.bus.arm9_irq_line_shadow = irq9;
        self.arm9.set_irq_line(irq9);

        if self.bus.arm7_irq_pending() {
            self.arm7.set_halted(false);
        }
        let irq7 = self.bus.arm7_irq_asserted();
        self.bus.arm7_irq_line_shadow = irq7;
        self.arm7.set_irq_line(irq7);
    }

    fn handle_soft_reset_requests(&mut self) {
        if self.bus.arm9_soft_reset_req {
            self.bus.arm9_soft_reset_req = false;
            let entry = self.bus.read_main_ram_u32(0x003F_FE24);
            if entry != 0 {
                self.arm9.set_cpsr(Mode::System.bits());
                self.arm9.set_sp(0x027C_3EC0);
                self.arm9.set_lr(entry);
                self.arm9.set_pc(entry & !3);
                self.arm9.set_halted(false);
            }
        }
        if self.bus.arm7_soft_reset_req {
            self.bus.arm7_soft_reset_req = false;
            let entry = self.bus.read_main_ram_u32(0x003F_FE34);
            if entry != 0 {
                self.arm7.set_cpsr(Mode::System.bits());
                self.arm7.set_sp(0x0380_FD80);
                self.arm7.set_lr(entry);
                self.arm7.set_pc(entry & !3);
                self.arm7.set_halted(false);
            }
        }
    }

    /// Runs both CPUs, timers, and audio across `arm7_budget` ARM7 cycles using coarse quantums
    /// and O(1) idle/halt skipping when both cores are halted. Returns `(arm7_cycles, approx_ops)`.
    fn run_dual_cpu_quantum_slice(&mut self, arm7_budget: u32) -> (u64, u64) {
        let mut remaining = arm7_budget;
        let mut executed_arm7 = 0u64;
        let mut approx_instrs = 0u64;

        while remaining > 0 {
            self.flush_smc_invalidations();
            self.sync_cpu_interrupts_and_intrwait();

            // O(1) Idle/Halt Event Skipping when BOTH CPUs are halted!
            if self.arm9.halted() && self.arm7.halted() {
                let skip = self.bus.next_idle_skip_arm7_cycles(remaining);
                self.arm9
                    .set_cycles(self.arm9.cycles().wrapping_add(u64::from(skip) * 2));
                self.arm7
                    .set_cycles(self.arm7.cycles().wrapping_add(u64::from(skip)));

                let irq9 = tick_timers(&mut self.bus.timers9, skip);
                if irq9 != 0 {
                    self.bus.if9 |= irq9;
                }
                let irq7 = tick_timers(&mut self.bus.timers7, skip);
                if irq7 != 0 {
                    self.bus.if7 |= irq7;
                }
                self.bus.step_audio(skip);
                self.bus.arm7_total_cycles =
                    self.bus.arm7_total_cycles.wrapping_add(u64::from(skip));
                self.bus.line_arm7_cycle = self.bus.line_arm7_cycle.saturating_add(skip);
                executed_arm7 += u64::from(skip);
                remaining -= skip;
                continue;
            }

            // Cap quantum to 64 ARM7 cycles (128 ARM9 cycles) or next timer overflow.
            let slice = self
                .bus
                .next_idle_skip_arm7_cycles(remaining.min(QUANTUM_ARM7_CYCLES));
            let mut actual_slice = slice;

            // 1. Run ARM9 (2 × ARM7 clock)
            let budget9 = slice.saturating_mul(2);
            let arm9_was_halted = self.arm9.halted();
            self.bus.ipc_sync_wakeup = false;
            if !arm9_was_halted {
                if self.arm9_cycle_overshoot >= budget9 {
                    self.arm9_cycle_overshoot -= budget9;
                } else {
                    let prev_overshoot9 = self.arm9_cycle_overshoot;
                    let run9 = budget9 - prev_overshoot9;
                    let mut ran9 = 0u32;
                    while ran9 < run9 && !self.arm9.halted() {
                        let irq9 = self.bus.arm9_irq_asserted();
                        self.bus.arm9_irq_line_shadow = irq9;
                        self.arm9.set_irq_line(irq9);
                        let mut view9 = Arm9BusView { bus: &mut self.bus };
                        ran9 = ran9.saturating_add(self.arm9.step_block(&mut view9, run9 - ran9));
                        if self.bus.ipc_sync_wakeup {
                            break;
                        }
                        let next_irq9 = self.bus.arm9_irq_asserted();
                        self.bus.arm9_irq_line_shadow = next_irq9;
                        self.arm9.set_irq_line(next_irq9);
                        if self.arm9.halted()
                            && self.bus.arm9_intr_wait_mask == 0
                            && self.bus.arm9_irq_pending()
                        {
                            self.arm9.set_halted(false);
                        }
                    }
                    let arm9_yielded = self.bus.ipc_sync_wakeup;
                    self.bus.ipc_sync_wakeup = false;
                    if !arm9_yielded && self.arm9.halted() && ran9 < run9 {
                        let idle = run9 - ran9;
                        self.arm9
                            .set_cycles(self.arm9.cycles().wrapping_add(u64::from(idle)));
                        ran9 = run9;
                    }
                    let total9 = prev_overshoot9.saturating_add(ran9);
                    if arm9_yielded && total9 < budget9 {
                        if total9 >= 2 {
                            actual_slice = (total9 / 2).min(slice);
                            self.arm9_cycle_overshoot = total9 - actual_slice * 2;
                        } else {
                            actual_slice = 1;
                            self.arm9_cycle_overshoot = 0;
                        }
                    } else {
                        self.arm9_cycle_overshoot = total9.saturating_sub(budget9);
                    }
                    approx_instrs += u64::from((ran9 >> 1).max(1));
                }
            } else {
                self.arm9_cycle_overshoot = 0;
            }

            // Propagate any ARM9 -> ARM7 SMC writes or IPC IRQ immediately before ARM7 runs!
            self.flush_smc_invalidations();
            if self.bus.arm7_irq_pending() {
                self.arm7.set_halted(false);
            }
            let irq7_pre = self.bus.arm7_irq_asserted();
            self.bus.arm7_irq_line_shadow = irq7_pre;
            self.arm7.set_irq_line(irq7_pre);

            // 2. Run ARM7 (1 × ARM7 clock)
            let mut step_arm7 = actual_slice;
            self.bus.ipc_sync_wakeup = false;
            if !self.arm7.halted() {
                if self.arm7_cycle_overshoot >= actual_slice {
                    self.arm7_cycle_overshoot -= actual_slice;
                } else {
                    let prev_overshoot7 = self.arm7_cycle_overshoot;
                    let run7 = actual_slice - prev_overshoot7;
                    let mut ran7 = 0u32;
                    while ran7 < run7 && !self.arm7.halted() {
                        let irq7 = self.bus.arm7_irq_asserted();
                        self.bus.arm7_irq_line_shadow = irq7;
                        self.arm7.set_irq_line(irq7);
                        let mut view7 = Arm7BusView { bus: &mut self.bus };
                        ran7 = ran7.saturating_add(self.arm7.step_block(&mut view7, run7 - ran7));
                        if self.bus.arm7_halt_req {
                            self.bus.arm7_halt_req = false;
                            self.arm7.set_halted(true);
                        }
                        if self.bus.ipc_sync_wakeup {
                            break;
                        }
                        let next_irq7 = self.bus.arm7_irq_asserted();
                        self.bus.arm7_irq_line_shadow = next_irq7;
                        self.arm7.set_irq_line(next_irq7);
                        if self.arm7.halted()
                            && self.bus.arm7_intr_wait_mask == 0
                            && self.bus.arm7_irq_pending()
                        {
                            self.arm7.set_halted(false);
                        }
                    }
                    let arm7_yielded = self.bus.ipc_sync_wakeup;
                    self.bus.ipc_sync_wakeup = false;
                    if !arm7_yielded && self.arm7.halted() && ran7 < run7 {
                        let idle = run7 - ran7;
                        self.arm7
                            .set_cycles(self.arm7.cycles().wrapping_add(u64::from(idle)));
                        ran7 = run7;
                    }
                    let total7 = prev_overshoot7.saturating_add(ran7);
                    if arm7_yielded && total7 < actual_slice {
                        step_arm7 = total7.max(1);
                        self.arm7_cycle_overshoot = 0;
                    } else {
                        self.arm7_cycle_overshoot = total7.saturating_sub(actual_slice);
                    }
                    approx_instrs += u64::from((ran7 >> 1).max(1));
                }
            } else {
                self.arm7
                    .set_cycles(self.arm7.cycles().wrapping_add(u64::from(actual_slice)));
                self.arm7_cycle_overshoot = 0;
            }

            // Reconcile ARM9 clock with `step_arm7`: halted ARM9 advances by exact committed
            // `step_arm7 * 2`; active ARM9 that already ran `actual_slice` ahead of an early
            // ARM7 IPC yield banks the unused ARM9 cycles into `arm9_cycle_overshoot`.
            if arm9_was_halted {
                self.arm9
                    .set_cycles(self.arm9.cycles().wrapping_add(u64::from(step_arm7) * 2));
            } else if step_arm7 < actual_slice {
                self.arm9_cycle_overshoot = self
                    .arm9_cycle_overshoot
                    .saturating_add((actual_slice - step_arm7).saturating_mul(2));
            }

            self.handle_soft_reset_requests();

            // 3. Advance Timers (33.51 MHz) & 16-channel ARM7 Audio
            let irq9 = tick_timers(&mut self.bus.timers9, step_arm7);
            if irq9 != 0 {
                self.bus.if9 |= irq9;
            }
            let irq7 = tick_timers(&mut self.bus.timers7, step_arm7);
            if irq7 != 0 {
                self.bus.if7 |= irq7;
            }
            self.bus.step_audio(step_arm7);

            self.bus.arm7_total_cycles = self
                .bus
                .arm7_total_cycles
                .wrapping_add(u64::from(step_arm7));
            self.bus.line_arm7_cycle = self.bus.line_arm7_cycle.saturating_add(step_arm7);
            executed_arm7 += u64::from(step_arm7);
            remaining -= step_arm7;
        }

        (executed_arm7, approx_instrs)
    }

    /// Latches scanline-0 PPU/capture state once per frame and rasterizes software 3D when
    /// needed for headless display or `DISPCAPCNT` VRAM capture (both CLI and Web!).
    #[inline]
    fn begin_frame_if_needed(&mut self, present_video: bool, use_sw_3d: bool) {
        if self.bus.scanline == 0 && !self.bus.frame_begun {
            self.bus.ppu2d.begin_frame();
            self.bus.frame_begun = true;
            let bg0_is_3d = (self.bus.ppu2d.engine_a.dispcnt & (1 << 3)) != 0;
            let cap = self.bus.ppu2d.active_capture;
            let need_display_3d = use_sw_3d && present_video && bg0_is_3d;
            let need_capture_3d =
                cap.active && cap.capture_mode != 1 && (bg0_is_3d || cap.source_a_3d_only);
            if need_display_3d || need_capture_3d {
                self.bus.gx3d.render_software_3d(&self.bus.vram);
            }
        }
    }

    /// Triggers HBlank start at dot 256 (`line_arm7_cycle == 1536`): renders visible scanline
    /// (2D Engine A + Engine B + optional software 3D composite), runs HBlank DMA, raises HBlank IRQs.
    fn on_hblank_start(&mut self, present_video: bool, use_sw_3d: bool) {
        self.bus.in_hblank = true;
        let y = self.bus.scanline;

        if y < NDS_VISIBLE_SCANLINES {
            let cap = self.bus.ppu2d.active_capture;
            if present_video || cap.active {
                let bg0_is_3d = (self.bus.ppu2d.engine_a.dispcnt & (1 << 3)) != 0;
                let need_display_3d = use_sw_3d && bg0_is_3d;
                let need_capture_3d =
                    cap.active && cap.capture_mode != 1 && (bg0_is_3d || cap.source_a_3d_only);
                let line_3d = if need_display_3d || need_capture_3d {
                    self.bus.gx3d.software_scanline(y)
                } else {
                    None
                };
                let line_3d_display = if need_display_3d { line_3d } else { None };
                let line_3d_capture = if need_capture_3d { line_3d } else { None };
                self.bus.ppu2d.render_scanline(
                    y,
                    &mut self.bus.vram,
                    &self.config,
                    line_3d_display,
                    line_3d_capture,
                );
            } else {
                self.bus.ppu2d.step_affine_only();
            }
            // ARM9 HBlank DMA (timing mode 2)
            self.bus.trigger_arm9_dma_timing(2);
        }

        if (self.bus.dispstat9 & (1 << 4)) != 0 {
            self.bus.if9 |= irq_bits::HBLANK;
        }
        if (self.bus.dispstat7 & (1 << 4)) != 0 {
            self.bus.if7 |= irq_bits::HBLANK;
        }
    }

    /// Advances to the next scanline at dot 355 (`line_arm7_cycle == 2130`), handling VBlank,
    /// VCount match, GX `SWAP_BUFFERS` + `WGP1` emission, and Wi-Fi microsecond ticks.
    fn on_scanline_end(&mut self, gpu_commands: Option<&mut GpuCommandBuffer>) {
        self.bus.in_hblank = false;
        self.bus.line_arm7_cycle = 0;

        // Tick Wi-Fi microsecond timer (~63.55 us per scanline)
        self.bus.wifi.tick_us(64);
        if self.bus.wifi.pending_irq() {
            self.bus.if7 |= irq_bits::WIFI;
        }

        self.bus.scanline += 1;
        if self.bus.scanline >= NDS_SCANLINES_PER_FRAME {
            self.bus.scanline = 0;
            self.bus.frame_complete = true;
            self.bus.frame_begun = false;
        }

        let y = self.bus.scanline;

        // VCount match IRQ checks (9-bit LYC: bits 8..15 + bit 7 as bit 8)
        let lyc9 = ((self.bus.dispstat9 >> 8) & 0xFF) | (((self.bus.dispstat9 >> 7) & 1) << 8);
        if y == lyc9 && (self.bus.dispstat9 & (1 << 5)) != 0 {
            self.bus.if9 |= irq_bits::VCOUNT;
        }
        let lyc7 = ((self.bus.dispstat7 >> 8) & 0xFF) | (((self.bus.dispstat7 >> 7) & 1) << 8);
        if y == lyc7 && (self.bus.dispstat7 & (1 << 5)) != 0 {
            self.bus.if7 |= irq_bits::VCOUNT;
        }

        // VBlank start at scanline 192
        if y == NDS_VISIBLE_SCANLINES {
            self.bus.ppu2d.end_frame();
            self.bus.gx3d.commit_swap_buffers();

            if let Some(gpu_buf) = gpu_commands {
                if self.bus.ppu2d.engine_a_bg0_3d_active() {
                    let dispcap = if self.bus.ppu2d.last_capture.active {
                        Some(self.bus.ppu2d.last_capture)
                    } else {
                        None
                    };
                    let target_display_id = if self.bus.ppu2d.engine_a_is_top(&self.config) {
                        0
                    } else {
                        1
                    };
                    self.bus.gx3d.emit_gpu_commands(
                        gpu_buf,
                        &self.bus.vram,
                        self.config.clamped_3d_scale(),
                        dispcap,
                        target_display_id,
                    );
                    self.last_gpu_cmd_count = gpu_buf.command_count();
                    self.last_gpu_cmd_bytes = if gpu_buf.is_empty() {
                        0
                    } else {
                        gpu_buf.len() as u32
                    };
                } else {
                    gpu_buf.clear();
                    self.last_gpu_cmd_count = 0;
                    self.last_gpu_cmd_bytes = 0;
                }
            } else {
                self.last_gpu_cmd_count = 0;
                self.last_gpu_cmd_bytes = 0;
            }

            if (self.bus.dispstat9 & (1 << 3)) != 0 {
                self.bus.if9 |= irq_bits::VBLANK;
            }
            if (self.bus.dispstat7 & (1 << 3)) != 0 {
                self.bus.if7 |= irq_bits::VBLANK;
            }

            // VBlank DMA (timing mode 1 on both ARM9 & ARM7)
            self.bus.trigger_arm9_dma_timing(1);
            self.bus.trigger_arm7_dma_timing(1);
        }
    }

    /// Resamples accumulated 32,768 Hz ARM7 stereo audio through the 16-tap+ SIMD Sinc DRC resampler.
    fn flush_audio(&mut self, sink: &mut dyn AudioSink, drc_fill_ratio: f32) -> u32 {
        let raw_rate = sink.sample_rate_hz();
        let host_rate = f64::from(if raw_rate == 0 {
            CANONICAL_SAMPLE_RATE_HZ
        } else {
            raw_rate.max(8000)
        });
        self.resampler
            .set_rates(NDS_AUDIO_SAMPLE_RATE_HZ_EXACT, host_rate);
        self.resampler.update_drc(drc_fill_ratio);

        let mut counting = CountingAudioSink {
            inner: sink,
            frames_written: 0,
        };
        self.resampler
            .push_stereo_slice(&self.bus.audio_samples, &mut counting);
        self.bus.audio_samples.clear();
        counting.frames_written
    }

    fn finalize_frame(&mut self, ctx: &mut FrameContext<'_>) -> u32 {
        if ctx.present_video {
            self.bus.ppu2d.present(ctx.video, &self.config);
        }
        self.bus.rtc.tick_frame();
        let audio_frames = self.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);
        self.bus.frame_complete = false;
        audio_frames
    }

    // ---- Breakpoint Helpers (Tier 2 Debug Stepping Only) ----

    fn check_exec_breakpoint(&self, cpu_id: u8) -> Option<u32> {
        let pc = if cpu_id == 0 {
            self.arm9.pc()
        } else {
            self.arm7.pc()
        };
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == cpu_id
                    && bp.kind == BreakpointKind::Execute
                    && bp.addr == pc
            })
            .map(|bp| bp.id)
    }

    fn check_mem_breakpoint(&self, cpu_id: u8, addr: u32, is_write: bool) -> Option<u32> {
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.cpu_id == cpu_id
                    && bp.addr == addr
                    && match bp.kind {
                        BreakpointKind::Read => !is_write,
                        BreakpointKind::Write => is_write,
                        BreakpointKind::ReadWrite => true,
                        BreakpointKind::Execute => false,
                    }
            })
            .map(|bp| bp.id)
    }

    fn has_dirty_save(&self) -> bool {
        self.bus
            .cart
            .as_ref()
            .is_some_and(|c| c.spi_backup().is_dirty())
    }
}

impl Machine for NdsMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        &NDS_DESCRIPTOR
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.bus.reset(hard);
        if hard {
            self.frame_number = 0;
            self.resampler.reset();
        }
        self.arm9_cycle_overshoot = 0;
        self.arm7_cycle_overshoot = 0;
        self.last_gpu_cmd_count = 0;
        self.last_gpu_cmd_bytes = 0;
        self.boot_loaded_cartridge();
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.bus.update_input(ctx.input);
        self.bus.frame_complete = false;

        let use_sw_3d = ctx.gpu_commands.is_none();
        let mut total_arm7_cycles = 0u64;
        let mut total_instrs = 0u64;

        // Run scanlines until frame boundary (`scanline` wraps 262 -> 0).
        while !self.bus.frame_complete {
            self.begin_frame_if_needed(ctx.present_video, use_sw_3d);

            // Phase 1: Active Display (`line_arm7_cycle` 0 -> 1536)
            if self.bus.line_arm7_cycle < ACTIVE_ARM7_CYCLES {
                let rem = ACTIVE_ARM7_CYCLES - self.bus.line_arm7_cycle;
                let (cyc, ins) = self.run_dual_cpu_quantum_slice(rem);
                total_arm7_cycles += cyc;
                total_instrs += ins;
                self.on_hblank_start(ctx.present_video, use_sw_3d);
            }

            // Phase 2: HBlank (`line_arm7_cycle` 1536 -> 2130)
            if self.bus.line_arm7_cycle < NDS_ARM7_CYCLES_PER_SCANLINE {
                let rem = NDS_ARM7_CYCLES_PER_SCANLINE - self.bus.line_arm7_cycle;
                let (cyc, ins) = self.run_dual_cpu_quantum_slice(rem);
                total_arm7_cycles += cyc;
                total_instrs += ins;
            }

            self.on_scanline_end(ctx.gpu_commands.as_deref_mut());
        }

        let audio_frames = self.finalize_frame(ctx);
        let gpu_command_bytes =
            ctx.gpu_commands
                .as_ref()
                .map_or(0, |b| if b.is_empty() { 0 } else { b.len() as u32 });

        Ok(FrameStats {
            cycles_executed: total_arm7_cycles * 2, // ARM9 master cycles
            instructions_executed: total_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes,
            video_updated: ctx.present_video,
            persistent_dirty: self.has_dirty_save(),
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.bus.update_input(ctx.input);
        let has_bp = self.breakpoints.iter().any(|bp| bp.enabled);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;

        let use_sw_3d = ctx.gpu_commands.is_none();
        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut frame_completed = false;
        let mut hit_bp = None;

        while cycles < max_cycles {
            self.begin_frame_if_needed(ctx.present_video, use_sw_3d);

            if !has_bp {
                let target_end = if self.bus.line_arm7_cycle < ACTIVE_ARM7_CYCLES {
                    ACTIVE_ARM7_CYCLES
                } else {
                    NDS_ARM7_CYCLES_PER_SCANLINE
                };
                let step = (max_cycles - cycles).min(target_end - self.bus.line_arm7_cycle);
                let (cyc, ins) = self.run_dual_cpu_quantum_slice(step);
                cycles = cycles.saturating_add(cyc as u32);
                instrs = instrs.saturating_add(ins as u32);
            } else {
                self.flush_smc_invalidations();
                self.sync_cpu_interrupts_and_intrwait();
                self.bus.last_mem_access = None;

                let c9 = {
                    let mut view9 = Arm9BusView { bus: &mut self.bus };
                    self.arm9.step(&mut view9)
                };
                if has_mem_bp {
                    if let Some((cid, addr, _, is_w)) = self.bus.last_mem_access {
                        if let Some(id) = self.check_mem_breakpoint(cid, addr, is_w) {
                            hit_bp = Some(id);
                        }
                    }
                }
                let arm7_step = (c9.div_ceil(2)).max(1);
                self.bus.last_mem_access = None;
                let mut a7_ran = 0u32;
                while a7_ran < arm7_step {
                    if self.bus.arm7_irq_pending() {
                        self.arm7.set_halted(false);
                    }
                    let irq7 = self.bus.arm7_irq_asserted();
                    self.bus.arm7_irq_line_shadow = irq7;
                    self.arm7.set_irq_line(irq7);
                    let mut view7 = Arm7BusView { bus: &mut self.bus };
                    a7_ran += self.arm7.step(&mut view7);
                    if self.bus.arm7_halt_req {
                        self.bus.arm7_halt_req = false;
                        self.arm7.set_halted(true);
                        break;
                    }
                    if has_mem_bp && hit_bp.is_none() {
                        if let Some((cid, addr, _, is_w)) = self.bus.last_mem_access {
                            if let Some(id) = self.check_mem_breakpoint(cid, addr, is_w) {
                                hit_bp = Some(id);
                                break;
                            }
                        }
                    }
                }
                self.handle_soft_reset_requests();

                let irq9 = tick_timers(&mut self.bus.timers9, arm7_step);
                if irq9 != 0 {
                    self.bus.if9 |= irq9;
                }
                let irq7 = tick_timers(&mut self.bus.timers7, arm7_step);
                if irq7 != 0 {
                    self.bus.if7 |= irq7;
                }
                self.bus.step_audio(arm7_step);
                self.bus.arm7_total_cycles = self
                    .bus
                    .arm7_total_cycles
                    .wrapping_add(u64::from(arm7_step));
                self.bus.line_arm7_cycle = self.bus.line_arm7_cycle.saturating_add(arm7_step);
                cycles = cycles.saturating_add(arm7_step);
                instrs = instrs.saturating_add(1);
            }

            if !self.bus.in_hblank && self.bus.line_arm7_cycle >= ACTIVE_ARM7_CYCLES {
                self.on_hblank_start(ctx.present_video, use_sw_3d);
            }
            if self.bus.line_arm7_cycle >= NDS_ARM7_CYCLES_PER_SCANLINE {
                self.on_scanline_end(ctx.gpu_commands.as_deref_mut());
                if self.bus.frame_complete {
                    let _ = self.finalize_frame(ctx);
                    frame_completed = true;
                }
            }

            if hit_bp.is_none() && has_bp {
                hit_bp = self
                    .check_exec_breakpoint(0)
                    .or_else(|| self.check_exec_breakpoint(1));
            }
            if hit_bp.is_some() {
                break;
            }
        }

        self.bus.track_mem_access = false;
        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: instrs,
            frame_completed,
            hit_breakpoint: hit_bp,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.bus.update_input(ctx.input);
        self.flush_smc_invalidations();
        self.sync_cpu_interrupts_and_intrwait();

        let use_sw_3d = ctx.gpu_commands.is_none();
        self.begin_frame_if_needed(ctx.present_video, use_sw_3d);

        if let Some(p) = probe {
            let snap = {
                let view9 = crate::bus::Arm9PeekBus { bus: &self.bus };
                self.arm9.trace_snapshot(&view9)
            };
            let rec = CpuTraceRecord {
                cpu_id: 0,
                cycle: snap.cycles,
                pc: snap.pc,
                opcode: snap.opcode,
                regs: snap.regs,
                flags: snap.cpsr,
            };
            p.on_cpu_trace(&rec);
        }

        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.bus.track_mem_access = has_mem_bp;
        self.bus.last_mem_access = None;

        let cyc9 = {
            let mut view9 = Arm9BusView { bus: &mut self.bus };
            self.arm9.step(&mut view9)
        };
        let mut hit_bp = if has_mem_bp {
            self.bus
                .last_mem_access
                .and_then(|(cid, addr, _, is_w)| self.check_mem_breakpoint(cid, addr, is_w))
        } else {
            None
        };

        let arm7_step = (cyc9.div_ceil(2)).max(1);
        self.bus.last_mem_access = None;
        if self.bus.arm7_irq_pending() {
            self.arm7.set_halted(false);
        }
        let irq7 = self.bus.arm7_irq_asserted();
        self.bus.arm7_irq_line_shadow = irq7;
        self.arm7.set_irq_line(irq7);
        {
            let mut view7 = Arm7BusView { bus: &mut self.bus };
            let _ = self.arm7.step(&mut view7);
            if self.bus.arm7_halt_req {
                self.bus.arm7_halt_req = false;
                self.arm7.set_halted(true);
            }
        }
        if hit_bp.is_none() && has_mem_bp {
            hit_bp = self
                .bus
                .last_mem_access
                .and_then(|(cid, addr, _, is_w)| self.check_mem_breakpoint(cid, addr, is_w));
        }
        self.bus.track_mem_access = false;
        self.handle_soft_reset_requests();

        let irq9 = tick_timers(&mut self.bus.timers9, arm7_step);
        if irq9 != 0 {
            self.bus.if9 |= irq9;
        }
        let irq7 = tick_timers(&mut self.bus.timers7, arm7_step);
        if irq7 != 0 {
            self.bus.if7 |= irq7;
        }
        self.bus.step_audio(arm7_step);
        self.bus.arm7_total_cycles = self
            .bus
            .arm7_total_cycles
            .wrapping_add(u64::from(arm7_step));
        self.bus.line_arm7_cycle = self.bus.line_arm7_cycle.saturating_add(arm7_step);

        let mut frame_completed = false;
        if !self.bus.in_hblank && self.bus.line_arm7_cycle >= ACTIVE_ARM7_CYCLES {
            self.on_hblank_start(ctx.present_video, use_sw_3d);
        }
        if self.bus.line_arm7_cycle >= NDS_ARM7_CYCLES_PER_SCANLINE {
            self.on_scanline_end(ctx.gpu_commands.as_deref_mut());
            if self.bus.frame_complete {
                let _ = self.finalize_frame(ctx);
                frame_completed = true;
            }
        }

        if hit_bp.is_none() {
            hit_bp = self
                .check_exec_breakpoint(0)
                .or_else(|| self.check_exec_breakpoint(1));
        }

        Ok(StepStats {
            cycles_executed: cyc9,
            instructions_executed: 1,
            frame_completed,
            hit_breakpoint: hit_bp,
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        match slot_id {
            media_slots::GAME_CARD => {
                let mut cart = NdsCartridge::from_storage(storage)?;
                let has_byo_bios = self.bus.bios7.is_some() && self.bus.bios9.is_some();
                cart.require_decrypted_or_bios(has_byo_bios)?;

                // Load any pre-mounted Slot 1 save backup into the new cartridge.
                if let Some(save_store) = self.save_storage.as_mut() {
                    if let Ok(existing) = save_store.read_all() {
                        if !existing.is_empty() {
                            cart.load_save(&existing);
                        }
                    }
                }

                self.bus.cart = Some(cart);
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE_BACKUP => {
                let existing = storage.read_all()?;
                if !existing.is_empty() {
                    if let Some(cart) = self.bus.cart.as_mut() {
                        cart.load_save(&existing);
                    }
                }
                self.save_storage = Some(storage);
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::GAME_CARD => {
                self.flush_persistent_storage()?;
                self.bus.cart = None;
                self.reset(ResetKind::Hard);
                Ok(())
            }
            media_slots::SAVE_BACKUP => {
                self.flush_persistent_storage()?;
                self.save_storage = None;
                Ok(())
            }
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        match slot_id {
            firmware_ids::BIOS7 => {
                if data.len() != BIOS7_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid nds-bios7 size: {} bytes (expected {BIOS7_BYTES})",
                        data.len()
                    )));
                }
                self.bus.bios7 = Some(data);
                self.arm7.invalidate_all();
                Ok(())
            }
            firmware_ids::BIOS9 => {
                if data.len() != BIOS9_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid nds-bios9 size: {} bytes (expected {BIOS9_BYTES})",
                        data.len()
                    )));
                }
                self.bus.bios9 = Some(data);
                self.arm9.invalidate_all();
                Ok(())
            }
            firmware_ids::FIRMWARE => {
                if data.len() != VIRTUAL_FIRMWARE_BYTES {
                    return Err(CoreError::InvalidMedia(format!(
                        "invalid nds-firmware size: {} bytes (expected {VIRTUAL_FIRMWARE_BYTES})",
                        data.len()
                    )));
                }
                self.bus.firmware_spi = FirmwareSpi::from_bytes(data.clone());
                self.bus.byo_firmware = Some(data);
                Ok(())
            }
            other => Err(CoreError::InvalidState(format!(
                "unknown NDS firmware slot '{other}'"
            ))),
        }
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // All 12 pure guest-only deterministic WMLT SaveState sections:
        // 1. ARM9 (excludes DecodedBlockCache)
        writer.write_section_serde("ARM9", 1, &self.arm9)?;

        // 2. ARM7 (excludes DecodedBlockCache)
        writer.write_section_serde("ARM7", 1, &self.arm7)?;

        // 3. MAIN_RAM (raw 4 MiB zero-serde memcpy)
        writer.write_section_bytes("MAIN_RAM", 1, &self.bus.main_ram)?;

        // 4. TCM_WRAM (raw 144 KiB: ITCM + DTCM + SH_WRAM + ARM7_WRAM)
        let mut tcm_wram = Vec::with_capacity(TCM_WRAM_SECTION_BYTES);
        tcm_wram.extend_from_slice(&self.bus.itcm);
        tcm_wram.extend_from_slice(&self.bus.dtcm);
        tcm_wram.extend_from_slice(&self.bus.sh_wram);
        tcm_wram.extend_from_slice(&self.bus.arm7_wram);
        writer.write_section_bytes("TCM_WRAM", 1, &tcm_wram)?;

        // 5. VRAM (raw 675,849 B: vramcnt[9] + vram[656K] + palette[2K] + oam[2K])
        let mut vram_raw = Vec::with_capacity(VRAM_SECTION_BYTES);
        vram_raw.extend_from_slice(self.bus.vram.vramcnt_raw());
        vram_raw.extend_from_slice(self.bus.vram.vram_bytes());
        vram_raw.extend_from_slice(self.bus.vram.palette_bytes());
        vram_raw.extend_from_slice(self.bus.vram.oam_bytes());
        writer.write_section_bytes("VRAM", 1, &vram_raw)?;

        // 6. PPU2D
        writer.write_section_serde("PPU2D", 1, &self.bus.ppu2d)?;

        // 7. GX3D (excludes scratch & host texture caches)
        writer.write_section_serde("GX3D", 1, &self.bus.gx3d)?;

        // 8. AUDIO
        writer.write_section_serde("AUDIO", 1, &self.bus.audio)?;

        // 9. BUS_IPC
        let bus_ipc = self.bus.snapshot_bus_ipc();
        writer.write_section_serde("BUS_IPC", 1, &bus_ipc)?;

        // 10. CART_SAVE (ROM stays external; only controller registers + SPI backup saved)
        let cart_snap: Option<CartridgeState> = self.bus.cart.as_ref().map(NdsCartridge::snapshot);
        writer.write_section_serde("CART_SAVE", 1, &cart_snap)?;

        // 11. WIFI
        writer.write_section_serde("WIFI", 1, &self.bus.wifi)?;

        // 12. SCHEDULER
        let sched = NdsSchedulerState {
            config: self.config,
            frame_number: self.frame_number,
            scanline: self.bus.scanline,
            line_arm7_cycle: self.bus.line_arm7_cycle,
            in_hblank: self.bus.in_hblank,
            arm7_total_cycles: self.bus.arm7_total_cycles,
            arm9_cycle_overshoot: self.arm9_cycle_overshoot,
            arm7_cycle_overshoot: self.arm7_cycle_overshoot,
            frame_begun: self.bus.frame_begun,
            frame_complete: self.bus.frame_complete,
            keyinput: self.bus.keyinput,
            extkeyin: self.bus.extkeyin,
            pen_down: self.bus.pen_down,
            touch_x: self.bus.touch_x,
            touch_y: self.bus.touch_y,
            mic_level: self.bus.mic_level,
            mic_flags: self.bus.mic_flags,
            mic_lfsr: self.bus.mic_lfsr,
            lid_closed: self.bus.lid_closed,
            resampler: self.resampler.snapshot(),
            pending_audio_samples: self.bus.audio_samples.clone(),
        };
        writer.write_section_serde("SCHEDULER", 1, &sched)?;

        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Nds, NDS_SCHEMA_VERSION)?;

        // 1. ARM9 (reconstructs fresh empty DecodedBlockCache!)
        let arm9: Arm946Es = reader.read_section_exact_version("ARM9", 1)?;

        // 2. ARM7 (reconstructs fresh empty DecodedBlockCache!)
        let arm7: Arm7Tdmi = reader.read_section_exact_version("ARM7", 1)?;

        // 3. MAIN_RAM
        let (mr_ver, mr_bytes) = reader.read_section_bytes("MAIN_RAM")?;
        if mr_ver != 1 || mr_bytes.len() != MAIN_RAM_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid MAIN_RAM savestate section (ver={mr_ver}, len={})",
                mr_bytes.len()
            )));
        }

        // 4. TCM_WRAM
        let (tw_ver, tw_bytes) = reader.read_section_bytes("TCM_WRAM")?;
        if tw_ver != 1 || tw_bytes.len() != TCM_WRAM_SECTION_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid TCM_WRAM savestate section (ver={tw_ver}, len={})",
                tw_bytes.len()
            )));
        }

        // 5. VRAM
        let (vr_ver, vr_bytes) = reader.read_section_bytes("VRAM")?;
        if vr_ver != 1 || vr_bytes.len() != VRAM_SECTION_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid VRAM savestate section (ver={vr_ver}, len={})",
                vr_bytes.len()
            )));
        }

        // 6..12. Decode remaining sections before mutating `self` (atomic on error).
        let mut ppu2d: NdsPpu2d = reader.read_section_exact_version("PPU2D", 1)?;
        ppu2d.ensure_buffers();

        let mut gx3d: NdsGx3d = reader.read_section_exact_version("GX3D", 1)?;
        gx3d.ensure_scratch_buffers();
        gx3d.reset_host_texture_cache();

        let audio: NdsAudio = reader.read_section_exact_version("AUDIO", 1)?;
        let bus_ipc: BusIpcSnapshot = reader.read_section_exact_version("BUS_IPC", 1)?;
        let cart_snap: Option<CartridgeState> =
            reader.read_section_exact_version("CART_SAVE", 1)?;
        let wifi: NdsWifiStub = reader.read_section_exact_version("WIFI", 1)?;
        let sched: NdsSchedulerState = reader.read_section_exact_version("SCHEDULER", 1)?;

        // Commit all 12 restored sections cleanly.
        self.arm9 = arm9;
        self.arm7 = arm7;
        self.bus.main_ram.copy_from_slice(mr_bytes);

        let mut off = 0usize;
        self.bus
            .itcm
            .copy_from_slice(&tw_bytes[off..off + ITCM_BYTES]);
        off += ITCM_BYTES;
        self.bus
            .dtcm
            .copy_from_slice(&tw_bytes[off..off + DTCM_BYTES]);
        off += DTCM_BYTES;
        self.bus
            .sh_wram
            .copy_from_slice(&tw_bytes[off..off + SH_WRAM_BYTES]);
        off += SH_WRAM_BYTES;
        self.bus
            .arm7_wram
            .copy_from_slice(&tw_bytes[off..off + ARM7_WRAM_BYTES]);

        let mut vramcnt = [0u8; VRAM_BANK_COUNT];
        vramcnt.copy_from_slice(&vr_bytes[0..VRAM_BANK_COUNT]);
        let v_start = VRAM_BANK_COUNT;
        let p_start = v_start + VRAM_TOTAL_BYTES;
        let o_start = p_start + PALETTE_RAM_BYTES;
        self.bus.vram.restore_raw(
            vramcnt,
            &vr_bytes[v_start..p_start],
            &vr_bytes[p_start..o_start],
            &vr_bytes[o_start..o_start + OAM_BYTES],
        );

        self.bus.ppu2d = ppu2d;
        self.bus.gx3d = gx3d;
        self.bus.audio = audio;
        self.bus.restore_bus_ipc(bus_ipc);
        self.bus.sync_gx_fifo_irq();
        self.bus.cp15_shadow = self.arm9.cp15().clone();

        if let (Some(cart), Some(snap)) = (self.bus.cart.as_mut(), cart_snap) {
            cart.restore(snap);
        }
        self.bus.wifi = wifi;

        self.config = sched.config;
        self.frame_number = sched.frame_number;
        self.bus.scanline = sched.scanline;
        self.bus.line_arm7_cycle = sched.line_arm7_cycle;
        self.bus.in_hblank = sched.in_hblank;
        self.bus.arm7_total_cycles = sched.arm7_total_cycles;
        self.arm9_cycle_overshoot = sched.arm9_cycle_overshoot;
        self.arm7_cycle_overshoot = sched.arm7_cycle_overshoot;
        self.bus.frame_begun = sched.frame_begun;
        self.bus.frame_complete = sched.frame_complete;
        self.bus.keyinput = sched.keyinput;
        self.bus.extkeyin = sched.extkeyin;
        self.bus.pen_down = sched.pen_down;
        self.bus.touch_x = sched.touch_x;
        self.bus.touch_y = sched.touch_y;
        self.bus.mic_level = sched.mic_level;
        self.bus.mic_flags = sched.mic_flags;
        self.bus.mic_lfsr = sched.mic_lfsr;
        self.bus.lid_closed = sched.lid_closed;
        self.resampler.restore(&sched.resampler);
        self.bus.audio_samples.clear();
        self.bus
            .audio_samples
            .extend_from_slice(&sched.pending_audio_samples);

        // Explicitly clear & rebuild decoded IR block caches and mark all Rewind pages dirty.
        self.arm9.invalidate_all();
        self.arm7.invalidate_all();
        self.bus.fastmem.dirty_bitset_mut().mark_all_dirty();
        self.bus.arm9_smc_pages = [0; 16];
        self.bus.arm7_smc_pages = [0; 16];
        self.bus.arm9_smc_any = false;
        self.bus.arm7_smc_any = false;
        self.bus.arm9_full_icache_dirty = false;
        self.bus.arm7_full_icache_dirty = false;
        self.sync_cpu_interrupts_and_intrwait();

        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.bus.fastmem.dirty_bitset_mut().take_into(out_bitset);
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        // Apply Raw RAM & Action Replay DS (`ArdsCheatDecoder`) RAM cheats once per frame
        // (zero CPU/bus hot-loop cost!).
        for entry in cheats.active_ram_cheats() {
            if let CheatKind::RamWrite {
                region_id,
                addr,
                value,
                width,
                compare,
            } = entry.kind
            {
                let byte_len = width.byte_len();
                let val_bytes = value.to_le_bytes();

                if region_id == 0 {
                    // Accept both direct 0..4 MiB Main RAM offsets and full NDS addresses (`0x02xx_xxxx`).
                    let main_off = if addr < MAIN_RAM_BYTES as u32 {
                        Some(addr as usize)
                    } else if (0x0200_0000..0x0300_0000).contains(&addr) {
                        Some((addr as usize) & (MAIN_RAM_BYTES - 1))
                    } else {
                        None
                    };

                    if let Some(off) = main_off {
                        if off + byte_len <= MAIN_RAM_BYTES {
                            if let Some(expected) = compare {
                                let mut cur = [0u8; 4];
                                cur[..byte_len]
                                    .copy_from_slice(&self.bus.main_ram[off..off + byte_len]);
                                if u32::from_le_bytes(cur) != expected {
                                    continue;
                                }
                            }
                            self.bus.main_ram[off..off + byte_len]
                                .copy_from_slice(&val_bytes[..byte_len]);
                            self.bus.mark_main_ram_dirty(off >> PAGE_SHIFT, true, true);
                            let last_page = (off + byte_len - 1) >> PAGE_SHIFT;
                            if last_page != (off >> PAGE_SHIFT) {
                                self.bus.mark_main_ram_dirty(last_page, true, true);
                            }
                        }
                        continue;
                    }
                }

                // Fallback for explicit regions 1..=9 (ITCM, DTCM, WRAM, VRAM, ARM9_BUS, ARM7_BUS)
                if let Some(expected) = compare {
                    let mut cur = [0u8; 4];
                    if self.read_memory(region_id, addr, &mut cur[..byte_len]) != byte_len
                        || u32::from_le_bytes(cur) != expected
                    {
                        continue;
                    }
                }
                let _ = self.write_memory(region_id, addr, &val_bytes[..byte_len]);
            }
        }
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        let Some(cart) = self.bus.cart.as_mut() else {
            return Ok(());
        };
        if !cart.spi_backup().is_dirty() {
            return Ok(());
        }
        let bytes = cart.export_save();
        if let Some(store) = self.save_storage.as_mut() {
            if !bytes.is_empty() {
                let mut written = 0usize;
                while written < bytes.len() {
                    let n = store.write_at(written as u64, &bytes[written..])?;
                    if n == 0 {
                        break;
                    }
                    written += n;
                }
                store.flush()?;
            }
        }
        let _ = cart.spi_backup_mut().take_dirty();
        Ok(())
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.bus
            .cart
            .as_ref()
            .map_or([0u8; 32], |c| c.header().media_fingerprint)
    }
}

#[inline]
fn rgba8888_to_nds_rgb555(px: &[u8]) -> u16 {
    if px[3] == 0 {
        return 0;
    }
    let r = u16::from(px[0] >> 3);
    let g = u16::from(px[1] >> 3);
    let b = u16::from(px[2] >> 3);
    0x8000 | r | (g << 5) | (b << 10)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::{InputFrame, NullAudioSink, OwnedFramebuffer};
    use wasmulator_cpu_arm::cpsr;

    struct MiniArmAsm {
        base: u32,
        words: Vec<u32>,
        literals: Vec<(usize, u32)>,
    }

    impl MiniArmAsm {
        fn new(base: u32) -> Self {
            Self {
                base,
                words: Vec::new(),
                literals: Vec::new(),
            }
        }

        fn pc(&self) -> u32 {
            self.base + (self.words.len() as u32) * 4
        }

        fn emit(&mut self, w: u32) {
            self.words.push(w);
        }

        fn mov_imm(&mut self, rd: u32, imm8: u32) {
            self.emit(0xE3A0_0000 | (rd << 12) | (imm8 & 0xFF));
        }

        fn add_imm(&mut self, rd: u32, rn: u32, imm8: u32) {
            self.emit(0xE280_0000 | (rn << 16) | (rd << 12) | (imm8 & 0xFF));
        }

        fn cmp_imm(&mut self, rn: u32, imm8: u32) {
            self.emit(0xE350_0000 | (rn << 16) | (imm8 & 0xFF));
        }

        fn cmp_reg(&mut self, rn: u32, rm: u32) {
            self.emit(0xE150_0000 | (rn << 16) | (rm & 0xF));
        }

        fn tst_imm(&mut self, rn: u32, imm8: u32) {
            self.emit(0xE310_0000 | (rn << 16) | (imm8 & 0xFF));
        }

        fn orr_reg(&mut self, rd: u32, rn: u32, rm: u32) {
            self.emit(0xE180_0000 | (rn << 16) | (rd << 12) | (rm & 0xF));
        }

        fn ldr32(&mut self, rd: u32, rn: u32, off: u32) {
            self.emit(0xE590_0000 | (rn << 16) | (rd << 12) | (off & 0xFFF));
        }

        fn ldr16(&mut self, rd: u32, rn: u32, off: u32) {
            assert!(off < 0x100, "ldr16 immediate offset overflow");
            let hi = (off >> 4) & 0xF;
            let lo = off & 0xF;
            self.emit(0xE1D0_00B0 | (rn << 16) | (rd << 12) | (hi << 8) | lo);
        }

        fn str32(&mut self, rd: u32, rn: u32, off: u32) {
            self.emit(0xE580_0000 | (rn << 16) | (rd << 12) | (off & 0xFFF));
        }

        fn str16(&mut self, rd: u32, rn: u32, off: u32) {
            assert!(off < 0x100, "str16 immediate offset overflow");
            let hi = (off >> 4) & 0xF;
            let lo = off & 0xF;
            self.emit(0xE1C0_00B0 | (rn << 16) | (rd << 12) | (hi << 8) | lo);
        }

        fn ldr_lit(&mut self, rd: u32, val: u32) {
            let idx = self.words.len();
            self.emit(0xE59F_0000 | (rd << 12));
            self.literals.push((idx, val));
        }

        fn b_cond(&mut self, cond: u32, target: u32) -> usize {
            let idx = self.words.len();
            let diff = ((target as i64 - (self.pc() as i64 + 8)) >> 2) as i32;
            self.emit((cond << 28) | 0x0A00_0000 | ((diff as u32) & 0x00FF_FFFF));
            idx
        }

        fn b(&mut self, target: u32) {
            let _ = self.b_cond(0xE, target);
        }

        fn bne(&mut self, target: u32) {
            let _ = self.b_cond(0x1, target);
        }

        fn patch_branch(&mut self, idx: usize, target: u32) {
            let pc = self.base + (idx as u32) * 4;
            let diff = ((target as i64 - (pc as i64 + 8)) >> 2) as i32;
            self.words[idx] = (self.words[idx] & 0xFF00_0000) | ((diff as u32) & 0x00FF_FFFF);
        }

        fn blx_reg(&mut self, rm: u32) {
            self.emit(0xE12F_FF30 | (rm & 0xF));
        }

        fn bx(&mut self, rm: u32) {
            self.emit(0xE12F_FF10 | (rm & 0xF));
        }

        fn swi(&mut self, num: u8) {
            self.emit(0xEF00_0000 | (u32::from(num) << 16));
        }

        fn finish(mut self) -> Vec<u8> {
            let mut pool: Vec<u32> = Vec::new();
            let code_words = self.words.len();
            for (idx, val) in self.literals {
                let pool_idx = match pool.iter().position(|&v| v == val) {
                    Some(p) => p,
                    None => {
                        pool.push(val);
                        pool.len() - 1
                    }
                };
                let lit_addr = self.base + ((code_words + pool_idx) as u32) * 4;
                let pc_plus_8 = self.base + (idx as u32) * 4 + 8;
                let off = lit_addr - pc_plus_8;
                assert!(off < 0x1000, "literal pool offset overflow");
                self.words[idx] |= off;
            }
            self.words.extend_from_slice(&pool);
            let mut out = Vec::with_capacity(self.words.len() * 4);
            for w in self.words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        }
    }

    fn build_test_nds_rom(
        title: &str,
        arm9_entry: u32,
        arm9_code: &[u8],
        arm7_entry: u32,
        arm7_code: &[u8],
    ) -> Vec<u8> {
        let arm9_off = 0x8000u32;
        let arm9_size = arm9_code.len() as u32;
        let arm7_off = ((arm9_off + arm9_size + 0x1FF) & !0x1FF).max(0xA000);
        let arm7_size = arm7_code.len() as u32;
        let total = (((arm7_off + arm7_size + 0x1FF) & !0x1FF) as usize).max(0x10000);
        let mut rom = vec![0u8; total];

        let tb = title.as_bytes();
        let n = tb.len().min(12);
        rom[..n].copy_from_slice(&tb[..n]);
        rom[0x0C..0x10].copy_from_slice(b"TEST");
        rom[0x10..0x12].copy_from_slice(b"01");
        rom[0x20..0x24].copy_from_slice(&arm9_off.to_le_bytes());
        rom[0x24..0x28].copy_from_slice(&arm9_entry.to_le_bytes());
        rom[0x28..0x2C].copy_from_slice(&arm9_entry.to_le_bytes());
        rom[0x2C..0x30].copy_from_slice(&arm9_size.to_le_bytes());
        rom[0x30..0x34].copy_from_slice(&arm7_off.to_le_bytes());
        rom[0x34..0x38].copy_from_slice(&arm7_entry.to_le_bytes());
        rom[0x38..0x3C].copy_from_slice(&arm7_entry.to_le_bytes());
        rom[0x3C..0x40].copy_from_slice(&arm7_size.to_le_bytes());
        rom[0x80..0x84].copy_from_slice(&(total as u32).to_le_bytes());
        rom[0x84..0x88].copy_from_slice(&0x4000u32.to_le_bytes());
        let crc = crate::crc16_nds(0xFFFF, &rom[0..0x15E]);
        rom[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());

        rom[arm9_off as usize..arm9_off as usize + arm9_code.len()].copy_from_slice(arm9_code);
        rom[arm7_off as usize..arm7_off as usize + arm7_code.len()].copy_from_slice(arm7_code);
        rom
    }

    fn read_main_u32(machine: &NdsMachine, addr: u32) -> u32 {
        let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
        u32::from_le_bytes([
            machine.bus().main_ram[off],
            machine.bus().main_ram[off + 1],
            machine.bus().main_ram[off + 2],
            machine.bus().main_ram[off + 3],
        ])
    }

    /// Emits a clean-room IRQ handler counting VBlank, HBlank, Timer0, and spurious (`IF == 0`)
    /// invocations, acknowledging `IF`, and OR-ing into `intr_check_addr`.
    fn emit_irq_counter_handler(
        base: u32,
        intr_check_addr: u32,
        stats_base: u32, // +0: hblank, +4: timer0, +8: vblank, +12: spurious
    ) -> Vec<u8> {
        let mut h = MiniArmAsm::new(base);
        h.ldr_lit(0, 0x0400_0214); // IF
        h.ldr32(1, 0, 0);
        h.ldr_lit(2, stats_base);
        // Spurious check: IF == 0?
        h.cmp_imm(1, 0);
        let not_spurious = h.b_cond(0x1, 0); // BNE
        h.ldr32(3, 2, 12);
        h.add_imm(3, 3, 1);
        h.str32(3, 2, 12);
        h.bx(14);

        let after_spurious = h.pc();
        h.patch_branch(not_spurious, after_spurious);
        // Acknowledge IF
        h.str32(1, 0, 0);

        // HBlank (bit 1)
        h.tst_imm(1, 1 << 1);
        let skip_hb = h.b_cond(0x0, 0); // BEQ
        h.ldr32(3, 2, 0);
        h.add_imm(3, 3, 1);
        h.str32(3, 2, 0);
        let after_hb = h.pc();
        h.patch_branch(skip_hb, after_hb);

        // Timer0 (bit 3)
        h.tst_imm(1, 1 << 3);
        let skip_tm0 = h.b_cond(0x0, 0); // BEQ
        h.ldr32(3, 2, 4);
        h.add_imm(3, 3, 1);
        h.str32(3, 2, 4);
        let after_tm0 = h.pc();
        h.patch_branch(skip_tm0, after_tm0);

        // VBlank (bit 0)
        h.tst_imm(1, 1 << 0);
        let skip_vb = h.b_cond(0x0, 0); // BEQ
        h.ldr32(3, 2, 8);
        h.add_imm(3, 3, 1);
        h.str32(3, 2, 8);
        let after_vb = h.pc();
        h.patch_branch(skip_vb, after_vb);

        // INTR_CHECK |= IF
        h.ldr_lit(0, intr_check_addr);
        h.ldr32(3, 0, 0);
        h.orr_reg(3, 3, 1);
        h.str32(3, 0, 0);
        h.bx(14);
        h.finish()
    }

    #[test]
    fn arm9_vblank_intrwait_arm_and_thumb_survives_hblank_and_timer0_without_early_escape() {
        let arm9_base = 0x0200_0000u32;
        let thumb_helper_addr = arm9_base + 0x400;
        let irq9_addr = arm9_base + 0x500;
        let arm7_base = 0x0238_0000u32;
        let stats_base = 0x0210_0000u32;
        // Layout at stats_base (`0x0210_0000`):
        // +0x00: arm_vbl_returns
        // +0x04: thumb_vbl_returns
        // +0x08: sentinel_mismatches (R4..R12 check)
        // +0x0C: non_vblank_returns (VCOUNT < 192 on return)
        // +0x20: hblank_irq_count
        // +0x24: timer0_irq_count
        // +0x28: vblank_irq_count
        // +0x2C: spurious_irq_count

        let mut a9 = MiniArmAsm::new(arm9_base);
        // Install ARM9 IRQ handler in DTCM+0x3FFC
        a9.ldr_lit(0, 0x027C_3FFC);
        a9.ldr_lit(1, irq9_addr);
        a9.str32(1, 0, 0);

        // Enable VBlank (bit 3) + HBlank (bit 4) in DISPSTAT
        a9.ldr_lit(0, 0x0400_0000);
        a9.mov_imm(1, (1 << 3) | (1 << 4));
        a9.str16(1, 0, 0x04);

        // Enable periodic Timer 0 IRQ (~512 ARM7 cycles per overflow -> ~1000+ IRQs/frame)
        a9.ldr_lit(0, 0x0400_0100);
        a9.ldr_lit(1, 0xFE00);
        a9.str16(1, 0, 0x00);
        a9.mov_imm(1, 0xC0); // Enable + IRQ, prescaler /1
        a9.str16(1, 0, 0x02);

        // Enable IE9 = VBlank | HBlank | Timer0, IME9 = 1
        a9.ldr_lit(0, 0x0400_0208);
        a9.mov_imm(1, (1 << 0) | (1 << 1) | (1 << 3));
        a9.str32(1, 0, 0x08);
        a9.mov_imm(1, 1);
        a9.str32(1, 0, 0x00);

        // Load distinctive sentinels into R4..R12
        a9.ldr_lit(4, stats_base);
        a9.ldr_lit(5, 0x5555_0005);
        a9.ldr_lit(6, 0x6666_0006);
        a9.ldr_lit(7, 0x7777_0007);
        a9.ldr_lit(8, 0x8888_0008);
        a9.ldr_lit(9, 0x9999_0009);
        a9.ldr_lit(10, 0xAAAA_000A);
        a9.ldr_lit(11, 0xBBBB_000B);
        a9.ldr_lit(12, 0xCCCC_000C);

        // Phase 1: 3 ARM-mode `SWI #0x050000` (`VBlankIntrWait`) iterations
        let arm_loop = a9.pc();
        a9.swi(0x05);
        // Check VCOUNT >= 192 right after return
        a9.ldr_lit(0, 0x0400_0006);
        a9.ldr16(1, 0, 0);
        a9.cmp_imm(1, 192);
        let ok_vbl1 = a9.b_cond(0x2, 0); // BCS (unsigned >=)
        a9.ldr32(2, 4, 0x0C);
        a9.add_imm(2, 2, 1);
        a9.str32(2, 4, 0x0C);
        let after_vbl1 = a9.pc();
        a9.patch_branch(ok_vbl1, after_vbl1);

        // Verify R5..R12 sentinels survived VBlankIntrWait + all HBlank/Timer0 IRQs!
        for (reg, expected) in [
            (5u32, 0x5555_0005u32),
            (6, 0x6666_0006),
            (7, 0x7777_0007),
            (8, 0x8888_0008),
            (9, 0x9999_0009),
            (10, 0xAAAA_000A),
            (11, 0xBBBB_000B),
            (12, 0xCCCC_000C),
        ] {
            a9.ldr_lit(0, expected);
            a9.cmp_reg(reg, 0);
            let ok_reg = a9.b_cond(0x0, 0); // BEQ
            a9.ldr32(2, 4, 0x08);
            a9.add_imm(2, 2, 1);
            a9.str32(2, 4, 0x08);
            let after_reg = a9.pc();
            a9.patch_branch(ok_reg, after_reg);
        }

        // Increment arm_vbl_returns until 3
        a9.ldr32(1, 4, 0x00);
        a9.add_imm(1, 1, 1);
        a9.str32(1, 4, 0x00);
        a9.cmp_imm(1, 3);
        a9.bne(arm_loop);

        // Phase 2: 3 Thumb-mode `SWI #5` (`VBlankIntrWait`) iterations via `BLX`
        // (matching Castlevania: Dawn of Sorrow's `0x020000d6: MOV R2,#0; SWI #5; BX LR`)
        let thumb_loop = a9.pc();
        a9.ldr_lit(0, thumb_helper_addr | 1);
        a9.blx_reg(0);

        // Verify VCOUNT >= 192 right after Thumb return
        a9.ldr_lit(0, 0x0400_0006);
        a9.ldr16(1, 0, 0);
        a9.cmp_imm(1, 192);
        let ok_vbl2 = a9.b_cond(0x2, 0); // BCS
        a9.ldr32(2, 4, 0x0C);
        a9.add_imm(2, 2, 1);
        a9.str32(2, 4, 0x0C);
        let after_vbl2 = a9.pc();
        a9.patch_branch(ok_vbl2, after_vbl2);

        // Verify R5..R12 sentinels survived Thumb VBlankIntrWait!
        for (reg, expected) in [
            (5u32, 0x5555_0005u32),
            (6, 0x6666_0006),
            (7, 0x7777_0007),
            (8, 0x8888_0008),
            (9, 0x9999_0009),
            (10, 0xAAAA_000A),
            (11, 0xBBBB_000B),
            (12, 0xCCCC_000C),
        ] {
            a9.ldr_lit(0, expected);
            a9.cmp_reg(reg, 0);
            let ok_reg = a9.b_cond(0x0, 0);
            a9.ldr32(2, 4, 0x08);
            a9.add_imm(2, 2, 1);
            a9.str32(2, 4, 0x08);
            let after_reg = a9.pc();
            a9.patch_branch(ok_reg, after_reg);
        }

        // Increment thumb_vbl_returns
        a9.ldr32(1, 4, 0x04);
        a9.add_imm(1, 1, 1);
        a9.str32(1, 4, 0x04);
        a9.b(thumb_loop);

        let mut a9_bytes = a9.finish();
        assert!(a9_bytes.len() <= 0x400);
        a9_bytes.resize(0x400, 0);

        // Emit Thumb helper at `thumb_helper_addr`:
        //   0x2200: MOV R2, #0
        //   0xDF05: SWI #5  (VBlankIntrWait)
        //   0x4770: BX LR
        for half in [0x2200u16, 0xDF05u16, 0x4770u16, 0x46C0u16] {
            a9_bytes.extend_from_slice(&half.to_le_bytes());
        }
        assert!(a9_bytes.len() <= 0x500);
        a9_bytes.resize(0x500, 0);

        a9_bytes.extend_from_slice(&emit_irq_counter_handler(
            irq9_addr,
            0x027C_3FF8,
            stats_base + 0x20,
        ));

        // ARM7 simply halts
        let mut a7 = MiniArmAsm::new(arm7_base);
        let halt7 = a7.pc();
        a7.swi(0x06);
        a7.b(halt7);

        let rom = build_test_nds_rom("INTRWAIT9", arm9_base, &a9_bytes, arm7_base, &a7.finish());
        let mut machine = NdsMachine::new();
        machine.load_rom_bytes(rom).unwrap();

        let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
        let mut audio = NullAudioSink::default();
        let input = InputFrame::neutral();

        for _ in 0..6 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
        }

        let arm_returns = read_main_u32(&machine, stats_base);
        let thumb_returns = read_main_u32(&machine, stats_base + 0x04);
        let sentinel_mismatches = read_main_u32(&machine, stats_base + 0x08);
        let non_vblank_returns = read_main_u32(&machine, stats_base + 0x0C);
        let hblank_irqs = read_main_u32(&machine, stats_base + 0x20);
        let timer0_irqs = read_main_u32(&machine, stats_base + 0x24);
        let vblank_irqs = read_main_u32(&machine, stats_base + 0x28);
        let spurious_irqs = read_main_u32(&machine, stats_base + 0x2C);

        assert_eq!(
            arm_returns, 3,
            "ARM VBlankIntrWait must return once per frame"
        );
        assert_eq!(
            thumb_returns, 3,
            "Thumb VBlankIntrWait must return once per frame"
        );
        assert_eq!(sentinel_mismatches, 0, "R4..R12 must be preserved");
        assert_eq!(
            non_vblank_returns, 0,
            "VBlankIntrWait must NEVER return during active scanlines on HBlank/Timer0"
        );
        assert!(
            hblank_irqs >= 6 * 260,
            "all HBlank IRQs must be serviced (got {hblank_irqs})"
        );
        assert!(
            timer0_irqs > 50,
            "periodic Timer0 IRQs must be serviced (got {timer0_irqs})"
        );
        assert_eq!(vblank_irqs, 6, "exact 1 VBlank IRQ per frame");
        assert_eq!(
            spurious_irqs, 0,
            "zero spurious IRQ re-entries when IF is acknowledged"
        );
        assert_eq!(machine.bus().ime9 & 1, 1);
    }

    #[test]
    fn arm7_intrwait_discard_old_0_and_1_survives_non_matching_irqs() {
        let arm9_base = 0x0200_0000u32;
        let arm7_base = 0x0238_0000u32;
        let irq7_addr = arm7_base + 0x300;
        let stats_base = 0x0210_0000u32;
        // Layout at stats_base:
        // +0x00: phase1_immediate_ok (1 if discard_old=0 returned immediately before VBlank)
        // +0x04: phase2_discard_ok   (1 if discard_old=1 waited for real VBlank despite preset bit)
        // +0x08: total_vbl_returns   (should equal 4 across 4 frames: phase2 + 3 loop frames)
        // +0x0C: sentinel_mismatches (R4..R12 preserved)
        // +0x10: non_vblank_returns  (0)
        // +0x20: hblank_irq_count
        // +0x24: timer0_irq_count
        // +0x28: vblank_irq_count
        // +0x2C: spurious_irq_count

        let mut a9 = MiniArmAsm::new(arm9_base);
        let halt9 = a9.pc();
        a9.swi(0x06);
        a9.b(halt9);

        let mut a7 = MiniArmAsm::new(arm7_base);
        // Install ARM7 IRQ handler at 0x0380_FFFC
        a7.ldr_lit(0, 0x0380_FFFC);
        a7.ldr_lit(1, irq7_addr);
        a7.str32(1, 0, 0);

        // Enable VBlank + HBlank in DISPSTAT7, Timer0 periodic IRQ, IE7, IME7
        a7.ldr_lit(0, 0x0400_0000);
        a7.mov_imm(1, (1 << 3) | (1 << 4));
        a7.str16(1, 0, 0x04);
        a7.ldr_lit(0, 0x0400_0100);
        a7.ldr_lit(1, 0xFE00);
        a7.str16(1, 0, 0x00);
        a7.mov_imm(1, 0xC0);
        a7.str16(1, 0, 0x02);

        a7.ldr_lit(0, 0x0400_0208);
        a7.mov_imm(1, (1 << 0) | (1 << 1) | (1 << 3));
        a7.str32(1, 0, 0x08);
        a7.mov_imm(1, 1);
        a7.str32(1, 0, 0x00);

        // Sentinels in R4..R12
        a7.ldr_lit(4, stats_base);
        a7.ldr_lit(5, 0x5757_0005);
        a7.ldr_lit(6, 0x6767_0006);
        a7.ldr_lit(7, 0x7777_0007);
        a7.ldr_lit(8, 0x8787_0008);
        a7.ldr_lit(9, 0x9797_0009);
        a7.ldr_lit(10, 0xA7A7_000A);
        a7.ldr_lit(11, 0xB7B7_000B);
        a7.ldr_lit(12, 0xC7C7_000C);

        // Phase 1: pre-set INTR_CHECK7 |= 1, call SWI 0x04 IntrWait(discard_old=0, mask=1).
        // Must return IMMEDIATELY while VCOUNT < 192 and vblank_irq_count == 0, clearing bit 0!
        a7.ldr_lit(0, 0x0380_FFF8);
        a7.mov_imm(1, 1);
        a7.str32(1, 0, 0);
        a7.mov_imm(0, 0); // discard_old = 0
        a7.mov_imm(1, 1); // mask = VBlank
        a7.swi(0x04);

        // Verify VCOUNT < 192 and [0x0380_FFF8] & 1 == 0
        a7.ldr_lit(0, 0x0400_0006);
        a7.ldr16(1, 0, 0);
        a7.cmp_imm(1, 192);
        let p1_fail_vc = a7.b_cond(0x2, 0); // BCS -> fail
        a7.ldr_lit(0, 0x0380_FFF8);
        a7.ldr32(1, 0, 0);
        a7.tst_imm(1, 1);
        let p1_fail_ic = a7.b_cond(0x1, 0); // BNE -> fail
        a7.mov_imm(1, 1);
        a7.str32(1, 4, 0x00);
        let after_p1 = a7.pc();
        a7.patch_branch(p1_fail_vc, after_p1);
        a7.patch_branch(p1_fail_ic, after_p1);

        // Phase 2: pre-set INTR_CHECK7 |= 1, call SWI 0x04 IntrWait(discard_old=1, mask=1).
        // Must DISCARD bit 0, ignore all HBlank/Timer0 IRQs, and return ONLY on real VBlank!
        a7.ldr_lit(0, 0x0380_FFF8);
        a7.mov_imm(1, 1);
        a7.str32(1, 0, 0);
        a7.mov_imm(0, 1); // discard_old = 1
        a7.mov_imm(1, 1); // mask = VBlank
        a7.swi(0x04);

        a7.ldr_lit(0, 0x0400_0006);
        a7.ldr16(1, 0, 0);
        a7.cmp_imm(1, 192);
        let p2_fail = a7.b_cond(0x3, 0); // BCC -> < 192 fail
        a7.mov_imm(1, 1);
        a7.str32(1, 4, 0x04);
        let after_p2 = a7.pc();
        a7.patch_branch(p2_fail, after_p2);

        // Record Phase 2 VBlank return (count = 1)
        a7.mov_imm(1, 1);
        a7.str32(1, 4, 0x08);

        // Phase 3: loop calling SWI 0x04 IntrWait(discard_old=0, mask=1) across remaining frames
        let vbl_loop = a7.pc();
        a7.mov_imm(0, 0); // discard_old = 0
        a7.mov_imm(1, 1); // mask = VBlank
        a7.swi(0x04);

        // Verify VCOUNT >= 192
        a7.ldr_lit(0, 0x0400_0006);
        a7.ldr16(1, 0, 0);
        a7.cmp_imm(1, 192);
        let ok_vc = a7.b_cond(0x2, 0); // BCS
        a7.ldr32(2, 4, 0x10);
        a7.add_imm(2, 2, 1);
        a7.str32(2, 4, 0x10);
        let after_vc = a7.pc();
        a7.patch_branch(ok_vc, after_vc);

        // Verify R5..R12 sentinels
        for (reg, expected) in [
            (5u32, 0x5757_0005u32),
            (6, 0x6767_0006),
            (7, 0x7777_0007),
            (8, 0x8787_0008),
            (9, 0x9797_0009),
            (10, 0xA7A7_000A),
            (11, 0xB7B7_000B),
            (12, 0xC7C7_000C),
        ] {
            a7.ldr_lit(0, expected);
            a7.cmp_reg(reg, 0);
            let ok_reg = a7.b_cond(0x0, 0);
            a7.ldr32(2, 4, 0x0C);
            a7.add_imm(2, 2, 1);
            a7.str32(2, 4, 0x0C);
            let after_reg = a7.pc();
            a7.patch_branch(ok_reg, after_reg);
        }

        a7.ldr32(1, 4, 0x08);
        a7.add_imm(1, 1, 1);
        a7.str32(1, 4, 0x08);
        a7.b(vbl_loop);

        let mut a7_bytes = a7.finish();
        assert!(a7_bytes.len() <= 0x300);
        a7_bytes.resize(0x300, 0);
        a7_bytes.extend_from_slice(&emit_irq_counter_handler(
            irq7_addr,
            0x0380_FFF8,
            stats_base + 0x20,
        ));

        let rom = build_test_nds_rom("INTRWAIT7", arm9_base, &a9.finish(), arm7_base, &a7_bytes);
        let mut machine = NdsMachine::new();
        machine.load_rom_bytes(rom).unwrap();

        let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
        let mut audio = NullAudioSink::default();
        let input = InputFrame::neutral();

        for _ in 0..4 {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
        }

        assert_eq!(
            read_main_u32(&machine, stats_base),
            1,
            "ARM7 IntrWait(discard_old=0) must return immediately on pre-set INTR_CHECK"
        );
        assert_eq!(
            read_main_u32(&machine, stats_base + 0x04),
            1,
            "ARM7 IntrWait(discard_old=1) must discard old flag and wait for real VBlank"
        );
        assert_eq!(
            read_main_u32(&machine, stats_base + 0x08),
            4,
            "ARM7 IntrWait must return exactly once per VBlank across 4 frames"
        );
        assert_eq!(
            read_main_u32(&machine, stats_base + 0x0C),
            0,
            "ARM7 R4..R12 must be preserved"
        );
        assert_eq!(
            read_main_u32(&machine, stats_base + 0x10),
            0,
            "ARM7 IntrWait must never return early on HBlank/Timer0"
        );
        let hblank_irqs = read_main_u32(&machine, stats_base + 0x20);
        let timer0_irqs = read_main_u32(&machine, stats_base + 0x24);
        let vblank_irqs = read_main_u32(&machine, stats_base + 0x28);
        let spurious_irqs = read_main_u32(&machine, stats_base + 0x2C);
        assert!(
            hblank_irqs >= 4 * 260,
            "HBlank IRQs serviced: {hblank_irqs}"
        );
        assert!(timer0_irqs > 40, "Timer0 IRQs serviced: {timer0_irqs}");
        assert_eq!(vblank_irqs, 4);
        assert_eq!(spurious_irqs, 0);
        assert_eq!(machine.bus().ime7 & 1, 1);
    }

    #[test]
    fn arm9_vblank_intrwait_works_when_called_with_cpsr_i_and_ime_disabled_and_restores_cpsr() {
        let arm9_base = 0x0200_0000u32;
        let irq9_addr = arm9_base + 0x200;
        let arm7_base = 0x0238_0000u32;
        let stats_base = 0x0210_0000u32;

        let mut a9 = MiniArmAsm::new(arm9_base);
        a9.ldr_lit(0, 0x027C_3FFC);
        a9.ldr_lit(1, irq9_addr);
        a9.str32(1, 0, 0);

        // Enable VBlank + HBlank in DISPSTAT, IE9 = VBlank | HBlank, leave IME9 = 0!
        a9.ldr_lit(0, 0x0400_0000);
        a9.mov_imm(1, (1 << 3) | (1 << 4));
        a9.str16(1, 0, 0x04);
        a9.ldr_lit(0, 0x0400_0208);
        a9.mov_imm(1, (1 << 0) | (1 << 1));
        a9.str32(1, 0, 0x08);
        a9.mov_imm(1, 0);
        a9.str32(1, 0, 0x00); // IME9 = 0

        // Mask CPSR.I = 1 in System mode (`MSR CPSR_c, #0x9F`) and set Z=1, C=1 (`CMP R1, #0`)
        a9.emit(0xE321_F09F); // MSR CPSR_c, #0x9F
        a9.cmp_imm(1, 0); // Z=1, C=1, N=0, V=0
        a9.swi(0x05); // VBlankIntrWait!

        // Capture returned CPSR at [stats_base + 0x00] and VCOUNT at [stats_base + 0x04]
        a9.ldr_lit(4, stats_base);
        a9.emit(0xE10F_0000); // MRS R0, CPSR
        a9.str32(0, 4, 0x00);
        a9.ldr_lit(0, 0x0400_0006);
        a9.ldr16(1, 0, 0);
        a9.str32(1, 4, 0x04);
        a9.mov_imm(1, 1);
        a9.str32(1, 4, 0x08); // done marker
        let park = a9.pc();
        a9.swi(0x06);
        a9.b(park);

        let mut a9_bytes = a9.finish();
        assert!(a9_bytes.len() <= 0x200);
        a9_bytes.resize(0x200, 0);
        a9_bytes.extend_from_slice(&emit_irq_counter_handler(
            irq9_addr,
            0x027C_3FF8,
            stats_base + 0x20,
        ));

        let mut a7 = MiniArmAsm::new(arm7_base);
        let halt7 = a7.pc();
        a7.swi(0x06);
        a7.b(halt7);

        let rom = build_test_nds_rom("INTR_CPSR", arm9_base, &a9_bytes, arm7_base, &a7.finish());
        let mut machine = NdsMachine::new();
        machine.load_rom_bytes(rom).unwrap();

        let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
        let mut audio = NullAudioSink::default();
        let input = InputFrame::neutral();

        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();

        assert_eq!(
            read_main_u32(&machine, stats_base + 0x08),
            1,
            "VBlankIntrWait must complete even when called with IME=0 and CPSR.I=1"
        );
        let ret_cpsr = read_main_u32(&machine, stats_base);
        let ret_vcount = read_main_u32(&machine, stats_base + 0x04);
        assert_eq!(
            ret_cpsr & 0xFF,
            Mode::System.bits() | cpsr::I,
            "MOVS PC, LR must restore caller's CPSR mode and I-bit"
        );
        assert_eq!(
            ret_cpsr & cpsr::NZCV,
            cpsr::Z | cpsr::C,
            "MOVS PC, LR must restore caller's NZCV flags"
        );
        assert!(ret_vcount >= 192, "returned at VCOUNT={ret_vcount}");
        assert_eq!(machine.bus().ime9 & 1, 1, "IntrWait must leave IME=1");
        assert!(read_main_u32(&machine, stats_base + 0x20) >= 192);
        assert_eq!(read_main_u32(&machine, stats_base + 0x28), 1);
        assert_eq!(read_main_u32(&machine, stats_base + 0x2C), 0);
    }
}
