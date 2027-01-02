// SPDX-License-Identifier: MIT
//! Complete clean-room Sega Mega-CD / Sega CD Triple-CPU System Engine ([`McdMachine`])
//! implementing [`wasmulator_core_api::Machine`] and [`wasmulator_core_api::DebugInspector`]:
//! - Reuses `wasmulator-md` (`MdBus` with `set_expansion_attached(true)` + zero-overhead
//!   monomorphized `MdExpandedBus` / `MdExpandedZ80BusView` / `catch_up_audio_with_mixer`).
//! - Main Motorola 68000 (`7.67 MHz` NTSC / `7.60 MHz` PAL) + Zilog Z80 (`3.58 MHz` / `3.55 MHz`)
//!   + Sub Motorola 68000 (`12.5 MHz` exact rational sync).
//! - Gate Array IPC, `512 KiB` banked/write-protected PRG-RAM, `256 KiB` `2M`/`1M` Word RAM +
//!   hardware `1M` cell swizzling, ASIC Affine Stamp Blitter + Font Color Expansion.
//! - Optical CD-ROM (`wasmulator-cdrom-drive`: `.cue`/`.bin`/`.chd`/`.iso`/`.m3u` + hot-swap),
//!   CDD `75 Hz` state machine + hardware fader, Sanyo LC89510 CDC `16 KiB` ring buffer + DMA.
//! - Ricoh RF5C164 8-ch PCM (`wasmulator-sound-rf5c68`) + Red Book CD-DA + YM2612 + SN76489
//!   mixed into `MdAudio`'s 48 kHz 16-tap+ SIMD windowed-Sinc `DrcResampler`.
//! - Internal `8 KiB` BRAM + optional `128 KiB` Backup RAM Cart, Clean-Room HLE CD Boot Stub +
//!   optional BYO BIOS (`mcd-bios-jp`/`mcd-bios-us`/`mcd-bios-eu`).
//! - `McdActionReplayDecoder` cheats (Regions `0=MAIN_WRAM`, `1=PRG_RAM`, `2=WORD_RAM`),
//!   Adaptive Dirty-Page XOR+`lz4` Rewind (`904 KiB` `"MAIN_RAM"`), and deterministic `WMLT`
//!   SaveState (`MCD_SCHEMA_VERSION = 1`).

use serde::{Deserialize, Serialize};
use wasmulator_cdrom_drive::{
    is_chd_storage, parse_cue, BoxedBlockStorage, CdImage, ChdImage, CueCdImage, RawCdImage,
    TrackMode, USER_DATA_SIZE,
};
use wasmulator_core_api::{
    BlockStorage, Breakpoint, BreakpointKind, CheatTable, CheatWidth, CoreError, CpuTraceRecord,
    DebugInspector, DebugProbe, FrameContext, FrameStats, Machine, MemoryBlockStorage, ResetKind,
    SaveStateReader, SaveStateWriter, StepStats, SystemDescriptor, SystemId,
};
use wasmulator_cpu_m68k::{BusM68k, CpuM68k, M68kSaveState};
use wasmulator_cpu_z80::{CpuZ80, CPU_Z80_STATE_BYTES};
use wasmulator_md::{
    MdAudioSaveState, MdBus, MdEffectiveRegion, MdExpandedBus, MdExpandedZ80BusView,
    MdInputSaveState, VdpSaveState, MD_MASTER_CYCLES_PER_FM_SAMPLE, MD_WRAM_BYTES,
    MD_Z80_RAM_BYTES,
};
use wasmulator_runtime::{
    CheatEngine, MCD_CHEAT_REGION_MAIN_WRAM, MCD_CHEAT_REGION_PRG_RAM, MCD_CHEAT_REGION_WORD_RAM,
};
use wasmulator_sound_rf5c68::Rf5c68Snapshot;

use crate::asic::McdAsic;
use crate::bios_hle::{
    build_hle_main_boot_rom, dispatch_sub_hle_trap, install_hle_sub_bios_module,
    load_disc_ip_sp_hle, McdDiscHeader, MCD_MAIN_RAM_HINT_VEC,
};
use crate::bram::McdBramSaveState;
use crate::bus::{dirty_page_base, McdExpansion, McdM68kBus, McdSubBus, MCD_MAIN_RAM_TOTAL_BYTES};
use crate::cdc::McdCdcSaveState;
use crate::cdd::McdCddSaveState;
use crate::gate_array::{sub_irq, McdGateArray};
use crate::profile::{
    descriptor_for_region, media_slots, McdConfig, McdEffectiveRegion, McdPadMode, McdRegion,
    McdVideoOptions, MCD_ACTIVE_MASTER_CYCLES_PER_LINE, MCD_HBLANK_MASTER_CYCLES_PER_LINE,
    MCD_MAIN_M68K_CLOCK_DIV, MCD_PCM_RAM_BYTES, MCD_PRG_RAM_BYTES, MCD_SUB_M68K_CLOCK_HZ,
    MCD_WORD_RAM_BYTES, MCD_Z80_CLOCK_DIV,
};
use crate::smoke_rom::{build_synthetic_mcd_smoke_disc_for_case, McdSmokeCase};

/// Current `WMLT` SaveState schema version for `SystemId::Mcd = 31`.
pub const MCD_SCHEMA_VERSION: u16 = 1;

/// Interleaving quantum inside a scanline slice (`1008` master cycles = 1 FM sample ≈ 144 Main
/// 68k cycles ≈ 235 Sub 68k cycles) keeping Main↔Sub IPC tight and audio sample-accurate.
const MCD_SLICE_QUANTUM_MASTER: u32 = MD_MASTER_CYCLES_PER_FM_SAMPLE;

/// Combined serializable Mega-CD hardware section (`"MCD_HW"` TLV section) consolidating
/// CPUs, VDP, audio, input, scheduler, Gate Array, ASIC, CDC, CDD, PCM, and BRAM state into a
/// single compact `postcard` blob (leaving `"CPU_Z80"` and dirty-tracked `"MAIN_RAM"` as raw
/// byte sections).
#[derive(Clone, Serialize, Deserialize)]
struct McdHwSaveState {
    frame_number: u64,
    config: McdConfig,
    effective_region: McdEffectiveRegion,
    main_m68k_master_accum: i32,
    sub_m68k_master_accum: u64,
    sub_m68k_cycle_accum: i32,
    z80_master_accum: i32,
    z80_busreq: bool,
    z80_reset: bool,
    z80_bank: u16,
    z80_int_lines: u8,
    tmss_latch: [u8; 4],
    pending_audio_master_cycles: u32,
    dma_stall_master_cycles: u32,
    current_scanline: u16,
    line_master_offset: u32,
    cdda_bresenham_accum: u64,
    using_byo_bios: bool,
    using_built_in_smoke: bool,
    hle_ip_entry_pc: u32,
    hle_sp_entry_pc: u32,
    gate: McdGateArray,
    asic: McdAsic,
    cdc: McdCdcSaveState,
    cdd: McdCddSaveState,
    bram: McdBramSaveState,
    main_m68k: M68kSaveState,
    sub_m68k: M68kSaveState,
    pcm: Rf5c68Snapshot,
    vdp_md: VdpSaveState,
    audio_md: MdAudioSaveState,
    input_md: MdInputSaveState,
}

/// Complete Sega Mega-CD / Sega CD Triple-CPU System Engine implementing [`Machine`].
pub struct McdMachine {
    pub(crate) config: McdConfig,
    pub(crate) main_m68k: CpuM68k,
    pub(crate) sub_m68k: CpuM68k,
    pub(crate) z80: CpuZ80,
    pub(crate) md: MdBus,
    pub(crate) exp: McdExpansion,

    pub(crate) frame_number: u64,
    main_m68k_master_accum: i32,
    sub_m68k_master_accum: u64,
    sub_m68k_cycle_accum: i32,
    z80_master_accum: i32,
    z80_int_lines: u8,
    current_scanline: u16,

    disc_header: Option<McdDiscHeader>,
    media_fingerprint: [u8; 32],
    using_built_in_smoke: bool,
    smoke_case: McdSmokeCase,
    hle_ip_entry_pc: u32,
    hle_sp_entry_pc: u32,
    staged_cue_tracks: Vec<(String, Vec<u8>)>,

    cheats: CheatEngine,
    pub(crate) breakpoints: Vec<Breakpoint>,
    pub(crate) next_bp_id: u32,
}

impl Default for McdMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl McdMachine {
    /// Creates a new Sega Mega-CD machine preloaded with the built-in clean-room smoke disc.
    pub fn new() -> Self {
        Self::with_config(McdConfig::default())
    }

    /// Creates a new Sega Mega-CD machine with explicit [`McdConfig`], automatically choosing a
    /// matching built-in clean-room smoke disc (including `1M` cell-remap mode when Bob +
    /// composite blend are selected, matching `tests/suites/mcd.toml`!).
    pub fn with_config(config: McdConfig) -> Self {
        let smoke_case = infer_smoke_case_from_config(config);
        Self::with_smoke_case(config, smoke_case)
    }

    /// Creates a new Sega Mega-CD machine configured for a specific [`McdSmokeCase`].
    pub fn with_smoke_case(config: McdConfig, smoke_case: McdSmokeCase) -> Self {
        let effective = config.region.resolve(None);
        let mut md = MdBus::new(effective, config.video_options.to_md_video_options());
        md.set_expansion_attached(true);
        md.input.pad_mode = config.pad_mode;

        let exp = McdExpansion::new(config.bram_cart_enabled);

        let mut machine = Self {
            config,
            main_m68k: CpuM68k::new(),
            sub_m68k: CpuM68k::new(),
            z80: CpuZ80::new(),
            md,
            exp,
            frame_number: 0,
            main_m68k_master_accum: 0,
            sub_m68k_master_accum: 0,
            sub_m68k_cycle_accum: 0,
            z80_master_accum: 0,
            z80_int_lines: 0,
            current_scanline: 0,
            disc_header: None,
            media_fingerprint: [0u8; 32],
            using_built_in_smoke: true,
            smoke_case,
            hle_ip_entry_pc: 0,
            hle_sp_entry_pc: 0,
            staged_cue_tracks: Vec::new(),
            cheats: CheatEngine::new(),
            breakpoints: Vec::new(),
            next_bp_id: 1,
        };

        let disc = build_synthetic_mcd_smoke_disc_for_case(smoke_case);
        machine.install_disc_internal(disc, false, true);
        machine
    }

    // ---- Public Accessors & Runtime Configuration (for Wave 2B & WASM ABI) ----

    #[inline]
    pub const fn config(&self) -> McdConfig {
        self.config
    }

    #[inline]
    pub const fn effective_region(&self) -> McdEffectiveRegion {
        self.md.effective_region
    }

    #[inline]
    pub const fn main_m68k(&self) -> &CpuM68k {
        &self.main_m68k
    }

    #[inline]
    pub fn main_m68k_mut(&mut self) -> &mut CpuM68k {
        &mut self.main_m68k
    }

    #[inline]
    pub const fn sub_m68k(&self) -> &CpuM68k {
        &self.sub_m68k
    }

    #[inline]
    pub fn sub_m68k_mut(&mut self) -> &mut CpuM68k {
        &mut self.sub_m68k
    }

    #[inline]
    pub const fn z80(&self) -> &CpuZ80 {
        &self.z80
    }

    #[inline]
    pub fn z80_mut(&mut self) -> &mut CpuZ80 {
        &mut self.z80
    }

    #[inline]
    pub const fn md_bus(&self) -> &MdBus {
        &self.md
    }

    #[inline]
    pub fn md_bus_mut(&mut self) -> &mut MdBus {
        &mut self.md
    }

    #[inline]
    pub const fn expansion(&self) -> &McdExpansion {
        &self.exp
    }

    #[inline]
    pub fn expansion_mut(&mut self) -> &mut McdExpansion {
        &mut self.exp
    }

    #[inline]
    pub const fn disc_header(&self) -> Option<&McdDiscHeader> {
        self.disc_header.as_ref()
    }

    #[inline]
    pub const fn using_byo_bios(&self) -> bool {
        self.exp.using_byo_bios
    }

    fn resolve_effective_region(&self) -> MdEffectiveRegion {
        let disc_reg = self.disc_header.as_ref().and_then(|h| h.detected_region);
        self.config.region.resolve(disc_reg)
    }

    fn sync_region_hardware(&mut self) -> bool {
        let next = self.resolve_effective_region();
        if next != self.md.effective_region {
            let pal_changed = next.is_pal() != self.md.effective_region.is_pal();
            self.md.effective_region = next;
            self.md.vdp.is_pal = next.is_pal();
            if pal_changed {
                self.md.audio.reconfigure_region(next);
            }
            return true;
        }
        false
    }

    /// Sets user region preference (`Auto`, `Us`, `Jp`, `Eu`).
    /// Returns `true` if the resolved TV timing / hardware region changed.
    pub fn set_region(&mut self, region: McdRegion) -> bool {
        self.config.region = region;
        let changed = self.sync_region_hardware();
        if changed && self.exp.bios_set.has_any() {
            // Re-select regional BYO BIOS cleanly when region changes.
            self.reset(ResetKind::Hard);
        }
        changed
    }

    /// Selects 3-button (`false`) or 6-button (`true`) pad protocol across Ports 1–4.
    pub fn set_pad_mode(&mut self, six_button: bool) {
        let mode = McdPadMode::from_six_button(six_button);
        self.config.pad_mode = mode;
        self.md.input.pad_mode = mode;
    }

    /// Updates Mega-CD video options (`deinterlace_bob` and `composite_blend`) without reset.
    pub fn set_video_options(&mut self, options: McdVideoOptions) {
        self.config.video_options = options;
        self.md.vdp.set_video_options(options.to_md_video_options());
    }

    #[inline]
    pub const fn video_options(&self) -> McdVideoOptions {
        self.config.video_options
    }

    pub fn video_options_json(&self) -> String {
        self.config.video_options.to_json()
    }

    /// Enables or disables the `128 KiB` Backup RAM Cartridge (`$400000..=$7FFFFF`).
    /// Returns `true` if the cartridge attachment state changed.
    pub fn set_bram_cart_enabled(&mut self, enabled: bool) -> bool {
        let changed = self.config.bram_cart_enabled != enabled;
        self.config.bram_cart_enabled = enabled;
        self.exp.bram.cart_enabled = enabled;
        changed
    }

    /// Applies combined Mega-CD runtime configuration atomically, returning `true` when hardware
    /// timing or BRAM cartridge attachment changed (signaling rewind clear).
    pub fn set_config(&mut self, config: McdConfig) -> bool {
        let region_changed = self.set_region(config.region);
        self.set_pad_mode(config.pad_mode.is_six_button());
        self.set_video_options(config.video_options);
        let cart_changed = self.set_bram_cart_enabled(config.bram_cart_enabled);
        region_changed || cart_changed
    }

    /// Unmounts an optional local BYO BIOS slot (`"mcd-bios-jp"`, `"mcd-bios-us"`,
    /// `"mcd-bios-eu"`), reverting to the Clean-Room HLE CD Boot Stub.
    pub fn clear_firmware(&mut self, slot_id: &str) -> Result<(), CoreError> {
        self.exp.bios_set.clear(slot_id)?;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Exports persistent media bytes for OPFS / CLI persistence:
    /// - `0` (`DISC`): empty (discs are read-only host media)
    /// - `1` (`BRAM_INTERNAL`): `8 KiB` Internal Backup RAM
    /// - `2` (`BRAM_CART`): `128 KiB` Backup RAM Cartridge (when enabled)
    pub fn export_media_bytes(&self, slot_id: u8) -> Vec<u8> {
        match slot_id {
            media_slots::BRAM_INTERNAL => self.exp.bram.export_internal_bytes(),
            media_slots::BRAM_CART => self.exp.bram.export_cart_bytes(),
            _ => Vec::new(),
        }
    }

    // ---- Optical Disc Loading, `.cue` Staging & Multi-Disc Hot-Swap ----

    /// Stages a companion `.cue` track file (`game.bin`, `track02.wav`, etc.) before calling
    /// [`Self::load_cue_manifest`].
    pub fn mount_cue_track(&mut self, name: &str, bytes: Vec<u8>) {
        let key = cue_track_basename(name);
        if let Some((_, existing)) = self
            .staged_cue_tracks
            .iter_mut()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
        {
            *existing = bytes;
        } else {
            self.staged_cue_tracks.push((key.to_string(), bytes));
        }
    }

    /// Clears all staged `.cue` companion track buffers.
    pub fn clear_cue_tracks(&mut self) {
        self.staged_cue_tracks.clear();
    }

    /// Parses a `.cue` manifest using previously staged track files from [`Self::mount_cue_track`]
    /// and boots the resulting Mega-CD optical disc.
    pub fn load_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        self.load_cue_manifest_internal(cue_text, false)
    }

    /// Parses a `.cue` manifest using previously staged track files from [`Self::mount_cue_track`]
    /// and hot-swaps the disc (`hot_swap = true`) without resetting Main WRAM / Sub PRG-RAM.
    pub fn swap_cue_manifest(&mut self, cue_text: &str) -> Result<(), CoreError> {
        self.load_cue_manifest_internal(cue_text, true)
    }

    fn load_cue_manifest_internal(
        &mut self,
        cue_text: &str,
        hot_swap: bool,
    ) -> Result<(), CoreError> {
        let sheet = parse_cue(cue_text)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to parse Mega-CD CUE: {e}")))?;

        let mut resolved: Vec<Option<usize>> = Vec::with_capacity(sheet.files.len());
        let mut use_counts = vec![0usize; self.staged_cue_tracks.len()];
        for cf in &sheet.files {
            let want = cue_track_basename(&cf.filename);
            if let Some(idx) = self
                .staged_cue_tracks
                .iter()
                .position(|(k, _)| k.eq_ignore_ascii_case(want))
            {
                resolved.push(Some(idx));
                use_counts[idx] += 1;
            } else if !cf.tracks.is_empty()
                && cf.tracks.iter().all(|t| matches!(t.mode, TrackMode::Audio))
            {
                resolved.push(None);
            } else {
                return Err(CoreError::InvalidMedia(format!(
                    "missing staged Mega-CD CUE track file '{}'",
                    cf.filename
                )));
            }
        }

        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.files.len());
        for entry in resolved {
            if let Some(idx) = entry {
                let bytes = if use_counts[idx] == 1 {
                    core::mem::take(&mut self.staged_cue_tracks[idx].1)
                } else {
                    self.staged_cue_tracks[idx].1.clone()
                };
                files.push(Box::new(MemoryBlockStorage::new_read_only(bytes)));
            } else {
                files.push(Box::new(MemoryBlockStorage::new_read_only(Vec::new())));
            }
        }
        self.staged_cue_tracks.clear();
        if hot_swap {
            self.swap_cue_files(cue_text, files)
        } else {
            self.mount_cue_files(cue_text, files)
        }
    }

    /// Mounts a `.cue` manifest with explicit [`BlockStorage`] backing files and boots the disc.
    pub fn mount_cue_files(
        &mut self,
        cue_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<(), CoreError> {
        let disc = CueCdImage::open_cue_str(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Mega-CD CUE: {e}")))?;
        self.mount_disc_image(Box::new(disc), false);
        Ok(())
    }

    /// Hot-swaps a `.cue` manifest with explicit [`BlockStorage`] backing files without reset.
    pub fn swap_cue_files(
        &mut self,
        cue_text: &str,
        files: Vec<Box<dyn BlockStorage>>,
    ) -> Result<(), CoreError> {
        let disc = CueCdImage::open_cue_str(cue_text, files)
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Mega-CD CUE: {e}")))?;
        self.mount_disc_image(Box::new(disc), true);
        Ok(())
    }

    /// Mounts or hot-swaps a [`CdImage`] directly into the Mega-CD CDD tray.
    pub fn mount_disc_image(&mut self, disc: Box<dyn CdImage>, hot_swap: bool) {
        self.install_disc_internal(disc, hot_swap, false);
    }

    /// Mounts a multi-disc optical set (e.g. loaded from an `.m3u` playlist) into the CDD tray
    /// and boots Disc 0 cleanly.
    pub fn mount_multi_disc(&mut self, discs: Vec<Box<dyn CdImage>>) -> Result<(), CoreError> {
        if discs.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "cannot mount empty Mega-CD multi-disc set",
            )));
        }
        self.exp.cdd.tray = wasmulator_cdrom_drive::DiscTray::with_discs(discs);
        let fp = self
            .exp
            .cdd
            .tray
            .active_disc()
            .map_or([0u8; 32], CdImage::disc_fingerprint);
        let mut sec0 = [0u8; USER_DATA_SIZE];
        let parsed = if self.exp.cdd.tray.read_sector_data(0, &mut sec0).is_ok() {
            McdDiscHeader::parse(&sec0)
        } else {
            None
        };
        self.media_fingerprint = fp;
        self.disc_header = parsed;
        self.using_built_in_smoke = false;
        let _ = self.sync_region_hardware();
        self.reset(ResetKind::Hard);
        Ok(())
    }

    /// Hot-swaps to disc index `slot` inside a mounted multi-disc `.m3u` set without resetting RAM.
    pub fn select_disc_slot(&mut self, slot: usize) -> Result<(), CoreError> {
        self.exp.cdd.tray.hot_swap(slot).map_err(|e| {
            CoreError::InvalidMedia(format!("failed to select Mega-CD disc {slot}: {e}"))
        })?;
        if let Ok(active) = self.exp.cdd.tray.active_disc() {
            self.media_fingerprint = active.disc_fingerprint();
        }
        Ok(())
    }

    /// Hot-swaps an optical disc (`BlockStorage`: `.chd`/`.iso`/`.bin`) without resetting RAM.
    pub fn swap_disc(&mut self, mut storage: Box<dyn BlockStorage>) -> Result<(), CoreError> {
        if storage_looks_like_cue_text(storage.as_mut()) {
            return Err(CoreError::InvalidMedia(String::from(
                "raw .cue text requires companion track files; call mount_cue_track + load_cue_manifest",
            )));
        }
        let disc = open_mcd_single_disc(storage)?;
        self.install_disc_internal(disc, true, false);
        Ok(())
    }

    fn install_disc_internal(
        &mut self,
        mut disc: Box<dyn CdImage>,
        hot_swap: bool,
        is_smoke: bool,
    ) {
        let fp = disc.disc_fingerprint();
        let mut sec0 = [0u8; USER_DATA_SIZE];
        let parsed = if disc.read_sector_data(0, &mut sec0).is_ok() {
            McdDiscHeader::parse(&sec0)
        } else {
            None
        };

        self.media_fingerprint = fp;
        self.disc_header = parsed;
        self.using_built_in_smoke = is_smoke;

        if hot_swap {
            self.exp.cdd.hot_swap_disc(disc);
            return;
        }

        self.exp.cdd.mount_disc(disc);
        let _ = self.sync_region_hardware();
        self.reset(ResetKind::Hard);
    }

    // ---- Triple-CPU + Gate Array / ASIC / CDD / CDC + Audio Slice Scheduler ----

    /// Advances Main 68k, Sub 68k (`12.5 MHz`), Z80, Gate Array timers, ASIC, CDD/CDC, and
    /// mixed RF5C164 + CD-DA + YM2612 + PSG audio by `master_cycles`.
    fn run_master_slice(&mut self, master_cycles: u32) -> (u64, u64) {
        let mut remaining = master_cycles;
        let mut total_main_cyc = 0u64;
        let mut total_main_ins = 0u64;

        while remaining > 0 {
            let chunk = remaining.min(MCD_SLICE_QUANTUM_MASTER);
            let (c, i, advanced) = self.run_quantum(chunk);
            let step = advanced.clamp(1, remaining);
            remaining -= step;
            total_main_cyc += c;
            total_main_ins += i;
        }

        (total_main_cyc, total_main_ins)
    }

    fn service_reset_strobes(&mut self) {
        if self.md.z80_reset_strobe {
            self.md.z80_reset_strobe = false;
            self.z80.reset();
            self.z80.set_int_line(false);
            self.z80_int_lines = 0;
        }

        // Real Sub 68k cannot fetch SSP/PC vectors until BOTH `SRES = 1` and `SBRQ = 0`.
        if self.exp.gate.sub_reset_strobe && self.exp.gate.sub_can_run() {
            self.exp.gate.sub_reset_strobe = false;
            self.reset_sub_cpu();
        }
    }

    fn run_quantum(&mut self, max_master_cycles: u32) -> (u64, u64, u32) {
        let mut main_cyc = 0u64;
        let mut main_ins = 0u64;

        // 1. Main Motorola 68000 (`master / 7`, via zero-overhead `MdExpandedBus`) with signed
        //    overshoot debt and proportional early yield on Main COMM writes.
        let budget_master = i32::try_from(max_master_cycles).unwrap_or(i32::MAX);
        let mut rem_main = self.main_m68k_master_accum + budget_master;
        let mut yielded = false;
        while rem_main >= MCD_MAIN_M68K_CLOCK_DIV as i32 {
            if self.md.dma_stall_master_cycles > 0 {
                let avail = rem_main as u32;
                let consumed = avail.min(self.md.dma_stall_master_cycles);
                self.md.dma_stall_master_cycles -= consumed;
                rem_main -= consumed as i32;
                self.md.line_master_offset = self.md.line_master_offset.saturating_add(consumed);
                self.md.vdp.line_master_pos = self.md.line_master_offset.min(3419) as u16;
                continue;
            }
            let budget_68k = (rem_main as u32) / MCD_MAIN_M68K_CLOCK_DIV;
            let mut ran = 0u32;
            self.exp.gate.comm_yield_hint = false;
            {
                let mut bus = McdM68kBus::Main(MdExpandedBus::new(&mut self.md, &mut self.exp));
                while ran < budget_68k {
                    if bus.should_yield() {
                        break;
                    }
                    let cyc = self.main_m68k.step(&mut bus);
                    ran = ran.saturating_add(cyc);
                    main_ins += 1;
                }
            }
            main_cyc += u64::from(ran);
            let used_master = (ran.saturating_mul(MCD_MAIN_M68K_CLOCK_DIV)) as i32;
            rem_main -= used_master;

            if self.exp.gate.comm_yield_hint {
                self.exp.gate.comm_yield_hint = false;
                yielded = true;
                break;
            }
            if ran == 0 {
                break;
            }
        }

        // On early yield, advance Sub/Z80/Audio only by the master cycles Main actually elapsed
        // so `main_m68k_master_accum` never accumulates lag across quanta!
        let advanced_master = if yielded && rem_main > 0 {
            let adv = (budget_master - rem_main).clamp(1, budget_master);
            self.main_m68k_master_accum = rem_main - (budget_master - adv);
            adv as u32
        } else {
            self.main_m68k_master_accum = rem_main;
            max_master_cycles
        };

        self.service_reset_strobes();

        // 2. Zilog Z80 Sound Sub-CPU (`master / 15`) with signed overshoot debt
        self.z80_master_accum += advanced_master as i32;
        if self.z80_master_accum >= MCD_Z80_CLOCK_DIV as i32 {
            let z80_budget = (self.z80_master_accum as u32) / MCD_Z80_CLOCK_DIV;
            if self.md.z80_can_run() {
                let mut zbus = MdExpandedZ80BusView {
                    md: &mut self.md,
                    exp: &mut self.exp,
                };
                let ran = self.z80.run_cycles(&mut zbus, z80_budget);
                if ran > 0 {
                    self.z80_master_accum -= (ran.saturating_mul(MCD_Z80_CLOCK_DIV)) as i32;
                } else {
                    self.z80_master_accum %= MCD_Z80_CLOCK_DIV as i32;
                }
            } else {
                self.z80_master_accum %= MCD_Z80_CLOCK_DIV as i32;
            }
        }

        // 3. Sub Motorola 68000 (`12.5 MHz` exact rational crystal divider against NTSC/PAL master)
        let master_hz_u32 = self.md.effective_region.master_clock_hz();
        let master_hz = u64::from(master_hz_u32);
        let total_sub_num = self
            .sub_m68k_master_accum
            .saturating_add(u64::from(advanced_master) * u64::from(MCD_SUB_M68K_CLOCK_HZ));
        let sub_budget = (total_sub_num / master_hz) as u32;
        self.sub_m68k_master_accum = total_sub_num % master_hz;

        if sub_budget > 0 {
            self.step_sub_domain(sub_budget);
        }

        // 4. Advance unified audio mixer: YM2612 + SN76489 + Ricoh RF5C164 + Red Book CD-DA
        self.md.pending_audio_master_cycles = self
            .md
            .pending_audio_master_cycles
            .saturating_add(advanced_master);
        let exp = &mut self.exp;
        self.md
            .catch_up_audio_with_mixer(|| exp.step_external_audio_for_fm_sample(master_hz_u32));

        (main_cyc, main_ins, advanced_master)
    }

    fn reset_sub_cpu(&mut self) {
        self.sub_m68k = CpuM68k::new();
        self.sub_m68k_cycle_accum = 0;
        let mut sub_bus = McdM68kBus::Sub(McdSubBus { exp: &mut self.exp });
        self.sub_m68k.reset(&mut sub_bus);
    }

    /// Advances Sub 68k CPU (carrying signed overshoot debt), Gate Array Stopwatch/Timer (`INT3`),
    /// ASIC (`INT1`), and CDD/CDC (`INT4`/`INT5`/`INT6`) by exact crystal `sub_cycles` (`12.5 MHz`).
    fn step_sub_domain(&mut self, sub_cycles: u32) {
        // 1. Sub 68000 execution (when `SRES = 1` and `SBRQ = 0`)
        if self.exp.gate.sub_can_run() {
            self.sub_m68k_cycle_accum += sub_cycles as i32;
            while self.sub_m68k_cycle_accum > 0 {
                let cyc = {
                    let mut sbus = McdM68kBus::Sub(McdSubBus { exp: &mut self.exp });
                    self.sub_m68k.step(&mut sbus)
                };
                if let Some(trap_id) = self.exp.hle_trap_pending.take() {
                    dispatch_sub_hle_trap(trap_id, &mut self.sub_m68k, &mut self.exp);
                }
                if cyc == 0 {
                    break;
                }
                self.sub_m68k_cycle_accum -= cyc as i32;
            }
        } else {
            self.sub_m68k_cycle_accum = 0;
        }

        // 2. Gate Array 12-bit Stopwatch & Programmable Timer (`INT3`)
        self.exp.gate.tick_timers(sub_cycles);

        // 3. ASIC Affine Stamp Blitter cycle-paced completion (`INT1` `GFX`)
        if self.exp.asic.tick(sub_cycles) {
            self.exp.gate.raise_sub_irq(sub_irq::GFX);
        }

        // 4. CDD 75 Hz sector cadence, CDC decode (`INT5`), and Subcode (`INT6`)
        let cdd_ev = self.exp.cdd.tick(sub_cycles, &mut self.exp.cdc);
        if cdd_ev.irq_cdd {
            self.exp.gate.raise_sub_irq(sub_irq::CDD);
        }
        if cdd_ev.irq_cdc {
            self.exp.gate.raise_sub_irq(sub_irq::CDC);
        }
        if cdd_ev.irq_subcode {
            self.exp.gate.raise_sub_irq(sub_irq::SUBCODE);
        }
    }

    /// Applies active `McdActionReplayDecoder` / `McdActionReplayProgram` Big-Endian RAM cheats
    /// across Regions `0=MAIN_WRAM`, `1=PRG_RAM`, and `2=WORD_RAM`, marking dirty pages cleanly.
    fn apply_active_ram_cheats(&mut self) {
        if !self.cheats.table().has_active_cheats() {
            return;
        }
        let mut wram_dirty: Vec<u32> = Vec::new();
        let mut prg_dirty: Vec<u32> = Vec::new();
        let mut word_dirty: Vec<u32> = Vec::new();

        {
            let mut banks = (
                self.md.wram.as_mut_slice(),
                self.exp.prg_ram.as_mut_slice(),
                self.exp.word_ram.as_mut_slice(),
            );
            let _ = self.cheats.apply_frame_ram_cheats(
                &mut banks,
                |(main, prg, word), region_id, addr, width| {
                    let buf: &[u8] = match region_id {
                        MCD_CHEAT_REGION_MAIN_WRAM => main,
                        MCD_CHEAT_REGION_PRG_RAM => prg,
                        MCD_CHEAT_REGION_WORD_RAM => word,
                        _ => return None,
                    };
                    let n = width.byte_len();
                    let off = (addr as usize) % buf.len();
                    if off + n > buf.len() {
                        return None;
                    }
                    Some(match width {
                        CheatWidth::U8 => u32::from(buf[off]),
                        CheatWidth::U16 => u32::from(u16::from_be_bytes([buf[off], buf[off + 1]])),
                        CheatWidth::U32 => {
                            u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
                        }
                    })
                },
                |(main, prg, word), region_id, addr, val, width| {
                    let (buf, kind): (&mut [u8], u8) = match region_id {
                        MCD_CHEAT_REGION_MAIN_WRAM => (main, 0),
                        MCD_CHEAT_REGION_PRG_RAM => (prg, 1),
                        MCD_CHEAT_REGION_WORD_RAM => (word, 2),
                        _ => return,
                    };
                    let n = width.byte_len();
                    let off = (addr as usize) % buf.len();
                    if off + n > buf.len() {
                        return;
                    }
                    match width {
                        CheatWidth::U8 => buf[off] = val as u8,
                        CheatWidth::U16 => {
                            buf[off..off + 2].copy_from_slice(&(val as u16).to_be_bytes());
                        }
                        CheatWidth::U32 => {
                            buf[off..off + 4].copy_from_slice(&val.to_be_bytes());
                        }
                    }
                    for i in 0..n {
                        let p = (off + i) as u32;
                        match kind {
                            0 => wram_dirty.push(p),
                            1 => prg_dirty.push(p),
                            _ => word_dirty.push(p),
                        }
                    }
                },
            );
        }

        for p in wram_dirty {
            self.md.dirty_pages.mark_addr_dirty(p);
        }
        for p in prg_dirty {
            self.exp.prg_dirty.mark_addr_dirty(p);
        }
        for p in word_dirty {
            self.exp.word_dirty.mark_addr_dirty(p);
        }
    }

    fn check_exec_breakpoint(&self) -> Option<u32> {
        let main_pc = self.main_m68k.pc & 0x00FF_FFFF;
        let sub_pc = self.sub_m68k.pc & 0x00FF_FFFF;
        let z80_pc = u32::from(self.z80.pc);
        self.breakpoints
            .iter()
            .find(|bp| {
                bp.enabled
                    && bp.kind == BreakpointKind::Execute
                    && match bp.cpu_id {
                        0 => (bp.addr & 0x00FF_FFFF) == main_pc,
                        1 => (bp.addr & 0x00FF_FFFF) == sub_pc,
                        2 => (bp.addr & 0xFFFF) == z80_pc,
                        _ => false,
                    }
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
}

impl Machine for McdMachine {
    fn descriptor(&self) -> &'static SystemDescriptor {
        descriptor_for_region(self.md.effective_region)
    }

    fn reset(&mut self, kind: ResetKind) {
        let hard = kind == ResetKind::Hard;
        self.md.reset(hard);
        self.md.set_expansion_attached(true);
        self.exp.reset(hard);
        self.exp.bram.cart_enabled = self.config.bram_cart_enabled;
        self.exp.bram.ensure_formatted();

        self.main_m68k_master_accum = 0;
        self.sub_m68k_master_accum = 0;
        self.sub_m68k_cycle_accum = 0;
        self.z80_master_accum = 0;
        self.z80_int_lines = 0;
        self.current_scanline = 0;

        if hard {
            self.frame_number = 0;
            self.main_m68k = CpuM68k::new();
            self.sub_m68k = CpuM68k::new();
            self.z80.power_on();
        } else {
            self.z80.reset();
        }
        self.z80.set_int_line(false);
        self.z80.set_nmi_line(false);

        // Select regional BYO BIOS if mounted, otherwise activate Clean-Room HLE CD Boot Stub!
        if let Some(byo) = self
            .exp
            .bios_set
            .select_for_region(self.md.effective_region)
        {
            self.exp.active_bios.copy_from_slice(byo);
            self.exp.using_byo_bios = true;
            self.hle_ip_entry_pc = 0;
            self.hle_sp_entry_pc = 0;
            // Real hardware: Sub 68k starts held in reset with reset strobe latched, and
            // `hint_vector` resets to `0xFFFF` until BYO BIOS writes `$A12006`.
            self.exp.gate.hint_vector = 0xFFFF;
            self.exp.gate.sub_reset_released = false;
            self.exp.gate.sub_bus_req = true;
            self.exp.gate.sub_reset_strobe = true;
        } else {
            self.exp.using_byo_bios = false;
            let loaded = load_disc_ip_sp_hle(&mut self.exp, self.md.wram.as_mut_slice());
            if loaded.header.is_some() {
                self.disc_header = loaded.header;
                let _ = self.sync_region_hardware();
            }
            self.hle_ip_entry_pc = loaded.ip_entry_pc;
            self.hle_sp_entry_pc = loaded.sp_entry_pc;
            self.exp.active_bios = build_hle_main_boot_rom(self.hle_ip_entry_pc);
            self.exp.gate.hint_vector = (MCD_MAIN_RAM_HINT_VEC & 0xFFFF) as u16;
            install_hle_sub_bios_module(
                &mut self.exp.prg_ram,
                loaded.sp_init_pc,
                loaded.sp_main_pc,
                loaded.sp_int2_pc,
            );
            // Release Sub 68k cleanly to execute SP from `$006000` (just as BIOS boot does!).
            self.exp.gate.sub_reset_released = true;
            self.exp.gate.sub_bus_req = false;
            self.exp.gate.sub_reset_strobe = false;
        }

        // Reset Main 68000 through `McdM68kBus::Main` so it fetches SSP/PC from `active_bios`.
        {
            let mut bus = McdM68kBus::Main(MdExpandedBus::new(&mut self.md, &mut self.exp));
            self.main_m68k.reset(&mut bus);
        }
        // Reset Sub 68000 if running under HLE boot.
        if self.exp.gate.sub_can_run() {
            self.reset_sub_cpu();
        }
        self.md.z80_reset_strobe = false;
        self.md.dirty_pages.clear();
        self.exp.prg_dirty.clear();
        self.exp.word_dirty.clear();
        self.exp.pcm_dirty.clear();
        self.exp.z80_dirty_pages = 0;
    }

    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError> {
        self.md.input.latch_input(ctx.input);
        self.apply_active_ram_cheats();

        let total_lines = self.md.effective_region.lines_per_frame();
        let mut total_main_cycles = 0u64;
        let mut total_main_instrs = 0u64;

        for line in 0..total_lines {
            self.current_scanline = line;
            self.md.line_master_offset = 0;
            self.md.vdp.begin_scanline(line);

            let act_h = self.md.vdp.active_height();
            if line == act_h {
                self.md.vdp.enter_vblank();
                self.z80.set_int_line(true);
                self.z80_int_lines = 1;
            }

            // Phase 1: Active display portion of scanline (`2560` master cycles)
            let (c1, i1) = self.run_master_slice(MCD_ACTIVE_MASTER_CYCLES_PER_LINE);
            total_main_cycles += c1;
            total_main_instrs += i1;

            // Transition to HBlank: render MD VDP scanline & step HINT counter
            self.md.vdp.set_hblank(true);
            if line < act_h {
                self.md.vdp.render_scanline(line, ctx.present_video);
            }
            self.md.vdp.step_hint_counter(line);

            // Phase 2: HBlank portion of scanline (`860` master cycles)
            let (c2, i2) = self.run_master_slice(MCD_HBLANK_MASTER_CYCLES_PER_LINE);
            total_main_cycles += c2;
            total_main_instrs += i2;

            // End-of-scanline housekeeping
            self.md.vdp.drain_fifo_scanline();
            self.md.input.tick_scanline();
            if self.z80_int_lines > 0 {
                self.z80_int_lines -= 1;
                if self.z80_int_lines == 0 {
                    self.z80.set_int_line(false);
                }
            }
        }

        self.md.vdp.end_frame();
        if ctx.present_video {
            self.md.vdp.present_to_video_sink(ctx.video);
        }
        let audio_frames = self.md.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);
        self.frame_number = self.frame_number.wrapping_add(1);

        let persistent_dirty = self.exp.bram.is_dirty();

        Ok(FrameStats {
            cycles_executed: total_main_cycles,
            instructions_executed: total_main_instrs,
            frame_number: self.frame_number,
            audio_frames_produced: audio_frames,
            gpu_command_bytes: 0,
            video_updated: ctx.present_video,
            persistent_dirty,
            rumble: [[0; 2]; 4],
        })
    }

    fn step_cycles(
        &mut self,
        max_cycles: u32,
        ctx: &mut FrameContext<'_>,
    ) -> Result<StepStats, CoreError> {
        self.md.input.latch_input(ctx.input);
        let has_mem_bp = self
            .breakpoints
            .iter()
            .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.md.track_mem_access = has_mem_bp;
        self.exp.track_sub_mem_access = has_mem_bp;

        let mut cycles = 0u32;
        let mut instrs = 0u32;
        let mut hit_bp = None;

        while cycles < max_cycles {
            self.md.step_mem_accesses.clear();
            self.exp.sub_step_mem_accesses.clear();

            let c = {
                let mut bus = McdM68kBus::Main(MdExpandedBus::new(&mut self.md, &mut self.exp));
                self.main_m68k.step(&mut bus)
            };
            cycles = cycles.saturating_add(c);
            instrs = instrs.saturating_add(1);

            self.service_reset_strobes();

            let master = c.saturating_mul(MCD_MAIN_M68K_CLOCK_DIV);
            // Step Z80 and Sub 68k proportionally
            self.z80_master_accum += master as i32;
            if self.z80_master_accum >= MCD_Z80_CLOCK_DIV as i32 {
                let z80_budget = (self.z80_master_accum as u32) / MCD_Z80_CLOCK_DIV;
                if self.md.z80_can_run() {
                    let mut zbus = MdExpandedZ80BusView {
                        md: &mut self.md,
                        exp: &mut self.exp,
                    };
                    let ran = self.z80.run_cycles(&mut zbus, z80_budget);
                    if ran > 0 {
                        self.z80_master_accum -= (ran.saturating_mul(MCD_Z80_CLOCK_DIV)) as i32;
                    } else {
                        self.z80_master_accum %= MCD_Z80_CLOCK_DIV as i32;
                    }
                } else {
                    self.z80_master_accum %= MCD_Z80_CLOCK_DIV as i32;
                }
            }

            let master_hz = u64::from(self.md.effective_region.master_clock_hz());
            let total_sub_num = self
                .sub_m68k_master_accum
                .saturating_add(u64::from(master) * u64::from(MCD_SUB_M68K_CLOCK_HZ));
            let sub_budget = (total_sub_num / master_hz) as u32;
            self.sub_m68k_master_accum = total_sub_num % master_hz;
            if sub_budget > 0 {
                self.step_sub_domain(sub_budget);
            }

            self.md.pending_audio_master_cycles =
                self.md.pending_audio_master_cycles.saturating_add(master);

            if has_mem_bp {
                for &(raw_cpu, addr, _, is_write) in &self.md.step_mem_accesses {
                    // Remap MdBus Z80 cpu_id `1` -> Triple-CPU Z80 cpu_id `2`
                    let cpu_id = if raw_cpu == 1 { 2 } else { raw_cpu };
                    if let Some(id) = self.check_mem_breakpoint(cpu_id, addr, is_write) {
                        hit_bp = Some(id);
                        break;
                    }
                }
                if hit_bp.is_none() {
                    for &(cpu_id, addr, _, is_write) in &self.exp.sub_step_mem_accesses {
                        if let Some(id) = self.check_mem_breakpoint(cpu_id, addr, is_write) {
                            hit_bp = Some(id);
                            break;
                        }
                    }
                }
                if hit_bp.is_some() {
                    break;
                }
            }
            if let Some(id) = self.check_exec_breakpoint() {
                hit_bp = Some(id);
                break;
            }
        }

        self.md.track_mem_access = false;
        self.exp.track_sub_mem_access = false;
        let master_hz = self.md.effective_region.master_clock_hz();
        let exp = &mut self.exp;
        self.md
            .catch_up_audio_with_mixer(|| exp.step_external_audio_for_fm_sample(master_hz));
        let _ = self.md.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: instrs,
            frame_completed: false,
            hit_breakpoint: hit_bp,
        })
    }

    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        mut probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError> {
        self.md.input.latch_input(ctx.input);
        let pc_before = self.main_m68k.pc & 0x00FF_FFFF;
        let opcode = u32::from(self.main_m68k.ird);

        if let Some(p) = probe.as_deref_mut() {
            let mut regs = [0u32; 16];
            regs[0..8].copy_from_slice(&self.main_m68k.d);
            regs[8..16].copy_from_slice(&self.main_m68k.a);
            p.on_cpu_trace(&CpuTraceRecord {
                cpu_id: 0,
                cycle: self.main_m68k.total_cycles,
                pc: pc_before,
                opcode,
                regs,
                flags: u32::from(self.main_m68k.sr),
            });
        }

        let has_mem_bp = probe.is_some()
            || self
                .breakpoints
                .iter()
                .any(|bp| bp.enabled && bp.kind != BreakpointKind::Execute);
        self.md.track_mem_access = has_mem_bp;
        self.exp.track_sub_mem_access = has_mem_bp;
        self.md.step_mem_accesses.clear();
        self.exp.sub_step_mem_accesses.clear();

        let cycles = {
            let mut bus = McdM68kBus::Main(MdExpandedBus::new(&mut self.md, &mut self.exp));
            self.main_m68k.step(&mut bus)
        };

        self.service_reset_strobes();

        let master = cycles.saturating_mul(MCD_MAIN_M68K_CLOCK_DIV);
        let master_hz_u32 = self.md.effective_region.master_clock_hz();
        let master_hz = u64::from(master_hz_u32);
        let total_sub_num = self
            .sub_m68k_master_accum
            .saturating_add(u64::from(master) * u64::from(MCD_SUB_M68K_CLOCK_HZ));
        let sub_budget = (total_sub_num / master_hz) as u32;
        self.sub_m68k_master_accum = total_sub_num % master_hz;
        if sub_budget > 0 {
            self.step_sub_domain(sub_budget);
        }

        self.md.track_mem_access = false;
        self.exp.track_sub_mem_access = false;

        if let Some(p) = probe {
            for &(raw_cpu, addr, val, is_write) in &self.md.step_mem_accesses {
                let cpu_id = if raw_cpu == 1 { 2 } else { raw_cpu };
                p.on_memory_access(cpu_id, addr, val, is_write);
            }
            for &(cpu_id, addr, val, is_write) in &self.exp.sub_step_mem_accesses {
                p.on_memory_access(cpu_id, addr, val, is_write);
            }
        }

        self.md.pending_audio_master_cycles =
            self.md.pending_audio_master_cycles.saturating_add(master);
        let exp = &mut self.exp;
        self.md
            .catch_up_audio_with_mixer(|| exp.step_external_audio_for_fm_sample(master_hz_u32));
        let _ = self.md.audio.flush_audio(ctx.audio, ctx.drc_fill_ratio);

        let hit_bp =
            self.md
                .step_mem_accesses
                .iter()
                .find_map(|&(raw_cpu, addr, _, is_write)| {
                    let cpu_id = if raw_cpu == 1 { 2 } else { raw_cpu };
                    self.check_mem_breakpoint(cpu_id, addr, is_write)
                })
                .or_else(|| {
                    self.exp.sub_step_mem_accesses.iter().find_map(
                        |&(cpu_id, addr, _, is_write)| {
                            self.check_mem_breakpoint(cpu_id, addr, is_write)
                        },
                    )
                })
                .or_else(|| self.check_exec_breakpoint());

        Ok(StepStats {
            cycles_executed: cycles,
            instructions_executed: 1,
            frame_completed: false,
            hit_breakpoint: hit_bp,
        })
    }

    fn mount_media(
        &mut self,
        slot_id: u8,
        mut storage: Box<dyn BlockStorage>,
    ) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DISC => {
                if storage_looks_like_cue_text(storage.as_mut()) {
                    return Err(CoreError::InvalidMedia(String::from(
                        "raw .cue text requires companion track files; call mount_cue_track + load_cue_manifest",
                    )));
                }
                let disc = open_mcd_single_disc(storage)?;
                self.install_disc_internal(disc, false, false);
                Ok(())
            }
            media_slots::BRAM_INTERNAL => self.exp.bram.mount_internal_storage(storage),
            media_slots::BRAM_CART => self.exp.bram.mount_cart_storage(storage),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError> {
        match slot_id {
            media_slots::DISC => {
                let disc = build_synthetic_mcd_smoke_disc_for_case(self.smoke_case);
                self.install_disc_internal(disc, false, true);
                Ok(())
            }
            media_slots::BRAM_INTERNAL => self.exp.bram.eject_internal_storage(),
            media_slots::BRAM_CART => self.exp.bram.eject_cart_storage(),
            other => Err(CoreError::InvalidSlot(other)),
        }
    }

    fn mount_firmware(&mut self, slot_id: &str, data: Vec<u8>) -> Result<(), CoreError> {
        self.exp.bios_set.mount(slot_id, data)?;
        self.reset(ResetKind::Hard);
        Ok(())
    }

    fn media_fingerprint(&self) -> [u8; 32] {
        self.media_fingerprint
    }

    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError> {
        // Avoid duplicating 64 KiB PCM Wave RAM (already stored in dirty-tracked `"MAIN_RAM"`).
        let mut pcm_snap = self.exp.rf5c68.save_snapshot();
        pcm_snap.wave_ram.clear();

        let hw = McdHwSaveState {
            frame_number: self.frame_number,
            config: self.config,
            effective_region: self.md.effective_region,
            main_m68k_master_accum: self.main_m68k_master_accum,
            sub_m68k_master_accum: self.sub_m68k_master_accum,
            sub_m68k_cycle_accum: self.sub_m68k_cycle_accum,
            z80_master_accum: self.z80_master_accum,
            z80_busreq: self.md.z80_busreq,
            z80_reset: self.md.z80_reset,
            z80_bank: self.md.z80_bank,
            z80_int_lines: self.z80_int_lines,
            tmss_latch: self.md.tmss_latch,
            pending_audio_master_cycles: self.md.pending_audio_master_cycles,
            dma_stall_master_cycles: self.md.dma_stall_master_cycles,
            current_scanline: self.current_scanline,
            line_master_offset: self.md.line_master_offset,
            cdda_bresenham_accum: self.exp.cdda_bresenham_accum,
            using_byo_bios: self.exp.using_byo_bios,
            using_built_in_smoke: self.using_built_in_smoke,
            hle_ip_entry_pc: self.hle_ip_entry_pc,
            hle_sp_entry_pc: self.hle_sp_entry_pc,
            gate: self.exp.gate.clone(),
            asic: self.exp.asic.clone(),
            cdc: self.exp.cdc.save_state(),
            cdd: self.exp.cdd.save_state(),
            bram: self.exp.bram.save_state(),
            main_m68k: self.main_m68k.save_state(),
            sub_m68k: self.sub_m68k.save_state(),
            pcm: pcm_snap,
            vdp_md: self.md.vdp.save_state(),
            audio_md: self.md.audio.save_state(),
            input_md: self.md.input.save_state(),
        };
        writer.write_section_serde("MCD_HW", 1, &hw)?;
        writer.write_section_bytes("CPU_Z80", 1, &self.z80.to_bytes())?;

        // Contiguous `904 KiB` `"MAIN_RAM"` section tracked by `RewindBuffer`'s Dirty-Page XOR+lz4!
        let mut main_ram = Vec::with_capacity(MCD_MAIN_RAM_TOTAL_BYTES);
        main_ram.extend_from_slice(self.md.wram.as_slice());
        main_ram.extend_from_slice(self.exp.prg_ram.as_slice());
        main_ram.extend_from_slice(self.exp.word_ram.as_slice());
        main_ram.extend_from_slice(self.exp.rf5c68.wave_ram().as_slice());
        main_ram.extend_from_slice(self.md.z80_ram.as_slice());
        writer.write_section_bytes("MAIN_RAM", 1, &main_ram)?;
        Ok(())
    }

    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError> {
        reader.expect_system(SystemId::Mcd, MCD_SCHEMA_VERSION)?;

        let (_, hw): (u16, McdHwSaveState) = reader.read_section_serde("MCD_HW")?;
        let (_, z80_raw) = reader.read_section_bytes("CPU_Z80")?;
        if z80_raw.len() != CPU_Z80_STATE_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Mega-CD Z80 CPU state length ({}, expected {})",
                z80_raw.len(),
                CPU_Z80_STATE_BYTES
            )));
        }
        let mut z80_arr = [0u8; CPU_Z80_STATE_BYTES];
        z80_arr.copy_from_slice(z80_raw);

        let (_, main_ram) = reader.read_section_bytes("MAIN_RAM")?;
        if main_ram.len() != MCD_MAIN_RAM_TOTAL_BYTES {
            return Err(CoreError::InvalidState(format!(
                "invalid Mega-CD MAIN_RAM length ({}, expected {})",
                main_ram.len(),
                MCD_MAIN_RAM_TOTAL_BYTES
            )));
        }

        let main_st = hw.main_m68k;
        let sub_st = hw.sub_m68k;
        let mut pcm_st = hw.pcm;
        let vdp_md_st = hw.vdp_md;
        let audio_md_st = hw.audio_md;
        let input_md_st = hw.input_md;

        self.frame_number = hw.frame_number;
        self.config = hw.config;
        self.md.effective_region = hw.effective_region;
        self.md.set_expansion_attached(true);
        self.main_m68k_master_accum = hw.main_m68k_master_accum;
        self.sub_m68k_master_accum = hw.sub_m68k_master_accum;
        self.sub_m68k_cycle_accum = hw.sub_m68k_cycle_accum;
        self.z80_master_accum = hw.z80_master_accum;
        self.md.z80_busreq = hw.z80_busreq;
        self.md.z80_reset = hw.z80_reset;
        self.md.z80_reset_strobe = false;
        self.md.z80_bank = hw.z80_bank;
        self.z80_int_lines = hw.z80_int_lines;
        self.md.tmss_latch = hw.tmss_latch;
        self.md.pending_audio_master_cycles = hw.pending_audio_master_cycles;
        self.md.dma_stall_master_cycles = hw.dma_stall_master_cycles;
        self.current_scanline = hw.current_scanline;
        self.md.line_master_offset = hw.line_master_offset;
        self.exp.cdda_bresenham_accum = hw.cdda_bresenham_accum;
        self.exp.using_byo_bios = hw.using_byo_bios;
        self.using_built_in_smoke = hw.using_built_in_smoke;
        self.hle_ip_entry_pc = hw.hle_ip_entry_pc;
        self.hle_sp_entry_pc = hw.hle_sp_entry_pc;

        if !self.exp.using_byo_bios {
            self.exp.active_bios = build_hle_main_boot_rom(self.hle_ip_entry_pc);
        } else if let Some(byo) = self
            .exp
            .bios_set
            .select_for_region(self.md.effective_region)
        {
            self.exp.active_bios.copy_from_slice(byo);
        }

        self.main_m68k.load_state(&main_st);
        self.sub_m68k.load_state(&sub_st);
        self.z80 = CpuZ80::from_bytes(&z80_arr);

        // Unpack contiguous `904 KiB` `"MAIN_RAM"`
        let mut cursor = 0usize;
        self.md
            .wram
            .copy_from_slice(&main_ram[cursor..cursor + MD_WRAM_BYTES]);
        cursor += MD_WRAM_BYTES;
        self.exp
            .prg_ram
            .copy_from_slice(&main_ram[cursor..cursor + MCD_PRG_RAM_BYTES]);
        cursor += MCD_PRG_RAM_BYTES;
        self.exp
            .word_ram
            .copy_from_slice(&main_ram[cursor..cursor + MCD_WORD_RAM_BYTES]);
        cursor += MCD_WORD_RAM_BYTES;
        pcm_st.wave_ram = main_ram[cursor..cursor + MCD_PCM_RAM_BYTES].to_vec();
        cursor += MCD_PCM_RAM_BYTES;
        self.md
            .z80_ram
            .copy_from_slice(&main_ram[cursor..cursor + MD_Z80_RAM_BYTES]);

        self.exp.gate = hw.gate;
        self.exp.asic = hw.asic;
        self.exp.cdc.load_state(&hw.cdc);
        self.exp.cdd.load_state(&hw.cdd);
        self.exp.rf5c68.load_snapshot(&pcm_st);
        self.exp.bram.load_state(&hw.bram);
        self.md.vdp.load_state(&vdp_md_st);
        self.md.audio.load_state(&audio_md_st);
        self.md.input.load_state(&input_md_st);

        // Recompute latched external stereo sample for mid-slice consistency.
        let (pl, pr) = self.exp.rf5c68.current_sample_f32();
        let (cl, cr) = self.exp.cdd.current_cdda_f32();
        self.exp.last_ext_stereo = (
            (pl * 0.55 + cl * 0.50).clamp(-1.0, 1.0),
            (pr * 0.55 + cr * 0.50).clamp(-1.0, 1.0),
        );
        self.md
            .audio
            .set_external_stereo_f32(self.exp.last_ext_stereo.0, self.exp.last_ext_stereo.1);

        self.exp.hle_trap_pending = None;
        self.md.dirty_pages.clear();
        self.exp.prg_dirty.clear();
        self.exp.word_dirty.clear();
        self.exp.pcm_dirty.clear();
        self.exp.z80_dirty_pages = 0;
        Ok(())
    }

    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        out_bitset.fill(0);
        let set_bit = |bits: &mut [u64], page: usize| {
            let word = page >> 6;
            if let Some(slot) = bits.get_mut(word) {
                *slot |= 1u64 << (page & 63);
            }
        };

        // 1. Main 68k WRAM (16 pages: 0..16)
        let mut wram_bits = [0u64; 1];
        self.md.dirty_pages.take_into(&mut wram_bits);
        let mut w = wram_bits[0] & 0xFFFF;
        while w != 0 {
            let p = w.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::MAIN_WRAM + p);
            w &= w - 1;
        }

        // 2. Sub 68k PRG-RAM (128 pages: 16..144)
        let mut prg_bits = [0u64; 2];
        self.exp.prg_dirty.take_into(&mut prg_bits);
        for (wi, &word) in prg_bits.iter().enumerate() {
            let mut m = word;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                set_bit(out_bitset, dirty_page_base::PRG_RAM + wi * 64 + b);
                m &= m - 1;
            }
        }

        // 3. Shared Word RAM (64 pages: 144..208)
        let mut word_bits = [0u64; 1];
        self.exp.word_dirty.take_into(&mut word_bits);
        let mut wm = word_bits[0];
        while wm != 0 {
            let b = wm.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::WORD_RAM + b);
            wm &= wm - 1;
        }

        // 4. RF5C164 PCM Wave RAM (16 pages: 208..224)
        let mut pcm_bits = [0u64; 1];
        self.exp.pcm_dirty.take_into(&mut pcm_bits);
        let mut pm = pcm_bits[0] & 0xFFFF;
        while pm != 0 {
            let b = pm.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::PCM_RAM + b);
            pm &= pm - 1;
        }

        // 5. Z80 Sound RAM (2 pages: 224..226)
        let mut z = self.exp.z80_dirty_pages & 0x03;
        self.exp.z80_dirty_pages = 0;
        while z != 0 {
            let b = z.trailing_zeros() as usize;
            set_bit(out_bitset, dirty_page_base::Z80_RAM + b);
            z &= z - 1;
        }
    }

    fn sync_cheats(&mut self, cheats: &CheatTable) {
        self.cheats.replace_table(cheats.clone());
        self.apply_active_ram_cheats();
    }

    fn flush_persistent_storage(&mut self) -> Result<(), CoreError> {
        self.exp.bram.flush_all()
    }

    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> {
        Some(self)
    }
}

fn infer_smoke_case_from_config(cfg: McdConfig) -> McdSmokeCase {
    if cfg.video_options.deinterlace_bob && cfg.video_options.composite_blend {
        McdSmokeCase::Mode1mCellRemapCdcDma
    } else if cfg.region == McdRegion::Jp {
        McdSmokeCase::JpNtsc3Button
    } else if cfg.region == McdRegion::Eu {
        McdSmokeCase::EuPal50Hz
    } else {
        McdSmokeCase::UsNtscAsic2m6Button
    }
}

fn open_mcd_single_disc(mut storage: Box<dyn BlockStorage>) -> Result<Box<dyn CdImage>, CoreError> {
    if is_chd_storage(storage.as_mut()) {
        let chd = ChdImage::open(BoxedBlockStorage(storage))
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Mega-CD CHD: {e}")))?;
        Ok(Box::new(chd))
    } else {
        let raw = RawCdImage::open_auto(BoxedBlockStorage(storage))
            .map_err(|e| CoreError::InvalidMedia(format!("failed to open Mega-CD disc: {e}")))?;
        Ok(Box::new(raw))
    }
}

fn cue_track_basename(name: &str) -> &str {
    name.rsplit(['/', '\\']).next().unwrap_or(name).trim()
}

fn storage_looks_like_cue_text(storage: &mut dyn BlockStorage) -> bool {
    let len = storage.len();
    if len == 0 || len > 65_536 {
        return false;
    }
    let mut sample = vec![0u8; (len as usize).min(4096)];
    if storage.read_at(0, &mut sample).is_err() {
        return false;
    }
    let trimmed = sample.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&sample);
    let Ok(text) = core::str::from_utf8(trimmed) else {
        return false;
    };
    let mut has_file = false;
    let mut has_track = false;
    for line in text.lines() {
        let up = line.trim_start().to_ascii_uppercase();
        if up.starts_with("FILE ") {
            has_file = true;
        } else if up.starts_with("TRACK ") {
            has_track = true;
        }
    }
    has_file && has_track
}
