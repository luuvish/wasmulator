// SPDX-License-Identifier: MIT
//! Stateful controller for `wasmulator tui` driving 4 toggleable panels, hotkeys,
//! SaveState slots, Dirty-Page Rewind, `.wmov` recording, RAM cheat search, and debugger ops.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;
#[cfg(feature = "sys-32x")]
use wasmulator_32x::{Sega32xEffectiveRegion, Sega32xMachine};
#[cfg(feature = "sys-amiga")]
use wasmulator_amiga::{
    AmigaAudioFilterMode, AmigaDeinterlaceMode, AmigaMachine, AmigaModel, AmigaRegion,
};
#[cfg(feature = "sys-atari")]
use wasmulator_atari::{
    system_flags as atari_system_flags, ActiveAtariHardware, AtariController, AtariMachine,
    AtariRegion,
};
#[cfg(feature = "sys-c64")]
use wasmulator_c64::{
    sid_model_slug, C64Machine, C64Region, C64_RESTORE_MATRIX_COL, C64_RESTORE_MATRIX_ROW,
    C64_SYSTEM_FLAG_RESTORE_NMI,
};
#[cfg(feature = "sys-coleco")]
use wasmulator_coleco::{ColecoControllerMode, ColecoMachine, ColecoRegion};
use wasmulator_core_api::{
    button_bits, mic_flags, pointer_flags, Breakpoint, BreakpointKind, DisasmLine, FrameContext,
    GpuCommandBuffer, InputDeviceKind, InputFrame, KeyboardLayout, MemoryRegionDesc,
    OwnedFramebuffer, RegisterEntry, ResetKind, SystemId, VideoDebugSnapshot,
};
#[cfg(feature = "sys-cps")]
use wasmulator_cps::{CpsEffectiveBoard, CpsMachine, CpsRotation};
#[cfg(feature = "sys-dc")]
use wasmulator_dc::{DcMachine, DcMapleSlotKind};
#[cfg(feature = "sys-fmtowns")]
use wasmulator_fmtowns::FmTownsScanlineMode;
#[cfg(feature = "sys-gb")]
use wasmulator_gb::{GbDmgPalettePreset, GbEffectiveMode, GbMachine, MbcKind};
#[cfg(feature = "sys-gba")]
use wasmulator_gba::GbaMachine;
#[cfg(feature = "sys-lynx")]
use wasmulator_lynx::{LynxEffectiveOrientation, LynxMachine, LynxModel, LynxOrientation};
#[cfg(feature = "sys-mcd")]
use wasmulator_mcd::{McdEffectiveRegion, McdMachine, McdPadMode, McdVideoOptions};
#[cfg(feature = "sys-md")]
use wasmulator_md::{MdEffectiveRegion, MdMachine, MdPadMode};
#[cfg(feature = "sys-msx")]
use wasmulator_msx::ppi::MsxKey;
#[cfg(feature = "sys-msx")]
use wasmulator_msx::MsxMachine;
#[cfg(feature = "sys-n64")]
use wasmulator_n64::{N64Machine, N64PakKind, N64RdpMode, RspMode};
#[cfg(feature = "sys-nds")]
use wasmulator_nds::NdsMachine;
#[cfg(feature = "sys-neogeo")]
use wasmulator_neogeo::{NeoGeoMachine, NeoGeoMachineMode, NeoGeoRegion};
#[cfg(feature = "sys-ngp")]
use wasmulator_ngp::{NgpLanguage, NgpMachine, NgpMonoPalette};
#[cfg(feature = "sys-pc88")]
use wasmulator_pc88::Pc88Machine;
#[cfg(feature = "sys-pc98")]
use wasmulator_pc98::{Pc98Machine, Pc98Profile, ResolvedSoundBoard};
#[cfg(feature = "sys-pce")]
use wasmulator_pce::{
    CddaState, PceColorSpace, PceEffectiveMode, PceMachine, PcePadMode, ScsiPhase, VceDotClock,
};
#[cfg(feature = "sys-psp")]
use wasmulator_psp::PspMachine;
#[cfg(feature = "sys-psx")]
use wasmulator_psx::{PsxControllerMode, PsxMachine};
use wasmulator_runtime::{
    load_machine_state, save_machine_state, CheatEngine, RamSearcher, RewindBuffer, RewindConfig,
    SchemaPolicy, SearchFilter, SearchWidth, WmovMovie,
};
#[cfg(feature = "sys-saturn")]
use wasmulator_saturn::{SaturnMachine, SaturnPadMode};
#[cfg(feature = "sys-sms")]
use wasmulator_sms::{SmsEffectiveProfile, SmsFmMode, SmsMachine, VdpMode};
#[cfg(feature = "sys-snes")]
use wasmulator_snes::SnesMachine;
#[cfg(feature = "sys-vb")]
use wasmulator_vb::{VbEyeSelect, VbMachine, VbStereoMode};
#[cfg(feature = "sys-ws")]
use wasmulator_ws::{WsMachine, WsMonoPalette, WsOrientation};
#[cfg(feature = "sys-x68k")]
use wasmulator_x68k::{X68kMachine, X68kProfile};

use crate::error::CliError;
#[cfg(feature = "sys-dos")]
use crate::factory::downcast_dos;
#[cfg(feature = "sys-dos")]
use crate::factory::downcast_dos_mut;
#[cfg(feature = "sys-fmtowns")]
use crate::factory::downcast_fmtowns;
#[cfg(feature = "sys-fmtowns")]
use crate::factory::downcast_fmtowns_mut;
use crate::factory::{
    add_cli_cheat, amiga_media_slots, c64_media_slots, dos_media_slots, fmtowns_media_slots,
    msx_media_slots, open_media_storage, open_media_storage_for_slot, open_pc88_disk_storage,
    open_x68k_disk_storage, pc88_media_slots, pc98_media_slots, x68k_media_slots, CliMachine,
};
use crate::media_io::{framebuffer_to_rgba, surface_to_rgba, RgbaImage};
use crate::run::{allocate_framebuffer, save_movie_file};
use crate::tui::audio::TuiAudioOutput;
use crate::tui::graphics::{fit_halfblock_rect, GraphicsProtocol};

#[cfg(feature = "sys-msx")]
const MSX_KB_ROWS: usize = 11;
#[cfg(feature = "sys-msx")]
const MSX_KB_COLS: usize = 8;
const KB_MATRIX_ROWS: usize = 16;
const KB_MATRIX_COLS: usize = 8;

#[allow(dead_code)]
pub(crate) mod snes_layer_mask {
    pub const BG1: u8 = 1 << 0;
    pub const BG2: u8 = 1 << 1;
    pub const BG3: u8 = 1 << 2;
    pub const BG4: u8 = 1 << 3;
    pub const OBJ: u8 = 1 << 4;
    pub const ALL: u8 = 0x1F;
}

#[allow(dead_code)]
pub(crate) mod nds_layer_mask {
    pub const BG0: u8 = 1 << 0;
    pub const BG1: u8 = 1 << 1;
    pub const BG2: u8 = 1 << 2;
    pub const BG3: u8 = 1 << 3;
    pub const OBJ: u8 = 1 << 4;
    pub const ALL: u8 = 0x1F;
}

#[allow(dead_code)]
pub(crate) mod gba_layer_mask {
    pub const BG0: u8 = 1 << 0;
    pub const BG1: u8 = 1 << 1;
    pub const BG2: u8 = 1 << 2;
    pub const BG3: u8 = 1 << 3;
    pub const OBJ: u8 = 1 << 4;
    pub const ALL: u8 = 0x1F;
}

#[cfg(feature = "sys-msx")]
const _: () = {
    assert!(MSX_KB_ROWS == wasmulator_msx::ppi::MSX_KB_ROWS);
    assert!(MSX_KB_COLS == wasmulator_msx::ppi::MSX_KB_COLS);
};

#[cfg(feature = "sys-snes")]
const _: () = {
    use wasmulator_snes::layer_mask as up;
    assert!(snes_layer_mask::BG1 == up::BG1);
    assert!(snes_layer_mask::BG2 == up::BG2);
    assert!(snes_layer_mask::BG3 == up::BG3);
    assert!(snes_layer_mask::BG4 == up::BG4);
    assert!(snes_layer_mask::OBJ == up::OBJ);
    assert!(snes_layer_mask::ALL == up::ALL);
};

#[cfg(feature = "sys-nds")]
const _: () = {
    use wasmulator_nds::layer_mask as up;
    assert!(nds_layer_mask::BG0 == up::BG0);
    assert!(nds_layer_mask::BG1 == up::BG1);
    assert!(nds_layer_mask::BG2 == up::BG2);
    assert!(nds_layer_mask::BG3 == up::BG3);
    assert!(nds_layer_mask::OBJ == up::OBJ);
    assert!(nds_layer_mask::ALL == up::ALL);
};

#[cfg(feature = "sys-gba")]
const _: () = {
    use wasmulator_gba::layer_mask as up;
    assert!(gba_layer_mask::BG0 == up::BG0);
    assert!(gba_layer_mask::BG1 == up::BG1);
    assert!(gba_layer_mask::BG2 == up::BG2);
    assert!(gba_layer_mask::BG3 == up::BG3);
    assert!(gba_layer_mask::OBJ == up::OBJ);
    assert!(gba_layer_mask::ALL == up::ALL);
};

/// Interactive TUI panel identifiers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TuiPanel {
    Viewport = 0,
    Cpu = 1,
    Memory = 2,
    Video = 3,
}

/// Snapshot of debugger/inspector data refreshed for Panels 2, 3, and 4.
#[derive(Clone, Debug, Default)]
pub struct InspectorCache {
    pub cpu_count: u8,
    pub selected_cpu_id: u8,
    pub cpu_label: String,
    pub registers: Vec<RegisterEntry>,
    pub spc_registers: Vec<RegisterEntry>,
    pub arm7_registers: Vec<RegisterEntry>,
    pub sub_z80_registers: Vec<RegisterEntry>,
    pub md_z80_registers: Vec<RegisterEntry>,
    pub n64_rsp_registers: Vec<RegisterEntry>,
    pub dc_arm7_registers: Vec<RegisterEntry>,
    pub saturn_slave_registers: Vec<RegisterEntry>,
    pub saturn_dsp_registers: Vec<RegisterEntry>,
    pub saturn_m68k_registers: Vec<RegisterEntry>,
    pub sega32x_z80_registers: Vec<RegisterEntry>,
    pub sega32x_msh2_registers: Vec<RegisterEntry>,
    pub sega32x_ssh2_registers: Vec<RegisterEntry>,
    pub neogeo_z80_registers: Vec<RegisterEntry>,
    pub cps_z80_registers: Vec<RegisterEntry>,
    pub ngp_z80_registers: Vec<RegisterEntry>,
    pub mcd_sub68k_registers: Vec<RegisterEntry>,
    pub mcd_z80_registers: Vec<RegisterEntry>,
    pub c64_1541_registers: Vec<RegisterEntry>,
    pub coproc_name: Option<String>,
    pub coproc_registers: Vec<RegisterEntry>,
    pub pc: u32,
    pub disassembly: Vec<DisasmLine>,
    pub breakpoints: Vec<Breakpoint>,
    pub regions: Vec<MemoryRegionDesc>,
    pub memory_slice: Vec<u8>,
    pub video: VideoDebugSnapshot,
    pub psp_module_summary: Option<String>,
    pub psp_ram_blocks: Vec<String>,
    pub psx_vram_summary: Option<String>,
    pub psx_spu_summary: Option<String>,
    pub psx_cdrom_summary: Option<String>,
    pub psx_sio_summary: Option<String>,
    pub pce_vdc_summary: Option<String>,
    pub pce_psg_summary: Option<String>,
    pub pce_cdrom_summary: Option<String>,
    pub pc88_video_summary: Option<String>,
    pub pc88_audio_summary: Option<String>,
    pub pc88_storage_summary: Option<String>,
    pub md_vdp_summary: Option<String>,
    pub md_audio_summary: Option<String>,
    pub sms_vdp_summary: Option<String>,
    pub sms_audio_summary: Option<String>,
    pub x68k_video_summary: Option<String>,
    pub x68k_audio_summary: Option<String>,
    pub x68k_storage_summary: Option<String>,
    pub pc98_video_summary: Option<String>,
    pub pc98_audio_summary: Option<String>,
    pub pc98_storage_summary: Option<String>,
    pub n64_cpu_summary: Option<String>,
    pub n64_rcp_summary: Option<String>,
    pub n64_vi_ai_summary: Option<String>,
    pub n64_io_summary: Option<String>,
    pub dc_cpu_summary: Option<String>,
    pub dc_pvr2_summary: Option<String>,
    pub dc_aica_gdrom_summary: Option<String>,
    pub dc_maple_vmu_summary: Option<String>,
    pub saturn_cpu_summary: Option<String>,
    pub saturn_vdp1_summary: Option<String>,
    pub saturn_vdp2_summary: Option<String>,
    pub saturn_scsp_cd_summary: Option<String>,
    pub sega32x_cpu_summary: Option<String>,
    pub sega32x_mars_comm_summary: Option<String>,
    pub sega32x_vdp_summary: Option<String>,
    pub sega32x_audio_summary: Option<String>,
    pub neogeo_cpu_summary: Option<String>,
    pub neogeo_lspc2_summary: Option<String>,
    pub neogeo_audio_summary: Option<String>,
    pub cps_cpu_summary: Option<String>,
    pub cps_ppu_summary: Option<String>,
    pub cps_audio_summary: Option<String>,
    pub ws_cpu_summary: Option<String>,
    pub ws_ppu_summary: Option<String>,
    pub ws_audio_summary: Option<String>,
    pub ngp_cpu_summary: Option<String>,
    pub ngp_ppu_summary: Option<String>,
    pub ngp_audio_summary: Option<String>,
    pub vb_cpu_summary: Option<String>,
    pub vb_vip_summary: Option<String>,
    pub vb_vsu_summary: Option<String>,
    pub dos_cpu_summary: Option<String>,
    pub dos_video_summary: Option<String>,
    pub dos_audio_summary: Option<String>,
    pub dos_storage_summary: Option<String>,
    pub fmtowns_cpu_summary: Option<String>,
    pub fmtowns_video_summary: Option<String>,
    pub fmtowns_audio_summary: Option<String>,
    pub fmtowns_storage_summary: Option<String>,
    pub mcd_cpu_summary: Option<String>,
    pub mcd_asic_summary: Option<String>,
    pub mcd_audio_summary: Option<String>,
    pub mcd_storage_summary: Option<String>,
    pub c64_cpu_summary: Option<String>,
    pub c64_vic_summary: Option<String>,
    pub c64_sid_summary: Option<String>,
    pub c64_storage_summary: Option<String>,
    pub amiga_cpu_summary: Option<String>,
    pub amiga_chipset_summary: Option<String>,
    pub amiga_paula_summary: Option<String>,
    pub amiga_storage_summary: Option<String>,
    pub coleco_vdp_summary: Option<String>,
    pub coleco_audio_summary: Option<String>,
    pub coleco_io_summary: Option<String>,
    pub atari_video_summary: Option<String>,
    pub atari_audio_summary: Option<String>,
    pub atari_io_summary: Option<String>,
    pub lynx_suzy_summary: Option<String>,
    pub lynx_mikey_summary: Option<String>,
    pub lynx_audio_summary: Option<String>,
}

/// Complete state of an interactive `wasmulator tui` session.
pub struct TuiApp {
    pub machine: Box<dyn CliMachine>,
    pub framebuffer: OwnedFramebuffer,
    pub gpu_commands: Option<GpuCommandBuffer>,
    pub audio: TuiAudioOutput,
    pub protocol: GraphicsProtocol,
    pub media_name: String,
    pub last_viewport_rect: Option<Rect>,

    pub running: bool,
    pub fast_forward: bool,
    pub show_help: bool,
    pub should_quit: bool,

    /// Toggleable visibility for the 4 core panels:
    /// `[0]=Viewport, [1]=CPU/Disasm/BP, [2]=Memory/Cheats, [3]=PPU/VRAM/Palette/OAM`.
    pub panels_visible: [bool; 4],
    pub active_panel: TuiPanel,

    /// Rolling per-frame durations in milliseconds for live FPS / frame-time bar.
    pub frame_times_ms: VecDeque<f64>,
    pub total_frames: u64,
    pub last_tick_fps: f64,

    /// 10 quick SaveState slots (`0..=9`).
    pub save_slots: [Option<Vec<u8>>; 10],
    pub active_slot: usize,

    /// Adaptive Dirty-Page Rewind ring buffer.
    pub rewind: RewindBuffer,

    /// Optional active `.wmov` movie recorder.
    pub recording_movie: Option<WmovMovie>,
    pub recording_output_dir: PathBuf,

    /// Cheat engine & interactive RAM searcher (Panel 3).
    pub cheats: CheatEngine,
    pub ram_searcher: RamSearcher,
    pub selected_region_idx: usize,
    pub mem_scroll_offset: u32,
    pub prompt_mode: Option<PromptKind>,
    pub prompt_input: String,

    /// Held gamepad buttons & optional keyboard matrix keys with short frame decay
    /// (terminals often omit KeyRelease events).
    pub current_input: InputFrame,
    button_hold_frames: [u8; 32],
    key_hold_frames: [[u8; KB_MATRIX_COLS]; KB_MATRIX_ROWS],
    /// Whether the active system exposes a `KeyboardMatrix` (e.g. MSX, PC-8801).
    pub has_keyboard: bool,
    /// When `true` on keyboard systems, alphanumeric/punctuation keys route directly to the
    /// guest keyboard matrix instead of TUI dashboard hotkeys (`F6` or `Ctrl+K` toggles).
    pub keyboard_capture: bool,
    /// Active keyboard matrix layout (`Intl`, `Jis`, `Korean2Bulsik`).
    pub keyboard_layout: KeyboardLayout,

    /// Active CPU index inspected in Panel 2 (`0` = Main CPU, `1` = SPC700 on SNES, `2` = Coprocessor).
    pub selected_cpu_id: u8,
    /// Whether the active system exposes a relative SNES Mouse pointer port.
    pub has_snes_mouse: bool,
    /// When `true` on SNES, Arrows + `z`/`x` (and terminal mouse events) drive the SNES Mouse.
    pub snes_mouse_mode: bool,
    /// Target SNES controller port for SNES Mouse mode (`0` = Port 1, `1` = Port 2).
    pub snes_mouse_port: u8,
    /// Active SNES PPU debug layer visibility mask (`BG1..BG4 | OBJ`).
    pub snes_layer_mask: u8,
    mouse_delta_x: i16,
    mouse_delta_y: i16,
    mouse_button_hold: [u8; 3],
    last_mouse_pos: Option<(u16, u16)>,

    /// NDS dual-screen layout (`false` = Stacked `256×384`, `true` = Side-by-Side `512×192`).
    pub nds_side_by_side: bool,
    /// NDS Main (Engine A) & Sub (Engine B) debug BG0..BG3/OBJ layer visibility masks.
    pub nds_layer_mask_a: u8,
    pub nds_layer_mask_b: u8,
    /// When `true`, keys `5..9` toggle Sub Engine B layers instead of Main Engine A (`F11`).
    pub nds_layer_target_sub: bool,
    /// NDS Lid Close latch (`l` toggles; sets `button_bits::LID`).
    pub nds_lid_closed: bool,
    /// NDS synthetic Touch Screen state on Display 1 (`t` toggles; `Shift+Arrows` / mouse moves).
    pub nds_touch_active: bool,
    pub nds_touch_x: i16,
    pub nds_touch_y: i16,
    /// NDS synthetic Mic Blow pulse counter (`k`/`F12` pulses; `K` latches).
    pub nds_mic_blow_latched: bool,
    nds_mic_blow_frames: u8,

    /// PSP Hold switch latch (`H` toggles; sets `button_bits::HOLD`).
    pub psp_hold_switch: bool,
    /// PSP 2-axis analog stick persistent deflection (`Shift+Arrows` nudges, `o` centers).
    pub psp_analog_x: i16,
    pub psp_analog_y: i16,
    /// Transient directional analog pulse (`i`/`j`/`k`/`l` deflects for 6 frames).
    psp_analog_pulse_x: i16,
    psp_analog_pulse_y: i16,
    psp_analog_pulse_frames: u8,
    /// PSP Panel 2 register bank view (`0`=MIPS32 GPR/CP0, `1`=COP1 FPU, `2`=COP2 VFPU).
    pub psp_reg_bank: u8,

    /// GBA debug PPU BG0..BG3/OBJ layer visibility mask (`5..9` toggles).
    pub gba_layer_mask: u8,
    /// GBA reflective LCD color/gamma correction LUT active state (`F6` toggles).
    pub gba_lcd_color_correction: bool,

    /// GB / GBC runtime CGB LCD color-correction active state (`F6` toggles).
    pub gb_color_correction: bool,
    /// GB DMG 4-shade palette preset index (`0`=Classic Olive, `1`=Pocket Gray, `2`=Grayscale; `F11` cycles).
    pub gb_palette_preset: usize,
    /// Active resolved GB/GBC hardware mode badge (`"DMG"`, `"CGB"`, `"CGB-Compat"`).
    pub gb_effective_mode_label: String,
    /// Active GB/GBC cartridge MBC controller summary (e.g. `"MBC3+RTC"`, `"MBC5+Rumble"`).
    pub gb_mbc_label: String,
    /// Whether MBC5 Rumble haptic motor was active on the most recent frame.
    pub gb_rumble_active: bool,

    /// PSX Panel 2 register bank view (`0`=R3000A GPR, `1`=COP0/IRQ, `2`=COP2 GTE).
    pub psx_reg_bank: u8,
    /// PSX DualShock left analog stick persistent deflection (`Shift+Arrows` nudges, `o` centers).
    pub psx_analog_x: i16,
    pub psx_analog_y: i16,
    /// Transient directional PSX analog pulse (`i`/`j`/`k`/`l` deflects for 6 frames).
    psx_analog_pulse_x: i16,
    psx_analog_pulse_y: i16,
    psx_analog_pulse_frames: u8,
    /// PSX runtime PGXP, dithering, resolution scale (`1..=4`), controller mode, and rumble telemetry.
    pub psx_pgxp_enabled: bool,
    pub psx_dithering: bool,
    pub psx_resolution_scale: u8,
    pub psx_digital_mode: bool,
    pub psx_rumble_active: bool,

    /// PCE / SuperGrafx / CD-ROM² runtime display & controller toggles (`F6`/`F11`/`F12`).
    pub pce_mode_label: String,
    pub pce_composite_color: bool,
    pub pce_sprite_limit: bool,
    pub pce_six_button: bool,

    /// PC-8801 active profile (`mk2sr`/`ma`), boot mode (`V2`/`V1H`/`V1S`/`N`), and 200-line scanlines flag.
    pub pc88_profile_label: String,
    pub pc88_mode_label: String,
    pub pc88_scanlines_200: bool,

    /// Mega Drive active region badge, pad mode, sprite limit, and composite blend toggles (`F6`/`F11`/`F12`).
    pub md_region_label: String,
    pub md_six_button: bool,
    pub md_sprite_limit: bool,
    pub md_composite_blend: bool,

    /// SMS / Game Gear active profile badge, FM mode, sprite limit, and GG LCD CC toggles (`F6`/`F11`/`F12`).
    pub sms_profile_label: String,
    pub sms_fm_mode_label: String,
    pub sms_sprite_limit: bool,
    pub sms_gg_lcd_cc: bool,

    /// Sharp X68000 / X68030 active profile, RAM MiB, MC68030 register bank (`0=M68k, 1=PMMU, 2=FPU`),
    /// and live video layer toggles (`5=Text, 6=GVRAM, 7=BG0/1, 8=Sprites, 9=Ext128Spr`).
    pub x68k_profile_label: String,
    pub x68k_ram_mb: u8,
    pub x68k_is_030: bool,
    pub x68k_reg_bank: u8,
    pub x68k_text_enabled: bool,
    pub x68k_gvram_enabled: bool,
    pub x68k_bg_enabled: bool,
    pub x68k_sprites_enabled: bool,
    pub x68k_extended_sprites: bool,

    /// PC-9801 / PC-9821 active profile, resolved sound board, and 24 kHz scanlines flag.
    pub pc98_profile_label: String,
    pub pc98_sound_label: String,
    pub pc98_scanlines_24k: bool,

    /// Nintendo 64 Panel 2 CPU/Register bank (`0`=VR4300i GPR, `1`=COP0/TLB, `2`=FPU/HW, `3`=RSP).
    pub n64_reg_bank: u8,
    /// Nintendo 64 Control Stick persistent deflection (`Shift+Arrows` nudges, `o` centers).
    pub n64_analog_x: i16,
    pub n64_analog_y: i16,
    /// Transient directional N64 analog pulse (`i`/`j`/`k`/`l` deflects for 6 frames).
    n64_analog_pulse_x: i16,
    n64_analog_pulse_y: i16,
    n64_analog_pulse_frames: u8,
    /// Nintendo 64 live hardware configuration & 4P rumble telemetry.
    pub n64_rsp_hle: bool,
    pub n64_rdp_hle: bool,
    pub n64_expansion_pak: bool,
    pub n64_scale: u8,
    pub n64_widescreen: bool,
    pub n64_is_pal: bool,
    pub n64_rumble_mask: u8,
    pub n64_paks_label: String,

    /// Sega Dreamcast Panel 2 CPU/Register bank (`0`=SH-4 GPR, `1`=FPU/SIMD, `2`=MMU/TLB, `3`=ARM7DI AICA).
    pub dc_reg_bank: u8,
    /// Sega Dreamcast Analog Stick persistent deflection (`Shift+Arrows` nudges, `o` centers).
    pub dc_analog_x: i16,
    pub dc_analog_y: i16,
    /// Transient directional Dreamcast analog pulse (`i`/`j`/`k`/`l` deflects for 6 frames).
    dc_analog_pulse_x: i16,
    dc_analog_pulse_y: i16,
    dc_analog_pulse_frames: u8,
    /// Sega Dreamcast live hardware configuration, VMU LCD (`display_id = 1`), and 4P Maple rumble telemetry.
    pub dc_oit_enabled: bool,
    pub dc_modifier_volumes: bool,
    pub dc_widescreen: bool,
    pub dc_show_vmu_lcd: bool,
    pub dc_scale: u8,
    pub dc_cable_label: String,
    pub dc_region_label: String,
    pub dc_rumble_mask: u8,
    pub dc_maple_label: String,

    /// Sega Saturn 3D Control Pad Analog Stick persistent deflection (`Shift+Arrows` nudges, `o` centers).
    pub saturn_analog_x: i16,
    pub saturn_analog_y: i16,
    /// Transient directional Saturn 3D Control Pad analog pulse (`i`/`j`/`k`/`l` deflects for 6 frames).
    saturn_analog_pulse_x: i16,
    saturn_analog_pulse_y: i16,
    saturn_analog_pulse_frames: u8,
    /// Sega Saturn live hardware configuration badges & toggles (`F6`/`F11`/`F12`/`M`).
    pub saturn_scale: u8,
    pub saturn_mesh_smooth: bool,
    pub saturn_deinterlace_bob: bool,
    pub saturn_3d_pad: bool,
    pub saturn_cart_label: String,
    pub saturn_region_label: String,

    /// Sega 32X live hardware configuration badges & toggles (`F6`/`F12`).
    pub sega32x_region_label: String,
    pub sega32x_six_button: bool,
    pub sega32x_composite_blend: bool,
    pub sega32x_aden: bool,

    /// SNK Neo Geo live hardware configuration badges & toggles (`F6`/`F11`).
    pub neogeo_mode_label: String,
    pub neogeo_region_label: String,
    pub neogeo_crop_overscan: bool,
    pub neogeo_sprite_limit: bool,
    pub neogeo_byo_bios: bool,

    /// Capcom CPS-1 / CPS-2 live hardware configuration badges & toggles (`F6`/`F11`).
    pub cps_board_label: String,
    pub cps_rotation_label: String,
    pub cps_is_tate: bool,
    pub cps_players: u8,
    pub cps_qsound_echo: bool,

    /// Bandai WonderSwan / Color live hardware configuration badges & toggles (`F6`/`F11`/`F12`).
    pub ws_model_label: String,
    pub ws_orientation_label: String,
    pub ws_is_vertical: bool,
    pub ws_lcd_cc: bool,
    pub ws_lcd_persistence: bool,
    pub ws_mono_palette_label: String,

    /// SNK Neo Geo Pocket / Color live hardware configuration badges & toggles (`F3`/`F6`/`F11`).
    pub ngp_model_label: String,
    pub ngp_lang_label: String,
    pub ngp_lcd_cc: bool,
    pub ngp_mono_palette_label: String,
    pub ngp_byo_bios: bool,

    /// Nintendo Virtual Boy live stereo configuration badges & toggles (`F6`/`F11`/`F12`).
    pub vb_stereo_mode_label: String,
    pub vb_is_sbs: bool,
    pub vb_eye_label: String,
    pub vb_anaglyph_ghosting: u8,
    pub vb_parallax_scale: u16,

    /// IBM PC / MS-DOS live hardware configuration badges & toggles (`F6`/`F8`/`F12`).
    pub dos_profile_label: String,
    pub dos_ram_mb: u8,
    pub dos_cga_composite: bool,
    pub dos_jit_label: String,

    /// Fujitsu FM Towns live hardware configuration badges & toggles (`F6`/`F8`/`F11`/`F12`).
    pub fmtowns_profile_label: String,
    pub fmtowns_ram_mb: u8,
    pub fmtowns_scanlines_label: String,
    pub fmtowns_jit_label: String,

    /// Sega Mega-CD live hardware configuration badges & toggles (`F3`/`F6`/`F11`/`F12`).
    pub mcd_region_label: String,
    pub mcd_six_button: bool,
    pub mcd_deinterlace_bob: bool,
    pub mcd_composite_blend: bool,
    pub mcd_bram_cart: bool,
    pub mcd_byo_bios: bool,

    /// Commodore 64 live hardware configuration badges & toggles (`F3`/`F6`/`F8`/`F12`/`J`/`M`).
    pub c64_region_label: String,
    pub c64_sid_label: String,
    pub c64_digi_boost: bool,
    pub c64_show_borders: bool,
    pub c64_joy_swap: bool,
    pub c64_mouse_1351: bool,
    pub c64_true_drive_1541: bool,
    pub c64_byo_rom: bool,
    c64_restore_hold_frames: u8,

    /// Commodore Amiga 500/1200 live hardware configuration badges & toggles (`F6`/`F8`/`F12`/`T`/`M`).
    pub amiga_model_label: String,
    pub amiga_is_a1200: bool,
    pub amiga_region_label: String,
    pub amiga_ram_label: String,
    pub amiga_deinterlace_bob: bool,
    pub amiga_audio_filter_label: String,
    pub amiga_stereo_sep: u8,
    pub amiga_floppy_turbo: bool,
    pub amiga_cd32_pad: bool,
    pub amiga_byo_kickstart: bool,

    /// ColecoVision live hardware configuration badges & toggles (`F6`/`F11`/`F12`).
    pub coleco_region_label: String,
    pub coleco_sgm: bool,
    pub coleco_sprite_limit: bool,
    pub coleco_overscan_border: bool,
    pub coleco_controller_label: String,
    pub coleco_byo_bios: bool,

    /// Atari 2600/7800 live hardware configuration badges & toggles (`F6`/`F11`/`F12`/`B`/`L`/`D`/`P`/`G`/`S`).
    pub atari_is_7800: bool,
    pub atari_model_label: String,
    pub atari_region_label: String,
    pub atari_phosphor_blend: bool,
    pub atari_artifact_colors: bool,
    pub atari_controller_label: String,
    pub atari_pokey_label: String,
    pub atari_hsc_enabled: bool,
    pub atari_bw_mode: bool,
    pub atari_left_diff_a: bool,
    pub atari_right_diff_a: bool,
    pub atari_pause_7800: bool,
    atari_reset_hold_frames: u8,
    atari_select_hold_frames: u8,

    /// Atari Lynx live hardware configuration badges & toggles (`F6`/`F11`/`F12`).
    pub lynx_model_label: String,
    pub lynx_orientation_label: String,
    pub lynx_is_vertical: bool,
    pub lynx_auto_rotate_controls: bool,
    pub lynx_lcd_cc: bool,
    pub lynx_lcd_grid: bool,
    pub lynx_byo_boot: bool,

    pub inspector_cache: InspectorCache,
    pub status_message: String,
}

/// Active mini-prompt at the bottom of the TUI for RAM search, cheat entry, memory jump, or floppy swap.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PromptKind {
    RamExactSearch,
    AddCheatCode,
    GotoMemoryAddr,
    SwapFloppyA,
    SwapFloppyB,
}

impl TuiApp {
    pub fn new(
        mut machine: Box<dyn CliMachine>,
        media_name: String,
        protocol: GraphicsProtocol,
        enable_audio: bool,
        cheats: CheatEngine,
    ) -> Result<Self, CliError> {
        let desc = machine.descriptor();
        let framebuffer = allocate_framebuffer(desc);
        // Leave `gpu_commands` unset by default so 3D-capable cores (e.g. NDS) composite via
        // deterministic software 3D into `framebuffer` for terminal display (Kitty/Sixel/HalfBlock).
        let gpu_commands = None;
        let (audio, audio_msg) = TuiAudioOutput::new(enable_audio);
        #[cfg(feature = "sys-pce")]
        let pce_stride = machine
            .as_any()
            .downcast_ref::<PceMachine>()
            .map(|pce| pce.effective_mode().recommended_rewind_stride());
        #[cfg(not(feature = "sys-pce"))]
        let pce_stride: Option<u8> = None;
        #[cfg(feature = "sys-x68k")]
        let x68k_stride = machine
            .as_any()
            .downcast_ref::<X68kMachine>()
            .map(|x| x.profile().recommended_rewind_stride(x.ram_mb()));
        #[cfg(not(feature = "sys-x68k"))]
        let x68k_stride: Option<u8> = None;
        #[cfg(feature = "sys-saturn")]
        let saturn_stride = machine
            .as_any()
            .downcast_ref::<SaturnMachine>()
            .map(|s| s.bus().backup_cart.active_cart.recommended_rewind_stride());
        #[cfg(not(feature = "sys-saturn"))]
        let saturn_stride: Option<u8> = None;
        #[cfg(feature = "sys-amiga")]
        let amiga_stride = machine.as_any().downcast_ref::<AmigaMachine>().map(|a| {
            let c = a.config();
            let total_kb = usize::from(c.chip_ram_kb)
                + usize::from(c.slow_ram_kb)
                + usize::from(c.fast_ram_mb) * 1024;
            if c.model == AmigaModel::Amiga1200 || total_kb > 2048 {
                4u8
            } else {
                1u8
            }
        });
        #[cfg(not(feature = "sys-amiga"))]
        let amiga_stride: Option<u8> = None;
        let stride = pce_stride
            .or(x68k_stride)
            .or(saturn_stride)
            .or(amiga_stride)
            .unwrap_or(desc.default_rewind_stride)
            .max(1);
        let mut rewind = RewindBuffer::new(RewindConfig {
            enabled: true,
            stride,
            schema_version: 1,
            ..RewindConfig::default()
        });
        if cheats.table().has_active_cheats() {
            machine.sync_cheats(cheats.table());
        }
        // Record initial frame 0 into rewind ring buffer.
        let _ = rewind.record_machine_frame(&mut *machine, 0, InputFrame::neutral());

        let has_keyboard = desc
            .input_ports
            .iter()
            .any(|p| matches!(p.kind, InputDeviceKind::KeyboardMatrix { .. }));
        #[cfg(feature = "sys-msx")]
        let keyboard_layout = machine
            .as_any()
            .downcast_ref::<MsxMachine>()
            .map(|msx| msx.config().profile.default_keyboard_layout())
            .unwrap_or(KeyboardLayout::Intl);
        #[cfg(not(feature = "sys-msx"))]
        let keyboard_layout = KeyboardLayout::Intl;
        let has_snes_mouse = desc.id == SystemId::Snes;
        #[cfg(feature = "sys-snes")]
        let (snes_mouse_mode, snes_mouse_port, snes_layer_mask) = machine
            .as_any()
            .downcast_ref::<SnesMachine>()
            .map(|snes| {
                let port_opt = snes.config().mouse_port;
                (
                    port_opt.is_some(),
                    port_opt.unwrap_or(0),
                    snes.ppu_layer_mask(),
                )
            })
            .unwrap_or((false, 0, snes_layer_mask::ALL));
        #[cfg(not(feature = "sys-snes"))]
        let (snes_mouse_mode, snes_mouse_port, snes_layer_mask) = (false, 0, snes_layer_mask::ALL);
        #[cfg(feature = "sys-nds")]
        let (nds_layer_mask_a, nds_layer_mask_b) = machine
            .as_any()
            .downcast_ref::<NdsMachine>()
            .map(|nds| (nds.ppu_layer_mask(false), nds.ppu_layer_mask(true)))
            .unwrap_or((nds_layer_mask::ALL, nds_layer_mask::ALL));
        #[cfg(not(feature = "sys-nds"))]
        let (nds_layer_mask_a, nds_layer_mask_b) = (nds_layer_mask::ALL, nds_layer_mask::ALL);
        #[cfg(feature = "sys-gba")]
        let (gba_layer_mask, gba_lcd_color_correction) = machine
            .as_any()
            .downcast_ref::<GbaMachine>()
            .map(|gba| {
                (
                    gba.bus().ppu.debug_layer_mask(),
                    gba.video_options().lcd_color_correction,
                )
            })
            .unwrap_or((gba_layer_mask::ALL, false));
        #[cfg(not(feature = "sys-gba"))]
        let (gba_layer_mask, gba_lcd_color_correction) = (gba_layer_mask::ALL, false);
        #[cfg(feature = "sys-gb")]
        let gb_color_correction = machine
            .as_any()
            .downcast_ref::<GbMachine>()
            .map(|gb| gb.config().color_correction)
            .unwrap_or(true);
        #[cfg(not(feature = "sys-gb"))]
        let gb_color_correction = true;
        #[cfg(feature = "sys-psx")]
        let (psx_pgxp_enabled, psx_dithering, psx_resolution_scale, psx_digital_mode) = machine
            .as_any()
            .downcast_ref::<PsxMachine>()
            .map(|psx| {
                let v = psx.video_options();
                (
                    v.pgxp_enabled,
                    v.dithering,
                    v.resolution_scale,
                    psx.config().controller_mode == PsxControllerMode::Digital,
                )
            })
            .unwrap_or((true, true, 1, false));
        #[cfg(not(feature = "sys-psx"))]
        let (psx_pgxp_enabled, psx_dithering, psx_resolution_scale, psx_digital_mode) =
            (true, true, 1, false);
        #[cfg(feature = "sys-pce")]
        let (pce_composite_color, pce_sprite_limit, pce_six_button) = machine
            .as_any()
            .downcast_ref::<PceMachine>()
            .map(|pce| {
                let c = pce.config();
                (
                    c.video.color_space == PceColorSpace::Composite,
                    c.video.sprite_limit,
                    c.pad.mode == PcePadMode::SixButton,
                )
            })
            .unwrap_or((false, true, false));
        #[cfg(not(feature = "sys-pce"))]
        let (pce_composite_color, pce_sprite_limit, pce_six_button) = (false, true, false);
        #[cfg(feature = "sys-pc88")]
        let (pc88_profile_label, pc88_mode_label, pc88_scanlines_200) = machine
            .as_any()
            .downcast_ref::<Pc88Machine>()
            .map(|pc88| {
                let c = pc88.config();
                (
                    c.profile.slug().to_string(),
                    c.mode.slug().to_ascii_uppercase(),
                    c.scanlines_200,
                )
            })
            .unwrap_or_else(|| (String::new(), String::new(), false));
        #[cfg(not(feature = "sys-pc88"))]
        let (pc88_profile_label, pc88_mode_label, pc88_scanlines_200) =
            (String::new(), String::new(), false);
        #[cfg(feature = "sys-md")]
        let (md_six_button, md_sprite_limit, md_composite_blend) = machine
            .as_any()
            .downcast_ref::<MdMachine>()
            .map(|md| {
                let c = md.config();
                (
                    c.pad_mode.is_six_button(),
                    c.video_options.sprite_limit,
                    c.video_options.composite_blend,
                )
            })
            .unwrap_or((true, true, false));
        #[cfg(not(feature = "sys-md"))]
        let (md_six_button, md_sprite_limit, md_composite_blend) = (true, true, false);
        #[cfg(feature = "sys-sms")]
        let (sms_sprite_limit, sms_gg_lcd_cc) = machine
            .as_any()
            .downcast_ref::<SmsMachine>()
            .map(|sms| {
                let v = sms.video_options();
                (v.sprite_limit, v.gg_lcd_cc)
            })
            .unwrap_or((true, true));
        #[cfg(not(feature = "sys-sms"))]
        let (sms_sprite_limit, sms_gg_lcd_cc) = (true, true);
        #[cfg(feature = "sys-x68k")]
        let (
            x68k_profile_label,
            x68k_ram_mb,
            x68k_is_030,
            x68k_text_enabled,
            x68k_gvram_enabled,
            x68k_bg_enabled,
            x68k_sprites_enabled,
            x68k_extended_sprites,
        ) = machine
            .as_any()
            .downcast_ref::<X68kMachine>()
            .map(|x| {
                let v = x.video_options();
                (
                    x.profile().display_name().to_string(),
                    x.ram_mb(),
                    x.profile() == X68kProfile::X68030,
                    v.text_enabled,
                    v.gvram_enabled,
                    v.bg_enabled,
                    v.sprites_enabled,
                    v.extended_sprite_limit,
                )
            })
            .unwrap_or_else(|| (String::new(), 4, false, true, true, true, true, false));
        #[cfg(not(feature = "sys-x68k"))]
        let (
            x68k_profile_label,
            x68k_ram_mb,
            x68k_is_030,
            x68k_text_enabled,
            x68k_gvram_enabled,
            x68k_bg_enabled,
            x68k_sprites_enabled,
            x68k_extended_sprites,
        ) = (String::new(), 4, false, true, true, true, true, false);
        #[cfg(feature = "sys-pc98")]
        let (pc98_profile_label, pc98_sound_label, pc98_scanlines_24k) = machine
            .as_any()
            .downcast_ref::<Pc98Machine>()
            .map(|pc98| {
                let c = pc98.config();
                let snd = match c.resolved_sound_board() {
                    ResolvedSoundBoard::Board26k => "26K",
                    ResolvedSoundBoard::Board86 => "86",
                    ResolvedSoundBoard::Board86Cs4231 => "86+CS4231",
                };
                (
                    c.profile.slug().to_string(),
                    snd.to_string(),
                    c.scanlines_24k,
                )
            })
            .unwrap_or_else(|| (String::new(), String::new(), false));
        #[cfg(not(feature = "sys-pc98"))]
        let (pc98_profile_label, pc98_sound_label, pc98_scanlines_24k) =
            (String::new(), String::new(), false);
        #[cfg(feature = "sys-n64")]
        let (n64_rsp_hle, n64_rdp_hle, n64_expansion_pak, n64_scale, n64_widescreen, n64_is_pal) =
            machine
                .as_any()
                .downcast_ref::<N64Machine>()
                .map(|n64| {
                    let c = n64.config();
                    (
                        c.rsp_mode == RspMode::Hle,
                        c.video.rdp_mode == N64RdpMode::Hle,
                        c.expansion_pak,
                        c.video.internal_scale,
                        c.video.widescreen_16x9,
                        n64.effective_is_pal(),
                    )
                })
                .unwrap_or((false, false, true, 1, false, false));
        #[cfg(not(feature = "sys-n64"))]
        let (n64_rsp_hle, n64_rdp_hle, n64_expansion_pak, n64_scale, n64_widescreen, n64_is_pal) =
            (false, false, true, 1, false, false);
        #[cfg(feature = "sys-dc")]
        let (
            dc_oit_enabled,
            dc_modifier_volumes,
            dc_widescreen,
            dc_show_vmu_lcd,
            dc_scale,
            dc_cable_label,
            dc_region_label,
        ) = machine
            .as_any()
            .downcast_ref::<DcMachine>()
            .map(|dc| {
                let c = dc.config();
                let v = dc.video_options();
                (
                    v.oit_enabled,
                    v.modifier_volumes,
                    v.widescreen_16x9,
                    v.show_vmu_lcd,
                    v.internal_scale,
                    c.cable.as_str().to_ascii_uppercase(),
                    if dc.effective_is_pal() {
                        String::from("PAL")
                    } else {
                        String::from("NTSC")
                    },
                )
            })
            .unwrap_or_else(|| {
                (
                    true,
                    true,
                    false,
                    true,
                    1,
                    String::from("VGA"),
                    String::from("NTSC"),
                )
            });
        #[cfg(not(feature = "sys-dc"))]
        let (
            dc_oit_enabled,
            dc_modifier_volumes,
            dc_widescreen,
            dc_show_vmu_lcd,
            dc_scale,
            dc_cable_label,
            dc_region_label,
        ) = (
            true,
            true,
            false,
            true,
            1,
            String::from("VGA"),
            String::from("NTSC"),
        );
        #[cfg(feature = "sys-saturn")]
        let (
            saturn_scale,
            saturn_mesh_smooth,
            saturn_deinterlace_bob,
            saturn_3d_pad,
            saturn_cart_label,
            saturn_region_label,
        ) = machine
            .as_any()
            .downcast_ref::<SaturnMachine>()
            .map(|sat| {
                let c = sat.config();
                let v = sat.video_options();
                (
                    v.internal_scale,
                    v.mesh_smooth_alpha,
                    v.deinterlace_bob,
                    c.pad_mode == SaturnPadMode::Pad3D,
                    sat.bus().backup_cart.active_cart.as_str().to_string(),
                    if sat.effective_is_pal() {
                        String::from("PAL")
                    } else {
                        String::from("NTSC")
                    },
                )
            })
            .unwrap_or_else(|| {
                (
                    1,
                    true,
                    true,
                    true,
                    String::from("auto"),
                    String::from("NTSC"),
                )
            });
        #[cfg(not(feature = "sys-saturn"))]
        let (
            saturn_scale,
            saturn_mesh_smooth,
            saturn_deinterlace_bob,
            saturn_3d_pad,
            saturn_cart_label,
            saturn_region_label,
        ) = (
            1,
            true,
            true,
            true,
            String::from("auto"),
            String::from("NTSC"),
        );
        #[cfg(feature = "sys-32x")]
        let (sega32x_region_label, sega32x_six_button, sega32x_composite_blend, sega32x_aden) =
            machine
                .as_any()
                .downcast_ref::<Sega32xMachine>()
                .map(|m32x| {
                    let c = m32x.config();
                    let reg = match m32x.effective_region() {
                        Sega32xEffectiveRegion::NtscU => "NTSC-U",
                        Sega32xEffectiveRegion::NtscJ => "NTSC-J",
                        Sega32xEffectiveRegion::Pal => "PAL",
                    };
                    (
                        reg.to_string(),
                        c.pad_mode.is_six_button(),
                        c.video_options.composite_blend,
                        m32x.bus().mars.aden,
                    )
                })
                .unwrap_or_else(|| (String::from("NTSC-U"), true, false, true));
        #[cfg(not(feature = "sys-32x"))]
        let (sega32x_region_label, sega32x_six_button, sega32x_composite_blend, sega32x_aden) =
            (String::from("NTSC-U"), true, false, true);
        #[cfg(feature = "sys-neogeo")]
        let (
            neogeo_mode_label,
            neogeo_region_label,
            neogeo_crop_overscan,
            neogeo_sprite_limit,
            neogeo_byo_bios,
        ) = machine
            .as_any()
            .downcast_ref::<NeoGeoMachine>()
            .map(|ng| {
                let c = ng.config();
                let mode = match c.machine_mode {
                    NeoGeoMachineMode::Aes => "AES",
                    NeoGeoMachineMode::Mvs => "MVS",
                };
                let reg = match c.region {
                    NeoGeoRegion::Us => "US",
                    NeoGeoRegion::Jp => "JP",
                    NeoGeoRegion::Eu => "EU",
                };
                (
                    mode.to_string(),
                    reg.to_string(),
                    c.crop_overscan,
                    c.sprite_limit,
                    ng.bus().byo_bios.is_some(),
                )
            })
            .unwrap_or_else(|| (String::from("AES"), String::from("US"), false, true, false));
        #[cfg(not(feature = "sys-neogeo"))]
        let (
            neogeo_mode_label,
            neogeo_region_label,
            neogeo_crop_overscan,
            neogeo_sprite_limit,
            neogeo_byo_bios,
        ) = (String::from("AES"), String::from("US"), false, true, false);
        #[cfg(feature = "sys-cps")]
        let (cps_board_label, cps_rotation_label, cps_is_tate, cps_players, cps_qsound_echo) =
            machine
                .as_any()
                .downcast_ref::<CpsMachine>()
                .map(|cps| {
                    let c = cps.config();
                    let board = match cps.effective_board() {
                        CpsEffectiveBoard::Cps1 => "CPS-1",
                        CpsEffectiveBoard::Cps1Qsound => "CPS-1Q",
                        CpsEffectiveBoard::Cps2 => "CPS-2",
                    };
                    let rot = match c.rotation {
                        CpsRotation::Normal => "0deg",
                        CpsRotation::TateCw => "TATE-CW",
                        CpsRotation::TateCcw => "TATE-CCW",
                    };
                    (
                        board.to_string(),
                        rot.to_string(),
                        c.rotation.is_vertical(),
                        c.players,
                        c.qsound_echo,
                    )
                })
                .unwrap_or_else(|| (String::from("CPS-1"), String::from("0deg"), false, 2, true));
        #[cfg(not(feature = "sys-cps"))]
        let (cps_board_label, cps_rotation_label, cps_is_tate, cps_players, cps_qsound_echo) =
            (String::from("CPS-1"), String::from("0deg"), false, 2, true);
        #[cfg(feature = "sys-ws")]
        let (
            ws_model_label,
            ws_orientation_label,
            ws_is_vertical,
            ws_lcd_cc,
            ws_lcd_persistence,
            ws_mono_palette_label,
        ) = machine
            .as_any()
            .downcast_ref::<WsMachine>()
            .map(|ws| {
                let c = ws.config();
                (
                    ws.effective_model().as_str().to_ascii_uppercase(),
                    c.orientation.as_str().to_string(),
                    ws.effective_vertical(),
                    c.lcd_color_correction,
                    c.lcd_persistence,
                    c.mono_palette.as_str().to_string(),
                )
            })
            .unwrap_or_else(|| {
                (
                    String::from("COLOR"),
                    String::from("auto"),
                    false,
                    true,
                    false,
                    String::from("classic"),
                )
            });
        #[cfg(not(feature = "sys-ws"))]
        let (
            ws_model_label,
            ws_orientation_label,
            ws_is_vertical,
            ws_lcd_cc,
            ws_lcd_persistence,
            ws_mono_palette_label,
        ) = (
            String::from("COLOR"),
            String::from("auto"),
            false,
            true,
            false,
            String::from("classic"),
        );
        #[cfg(feature = "sys-ngp")]
        let (ngp_model_label, ngp_lang_label, ngp_lcd_cc, ngp_mono_palette_label, ngp_byo_bios) =
            machine
                .as_any()
                .downcast_ref::<NgpMachine>()
                .map(|ngp| {
                    let c = ngp.config();
                    let mdl = if ngp.effective_model().is_color() {
                        "NGPC"
                    } else {
                        "NGP"
                    };
                    let lang = match c.language {
                        NgpLanguage::En => "EN",
                        NgpLanguage::Jp => "JP",
                    };
                    (
                        mdl.to_string(),
                        lang.to_string(),
                        c.lcd_color_correction,
                        c.mono_palette.as_str().to_string(),
                        ngp.bus().byo_bios.is_some(),
                    )
                })
                .unwrap_or_else(|| {
                    (
                        String::from("NGPC"),
                        String::from("EN"),
                        true,
                        String::from("grayscale"),
                        false,
                    )
                });
        #[cfg(not(feature = "sys-ngp"))]
        let (ngp_model_label, ngp_lang_label, ngp_lcd_cc, ngp_mono_palette_label, ngp_byo_bios) = (
            String::from("NGPC"),
            String::from("EN"),
            true,
            String::from("grayscale"),
            false,
        );
        #[cfg(feature = "sys-vb")]
        let (
            vb_stereo_mode_label,
            vb_is_sbs,
            vb_eye_label,
            vb_anaglyph_ghosting,
            vb_parallax_scale,
        ) = machine
            .as_any()
            .downcast_ref::<VbMachine>()
            .map(|vb| {
                let c = vb.config();
                (
                    c.stereo_mode.as_str().to_string(),
                    c.stereo_mode == VbStereoMode::SideBySide3d,
                    c.eye_select.as_str().to_string(),
                    c.anaglyph_ghosting,
                    c.parallax_scale,
                )
            })
            .unwrap_or_else(|| {
                (
                    String::from("anaglyph-red-cyan"),
                    false,
                    String::from("left"),
                    0,
                    100,
                )
            });
        #[cfg(not(feature = "sys-vb"))]
        let (
            vb_stereo_mode_label,
            vb_is_sbs,
            vb_eye_label,
            vb_anaglyph_ghosting,
            vb_parallax_scale,
        ) = (
            String::from("anaglyph-red-cyan"),
            false,
            String::from("left"),
            0,
            100,
        );
        #[cfg(feature = "sys-dos")]
        let (dos_profile_label, dos_ram_mb, dos_cga_composite, dos_jit_label) =
            downcast_dos(&*machine)
                .map(|dos| {
                    let c = dos.config();
                    let jit = {
                        #[cfg(feature = "native-jit")]
                        {
                            if dos.native_jit_enabled() {
                                "NJIT"
                            } else if c.use_wasm_jit {
                                "WJIT"
                            } else {
                                "IR"
                            }
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            if c.use_wasm_jit {
                                "WJIT"
                            } else {
                                "IR"
                            }
                        }
                    };
                    (
                        c.profile.slug().to_ascii_uppercase(),
                        c.ram_mb,
                        c.cga_composite,
                        jit.to_string(),
                    )
                })
                .unwrap_or_else(|| (String::from("PC386DX"), 16, false, String::from("IR")));
        #[cfg(not(feature = "sys-dos"))]
        let (dos_profile_label, dos_ram_mb, dos_cga_composite, dos_jit_label) =
            (String::from("PC386DX"), 16, false, String::from("IR"));

        #[cfg(feature = "sys-fmtowns")]
        let (fmtowns_profile_label, fmtowns_ram_mb, fmtowns_scanlines_label, fmtowns_jit_label) =
            downcast_fmtowns(&*machine)
                .map(|ft| {
                    let c = ft.config();
                    let jit = {
                        #[cfg(feature = "native-jit")]
                        {
                            if ft.native_jit().enabled() {
                                "NJIT"
                            } else if c.use_wasm_jit {
                                "WJIT"
                            } else {
                                "IR"
                            }
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            if c.use_wasm_jit {
                                "WJIT"
                            } else {
                                "IR"
                            }
                        }
                    };
                    (
                        c.profile.slug().to_ascii_uppercase(),
                        c.ram_mb,
                        c.scanline_mode.slug().to_string(),
                        jit.to_string(),
                    )
                })
                .unwrap_or_else(|| {
                    (
                        String::from("FMTOWNS33"),
                        16,
                        String::from("off"),
                        String::from("IR"),
                    )
                });
        #[cfg(not(feature = "sys-fmtowns"))]
        let (fmtowns_profile_label, fmtowns_ram_mb, fmtowns_scanlines_label, fmtowns_jit_label) = (
            String::from("FMTOWNS33"),
            16,
            String::from("off"),
            String::from("IR"),
        );

        #[cfg(feature = "sys-mcd")]
        let (
            mcd_region_label,
            mcd_six_button,
            mcd_deinterlace_bob,
            mcd_composite_blend,
            mcd_bram_cart,
            mcd_byo_bios,
        ) = machine
            .as_any()
            .downcast_ref::<McdMachine>()
            .map(|mcd| {
                let c = mcd.config();
                let reg = match mcd.effective_region() {
                    McdEffectiveRegion::NtscU => "US",
                    McdEffectiveRegion::NtscJ => "JP",
                    McdEffectiveRegion::Pal => "EU",
                };
                (
                    reg.to_string(),
                    c.pad_mode == McdPadMode::SixButton,
                    c.video_options.deinterlace_bob,
                    c.video_options.composite_blend,
                    c.bram_cart_enabled,
                    mcd.using_byo_bios(),
                )
            })
            .unwrap_or_else(|| (String::from("US"), true, false, false, true, false));
        #[cfg(not(feature = "sys-mcd"))]
        let (
            mcd_region_label,
            mcd_six_button,
            mcd_deinterlace_bob,
            mcd_composite_blend,
            mcd_bram_cart,
            mcd_byo_bios,
        ) = (String::from("US"), true, false, false, true, false);

        #[cfg(feature = "sys-c64")]
        let (
            c64_region_label,
            c64_sid_label,
            c64_digi_boost,
            c64_show_borders,
            c64_joy_swap,
            c64_mouse_1351,
            c64_true_drive_1541,
            c64_byo_rom,
        ) = machine
            .as_any()
            .downcast_ref::<C64Machine>()
            .map(|c64| {
                let c = c64.config();
                let reg = match c.region {
                    C64Region::Pal => "PAL",
                    C64Region::Ntsc => "NTSC",
                };
                let byo = c64.bus().has_byo_kernal
                    || c64.bus().has_byo_basic
                    || c64.bus().has_byo_chargen;
                (
                    reg.to_string(),
                    sid_model_slug(c.sid_model).to_string(),
                    c.digi_boost,
                    c.show_borders,
                    c.joy_swap,
                    c.mouse_1351,
                    c.true_drive_1541,
                    byo,
                )
            })
            .unwrap_or_else(|| {
                (
                    String::from("PAL"),
                    String::from("6581"),
                    false,
                    true,
                    false,
                    false,
                    false,
                    false,
                )
            });
        #[cfg(not(feature = "sys-c64"))]
        let (
            c64_region_label,
            c64_sid_label,
            c64_digi_boost,
            c64_show_borders,
            c64_joy_swap,
            c64_mouse_1351,
            c64_true_drive_1541,
            c64_byo_rom,
        ) = (
            String::from("PAL"),
            String::from("6581"),
            false,
            true,
            false,
            false,
            false,
            false,
        );

        #[cfg(feature = "sys-amiga")]
        let (
            amiga_model_label,
            amiga_is_a1200,
            amiga_region_label,
            amiga_ram_label,
            amiga_deinterlace_bob,
            amiga_audio_filter_label,
            amiga_stereo_sep,
            amiga_floppy_turbo,
            amiga_cd32_pad,
            amiga_byo_kickstart,
        ) = machine
            .as_any()
            .downcast_ref::<AmigaMachine>()
            .map(|am| {
                let c = am.config();
                let is_a1200 = c.model == AmigaModel::Amiga1200;
                let mdl = if is_a1200 { "A1200" } else { "A500" };
                let reg = match c.region {
                    AmigaRegion::Pal => "PAL",
                    AmigaRegion::Ntsc => "NTSC",
                };
                let ram = format!("{}K/{}K/{}M", c.chip_ram_kb, c.slow_ram_kb, c.fast_ram_mb);
                let flt = match c.audio_filter {
                    AmigaAudioFilterMode::Auto => "auto",
                    AmigaAudioFilterMode::On => "on",
                    AmigaAudioFilterMode::Off => "off",
                };
                (
                    mdl.to_string(),
                    is_a1200,
                    reg.to_string(),
                    ram,
                    c.deinterlace == AmigaDeinterlaceMode::Bob,
                    flt.to_string(),
                    c.stereo_separation,
                    c.floppy_turbo,
                    c.cd32_pad,
                    am.bus().using_byo_kickstart,
                )
            })
            .unwrap_or_else(|| {
                (
                    String::from("A500"),
                    false,
                    String::from("PAL"),
                    String::from("512K/512K/0M"),
                    false,
                    String::from("auto"),
                    70,
                    false,
                    false,
                    false,
                )
            });
        #[cfg(not(feature = "sys-amiga"))]
        let (
            amiga_model_label,
            amiga_is_a1200,
            amiga_region_label,
            amiga_ram_label,
            amiga_deinterlace_bob,
            amiga_audio_filter_label,
            amiga_stereo_sep,
            amiga_floppy_turbo,
            amiga_cd32_pad,
            amiga_byo_kickstart,
        ) = (
            String::from("A500"),
            false,
            String::from("PAL"),
            String::from("512K/512K/0M"),
            false,
            String::from("auto"),
            70,
            false,
            false,
            false,
        );
        let mut current_input = InputFrame::neutral();
        current_input.keyboard_layout = keyboard_layout as u8;

        #[cfg(feature = "sys-coleco")]
        let (
            coleco_region_label,
            coleco_sgm,
            coleco_sprite_limit,
            coleco_overscan_border,
            coleco_controller_label,
            coleco_byo_bios,
        ) = machine
            .as_any()
            .downcast_ref::<ColecoMachine>()
            .map(|c| {
                let cfg = c.config();
                (
                    if cfg.region == ColecoRegion::Pal {
                        String::from("PAL")
                    } else {
                        String::from("NTSC")
                    },
                    cfg.sgm,
                    cfg.sprite_limit,
                    cfg.overscan_border,
                    String::from(cfg.controller.slug()),
                    c.bus().byo_bios_active(),
                )
            })
            .unwrap_or_else(|| {
                (
                    String::from("NTSC"),
                    false,
                    true,
                    false,
                    String::from("standard"),
                    false,
                )
            });
        #[cfg(not(feature = "sys-coleco"))]
        let (
            coleco_region_label,
            coleco_sgm,
            coleco_sprite_limit,
            coleco_overscan_border,
            coleco_controller_label,
            coleco_byo_bios,
        ) = (
            String::from("NTSC"),
            false,
            true,
            false,
            String::from("standard"),
            false,
        );

        #[cfg(feature = "sys-atari")]
        let (
            atari_is_7800,
            atari_model_label,
            atari_region_label,
            atari_phosphor_blend,
            atari_artifact_colors,
            atari_controller_label,
            atari_pokey_label,
            atari_hsc_enabled,
        ) = machine
            .as_any()
            .downcast_ref::<AtariMachine>()
            .map(|a| {
                let cfg = a.config();
                let is_7800 = a.active_hardware() == ActiveAtariHardware::Atari7800;
                (
                    is_7800,
                    if is_7800 {
                        String::from("7800")
                    } else {
                        String::from("2600")
                    },
                    if cfg.region == AtariRegion::Pal {
                        String::from("PAL")
                    } else {
                        String::from("NTSC")
                    },
                    cfg.phosphor_blend,
                    cfg.artifact_colors,
                    String::from(cfg.controller.slug()),
                    String::from(cfg.pokey.slug()),
                    cfg.hsc_enabled,
                )
            })
            .unwrap_or_else(|| {
                (
                    false,
                    String::from("2600"),
                    String::from("NTSC"),
                    false,
                    false,
                    String::from("joystick"),
                    String::from("auto"),
                    true,
                )
            });
        #[cfg(not(feature = "sys-atari"))]
        let (
            atari_is_7800,
            atari_model_label,
            atari_region_label,
            atari_phosphor_blend,
            atari_artifact_colors,
            atari_controller_label,
            atari_pokey_label,
            atari_hsc_enabled,
        ) = (
            false,
            String::from("2600"),
            String::from("NTSC"),
            false,
            false,
            String::from("joystick"),
            String::from("auto"),
            true,
        );

        #[cfg(feature = "sys-lynx")]
        let (
            lynx_model_label,
            lynx_orientation_label,
            lynx_is_vertical,
            lynx_auto_rotate_controls,
            lynx_lcd_cc,
            lynx_lcd_grid,
            lynx_byo_boot,
        ) = machine
            .as_any()
            .downcast_ref::<LynxMachine>()
            .map(|l| {
                let cfg = l.config();
                let eff = l.effective_orientation();
                (
                    if cfg.model == LynxModel::Lynx1 {
                        String::from("Lynx1")
                    } else {
                        String::from("Lynx2")
                    },
                    String::from(eff.as_str()),
                    eff.is_vertical(),
                    cfg.auto_rotate_controls,
                    cfg.lcd_color_correction,
                    cfg.lcd_grid,
                    l.bus().byo_boot_active(),
                )
            })
            .unwrap_or_else(|| {
                (
                    String::from("Lynx2"),
                    String::from("normal"),
                    false,
                    true,
                    true,
                    false,
                    false,
                )
            });
        #[cfg(not(feature = "sys-lynx"))]
        let (
            lynx_model_label,
            lynx_orientation_label,
            lynx_is_vertical,
            lynx_auto_rotate_controls,
            lynx_lcd_cc,
            lynx_lcd_grid,
            lynx_byo_boot,
        ) = (
            String::from("Lynx2"),
            String::from("normal"),
            false,
            true,
            true,
            false,
            false,
        );

        let mut app = Self {
            machine,
            framebuffer,
            gpu_commands,
            audio,
            protocol,
            media_name,
            last_viewport_rect: None,
            running: true,
            fast_forward: false,
            show_help: false,
            should_quit: false,
            panels_visible: [true, true, true, true],
            active_panel: TuiPanel::Viewport,
            frame_times_ms: VecDeque::with_capacity(64),
            total_frames: 0,
            last_tick_fps: 0.0,
            save_slots: Default::default(),
            active_slot: 0,
            rewind,
            recording_movie: None,
            recording_output_dir: PathBuf::from("."),
            cheats,
            ram_searcher: RamSearcher::new(SearchWidth::U8),
            selected_region_idx: 0,
            mem_scroll_offset: 0,
            prompt_mode: None,
            prompt_input: String::new(),
            current_input,
            button_hold_frames: [0; 32],
            key_hold_frames: [[0; KB_MATRIX_COLS]; KB_MATRIX_ROWS],
            has_keyboard,
            keyboard_capture: false,
            keyboard_layout,
            selected_cpu_id: 0,
            has_snes_mouse,
            snes_mouse_mode,
            snes_mouse_port,
            snes_layer_mask,
            mouse_delta_x: 0,
            mouse_delta_y: 0,
            mouse_button_hold: [0; 3],
            last_mouse_pos: None,
            nds_side_by_side: false,
            nds_layer_mask_a,
            nds_layer_mask_b,
            nds_layer_target_sub: false,
            nds_lid_closed: false,
            nds_touch_active: false,
            nds_touch_x: 128,
            nds_touch_y: 96,
            nds_mic_blow_latched: false,
            nds_mic_blow_frames: 0,
            psp_hold_switch: false,
            psp_analog_x: 0,
            psp_analog_y: 0,
            psp_analog_pulse_x: 0,
            psp_analog_pulse_y: 0,
            psp_analog_pulse_frames: 0,
            psp_reg_bank: 0,
            gba_layer_mask,
            gba_lcd_color_correction,
            gb_color_correction,
            gb_palette_preset: 0,
            gb_effective_mode_label: String::new(),
            gb_mbc_label: String::new(),
            gb_rumble_active: false,
            psx_reg_bank: 0,
            psx_analog_x: 0,
            psx_analog_y: 0,
            psx_analog_pulse_x: 0,
            psx_analog_pulse_y: 0,
            psx_analog_pulse_frames: 0,
            psx_pgxp_enabled,
            psx_dithering,
            psx_resolution_scale,
            psx_digital_mode,
            psx_rumble_active: false,
            pce_mode_label: String::new(),
            pce_composite_color,
            pce_sprite_limit,
            pce_six_button,
            pc88_profile_label,
            pc88_mode_label,
            pc88_scanlines_200,
            md_region_label: String::new(),
            md_six_button,
            md_sprite_limit,
            md_composite_blend,
            sms_profile_label: String::new(),
            sms_fm_mode_label: String::new(),
            sms_sprite_limit,
            sms_gg_lcd_cc,
            x68k_profile_label,
            x68k_ram_mb,
            x68k_is_030,
            x68k_reg_bank: 0,
            x68k_text_enabled,
            x68k_gvram_enabled,
            x68k_bg_enabled,
            x68k_sprites_enabled,
            x68k_extended_sprites,
            pc98_profile_label,
            pc98_sound_label,
            pc98_scanlines_24k,
            n64_reg_bank: 0,
            n64_analog_x: 0,
            n64_analog_y: 0,
            n64_analog_pulse_x: 0,
            n64_analog_pulse_y: 0,
            n64_analog_pulse_frames: 0,
            n64_rsp_hle,
            n64_rdp_hle,
            n64_expansion_pak,
            n64_scale,
            n64_widescreen,
            n64_is_pal,
            n64_rumble_mask: 0,
            n64_paks_label: String::from("P1:M P2:M P3:M P4:M"),
            dc_reg_bank: 0,
            dc_analog_x: 0,
            dc_analog_y: 0,
            dc_analog_pulse_x: 0,
            dc_analog_pulse_y: 0,
            dc_analog_pulse_frames: 0,
            dc_oit_enabled,
            dc_modifier_volumes,
            dc_widescreen,
            dc_show_vmu_lcd,
            dc_scale,
            dc_cable_label,
            dc_region_label,
            dc_rumble_mask: 0,
            dc_maple_label: String::from("A:VR B:VR C:VR D:VR"),
            saturn_analog_x: 0,
            saturn_analog_y: 0,
            saturn_analog_pulse_x: 0,
            saturn_analog_pulse_y: 0,
            saturn_analog_pulse_frames: 0,
            saturn_scale,
            saturn_mesh_smooth,
            saturn_deinterlace_bob,
            saturn_3d_pad,
            saturn_cart_label,
            saturn_region_label,
            sega32x_region_label,
            sega32x_six_button,
            sega32x_composite_blend,
            sega32x_aden,
            neogeo_mode_label,
            neogeo_region_label,
            neogeo_crop_overscan,
            neogeo_sprite_limit,
            neogeo_byo_bios,
            cps_board_label,
            cps_rotation_label,
            cps_is_tate,
            cps_players,
            cps_qsound_echo,
            ws_model_label,
            ws_orientation_label,
            ws_is_vertical,
            ws_lcd_cc,
            ws_lcd_persistence,
            ws_mono_palette_label,
            ngp_model_label,
            ngp_lang_label,
            ngp_lcd_cc,
            ngp_mono_palette_label,
            ngp_byo_bios,
            vb_stereo_mode_label,
            vb_is_sbs,
            vb_eye_label,
            vb_anaglyph_ghosting,
            vb_parallax_scale,
            dos_profile_label,
            dos_ram_mb,
            dos_cga_composite,
            dos_jit_label,
            fmtowns_profile_label,
            fmtowns_ram_mb,
            fmtowns_scanlines_label,
            fmtowns_jit_label,
            mcd_region_label,
            mcd_six_button,
            mcd_deinterlace_bob,
            mcd_composite_blend,
            mcd_bram_cart,
            mcd_byo_bios,
            c64_region_label,
            c64_sid_label,
            c64_digi_boost,
            c64_show_borders,
            c64_joy_swap,
            c64_mouse_1351,
            c64_true_drive_1541,
            c64_byo_rom,
            c64_restore_hold_frames: 0,
            amiga_model_label,
            amiga_is_a1200,
            amiga_region_label,
            amiga_ram_label,
            amiga_deinterlace_bob,
            amiga_audio_filter_label,
            amiga_stereo_sep,
            amiga_floppy_turbo,
            amiga_cd32_pad,
            amiga_byo_kickstart,
            coleco_region_label,
            coleco_sgm,
            coleco_sprite_limit,
            coleco_overscan_border,
            coleco_controller_label,
            coleco_byo_bios,
            atari_is_7800,
            atari_model_label,
            atari_region_label,
            atari_phosphor_blend,
            atari_artifact_colors,
            atari_controller_label,
            atari_pokey_label,
            atari_hsc_enabled,
            atari_bw_mode: false,
            atari_left_diff_a: false,
            atari_right_diff_a: false,
            atari_pause_7800: false,
            atari_reset_hold_frames: 0,
            atari_select_hold_frames: 0,
            lynx_model_label,
            lynx_orientation_label,
            lynx_is_vertical,
            lynx_auto_rotate_controls,
            lynx_lcd_cc,
            lynx_lcd_grid,
            lynx_byo_boot,
            inspector_cache: InspectorCache::default(),
            status_message: format!("Ready | graphics={} | audio={audio_msg}", protocol.label()),
        };
        app.refresh_inspector_cache();
        Ok(app)
    }

    /// Composites the active display(s) into a single RGBA8888 viewport image
    /// (Display 0 alone on single-screen systems, or Stacked `256×384` / Side-by-Side `512×192`
    /// on dual-screen NDS).
    pub fn composite_viewport_rgba(&self) -> Result<Option<RgbaImage>, CliError> {
        // On Sega Dreamcast, Display 0 (`640×480` PVR2) fills Panel 1 while Display 1
        // (`48×32` live VMU LCD) renders in its own dedicated preview widget inside Panel 4.
        if self.machine.descriptor().id == SystemId::Dc {
            let (Some(m0), Some(px0)) = (
                self.framebuffer.meta(0),
                self.framebuffer.presented_pixels(0),
            ) else {
                return Ok(None);
            };
            return Ok(Some(surface_to_rgba(
                px0,
                m0.width,
                m0.height,
                m0.stride_bytes,
                m0.format,
            )?));
        }
        framebuffer_to_rgba(&self.framebuffer, self.nds_side_by_side)
    }

    /// Extracts the live secondary `48 × 32` Dreamcast VMU LCD (`display_id = 1`) as RGBA8888.
    pub fn vmu_lcd_rgba(&self) -> Result<Option<RgbaImage>, CliError> {
        if self.machine.descriptor().id != SystemId::Dc {
            return Ok(None);
        }
        let (Some(m1), Some(px1)) = (
            self.framebuffer.meta(1),
            self.framebuffer.presented_pixels(1),
        ) else {
            return Ok(None);
        };
        if m1.width == 0 || m1.height == 0 || px1.is_empty() {
            return Ok(None);
        }
        Ok(Some(surface_to_rgba(
            px1,
            m1.width,
            m1.height,
            m1.stride_bytes,
            m1.format,
        )?))
    }

    /// Returns the active Dreamcast Analog Stick `(lx, ly)` deflection in `[-32767..=32767]`.
    #[inline]
    pub const fn dc_analog_xy(&self) -> (i16, i16) {
        if self.dc_analog_pulse_frames > 0 {
            let x = if self.dc_analog_pulse_x != 0 {
                self.dc_analog_pulse_x
            } else {
                self.dc_analog_x
            };
            let y = if self.dc_analog_pulse_y != 0 {
                self.dc_analog_pulse_y
            } else {
                self.dc_analog_y
            };
            (x, y)
        } else {
            (self.dc_analog_x, self.dc_analog_y)
        }
    }

    /// Returns the short label for the active Dreamcast Panel 2 CPU/Register view.
    #[inline]
    pub const fn dc_reg_bank_label(&self) -> &'static str {
        match self.dc_reg_bank % 4 {
            0 => "GPR",
            1 => "FPU/SIMD",
            2 => "MMU/TLB",
            _ => "ARM7DI",
        }
    }

    /// Cycles the Dreamcast Panel 2 CPU/Register view (`SH-4 GPR -> FPU/SIMD -> MMU/TLB -> ARM7DI AICA`).
    pub fn cycle_dc_reg_bank(&mut self) {
        if self.machine.descriptor().id != SystemId::Dc {
            return;
        }
        self.dc_reg_bank = (self.dc_reg_bank + 1) % 4;
        self.selected_cpu_id = if self.dc_reg_bank == 3 { 1 } else { 0 };
        self.refresh_inspector_cache();
        self.status_message = format!("DC CPU View: {}", self.dc_reg_bank_label());
    }

    /// Adjusts persistent Dreamcast Analog Stick deflection (clamped to `[-32767..=32767]`).
    pub fn nudge_dc_analog(&mut self, dx: i16, dy: i16) {
        if self.machine.descriptor().id != SystemId::Dc {
            return;
        }
        self.dc_analog_x =
            (i32::from(self.dc_analog_x) + i32::from(dx)).clamp(-32_767, 32_767) as i16;
        self.dc_analog_y =
            (i32::from(self.dc_analog_y) + i32::from(dy)).clamp(-32_767, 32_767) as i16;
        self.status_message = format!(
            "DC Analog Stick: ({}, {}) [o=Center]",
            self.dc_analog_x, self.dc_analog_y
        );
    }

    /// Pulses transient Dreamcast Analog Stick deflection for 6 frames (`i`/`j`/`k`/`l`).
    pub fn pulse_dc_analog(&mut self, x: i16, y: i16) {
        if self.machine.descriptor().id != SystemId::Dc {
            return;
        }
        self.dc_analog_pulse_x = x;
        self.dc_analog_pulse_y = y;
        self.dc_analog_pulse_frames = 6;
    }

    /// Recenters the Dreamcast Analog Stick to `(0, 0)`.
    pub fn center_dc_analog(&mut self) {
        if self.machine.descriptor().id != SystemId::Dc {
            return;
        }
        self.dc_analog_x = 0;
        self.dc_analog_y = 0;
        self.dc_analog_pulse_x = 0;
        self.dc_analog_pulse_y = 0;
        self.dc_analog_pulse_frames = 0;
        self.status_message = String::from("DC Analog Stick centered (0, 0)");
    }

    /// Toggles Dreamcast PowerVR2 Order-Independent Transparency (`F6`).
    pub fn toggle_dc_oit(&mut self) {
        #[cfg(feature = "sys-dc")]
        {
            let Some(dc) = self.machine.as_any_mut().downcast_mut::<DcMachine>() else {
                return;
            };
            let mut opts = dc.video_options();
            opts.oit_enabled = !opts.oit_enabled;
            dc.set_video_options(opts);
            self.dc_oit_enabled = opts.oit_enabled;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "DC PVR2 OIT: {}",
                if opts.oit_enabled { "ON" } else { "OFF" }
            );
        }
    }

    /// Toggles Dreamcast PowerVR2 2-Volume Modifier Volumes (`F11`).
    pub fn toggle_dc_modifier_volumes(&mut self) {
        #[cfg(feature = "sys-dc")]
        {
            let Some(dc) = self.machine.as_any_mut().downcast_mut::<DcMachine>() else {
                return;
            };
            let mut opts = dc.video_options();
            opts.modifier_volumes = !opts.modifier_volumes;
            dc.set_video_options(opts);
            self.dc_modifier_volumes = opts.modifier_volumes;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "DC PVR2 Modifier Volumes: {}",
                if opts.modifier_volumes { "ON" } else { "OFF" }
            );
        }
    }

    /// Cycles Dreamcast PowerVR2 internal resolution scale (`1x -> 2x -> 3x -> 4x -> 1x`, `F12`).
    pub fn cycle_dc_scale(&mut self) {
        #[cfg(feature = "sys-dc")]
        {
            let Some(dc) = self.machine.as_any_mut().downcast_mut::<DcMachine>() else {
                return;
            };
            let mut opts = dc.video_options();
            opts.internal_scale = (opts.internal_scale % 4) + 1;
            dc.set_video_options(opts);
            self.dc_scale = opts.internal_scale;
            self.refresh_inspector_cache();
            self.status_message = format!("DC PVR2 Scale: {}x", opts.internal_scale);
        }
    }

    /// Toggles Dreamcast live `48 × 32` VMU LCD presentation (`display_id = 1`, `V`).
    pub fn toggle_dc_vmu_lcd(&mut self) {
        #[cfg(feature = "sys-dc")]
        {
            let Some(dc) = self.machine.as_any_mut().downcast_mut::<DcMachine>() else {
                return;
            };
            let mut opts = dc.video_options();
            opts.show_vmu_lcd = !opts.show_vmu_lcd;
            dc.set_video_options(opts);
            self.dc_show_vmu_lcd = opts.show_vmu_lcd;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "DC VMU LCD (display_id=1): {}",
                if opts.show_vmu_lcd { "ON" } else { "OFF" }
            );
        }
    }

    /// Cycles Dreamcast Port A Maple sub-slot accessory (`VmuRumble -> VmuOnly -> RumbleOnly -> None`, `M`).
    pub fn cycle_dc_p1_maple(&mut self) {
        #[cfg(feature = "sys-dc")]
        {
            let Some(dc) = self.machine.as_any_mut().downcast_mut::<DcMachine>() else {
                return;
            };
            let next = match dc.config().maple_ports[0] {
                DcMapleSlotKind::VmuRumble => DcMapleSlotKind::VmuOnly,
                DcMapleSlotKind::VmuOnly => DcMapleSlotKind::RumbleOnly,
                DcMapleSlotKind::RumbleOnly => DcMapleSlotKind::None,
                DcMapleSlotKind::None => DcMapleSlotKind::VmuRumble,
            };
            dc.set_maple_port(0, next);
            self.refresh_inspector_cache();
            self.status_message = format!("DC Maple Port A: {}", next.as_str());
        }
    }

    /// Returns the active Saturn 3D Control Pad Analog Stick `(lx, ly)` in `[-32767..=32767]`.
    #[inline]
    pub const fn saturn_analog_xy(&self) -> (i16, i16) {
        if self.saturn_analog_pulse_frames > 0 {
            let x = if self.saturn_analog_pulse_x != 0 {
                self.saturn_analog_pulse_x
            } else {
                self.saturn_analog_x
            };
            let y = if self.saturn_analog_pulse_y != 0 {
                self.saturn_analog_pulse_y
            } else {
                self.saturn_analog_y
            };
            (x, y)
        } else {
            (self.saturn_analog_x, self.saturn_analog_y)
        }
    }

    /// Adjusts persistent Saturn 3D Control Pad analog deflection (clamped to `[-32767..=32767]`).
    pub fn nudge_saturn_analog(&mut self, dx: i16, dy: i16) {
        if self.machine.descriptor().id != SystemId::Saturn {
            return;
        }
        self.saturn_analog_x =
            (i32::from(self.saturn_analog_x) + i32::from(dx)).clamp(-32_767, 32_767) as i16;
        self.saturn_analog_y =
            (i32::from(self.saturn_analog_y) + i32::from(dy)).clamp(-32_767, 32_767) as i16;
        self.status_message = format!(
            "Saturn 3D Stick: ({}, {}) [o=Center]",
            self.saturn_analog_x, self.saturn_analog_y
        );
    }

    /// Pulses transient Saturn 3D Control Pad analog deflection for 6 frames (`i`/`j`/`k`/`l`).
    pub fn pulse_saturn_analog(&mut self, x: i16, y: i16) {
        if self.machine.descriptor().id != SystemId::Saturn {
            return;
        }
        self.saturn_analog_pulse_x = x;
        self.saturn_analog_pulse_y = y;
        self.saturn_analog_pulse_frames = 6;
    }

    /// Recenters the Saturn 3D Control Pad analog stick to `(0, 0)`.
    pub fn center_saturn_analog(&mut self) {
        if self.machine.descriptor().id != SystemId::Saturn {
            return;
        }
        self.saturn_analog_x = 0;
        self.saturn_analog_y = 0;
        self.saturn_analog_pulse_x = 0;
        self.saturn_analog_pulse_y = 0;
        self.saturn_analog_pulse_frames = 0;
        self.status_message = String::from("Saturn 3D Stick centered (0, 0)");
    }

    /// Toggles Sega Saturn VDP1 smooth-alpha mesh transparency (`F6`).
    pub fn toggle_saturn_mesh_smooth(&mut self) {
        #[cfg(feature = "sys-saturn")]
        {
            let Some(sat) = self.machine.as_any_mut().downcast_mut::<SaturnMachine>() else {
                return;
            };
            let mut opts = sat.video_options();
            opts.mesh_smooth_alpha = !opts.mesh_smooth_alpha;
            sat.set_video_options(opts);
            self.saturn_mesh_smooth = opts.mesh_smooth_alpha;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "Saturn VDP1 Mesh: {}",
                if opts.mesh_smooth_alpha {
                    "Smooth-Alpha"
                } else {
                    "Checkerboard"
                }
            );
        }
    }

    /// Toggles Sega Saturn VDP2 interlaced deinterlace mode between Bob and Weave (`F11`).
    pub fn toggle_saturn_deinterlace(&mut self) {
        #[cfg(feature = "sys-saturn")]
        {
            let Some(sat) = self.machine.as_any_mut().downcast_mut::<SaturnMachine>() else {
                return;
            };
            let mut opts = sat.video_options();
            opts.deinterlace_bob = !opts.deinterlace_bob;
            sat.set_video_options(opts);
            self.saturn_deinterlace_bob = opts.deinterlace_bob;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "Saturn VDP2 Deinterlace: {}",
                if self.saturn_deinterlace_bob {
                    "Bob"
                } else {
                    "Weave"
                }
            );
        }
    }

    /// Cycles Sega Saturn VDP1 `SHADER_SATURN_VDP1` internal scale (`1x -> 2x -> 3x -> 4x -> 1x`, `F12`).
    pub fn cycle_saturn_scale(&mut self) {
        #[cfg(feature = "sys-saturn")]
        {
            let Some(sat) = self.machine.as_any_mut().downcast_mut::<SaturnMachine>() else {
                return;
            };
            let mut opts = sat.video_options();
            opts.internal_scale = (opts.internal_scale % 4) + 1;
            sat.set_video_options(opts);
            self.saturn_scale = opts.internal_scale;
            self.refresh_inspector_cache();
            self.status_message = format!("Saturn VDP1 Scale: {}x", opts.internal_scale);
        }
    }

    /// Toggles Sega Saturn SMPC controller mode between 3D Control Pad and 6-Button Digital (`M`).
    pub fn toggle_saturn_pad_mode(&mut self) {
        #[cfg(feature = "sys-saturn")]
        {
            let Some(sat) = self.machine.as_any_mut().downcast_mut::<SaturnMachine>() else {
                return;
            };
            let next = match sat.config().pad_mode {
                SaturnPadMode::Pad3D => SaturnPadMode::Standard6Btn,
                SaturnPadMode::Standard6Btn => SaturnPadMode::Pad3D,
            };
            sat.set_pad_mode(next);
            self.saturn_3d_pad = next == SaturnPadMode::Pad3D;
            self.refresh_inspector_cache();
            self.status_message = format!("Saturn Pad Mode: {}", next.as_str());
        }
    }

    /// Toggles Sega 32X controller pad mode between 6-Button and 3-Button (`F6`).
    pub fn toggle_sega32x_pad_mode(&mut self) {
        #[cfg(feature = "sys-32x")]
        {
            let Some(m32x) = self.machine.as_any_mut().downcast_mut::<Sega32xMachine>() else {
                return;
            };
            let next = !m32x.config().pad_mode.is_six_button();
            m32x.set_pad_mode(next);
            self.sega32x_six_button = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("32X Pad Mode: 6-Button")
            } else {
                String::from("32X Pad Mode: 3-Button")
            };
        }
    }

    /// Toggles Sega 32X composite/dither blend filter live (`F12`).
    pub fn toggle_sega32x_composite_blend(&mut self) {
        #[cfg(feature = "sys-32x")]
        {
            let Some(m32x) = self.machine.as_any_mut().downcast_mut::<Sega32xMachine>() else {
                return;
            };
            let mut opts = m32x.config().video_options;
            opts.composite_blend = !opts.composite_blend;
            m32x.set_video_options(opts);
            self.sega32x_composite_blend = opts.composite_blend;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "32X Composite Blend: {}",
                if opts.composite_blend { "ON" } else { "OFF" }
            );
        }
    }

    /// Toggles SNK Neo Geo horizontal overscan crop (`320×224` <-> `304×224`) live (`F6`).
    pub fn toggle_neogeo_crop_overscan(&mut self) {
        #[cfg(feature = "sys-neogeo")]
        {
            let Some(ng) = self.machine.as_any_mut().downcast_mut::<NeoGeoMachine>() else {
                return;
            };
            let c = ng.config();
            let next_crop = !c.crop_overscan;
            ng.set_video_options(next_crop, c.sprite_limit);
            self.neogeo_crop_overscan = next_crop;
            self.refresh_inspector_cache();
            self.status_message = if next_crop {
                String::from("Neo Geo Overscan Crop: ON (304x224)")
            } else {
                String::from("Neo Geo Overscan Crop: OFF (320x224)")
            };
        }
    }

    /// Toggles SNK Neo Geo LSPC2 authentic 96-sprite/scanline limit live (`F11`).
    pub fn toggle_neogeo_sprite_limit(&mut self) {
        #[cfg(feature = "sys-neogeo")]
        {
            let Some(ng) = self.machine.as_any_mut().downcast_mut::<NeoGeoMachine>() else {
                return;
            };
            let c = ng.config();
            let next_limit = !c.sprite_limit;
            ng.set_video_options(c.crop_overscan, next_limit);
            self.neogeo_sprite_limit = next_limit;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "Neo Geo 96-Sprite Limit: {}",
                if next_limit { "ON" } else { "OFF (Unlimited)" }
            );
        }
    }

    /// Cycles Capcom CPS TATE rotation (`Normal 384×224` -> `TATE CW 224×384` -> `TATE CCW 224×384`) live (`F6`).
    pub fn cycle_cps_rotation(&mut self) {
        #[cfg(feature = "sys-cps")]
        {
            let Some(cps) = self.machine.as_any_mut().downcast_mut::<CpsMachine>() else {
                return;
            };
            let c = cps.config();
            let next = match c.rotation {
                CpsRotation::Normal => CpsRotation::TateCw,
                CpsRotation::TateCw => CpsRotation::TateCcw,
                CpsRotation::TateCcw => CpsRotation::Normal,
            };
            cps.set_rotation(next, c.tate_rotate_controls);
            self.cps_is_tate = next.is_vertical();
            self.cps_rotation_label = match next {
                CpsRotation::Normal => String::from("0deg"),
                CpsRotation::TateCw => String::from("TATE-CW"),
                CpsRotation::TateCcw => String::from("TATE-CCW"),
            };
            self.refresh_inspector_cache();
            self.status_message = format!("CPS Rotation: {}", self.cps_rotation_label);
        }
    }

    /// Toggles Capcom CPS clean-room HLE QSound spatial echo live (`F11`).
    pub fn toggle_cps_qsound_echo(&mut self) {
        #[cfg(feature = "sys-cps")]
        {
            let Some(cps) = self.machine.as_any_mut().downcast_mut::<CpsMachine>() else {
                return;
            };
            let next = !cps.config().qsound_echo;
            cps.set_qsound_echo(next);
            self.cps_qsound_echo = next;
            self.refresh_inspector_cache();
            self.status_message = format!("CPS QSound Echo: {}", if next { "ON" } else { "OFF" });
        }
    }

    /// Cycles WonderSwan orientation (`horizontal` [224×144] -> `vertical` [TATE 144×224] -> `auto`) live (`F6`).
    pub fn cycle_ws_orientation(&mut self) {
        #[cfg(feature = "sys-ws")]
        {
            let Some(ws) = self.machine.as_any_mut().downcast_mut::<WsMachine>() else {
                return;
            };
            let c = ws.config();
            let next = match c.orientation {
                WsOrientation::Auto => WsOrientation::Vertical,
                WsOrientation::Vertical => WsOrientation::Horizontal,
                WsOrientation::Horizontal => WsOrientation::Auto,
            };
            ws.set_orientation(next, c.auto_rotate_controls);
            self.ws_orientation_label = next.as_str().to_string();
            self.ws_is_vertical = ws.effective_vertical();
            self.refresh_inspector_cache();
            self.status_message = format!(
                "WonderSwan Orientation: {} ({})",
                next.as_str(),
                if self.ws_is_vertical {
                    "144x224 TATE"
                } else {
                    "224x144"
                }
            );
        }
    }

    /// Cycles WonderSwan Mono 8-shade LCD palette (`classic` -> `grayscale` -> `amber`) live (`F11`).
    pub fn cycle_ws_mono_palette(&mut self) {
        #[cfg(feature = "sys-ws")]
        {
            let Some(ws) = self.machine.as_any_mut().downcast_mut::<WsMachine>() else {
                return;
            };
            let next = match ws.config().mono_palette {
                WsMonoPalette::Classic => WsMonoPalette::Grayscale,
                WsMonoPalette::Grayscale => WsMonoPalette::Amber,
                WsMonoPalette::Amber => WsMonoPalette::Classic,
            };
            ws.set_mono_palette(next);
            self.ws_mono_palette_label = next.as_str().to_string();
            self.refresh_inspector_cache();
            self.status_message = format!("WonderSwan Mono Palette: {}", next.as_str());
        }
    }

    /// Toggles WonderSwan Color reflective TFT LCD color correction live (`F12`).
    pub fn toggle_ws_lcd_color_correction(&mut self) {
        #[cfg(feature = "sys-ws")]
        {
            let Some(ws) = self.machine.as_any_mut().downcast_mut::<WsMachine>() else {
                return;
            };
            let c = ws.config();
            let next = !c.lcd_color_correction;
            ws.set_video_options(next, c.lcd_persistence);
            self.ws_lcd_cc = next;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "WonderSwan LCD Color Correction: {}",
                if next { "ON" } else { "OFF" }
            );
        }
    }

    /// Toggles Neo Geo Pocket Color reflective TFT LCD color correction live (`F6`).
    pub fn toggle_ngp_lcd_color_correction(&mut self) {
        #[cfg(feature = "sys-ngp")]
        {
            let Some(ngp) = self.machine.as_any_mut().downcast_mut::<NgpMachine>() else {
                return;
            };
            let c = ngp.config();
            let next = !c.lcd_color_correction;
            ngp.set_video_options(next, c.mono_palette);
            self.ngp_lcd_cc = next;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "NGP LCD Color Correction: {}",
                if next { "ON" } else { "OFF" }
            );
        }
    }

    /// Cycles Neo Geo Pocket K1GE monochrome 8-shade palette (`grayscale` -> `k1ge-green` -> `k1ge-amber` -> `k1ge-red`) live (`F11`).
    pub fn cycle_ngp_mono_palette(&mut self) {
        #[cfg(feature = "sys-ngp")]
        {
            let Some(ngp) = self.machine.as_any_mut().downcast_mut::<NgpMachine>() else {
                return;
            };
            let c = ngp.config();
            let next = match c.mono_palette {
                NgpMonoPalette::Grayscale => NgpMonoPalette::K1geGreen,
                NgpMonoPalette::K1geGreen => NgpMonoPalette::K1geAmber,
                NgpMonoPalette::K1geAmber => NgpMonoPalette::K1geRed,
                NgpMonoPalette::K1geRed => NgpMonoPalette::Grayscale,
            };
            ngp.set_video_options(c.lcd_color_correction, next);
            self.ngp_mono_palette_label = next.as_str().to_string();
            self.refresh_inspector_cache();
            self.status_message = format!("NGP Mono Palette: {}", next.as_str());
        }
    }

    /// Cycles Virtual Boy stereoscopic output mode (`anaglyph-red-cyan` -> `2d-red` -> `2d-grayscale` -> `sbs-3d` [768×224] -> `anaglyph-red-blue`) live (`F6`).
    pub fn cycle_vb_stereo_mode(&mut self) {
        #[cfg(feature = "sys-vb")]
        {
            let Some(vb) = self.machine.as_any_mut().downcast_mut::<VbMachine>() else {
                return;
            };
            let next = match vb.config().stereo_mode {
                VbStereoMode::AnaglyphRedCyan => VbStereoMode::MonochromeRed,
                VbStereoMode::MonochromeRed => VbStereoMode::Grayscale,
                VbStereoMode::Grayscale => VbStereoMode::SideBySide3d,
                VbStereoMode::SideBySide3d => VbStereoMode::AnaglyphRedBlue,
                VbStereoMode::AnaglyphRedBlue => VbStereoMode::AnaglyphRedCyan,
            };
            vb.set_stereo_mode(next);
            self.vb_stereo_mode_label = next.as_str().to_string();
            self.vb_is_sbs = next == VbStereoMode::SideBySide3d;
            self.refresh_inspector_cache();
            let (w, h) = next.output_dimensions();
            self.status_message = format!("Virtual Boy Stereo Mode: {} ({w}x{h})", next.as_str());
        }
    }

    /// Toggles Virtual Boy 2D single-eye selection (`left` <-> `right`) live (`F11`).
    pub fn toggle_vb_eye_select(&mut self) {
        #[cfg(feature = "sys-vb")]
        {
            let Some(vb) = self.machine.as_any_mut().downcast_mut::<VbMachine>() else {
                return;
            };
            let next = match vb.config().eye_select {
                VbEyeSelect::Left => VbEyeSelect::Right,
                VbEyeSelect::Right => VbEyeSelect::Left,
            };
            vb.set_eye_select(next);
            self.vb_eye_label = next.as_str().to_string();
            self.refresh_inspector_cache();
            self.status_message = format!("Virtual Boy Eye Select: {}", next.as_str());
        }
    }

    /// Cycles Virtual Boy stereoscopic parallax depth scale (`100%` -> `125%` -> `150%` -> `0%` -> `50%`) live (`F12`).
    pub fn cycle_vb_parallax_scale(&mut self) {
        #[cfg(feature = "sys-vb")]
        {
            let Some(vb) = self.machine.as_any_mut().downcast_mut::<VbMachine>() else {
                return;
            };
            let next = match vb.config().parallax_scale {
                100 => 125,
                125 => 150,
                150 => 0,
                0 => 50,
                _ => 100,
            };
            vb.set_parallax_scale(next);
            self.vb_parallax_scale = next;
            self.refresh_inspector_cache();
            self.status_message = format!("Virtual Boy Parallax Scale: {next}%");
        }
    }

    /// Returns whether synthetic NDS Microphone Blow is currently active.
    #[inline]
    pub const fn nds_mic_active(&self) -> bool {
        self.nds_mic_blow_latched || self.nds_mic_blow_frames > 0
    }

    /// Returns the active PSP 2-axis analog stick `(lx, ly)` deflection in `[-32767..=32767]`.
    #[inline]
    pub const fn psp_analog_xy(&self) -> (i16, i16) {
        if self.psp_analog_pulse_frames > 0 {
            let x = if self.psp_analog_pulse_x != 0 {
                self.psp_analog_pulse_x
            } else {
                self.psp_analog_x
            };
            let y = if self.psp_analog_pulse_y != 0 {
                self.psp_analog_pulse_y
            } else {
                self.psp_analog_y
            };
            (x, y)
        } else {
            (self.psp_analog_x, self.psp_analog_y)
        }
    }

    /// Returns the short label for the active PSP register bank in Panel 2 (`GPR`/`FPU`/`VFPU`).
    #[inline]
    pub const fn psp_reg_bank_label(&self) -> &'static str {
        match self.psp_reg_bank % 3 {
            0 => "GPR",
            1 => "FPU",
            _ => "VFPU",
        }
    }

    /// Cycles the PSP Panel 2 register bank between MIPS32 GPR/CP0, COP1 FPU, and COP2 VFPU.
    pub fn cycle_psp_reg_bank(&mut self) {
        if self.machine.descriptor().id != SystemId::Psp {
            return;
        }
        self.psp_reg_bank = (self.psp_reg_bank + 1) % 3;
        self.status_message = format!("PSP Register Bank: {}", self.psp_reg_bank_label());
    }

    /// Toggles the PSP Hold switch latch (`button_bits::HOLD`).
    pub fn toggle_psp_hold(&mut self) {
        if self.machine.descriptor().id != SystemId::Psp {
            return;
        }
        self.psp_hold_switch = !self.psp_hold_switch;
        self.status_message = if self.psp_hold_switch {
            String::from("PSP Hold ON (press 'H' again to release)")
        } else {
            String::from("PSP Hold OFF")
        };
    }

    /// Adjusts persistent PSP analog stick deflection (clamped to `[-32767..=32767]`).
    pub fn nudge_psp_analog(&mut self, dx: i16, dy: i16) {
        if self.machine.descriptor().id != SystemId::Psp {
            return;
        }
        self.psp_analog_x =
            (i32::from(self.psp_analog_x) + i32::from(dx)).clamp(-32_767, 32_767) as i16;
        self.psp_analog_y =
            (i32::from(self.psp_analog_y) + i32::from(dy)).clamp(-32_767, 32_767) as i16;
        self.status_message = format!(
            "PSP Analog: ({}, {}) [o=Center]",
            self.psp_analog_x, self.psp_analog_y
        );
    }

    /// Pulses transient PSP analog stick deflection for 6 frames (`i`/`j`/`k`/`l`).
    pub fn pulse_psp_analog(&mut self, x: i16, y: i16) {
        if self.machine.descriptor().id != SystemId::Psp {
            return;
        }
        self.psp_analog_pulse_x = x;
        self.psp_analog_pulse_y = y;
        self.psp_analog_pulse_frames = 6;
    }

    /// Recenters the PSP 2-axis analog stick to `(0, 0)`.
    pub fn center_psp_analog(&mut self) {
        if self.machine.descriptor().id != SystemId::Psp {
            return;
        }
        self.psp_analog_x = 0;
        self.psp_analog_y = 0;
        self.psp_analog_pulse_x = 0;
        self.psp_analog_pulse_y = 0;
        self.psp_analog_pulse_frames = 0;
        self.status_message = String::from("PSP Analog centered (0, 0)");
    }

    /// Returns the active N64 Control Stick `(lx, ly)` deflection in `[-32767..=32767]`.
    #[inline]
    pub const fn n64_analog_xy(&self) -> (i16, i16) {
        if self.n64_analog_pulse_frames > 0 {
            let x = if self.n64_analog_pulse_x != 0 {
                self.n64_analog_pulse_x
            } else {
                self.n64_analog_x
            };
            let y = if self.n64_analog_pulse_y != 0 {
                self.n64_analog_pulse_y
            } else {
                self.n64_analog_y
            };
            (x, y)
        } else {
            (self.n64_analog_x, self.n64_analog_y)
        }
    }

    /// Returns the short label for the active N64 Panel 2 CPU/Register bank.
    #[inline]
    pub const fn n64_reg_bank_label(&self) -> &'static str {
        match self.n64_reg_bank % 4 {
            0 => "GPR",
            1 => "COP0/TLB",
            2 => "FPU/HW",
            _ => "RSP",
        }
    }

    /// Cycles the N64 Panel 2 CPU/Register view (`GPR -> COP0/TLB -> FPU/HW -> RSP`).
    pub fn cycle_n64_reg_bank(&mut self) {
        if self.machine.descriptor().id != SystemId::N64 {
            return;
        }
        self.n64_reg_bank = (self.n64_reg_bank + 1) % 4;
        self.selected_cpu_id = if self.n64_reg_bank == 3 { 1 } else { 0 };
        self.refresh_inspector_cache();
        self.status_message = format!("N64 CPU View: {}", self.n64_reg_bank_label());
    }

    /// Adjusts persistent N64 Control Stick deflection (clamped to `[-32767..=32767]`).
    pub fn nudge_n64_analog(&mut self, dx: i16, dy: i16) {
        if self.machine.descriptor().id != SystemId::N64 {
            return;
        }
        self.n64_analog_x =
            (i32::from(self.n64_analog_x) + i32::from(dx)).clamp(-32_767, 32_767) as i16;
        self.n64_analog_y =
            (i32::from(self.n64_analog_y) + i32::from(dy)).clamp(-32_767, 32_767) as i16;
        self.status_message = format!(
            "N64 Control Stick: ({}, {}) [o=Center]",
            self.n64_analog_x, self.n64_analog_y
        );
    }

    /// Pulses transient N64 Control Stick deflection for 6 frames (`i`/`j`/`k`/`l`).
    pub fn pulse_n64_analog(&mut self, x: i16, y: i16) {
        if self.machine.descriptor().id != SystemId::N64 {
            return;
        }
        self.n64_analog_pulse_x = x;
        self.n64_analog_pulse_y = y;
        self.n64_analog_pulse_frames = 6;
    }

    /// Recenters the N64 Control Stick to `(0, 0)`.
    pub fn center_n64_analog(&mut self) {
        if self.machine.descriptor().id != SystemId::N64 {
            return;
        }
        self.n64_analog_x = 0;
        self.n64_analog_y = 0;
        self.n64_analog_pulse_x = 0;
        self.n64_analog_pulse_y = 0;
        self.n64_analog_pulse_frames = 0;
        self.status_message = String::from("N64 Control Stick centered (0, 0)");
    }

    /// Toggles N64 RSP execution mode between LLE and HLE (`F6`).
    pub fn toggle_n64_rsp_mode(&mut self) {
        #[cfg(feature = "sys-n64")]
        {
            let Some(n64) = self.machine.as_any_mut().downcast_mut::<N64Machine>() else {
                return;
            };
            let next = match n64.config().rsp_mode {
                RspMode::Lle => RspMode::Hle,
                RspMode::Hle => RspMode::Lle,
            };
            n64.set_rsp_mode(next);
            self.n64_rsp_hle = next == RspMode::Hle;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "N64 RSP Mode: {}",
                if self.n64_rsp_hle { "HLE" } else { "LLE" }
            );
        }
    }

    /// Toggles N64 RDP presentation mode between WebGPU-LLE and HLE (`F11`).
    pub fn toggle_n64_rdp_mode(&mut self) {
        #[cfg(feature = "sys-n64")]
        {
            let Some(n64) = self.machine.as_any_mut().downcast_mut::<N64Machine>() else {
                return;
            };
            let next = match n64.video_options().rdp_mode {
                N64RdpMode::WebGpuLle => N64RdpMode::Hle,
                N64RdpMode::Hle => N64RdpMode::WebGpuLle,
            };
            n64.set_rdp_mode(next);
            self.n64_rdp_hle = next == N64RdpMode::Hle;
            self.refresh_inspector_cache();
            self.status_message = format!("N64 RDP Mode: {}", next.as_str());
        }
    }

    /// Cycles N64 RDP internal resolution scale (`1x -> 2x -> 3x -> 4x -> 1x`, `F12`).
    pub fn cycle_n64_scale(&mut self) {
        #[cfg(feature = "sys-n64")]
        {
            let Some(n64) = self.machine.as_any_mut().downcast_mut::<N64Machine>() else {
                return;
            };
            let mut opts = n64.video_options();
            opts.internal_scale = (opts.internal_scale % 4) + 1;
            n64.set_video_options(opts);
            self.n64_scale = opts.internal_scale;
            self.refresh_inspector_cache();
            self.status_message = format!("N64 RDP Scale: {}x", opts.internal_scale);
        }
    }

    /// Cycles N64 Player 1 Controller Pak (`Mempak -> Rumble -> None`, `M`).
    pub fn cycle_n64_p1_pak(&mut self) {
        #[cfg(feature = "sys-n64")]
        {
            let Some(n64) = self.machine.as_any_mut().downcast_mut::<N64Machine>() else {
                return;
            };
            let next = match n64.config().controller_paks[0] {
                N64PakKind::Mempak => N64PakKind::Rumble,
                N64PakKind::Rumble => N64PakKind::None,
                N64PakKind::None => N64PakKind::Mempak,
            };
            n64.set_controller_pak(0, next);
            self.refresh_inspector_cache();
            self.status_message = format!("N64 P1 Accessory Pak: {}", next.as_str());
        }
    }

    /// Returns the active PSX DualShock left analog stick `(lx, ly)` in `[-32767..=32767]`.
    #[inline]
    pub const fn psx_analog_xy(&self) -> (i16, i16) {
        if self.psx_analog_pulse_frames > 0 {
            let x = if self.psx_analog_pulse_x != 0 {
                self.psx_analog_pulse_x
            } else {
                self.psx_analog_x
            };
            let y = if self.psx_analog_pulse_y != 0 {
                self.psx_analog_pulse_y
            } else {
                self.psx_analog_y
            };
            (x, y)
        } else {
            (self.psx_analog_x, self.psx_analog_y)
        }
    }

    /// Returns the short label for the active PSX register bank in Panel 2 (`R3000A`/`COP0`/`GTE`).
    #[inline]
    pub const fn psx_reg_bank_label(&self) -> &'static str {
        match self.psx_reg_bank % 3 {
            0 => "R3000A",
            1 => "COP0",
            _ => "GTE",
        }
    }

    /// Cycles the PSX Panel 2 register bank between R3000A GPRs, COP0/IRQ, and COP2 GTE.
    pub fn cycle_psx_reg_bank(&mut self) {
        if self.machine.descriptor().id != SystemId::Psx {
            return;
        }
        self.psx_reg_bank = (self.psx_reg_bank + 1) % 3;
        self.status_message = format!("PSX Register Bank: {}", self.psx_reg_bank_label());
    }

    /// Adjusts persistent PSX DualShock left analog stick deflection.
    pub fn nudge_psx_analog(&mut self, dx: i16, dy: i16) {
        if self.machine.descriptor().id != SystemId::Psx {
            return;
        }
        self.psx_analog_x =
            (i32::from(self.psx_analog_x) + i32::from(dx)).clamp(-32_767, 32_767) as i16;
        self.psx_analog_y =
            (i32::from(self.psx_analog_y) + i32::from(dy)).clamp(-32_767, 32_767) as i16;
        self.status_message = format!(
            "PSX DualShock Stick: ({}, {}) [o=Center]",
            self.psx_analog_x, self.psx_analog_y
        );
    }

    /// Pulses transient PSX DualShock left analog stick deflection for 6 frames (`i`/`j`/`k`/`l`).
    pub fn pulse_psx_analog(&mut self, x: i16, y: i16) {
        if self.machine.descriptor().id != SystemId::Psx {
            return;
        }
        self.psx_analog_pulse_x = x;
        self.psx_analog_pulse_y = y;
        self.psx_analog_pulse_frames = 6;
    }

    /// Recenters the PSX DualShock analog stick to `(0, 0)`.
    pub fn center_psx_analog(&mut self) {
        if self.machine.descriptor().id != SystemId::Psx {
            return;
        }
        self.psx_analog_x = 0;
        self.psx_analog_y = 0;
        self.psx_analog_pulse_x = 0;
        self.psx_analog_pulse_y = 0;
        self.psx_analog_pulse_frames = 0;
        self.status_message = String::from("PSX DualShock Stick centered (0, 0)");
    }

    /// Toggles PSX PGXP sub-pixel perspective correction live (`F6`).
    pub fn toggle_psx_pgxp(&mut self) {
        #[cfg(feature = "sys-psx")]
        {
            let Some(psx) = self.machine.as_any_mut().downcast_mut::<PsxMachine>() else {
                return;
            };
            let mut opts = psx.video_options();
            opts.pgxp_enabled = !opts.pgxp_enabled;
            psx.set_video_options(opts);
            self.psx_pgxp_enabled = opts.pgxp_enabled;
            self.refresh_inspector_cache();
            self.status_message = if opts.pgxp_enabled {
                String::from("PSX PGXP ON")
            } else {
                String::from("PSX PGXP OFF (Affine)")
            };
        }
    }

    /// Toggles PSX 4×4 Bayer dithering live (`F11`).
    pub fn toggle_psx_dithering(&mut self) {
        #[cfg(feature = "sys-psx")]
        {
            let Some(psx) = self.machine.as_any_mut().downcast_mut::<PsxMachine>() else {
                return;
            };
            let mut opts = psx.video_options();
            opts.dithering = !opts.dithering;
            psx.set_video_options(opts);
            self.psx_dithering = opts.dithering;
            self.refresh_inspector_cache();
            self.status_message = if opts.dithering {
                String::from("PSX 4x4 Bayer Dithering ON")
            } else {
                String::from("PSX 4x4 Bayer Dithering OFF")
            };
        }
    }

    /// Cycles PSX `SHADER_PSX_3D` internal scale (`1x -> 2x -> 3x -> 4x -> 1x`, `F12`).
    pub fn cycle_psx_scale(&mut self) {
        #[cfg(feature = "sys-psx")]
        {
            let Some(psx) = self.machine.as_any_mut().downcast_mut::<PsxMachine>() else {
                return;
            };
            let mut opts = psx.video_options();
            opts.resolution_scale = (opts.resolution_scale % 4) + 1;
            psx.set_video_options(opts);
            self.psx_resolution_scale = opts.resolution_scale;
            self.refresh_inspector_cache();
            self.status_message = format!("PSX 3D Scale: {}x", opts.resolution_scale);
        }
    }

    /// Toggles PSX SIO0 controller mode between DualShock (`0x73`) and Digital (`0x41`, `M`).
    pub fn toggle_psx_controller_mode(&mut self) {
        #[cfg(feature = "sys-psx")]
        {
            let Some(psx) = self.machine.as_any_mut().downcast_mut::<PsxMachine>() else {
                return;
            };
            let next = if psx.config().controller_mode == PsxControllerMode::Digital {
                PsxControllerMode::DualShock
            } else {
                PsxControllerMode::Digital
            };
            psx.set_controller_mode(next);
            self.psx_digital_mode = next == PsxControllerMode::Digital;
            self.refresh_inspector_cache();
            self.status_message = format!("PSX Controller Mode: {}", next.as_str());
        }
    }

    /// Toggles PC Engine HuC6260 VCE color space between RGB and NTSC Composite (`F6`).
    pub fn toggle_pce_color_space(&mut self) {
        #[cfg(feature = "sys-pce")]
        {
            let Some(pce) = self.machine.as_any_mut().downcast_mut::<PceMachine>() else {
                return;
            };
            let mut opts = pce.config().video;
            opts.color_space = match opts.color_space {
                PceColorSpace::Rgb => PceColorSpace::Composite,
                PceColorSpace::Composite => PceColorSpace::Rgb,
            };
            pce.set_video_options(opts);
            self.pce_composite_color = opts.color_space == PceColorSpace::Composite;
            self.refresh_inspector_cache();
            self.status_message = format!("PCE VCE Color Space: {}", opts.color_space.slug());
        }
    }

    /// Toggles authentic 16-sprite/scanline HuC6270 hardware limit live (`F11`).
    pub fn toggle_pce_sprite_limit(&mut self) {
        #[cfg(feature = "sys-pce")]
        {
            let Some(pce) = self.machine.as_any_mut().downcast_mut::<PceMachine>() else {
                return;
            };
            let mut opts = pce.config().video;
            opts.sprite_limit = !opts.sprite_limit;
            pce.set_video_options(opts);
            self.pce_sprite_limit = opts.sprite_limit;
            self.refresh_inspector_cache();
            self.status_message = if opts.sprite_limit {
                String::from("PCE 16-Sprite/Line Hardware Limit ON")
            } else {
                String::from("PCE 16-Sprite/Line Hardware Limit OFF (No Flicker)")
            };
        }
    }

    /// Toggles PC Engine controller pad mode between 2-Button and 6-Button Avenue Pad 6 (`F12`).
    pub fn toggle_pce_pad_mode(&mut self) {
        #[cfg(feature = "sys-pce")]
        {
            let Some(pce) = self.machine.as_any_mut().downcast_mut::<PceMachine>() else {
                return;
            };
            let mut pad = pce.config().pad;
            pad.mode = match pad.mode {
                PcePadMode::TwoButton => PcePadMode::SixButton,
                PcePadMode::SixButton => PcePadMode::TwoButton,
            };
            pce.set_pad_config(pad);
            self.pce_six_button = pad.mode == PcePadMode::SixButton;
            self.refresh_inspector_cache();
            self.status_message = format!("PCE Controller Pad Mode: {}", pad.mode.slug());
        }
    }

    /// Toggles Mega Drive controller pad protocol between 6-Button and 3-Button (`F6`).
    pub fn toggle_md_pad_mode(&mut self) {
        #[cfg(feature = "sys-md")]
        {
            let Some(md) = self.machine.as_any_mut().downcast_mut::<MdMachine>() else {
                return;
            };
            let next = !md.config().pad_mode.is_six_button();
            md.set_pad_mode(next);
            self.md_six_button = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("MD Pad Mode: 6-Button")
            } else {
                String::from("MD Pad Mode: 3-Button")
            };
        }
    }

    /// Toggles Mega Drive YM7101 per-scanline sprite limit (`F11`).
    pub fn toggle_md_sprite_limit(&mut self) {
        #[cfg(feature = "sys-md")]
        {
            let Some(md) = self.machine.as_any_mut().downcast_mut::<MdMachine>() else {
                return;
            };
            let mut opts = md.config().video_options;
            opts.sprite_limit = !opts.sprite_limit;
            md.set_video_options(opts);
            self.md_sprite_limit = opts.sprite_limit;
            self.refresh_inspector_cache();
            self.status_message = if opts.sprite_limit {
                String::from("MD YM7101 Sprite Limit ON")
            } else {
                String::from("MD YM7101 Sprite Limit OFF")
            };
        }
    }

    /// Toggles Mega Drive horizontal composite/dither blend pass (`F12`).
    pub fn toggle_md_composite_blend(&mut self) {
        #[cfg(feature = "sys-md")]
        {
            let Some(md) = self.machine.as_any_mut().downcast_mut::<MdMachine>() else {
                return;
            };
            let mut opts = md.config().video_options;
            opts.composite_blend = !opts.composite_blend;
            md.set_video_options(opts);
            self.md_composite_blend = opts.composite_blend;
            self.refresh_inspector_cache();
            self.status_message = if opts.composite_blend {
                String::from("MD Composite Blend ON")
            } else {
                String::from("MD Composite Blend OFF")
            };
        }
    }

    /// Cycles SMS YM2413 FM Sound Unit mode (`Auto -> On -> Off -> Auto`, `F6`).
    pub fn cycle_sms_fm_mode(&mut self) {
        #[cfg(feature = "sys-sms")]
        {
            let Some(sms) = self.machine.as_any_mut().downcast_mut::<SmsMachine>() else {
                return;
            };
            let cur = sms.video_options();
            let next_fm = match cur.fm_mode {
                SmsFmMode::Auto => SmsFmMode::On,
                SmsFmMode::On => SmsFmMode::Off,
                SmsFmMode::Off => SmsFmMode::Auto,
            };
            sms.set_video_options(next_fm, cur.sprite_limit, cur.gg_lcd_cc);
            self.refresh_inspector_cache();
            let lbl = match next_fm {
                SmsFmMode::Auto => "Auto",
                SmsFmMode::On => "On",
                SmsFmMode::Off => "Off",
            };
            self.status_message = format!("SMS YM2413 FM Mode: {lbl}");
        }
    }

    /// Toggles SMS / Game Gear VDP hardware sprite-per-line limit (`F11`).
    pub fn toggle_sms_sprite_limit(&mut self) {
        #[cfg(feature = "sys-sms")]
        {
            let Some(sms) = self.machine.as_any_mut().downcast_mut::<SmsMachine>() else {
                return;
            };
            let cur = sms.video_options();
            let next = !cur.sprite_limit;
            sms.set_video_options(cur.fm_mode, next, cur.gg_lcd_cc);
            self.sms_sprite_limit = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("SMS/GG Sprite Limit ON")
            } else {
                String::from("SMS/GG Sprite Limit OFF")
            };
        }
    }

    /// Toggles Game Gear backlit TFT LCD color correction (`F12`).
    pub fn toggle_sms_gg_lcd_cc(&mut self) {
        #[cfg(feature = "sys-sms")]
        {
            let Some(sms) = self.machine.as_any_mut().downcast_mut::<SmsMachine>() else {
                return;
            };
            let cur = sms.video_options();
            let next = !cur.gg_lcd_cc;
            sms.set_video_options(cur.fm_mode, cur.sprite_limit, next);
            self.sms_gg_lcd_cc = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("Game Gear LCD Color Correction ON")
            } else {
                String::from("Game Gear LCD Color Correction OFF (Raw)")
            };
        }
    }

    /// Returns the short label for the active Sharp X68030 register bank in Panel 2
    /// (`M68k` / `PMMU` / `FPU`).
    #[inline]
    pub const fn x68k_reg_bank_label(&self) -> &'static str {
        if !self.x68k_is_030 {
            return "M68k";
        }
        match self.x68k_reg_bank % 3 {
            0 => "M68k",
            1 => "PMMU",
            _ => "FPU",
        }
    }

    /// Cycles the Sharp X68030 Panel 2 register bank between MC68030 GPR, PMMU, and 68881/68882 FPU.
    pub fn cycle_x68k_reg_bank(&mut self) {
        if self.machine.descriptor().id != SystemId::X68k {
            return;
        }
        if !self.x68k_is_030 {
            self.status_message =
                String::from("X68000 MC68000 (PMMU & 68881 FPU banks active on --profile x68030)");
            return;
        }
        self.x68k_reg_bank = (self.x68k_reg_bank + 1) % 3;
        self.status_message = format!("X68030 Register Bank: {}", self.x68k_reg_bank_label());
    }

    /// Toggles Sharp X68k live video layer visibility or extended Cynthia sprite limit (`5..9`)
    /// without resetting the machine.
    pub fn toggle_x68k_layer(&mut self, which: u8) {
        #[cfg(feature = "sys-x68k")]
        {
            let Some(x68k) = self.machine.as_any_mut().downcast_mut::<X68kMachine>() else {
                return;
            };
            let mut opts = x68k.video_options();
            let (label, enabled) = match which {
                0 => {
                    opts.text_enabled = !opts.text_enabled;
                    ("Text (TVRAM)", opts.text_enabled)
                }
                1 => {
                    opts.gvram_enabled = !opts.gvram_enabled;
                    ("GVRAM", opts.gvram_enabled)
                }
                2 => {
                    opts.bg_enabled = !opts.bg_enabled;
                    ("Cynthia BG0/1", opts.bg_enabled)
                }
                3 => {
                    opts.sprites_enabled = !opts.sprites_enabled;
                    ("Cynthia Sprites", opts.sprites_enabled)
                }
                _ => {
                    opts.extended_sprite_limit = !opts.extended_sprite_limit;
                    ("Extended 128-Spr/Line", opts.extended_sprite_limit)
                }
            };
            x68k.set_video_options(opts);
            self.x68k_text_enabled = opts.text_enabled;
            self.x68k_gvram_enabled = opts.gvram_enabled;
            self.x68k_bg_enabled = opts.bg_enabled;
            self.x68k_sprites_enabled = opts.sprites_enabled;
            self.x68k_extended_sprites = opts.extended_sprite_limit;
            self.refresh_inspector_cache();
            self.status_message = format!("X68k {label}: {}", if enabled { "ON" } else { "OFF" });
        }
        #[cfg(not(feature = "sys-x68k"))]
        {
            let _ = which;
        }
    }

    /// Computes rolling average frame execution time in milliseconds.
    pub fn avg_frame_ms(&self) -> f64 {
        if self.frame_times_ms.is_empty() {
            0.0
        } else {
            self.frame_times_ms.iter().sum::<f64>() / (self.frame_times_ms.len() as f64)
        }
    }

    /// Refreshes Panel 2/3/4 inspector data via `DebugInspector`.
    pub fn refresh_inspector_cache(&mut self) {
        let system = self.machine.descriptor().id;
        #[cfg(feature = "sys-snes")]
        let coproc_name = self
            .machine
            .as_any()
            .downcast_ref::<SnesMachine>()
            .and_then(|snes| {
                self.snes_layer_mask = snes.ppu_layer_mask();
                if snes.bus().coproc.is_present() {
                    let name = snes.bus().coproc.name();
                    if snes.bus().coproc.is_lle_active() {
                        Some(format!("{name} [LLE]"))
                    } else {
                        Some(name.to_string())
                    }
                } else {
                    None
                }
            });
        #[cfg(not(feature = "sys-snes"))]
        let coproc_name: Option<String> = None;

        #[cfg(feature = "sys-nds")]
        if let Some(nds) = self.machine.as_any().downcast_ref::<NdsMachine>() {
            self.nds_layer_mask_a = nds.ppu_layer_mask(false);
            self.nds_layer_mask_b = nds.ppu_layer_mask(true);
        }

        #[cfg(feature = "sys-psp")]
        let (psp_module_summary, psp_ram_blocks) = self
            .machine
            .as_any()
            .downcast_ref::<PspMachine>()
            .map(|psp| {
                let title = psp
                    .title_sfo()
                    .map(|s| format!("{} [{}]", s.title, s.disc_id))
                    .unwrap_or_else(|| String::from("PSP Executable"));
                let mhz = psp.bus().hle.sys_net.cpu_freq_mhz;
                let ram_mb = psp.config().ram_size_mb;
                let nblocks = psp.bus().hle.sysmem.blocks.len();
                let summary = format!("{title} | {mhz} MHz | {ram_mb} MiB | {nblocks} memblk");
                let blocks: Vec<String> = psp
                    .bus()
                    .hle
                    .sysmem
                    .blocks
                    .iter()
                    .take(4)
                    .map(|b| {
                        format!(
                            "P{} '{}' ${:08X} ({}B)",
                            b.partition_id, b.name, b.addr, b.size
                        )
                    })
                    .collect();
                (Some(summary), blocks)
            })
            .unwrap_or((None, Vec::new()));
        #[cfg(not(feature = "sys-psp"))]
        let (psp_module_summary, psp_ram_blocks): (Option<String>, Vec<String>) =
            (None, Vec::new());

        #[cfg(feature = "sys-gba")]
        if let Some(gba) = self.machine.as_any().downcast_ref::<GbaMachine>() {
            self.gba_layer_mask = gba.bus().ppu.debug_layer_mask();
            self.gba_lcd_color_correction = gba.video_options().lcd_color_correction;
        }

        #[cfg(feature = "sys-gb")]
        if let Some(gb) = self.machine.as_any().downcast_ref::<GbMachine>() {
            self.gb_color_correction = gb.config().color_correction;
            self.gb_effective_mode_label = match gb.effective_mode() {
                GbEffectiveMode::Dmg => String::from("DMG"),
                GbEffectiveMode::Cgb => String::from("CGB"),
                GbEffectiveMode::CgbDmgCompat => String::from("CGB-Compat"),
            };
            self.gb_mbc_label = gb
                .bus()
                .cart
                .as_ref()
                .map(|c| {
                    let base = match c.header.mbc_kind {
                        MbcKind::RomOnly => "ROM",
                        MbcKind::Mbc1 { multicart: true } => "MBC1M",
                        MbcKind::Mbc1 { multicart: false } => "MBC1",
                        MbcKind::Mbc2 => "MBC2",
                        MbcKind::Mbc3 { mbc30: true } => "MBC30",
                        MbcKind::Mbc3 { mbc30: false } => "MBC3",
                        MbcKind::Mbc5 => "MBC5",
                        MbcKind::HuC1 => "HuC1",
                        MbcKind::Mmm01 => "MMM01",
                    };
                    let mut tags = String::from(base);
                    if c.header.has_rtc {
                        tags.push_str("+RTC");
                    }
                    if c.header.has_rumble {
                        tags.push_str("+Rumble");
                    }
                    if c.header.has_battery {
                        tags.push_str("+Bat");
                    }
                    tags
                })
                .unwrap_or_else(|| String::from("None"));
        }

        #[cfg(feature = "sys-psx")]
        let (psx_vram_summary, psx_spu_summary, psx_cdrom_summary, psx_sio_summary) = self
            .machine
            .as_any()
            .downcast_ref::<PsxMachine>()
            .map(|psx| {
                let v = psx.video_options();
                self.psx_pgxp_enabled = v.pgxp_enabled;
                self.psx_dithering = v.dithering;
                self.psx_resolution_scale = v.resolution_scale;
                self.psx_digital_mode =
                    psx.config().controller_mode == PsxControllerMode::Digital;

                let bus = psx.bus();
                let (dw, dh) = bus.gpu.display_dimensions();
                let vram_sum = format!(
                    "Disp:{dw}x{dh} ({}x) PGXP:{} Dith:{} Draw:({},{})-({},{}) Prims:{} WGP1:{}cmds",
                    v.resolution_scale,
                    if v.pgxp_enabled { "ON" } else { "OFF" },
                    if v.dithering { "ON" } else { "OFF" },
                    bus.gpu.reg.draw_area_x1,
                    bus.gpu.reg.draw_area_y1,
                    bus.gpu.reg.draw_area_x2,
                    bus.gpu.reg.draw_area_y2,
                    bus.gpu.last_primitives_drawn,
                    bus.gpu.last_wgp1_commands,
                );
                let active_voices = bus
                    .spu
                    .voices()
                    .iter()
                    .filter(|voice| voice.read_reg(6) > 0)
                    .count();
                let spucnt = bus.spu.read_u16(0x1F80_1DAA);
                let spustat = bus.spu.read_spustat();
                let rev_on = (spucnt & 0x0080) != 0;
                let spu_sum = format!(
                    "Voices:{active_voices}/24 SPUCNT:${spucnt:04X} STAT:${spustat:04X} Rev:{} IRQ9:{}",
                    if rev_on { "ON" } else { "OFF" },
                    u8::from(bus.spu.irq_pending()),
                );
                let tray = &bus.cdrom.tray;
                let disc_lbl = if tray.is_lid_open() {
                    "LidOpen"
                } else if tray.has_disc() {
                    "Loaded"
                } else {
                    "NoDisc"
                };
                let reg_lbl = if psx.effective_is_pal() { "PAL" } else { "NTSC" };
                let cd_sum = format!(
                    "Tray:{disc_lbl} ({} disc, {} swap) {reg_lbl} AudioFIFO:{} BIOS:{}",
                    tray.disc_count(),
                    tray.swap_counter(),
                    bus.cdrom.audio_fifo_len(),
                    if bus.is_hle_bios_active() { "HLE" } else { "BYO" },
                );
                let mc_flag = |idx: usize| -> &'static str {
                    let mc = &bus.sio.memcards[idx];
                    if !mc.inserted {
                        "Empty"
                    } else if mc.dirty {
                        "Dirty"
                    } else {
                        "OK"
                    }
                };
                let sio_sum = format!(
                    "Pad:{} MC0:{} MC1:{}",
                    psx.config().controller_mode.as_str(),
                    mc_flag(0),
                    mc_flag(1),
                );
                (
                    Some(vram_sum),
                    Some(spu_sum),
                    Some(cd_sum),
                    Some(sio_sum),
                )
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-psx"))]
        let (psx_vram_summary, psx_spu_summary, psx_cdrom_summary, psx_sio_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-pce")]
        let (pce_vdc_summary, pce_psg_summary, pce_cdrom_summary) =
            self.machine
                .as_any()
                .downcast_ref::<PceMachine>()
                .map(|pce| {
                    let cfg = pce.config();
                    self.pce_composite_color = cfg.video.color_space == PceColorSpace::Composite;
                    self.pce_sprite_limit = cfg.video.sprite_limit;
                    self.pce_six_button = cfg.pad.mode == PcePadMode::SixButton;
                    let mode = pce.effective_mode();
                    let mode_str = match mode {
                        PceEffectiveMode::Pce => "PCE",
                        PceEffectiveMode::SuperGrafx => "SuperGrafx",
                        PceEffectiveMode::CdRom2 => "CD-ROM2",
                        PceEffectiveMode::SuperCdRom2 => "SuperCD2",
                        PceEffectiveMode::ArcadeCard => "ArcadeCard",
                    };
                    self.pce_mode_label = String::from(mode_str);
                    let bus = pce.bus();
                    let clk_lbl = match bus.vce.dot_clock() {
                        VceDotClock::Mhz5_37 => "5.37MHz",
                        VceDotClock::Mhz7_16 => "7.16MHz",
                        VceDotClock::Mhz10_74 => "10.74MHz",
                    };
                    let sgx_extra = if mode.is_supergrafx() {
                        format!(
                            " VDC2:${:04X} VPC:${:02X}/{:02X}",
                            bus.vdc2.regs[0x05], bus.vpc.priority[0], bus.vpc.priority[1]
                        )
                    } else {
                        String::new()
                    };
                    let vdc_sum = format!(
                        "VCE:{}x{} ({clk_lbl}) {} SprLim:{}{sgx_extra}",
                        pce.active_width(),
                        pce.active_height(),
                        if self.pce_composite_color {
                            "Comp"
                        } else {
                            "RGB"
                        },
                        if self.pce_sprite_limit { "16" } else { "OFF" },
                    );
                    let active_ch = bus
                        .psg
                        .channels
                        .iter()
                        .filter(|c| c.is_enabled() && c.volume() > 0)
                        .count();
                    let ch_mask: String = bus
                        .psg
                        .channels
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            if c.is_dda() {
                                'D'
                            } else if c.is_enabled() && c.volume() > 0 {
                                char::from(b'0' + (i as u8))
                            } else {
                                '.'
                            }
                        })
                        .collect();
                    let psg_sum = format!(
                        "PSG:{active_ch}/6 [{ch_mask}] Bal:${:02X} LFO:${:02X}/${:02X} Pad:{}",
                        bus.psg.main_balance,
                        bus.psg.lfo_freq,
                        bus.psg.lfo_ctrl,
                        if self.pce_six_button { "6B" } else { "2B" },
                    );
                    let scsi_lbl = match bus.cdrom.scsi_phase {
                        ScsiPhase::BusFree => "Free",
                        ScsiPhase::Command => "Cmd",
                        ScsiPhase::DataIn => "DataIn",
                        ScsiPhase::Status => "Status",
                        ScsiPhase::MessageIn => "MsgIn",
                    };
                    let cdda_lbl = match bus.cdrom.cdda_state {
                        CddaState::Stopped => "Stop",
                        CddaState::Playing => "Play",
                        CddaState::Paused => "Pause",
                    };
                    let bios_lbl = if bus.syscard_rom.is_some() {
                        "BYO"
                    } else if bus.hle_bios_active() {
                        "HLE"
                    } else {
                        "HuCard"
                    };
                    let bram_lbl = if bus.cdrom.bram_dirty {
                        "Dirty"
                    } else if bus.cdrom.bram_unlocked {
                        "Unlock"
                    } else {
                        "OK"
                    };
                    let cd_sum = format!(
                    "CD:{} ({bios_lbl}) SCSI:{scsi_lbl} CDDA:{cdda_lbl} ADPCM:{} BRAM:{bram_lbl}",
                    if bus.cdrom.has_disc() { "Disc" } else { "None" },
                    if bus.cdrom.adpcm.playing { "Play" } else { "Idle" },
                );
                    (Some(vdc_sum), Some(psg_sum), Some(cd_sum))
                })
                .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-pce"))]
        let (pce_vdc_summary, pce_psg_summary, pce_cdrom_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-pc88")]
        let (pc88_video_summary, pc88_audio_summary, pc88_storage_summary) = self
            .machine
            .as_any()
            .downcast_ref::<Pc88Machine>()
            .map(|pc88| {
                let c = pc88.config();
                self.pc88_profile_label = c.profile.slug().to_string();
                self.pc88_mode_label = c.mode.slug().to_ascii_uppercase();
                self.pc88_scanlines_200 = c.scanlines_200;

                let bus = pc88.bus();
                let vid = &bus.video;
                let pal_mode = if vid.analog_palette {
                    "512-Analog"
                } else {
                    "8-Digital"
                };
                let bank_lbl = match vid.gvram_bank {
                    0 => "B",
                    1 => "R",
                    2 => "G",
                    _ => "RAM",
                };
                let alu_on = (vid.port_32 & 0x40) != 0;
                let scan_lbl = if vid.scanlines_200 { "ON" } else { "OFF" };
                let video_sum = format!(
                    "{}/{} Pal:{pal_mode} Bank:{bank_lbl} CRTC:{}x{} ALU:{}(${:02X}/${:02X}) Scan:{scan_lbl}",
                    c.profile.slug(),
                    c.mode.slug().to_ascii_uppercase(),
                    vid.crtc.cols,
                    vid.crtc.rows,
                    if alu_on { "ON" } else { "OFF" },
                    vid.alu.alu1,
                    vid.alu.alu2,
                );

                let chip_lbl = if c.profile.is_8mhz() {
                    "YM2608 OPNA 8MHz"
                } else {
                    "YM2203 OPN 4MHz"
                };
                let audio_sum = format!(
                    "{chip_lbl} ST0:${:02X} ST1:${:02X} IRQ:{}",
                    bus.audio.read_port0_status(),
                    bus.audio.read_port1_status(),
                    u8::from(bus.audio.irq_pending()),
                );

                let fmt_drv = |drv: usize| -> String {
                    if !bus.sub.fdc.is_disk_mounted(drv) {
                        return String::from("Empty");
                    }
                    let trk = bus.sub.fdc.physical_track(drv).unwrap_or(0);
                    let dirty = if bus.sub.fdc.is_drive_dirty(drv) {
                        "*"
                    } else {
                        ""
                    };
                    format!("T{trk:02}{dirty}")
                };
                let tape_lbl = if bus.cassette.is_loaded() {
                    format!(
                        "{}/{} {}",
                        bus.cassette.current_block_index(),
                        bus.cassette.block_count(),
                        if bus.cassette.motor_on() { "RUN" } else { "STOP" }
                    )
                } else {
                    String::from("Empty")
                };
                let bios_lbl = if bus.using_hle_main_rom() {
                    "HLE"
                } else {
                    "BYO"
                };
                let kanji_lbl = if bus.byo_kanji.is_some() {
                    "BYO"
                } else {
                    "JIS"
                };
                let storage_sum = format!(
                    "D1:{} D2:{} Tape:{tape_lbl} BIOS:{bios_lbl} Kanji:{kanji_lbl}",
                    fmt_drv(0),
                    fmt_drv(1),
                );
                (Some(video_sum), Some(audio_sum), Some(storage_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-pc88"))]
        let (pc88_video_summary, pc88_audio_summary, pc88_storage_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-md")]
        let (md_vdp_summary, md_audio_summary) = self
            .machine
            .as_any()
            .downcast_ref::<MdMachine>()
            .map(|md| {
                let c = md.config();
                let reg_lbl = match md.effective_region() {
                    MdEffectiveRegion::NtscU => "NTSC-U",
                    MdEffectiveRegion::NtscJ => "NTSC-J",
                    MdEffectiveRegion::Pal => "PAL",
                };
                self.md_region_label = String::from(reg_lbl);
                self.md_six_button = c.pad_mode == MdPadMode::SixButton;
                self.md_sprite_limit = c.video_options.sprite_limit;
                self.md_composite_blend = c.video_options.composite_blend;

                let bus = md.bus();
                let vdp = &bus.vdp;
                let h_lbl = if vdp.is_h40() { "H40" } else { "H32" };
                let v_lbl = if vdp.is_v30() { "V30" } else { "V28" };
                let sh_tag = if vdp.is_shadow_highlight() { " S/H" } else { "" };
                let svp_tag = if bus.cart.as_ref().is_some_and(|c| c.svp.is_some()) {
                    " SVP"
                } else {
                    ""
                };
                let vdp_sum = format!(
                    "VDP:{}x{} ({reg_lbl} {h_lbl}/{v_lbl}{sh_tag}{svp_tag}) SprLim:{} Comp:{} Pad:{}",
                    vdp.active_width(),
                    vdp.active_height(),
                    if c.video_options.sprite_limit { "ON" } else { "OFF" },
                    if c.video_options.composite_blend { "ON" } else { "OFF" },
                    if self.md_six_button { "6B" } else { "3B" },
                );
                let z80_state = if bus.z80_reset {
                    "RST"
                } else if bus.z80_busreq {
                    "BUSREQ"
                } else {
                    "RUN"
                };
                let audio_sum = format!(
                    "YM2612:ST:${:02X} Lad:{} | PSG:T0:${:03X} V0:{:X} | Z80:{z80_state} Bank:${:03X}",
                    bus.audio.read_ym2612_status(),
                    if bus.audio.ym2612_ladder() { "ON" } else { "OFF" },
                    bus.audio.psg.tone_period(0),
                    bus.audio.psg.volume(0),
                    bus.z80_bank,
                );
                (Some(vdp_sum), Some(audio_sum))
            })
            .unwrap_or((None, None));
        #[cfg(not(feature = "sys-md"))]
        let (md_vdp_summary, md_audio_summary): (Option<String>, Option<String>) = (None, None);

        #[cfg(feature = "sys-sms")]
        let (sms_vdp_summary, sms_audio_summary) = self
            .machine
            .as_any()
            .downcast_ref::<SmsMachine>()
            .map(|sms| {
                let eff = sms.effective_profile();
                let prof_lbl = match eff {
                    SmsEffectiveProfile::SmsNtsc => "SMS-NTSC",
                    SmsEffectiveProfile::SmsPal => "SMS-PAL",
                    SmsEffectiveProfile::SmsJapanFm => "SMS-JP-FM",
                    SmsEffectiveProfile::GameGear => "GameGear",
                    SmsEffectiveProfile::Sg1000 => "SG-1000",
                };
                let vopts = sms.video_options();
                let fm_lbl = match vopts.fm_mode {
                    SmsFmMode::Auto => "Auto",
                    SmsFmMode::On => "On",
                    SmsFmMode::Off => "Off",
                };
                self.sms_profile_label = String::from(prof_lbl);
                self.sms_fm_mode_label = String::from(fm_lbl);
                self.sms_sprite_limit = vopts.sprite_limit;
                self.sms_gg_lcd_cc = vopts.gg_lcd_cc;

                let bus = sms.bus();
                let (out_w, out_h) = bus.vdp.output_dimensions();
                let mode_lbl = match bus.vdp.mode() {
                    VdpMode::Mode4_192 => "Mode4-192",
                    VdpMode::Mode4_224 => "Mode4-224",
                    VdpMode::Mode4_240 => "Mode4-240",
                    VdpMode::TmsMode0Text => "TMS-M0",
                    VdpMode::TmsMode1Graphics1 => "TMS-M1",
                    VdpMode::TmsMode2Graphics2 => "TMS-M2",
                    VdpMode::TmsMode3Multicolor => "TMS-M3",
                };
                let bios_lbl = if bus.has_bios_for(eff) { "BYO" } else { "Direct" };
                let mapper_lbl = bus
                    .cart
                    .as_ref()
                    .map(|c| format!("{:?}", c.mapper))
                    .unwrap_or_else(|| String::from("None"));
                let vdp_sum = format!(
                    "{prof_lbl} {mode_lbl} ({out_w}x{out_h}) SprLim:{} GG-CC:{} Map:{mapper_lbl} BIOS:{bios_lbl}",
                    if vopts.sprite_limit { "ON" } else { "OFF" },
                    if vopts.gg_lcd_cc { "ON" } else { "OFF" },
                );
                let fm_hw = if bus.audio.opll_active {
                    "Active"
                } else if bus.audio.fm_hardware_present() {
                    "Ready"
                } else {
                    "Off"
                };
                let audio_sum = format!(
                    "SN76489 PSG Stereo:${:02X} | YM2413 FM:{fm_lbl}({fm_hw}) Ctrl:${:02X}",
                    bus.audio.psg.stereo(),
                    bus.audio.read_fm_ctrl(),
                );
                (Some(vdp_sum), Some(audio_sum))
            })
            .unwrap_or((None, None));
        #[cfg(not(feature = "sys-sms"))]
        let (sms_vdp_summary, sms_audio_summary): (Option<String>, Option<String>) = (None, None);

        #[cfg(feature = "sys-x68k")]
        let (x68k_video_summary, x68k_audio_summary, x68k_storage_summary) = self
            .machine
            .as_any()
            .downcast_ref::<X68kMachine>()
            .map(|x68k| {
                self.x68k_profile_label = x68k.profile().display_name().to_string();
                self.x68k_ram_mb = x68k.ram_mb();
                self.x68k_is_030 = x68k.profile() == X68kProfile::X68030;
                let vopts = x68k.video_options();
                self.x68k_text_enabled = vopts.text_enabled;
                self.x68k_gvram_enabled = vopts.gvram_enabled;
                self.x68k_bg_enabled = vopts.bg_enabled;
                self.x68k_sprites_enabled = vopts.sprites_enabled;
                self.x68k_extended_sprites = vopts.extended_sprite_limit;

                let bus = x68k.bus();
                let vid = &bus.video;
                let video_sum = format!(
                    "CRTC:{}x{} R09:${:04X} R20:${:04X} | Vicon R0:${:04X} R1:${:04X} R2:${:04X} SprLim:{}",
                    vid.active_width,
                    vid.active_height,
                    vid.crtc_regs[9],
                    vid.crtc_regs[20],
                    vid.vicon_r0,
                    vid.vicon_r1,
                    vid.vicon_r2,
                    if vopts.extended_sprite_limit { 128 } else { 16 },
                );

                let opm_st = bus.audio.read_opm_status();
                let opm_irq = u8::from(bus.audio.opm_irq_active());
                let adpcm_hz = bus.audio.adpcm.sample_rate_hz() as u32;
                let adpcm_st = if bus.audio.adpcm.is_playing() {
                    "PLAY"
                } else {
                    "IDLE"
                };
                let ch3 = bus.dmac.channels[3];
                let audio_sum = format!(
                    "OPM:ST:${opm_st:02X} IRQ:{opm_irq} | ADPCM:{adpcm_st} {adpcm_hz}Hz FIFO:{} | DMA3:MTC:${:04X} CSR:${:02X}",
                    bus.audio.adpcm.fifo_len(),
                    ch3.mtc,
                    ch3.csr,
                );

                let fmt_fdd = |drv: usize| -> String {
                    if !bus.fdc.is_mounted(drv) {
                        return String::from("Empty");
                    }
                    let trk = bus.fdc.fdc.physical_track(drv).unwrap_or(0);
                    let dirty = if bus.fdc.fdc.is_drive_dirty(drv) {
                        "*"
                    } else {
                        ""
                    };
                    format!("T{trk:02}{dirty}")
                };
                let hdd_lbl = if bus.hdd.is_mounted() {
                    let json = bus.hdd.cow_stats_json();
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&json) {
                        let dirty_blks = v
                            .get("dirty_block_count")
                            .and_then(|x| x.as_u64())
                            .unwrap_or(0);
                        let ov_kb = v
                            .get("overlay_bytes")
                            .and_then(|x| x.as_u64())
                            .unwrap_or(0)
                            / 1024;
                        format!("CoW({dirty_blks}blk/{ov_kb}KiB)")
                    } else {
                        String::from("CoW")
                    }
                } else {
                    String::from("None")
                };
                let ipl_lbl = if bus.using_byo_ipl { "BYO" } else { "HLE" };
                let cg_lbl = if bus.cgrom.has_byo() { "BYO" } else { "JIS" };
                let storage_sum = format!(
                    "FDD0:{} FDD1:{} HDD0:{hdd_lbl} | IPL:{ipl_lbl} CG:{cg_lbl}",
                    fmt_fdd(0),
                    fmt_fdd(1),
                );
                (Some(video_sum), Some(audio_sum), Some(storage_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-x68k"))]
        let (x68k_video_summary, x68k_audio_summary, x68k_storage_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-pc98")]
        let (pc98_video_summary, pc98_audio_summary, pc98_storage_summary, pc98_cpu_name) = self
            .machine
            .as_any()
            .downcast_ref::<Pc98Machine>()
            .map(|pc98| {
                let c = pc98.config();
                let snd = match c.resolved_sound_board() {
                    ResolvedSoundBoard::Board26k => "26K",
                    ResolvedSoundBoard::Board86 => "86",
                    ResolvedSoundBoard::Board86Cs4231 => "86+CS4231",
                };
                self.pc98_profile_label = c.profile.slug().to_string();
                self.pc98_sound_label = snd.to_string();
                self.pc98_scanlines_24k = c.scanlines_24k;

                let bus = pc98.bus();
                let vid = &bus.video;
                let mode_lbl = if vid.is_pegc_256_active() {
                    format!("PEGC-256 640x{}", vid.active_height())
                } else if vid.is_egc_active() {
                    String::from("16-Col EGC 640x400")
                } else if (vid.grcg_mode & 0x80) != 0 {
                    String::from("16-Col GRCG 640x400")
                } else {
                    String::from("GDC 640x400")
                };
                let scan_lbl = if vid.scanlines_24k { "ON" } else { "OFF" };
                let video_sum = format!(
                    "{} {mode_lbl} A20:{} Scan:{scan_lbl}",
                    c.profile.slug(),
                    u8::from(bus.chipset.a20_enabled),
                );
                let audio_sum = format!(
                    "{snd} OPN:${:02X} FIFO86:{}B CS4231:${:02X}",
                    bus.audio.opn.read_status(),
                    bus.audio.pcm86.count,
                    bus.audio.cs4231.status_reg,
                );
                let fmt_fdd = |d: usize| -> String {
                    if !bus.storage.fdc.is_disk_mounted(d) {
                        String::from("Empty")
                    } else {
                        let dirty = if bus.storage.fdc.is_drive_dirty(d) {
                            "*"
                        } else {
                            ""
                        };
                        format!("Mnt{dirty}")
                    }
                };
                let cow = bus.storage.hdd_cow_stats();
                let hdd_lbl = if cow.mounted {
                    format!("CoW({}blk)", cow.dirty_blocks)
                } else {
                    String::from("None")
                };
                let jit = pc98.cpu().executor().jit_stats();
                let jit_lbl = if pc98.cpu().executor().enabled() {
                    format!("JIT({}/{})", jit.blocks_compiled, jit.blocks_executed)
                } else {
                    String::from("IR")
                };
                let bios_lbl = if bus.byo_bios.is_some() { "BYO" } else { "HLE" };
                let storage_sum = format!(
                    "FDD0:{} FDD1:{} HDD:{hdd_lbl} BIOS:{bios_lbl} {jit_lbl}",
                    fmt_fdd(0),
                    fmt_fdd(1),
                );
                let cpu_nm = match c.profile {
                    Pc98Profile::Pc9801Vm => "NEC V30",
                    Pc98Profile::Pc9801Vx => "80286",
                    Pc98Profile::Pc9821 => "80386DX",
                };
                (
                    Some(video_sum),
                    Some(audio_sum),
                    Some(storage_sum),
                    Some(cpu_nm),
                )
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-pc98"))]
        let (pc98_video_summary, pc98_audio_summary, pc98_storage_summary, pc98_cpu_name): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<&'static str>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-n64")]
        let (n64_cpu_summary, n64_rcp_summary, n64_vi_ai_summary, n64_io_summary) = self
            .machine
            .as_any()
            .downcast_ref::<N64Machine>()
            .map(|n64| {
                let c = n64.config();
                let v = n64.video_options();
                let is_pal = n64.effective_is_pal();
                self.n64_rsp_hle = c.rsp_mode == RspMode::Hle;
                self.n64_rdp_hle = v.rdp_mode == N64RdpMode::Hle;
                self.n64_expansion_pak = c.expansion_pak;
                self.n64_scale = v.internal_scale;
                self.n64_widescreen = v.widescreen_16x9;
                self.n64_is_pal = is_pal;

                let c0 = n64.cpu().cop0();
                let valid_tlb = c0
                    .tlb
                    .iter()
                    .filter(|e| ((e.entry_lo0 | e.entry_lo1) & 0x2) != 0)
                    .count();
                #[cfg(feature = "native-jit")]
                let jit_lbl = if n64.native_jit_enabled() {
                    format!(
                        "Cranelift({}/{})",
                        n64.native_jit().compilations(),
                        n64.native_jit().jit_hits()
                    )
                } else if c.use_wasm_jit {
                    String::from("WASM-JIT")
                } else {
                    String::from("Stage1-IR")
                };
                #[cfg(not(feature = "native-jit"))]
                let jit_lbl = if c.use_wasm_jit {
                    String::from("WASM-JIT")
                } else {
                    String::from("Stage1-IR")
                };
                let cpu_sum = format!(
                    "SR:${:08X} CAUSE:${:08X} CNT:${:08X} TLB:{valid_tlb}/32 | {jit_lbl}",
                    c0.status(),
                    c0.cause(),
                    c0.count(),
                );

                let bus = n64.bus();
                let rsp_lbl = if self.n64_rsp_hle { "HLE" } else { "LLE" };
                let rsp_run = if bus.rcp.rsp.is_halted() {
                    "HALT"
                } else {
                    "RUN"
                };
                let rdp_lbl = v.rdp_mode.as_str();
                let rcp_sum = format!(
                    "RSP:{rsp_lbl}({rsp_run} PC:${:03X} ST:${:04X}) | RDP:{rdp_lbl} {}x DP:${:04X}",
                    bus.rcp.rsp.pc,
                    bus.rcp.rsp.status,
                    v.internal_scale,
                    bus.rcp.rdp.dp_status,
                );

                let (vw, vh) = bus.vi.active_dimensions();
                let reg_lbl = if is_pal { "PAL50" } else { "NTSC60" };
                let ram_mb = if c.expansion_pak { 8 } else { 4 };
                let ai_hz = bus.ai.sample_rate_hz(is_pal);
                let vi_ai_sum = format!(
                    "VI:{vw}x{vh} {reg_lbl} AA:{} Gam:{} | AI:{ai_hz}Hz FIFO:{} | RDRAM:{ram_mb}MiB",
                    if v.vi_aa_divot { "ON" } else { "OFF" },
                    if v.vi_gamma { "ON" } else { "OFF" },
                    bus.ai.fifo_count,
                );

                let paks: String = (0..4)
                    .map(|p| {
                        let ch = match bus.pif.controllers[p].pak {
                            N64PakKind::Mempak => 'M',
                            N64PakKind::Rumble => {
                                if bus.pif.controllers[p].rumble_on {
                                    '!'
                                } else {
                                    'R'
                                }
                            }
                            N64PakKind::None => '-',
                        };
                        format!("P{}:{ch}", p + 1)
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                self.n64_paks_label = paks.clone();
                let p1 = &bus.pif.controllers[0];
                let title = bus.cart.header.title.trim();
                let title_lbl = if title.is_empty() { "N64" } else { title };
                let io_sum = format!(
                    "4P:[{paks}] Stick:({},{}) | {} {:?} Save:{:?}",
                    p1.stick_x,
                    p1.stick_y,
                    title_lbl,
                    bus.cart.cic,
                    bus.cart_save.save_type,
                );
                (Some(cpu_sum), Some(rcp_sum), Some(vi_ai_sum), Some(io_sum))
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-n64"))]
        let (n64_cpu_summary, n64_rcp_summary, n64_vi_ai_summary, n64_io_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-dc")]
        let (dc_cpu_summary, dc_pvr2_summary, dc_aica_gdrom_summary, dc_maple_vmu_summary) = self
            .machine
            .as_any()
            .downcast_ref::<DcMachine>()
            .map(|dc| {
                let c = dc.config();
                let v = dc.video_options();
                self.dc_oit_enabled = v.oit_enabled;
                self.dc_modifier_volumes = v.modifier_volumes;
                self.dc_widescreen = v.widescreen_16x9;
                self.dc_show_vmu_lcd = v.show_vmu_lcd;
                self.dc_scale = v.internal_scale;
                self.dc_cable_label = c.cable.as_str().to_ascii_uppercase();
                self.dc_region_label = if dc.effective_is_pal() {
                    String::from("PAL")
                } else {
                    String::from("NTSC")
                };

                let cpu = dc.cpu();
                let mmu = cpu.mmu();
                let valid_itlb = mmu.itlb.iter().filter(|e| e.valid).count();
                let valid_utlb = mmu.utlb.iter().filter(|e| e.valid).count();
                #[cfg(feature = "native-jit")]
                let jit_lbl = if dc.native_jit_enabled() {
                    format!(
                        "Cranelift({}/{})",
                        dc.native_jit().compilations(),
                        dc.native_jit().jit_hits()
                    )
                } else if c.use_wasm_jit {
                    String::from("WASM-JIT")
                } else {
                    String::from("Stage1-IR")
                };
                #[cfg(not(feature = "native-jit"))]
                let jit_lbl = if c.use_wasm_jit {
                    String::from("WASM-JIT")
                } else {
                    String::from("Stage1-IR")
                };
                let cpu_sum = format!(
                    "SR:${:08X} FPSCR:${:08X} MMU:{} ITLB:{valid_itlb}/4 UTLB:{valid_utlb}/64 | {jit_lbl}",
                    cpu.sr(),
                    cpu.fpu().fpscr,
                    if (mmu.mmucr & 1) != 0 { "ON" } else { "OFF" },
                );

                let bus = dc.bus();
                let ta = &bus.pvr2.ta;
                let wgp1_cmds = wasmulator_core_api::DebugInspector::inspect_video_state(dc)
                    .extra_registers
                    .iter()
                    .find(|r| r.name == "WGP1_CMDS")
                    .map(|r| r.value)
                    .unwrap_or(0);
                let pvr2_sum = format!(
                    "TA:Op:{} OMV:{} Tr:{} TMV:{} PT:{} | {}x OIT:{} MV:{} WGP1:{}",
                    ta.opaque.len(),
                    ta.opaque_mv.len(),
                    ta.translucent.len(),
                    ta.translucent_mv.len(),
                    ta.punch_through.len(),
                    v.internal_scale,
                    if v.oit_enabled { "ON" } else { "OFF" },
                    if v.modifier_volumes { "ON" } else { "OFF" },
                    wgp1_cmds,
                );

                let active_ch = bus.aica.core.channels.iter().filter(|ch| ch.active).count();
                let arm_st = if bus.aica.arm_in_reset() { "RST" } else { "RUN" };
                let disc_tracks = bus
                    .gdrom
                    .tray
                    .active_disc()
                    .map(|d| d.toc().tracks.len())
                    .unwrap_or(0);
                let gd_lbl = if bus.gdrom.has_disc() {
                    format!(
                        "Disc({disc_tracks}tr,{}sec{})",
                        bus.gdrom.sectors_read,
                        if bus.gdrom.cdda_playing { ",CDDA" } else { "" }
                    )
                } else {
                    String::from("HLE-Smoke")
                };
                let aica_gd_sum = format!(
                    "AICA:{active_ch}/64ch ARM7:{arm_st}(${:06X}) | GD-ROM:{gd_lbl}",
                    bus.aica.arm().pc() & 0x001F_FFFF,
                );

                let port_names = ['A', 'B', 'C', 'D'];
                let maple: String = (0..4)
                    .map(|p| {
                        let tag = match c.maple_ports[p] {
                            DcMapleSlotKind::VmuRumble => "VR",
                            DcMapleSlotKind::VmuOnly => "V-",
                            DcMapleSlotKind::RumbleOnly => "-R",
                            DcMapleSlotKind::None => "--",
                        };
                        format!("{}:{tag}", port_names[p])
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                self.dc_maple_label = maple.clone();
                let p1 = bus.maple.pads[0];
                let vmu_writes = bus.maple.vmus[0].lcd_write_count;
                let maple_sum = format!(
                    "Maple:[{maple}] Stk:({},{}) Trg:L{}R{} | VMU-LCD:{}(w={vmu_writes})",
                    p1.joyx,
                    p1.joyy,
                    p1.ltrig,
                    p1.rtrig,
                    if v.show_vmu_lcd { "ON" } else { "OFF" },
                );
                (
                    Some(cpu_sum),
                    Some(pvr2_sum),
                    Some(aica_gd_sum),
                    Some(maple_sum),
                )
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-dc"))]
        let (dc_cpu_summary, dc_pvr2_summary, dc_aica_gdrom_summary, dc_maple_vmu_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-saturn")]
        let (
            saturn_cpu_summary,
            saturn_vdp1_summary,
            saturn_vdp2_summary,
            saturn_scsp_cd_summary,
        ) = self
            .machine
            .as_any()
            .downcast_ref::<SaturnMachine>()
            .map(|sat| {
                let c = sat.config();
                let v = sat.video_options();
                let bus = sat.bus();
                self.saturn_scale = v.internal_scale;
                self.saturn_mesh_smooth = v.mesh_smooth_alpha;
                self.saturn_deinterlace_bob = v.deinterlace_bob;
                self.saturn_3d_pad = c.pad_mode == SaturnPadMode::Pad3D;
                self.saturn_cart_label = bus.backup_cart.active_cart.as_str().to_string();
                self.saturn_region_label = if sat.effective_is_pal() {
                    String::from("PAL")
                } else {
                    String::from("NTSC")
                };

                #[cfg(feature = "native-jit")]
                let jit_lbl = if sat.native_jit_enabled() {
                    format!(
                        "Cranelift({}/{})",
                        sat.master_native_jit().compilations()
                            + sat.slave_native_jit().compilations(),
                        sat.master_native_jit().jit_hits() + sat.slave_native_jit().jit_hits()
                    )
                } else if c.use_wasm_jit {
                    String::from("WASM-JIT")
                } else {
                    String::from("Stage1-IR")
                };
                #[cfg(not(feature = "native-jit"))]
                let jit_lbl = if c.use_wasm_jit {
                    String::from("WASM-JIT")
                } else {
                    String::from("Stage1-IR")
                };
                let cpu_sum = format!(
                    "MSH2:${:08X} SSH2:{}(${:08X}) DSP:${:02X}(cyc={}) 68k:{}(${:06X}) | {jit_lbl}",
                    sat.master_cpu().pc(),
                    if sat.slave_enabled() { "ON" } else { "OFF" },
                    sat.slave_cpu().pc(),
                    bus.scu.dsp.pc,
                    bus.scu.dsp.cycles,
                    if sat.m68k_enabled() { "ON" } else { "OFF" },
                    sat.m68k().pc & 0x000F_FFFF,
                );

                let vid = wasmulator_core_api::DebugInspector::inspect_video_state(sat);
                let wgp1_cmds = vid
                    .extra_registers
                    .iter()
                    .find(|r| r.name == "WGP1_CMDS")
                    .map(|r| r.value)
                    .unwrap_or(0);
                let vdp1_prims = bus.vdp.vdp1.captured_display.primitives.len();
                let vdp1_sum = format!(
                    "Prims:{vdp1_prims} Draws:{} {}x Mesh:{} TVMR:${:04X} EDSR:${:04X} WGP1:{wgp1_cmds}",
                    bus.vdp.vdp1.frames_drawn,
                    v.internal_scale,
                    if v.mesh_smooth_alpha { "Smooth" } else { "Dith" },
                    bus.vdp.vdp1.regs.tvmr,
                    bus.vdp.vdp1.regs.edsr,
                );
                let tvmd = vid
                    .extra_registers
                    .iter()
                    .find(|r| r.name == "TVMD")
                    .map(|r| r.value)
                    .unwrap_or(0);
                let bgon = vid
                    .extra_registers
                    .iter()
                    .find(|r| r.name == "BGON")
                    .map(|r| r.value)
                    .unwrap_or(0);
                let vdp2_sum = format!(
                    "{}x{} {} Deint:{} TVMD:${tvmd:04X} BGON:${bgon:04X} SCU-DMA:{}",
                    vid.tile_atlas_width,
                    vid.tile_atlas_height,
                    self.saturn_region_label,
                    if self.saturn_deinterlace_bob {
                        "Bob"
                    } else {
                        "Weave"
                    },
                    bus.scu.dma_transfers,
                );
                let disc_tracks = bus
                    .cdblock
                    .tray
                    .active_disc()
                    .map(|d| d.toc().tracks.len())
                    .unwrap_or(0);
                let cd_lbl = if bus.cdblock.has_disc() {
                    format!(
                        "Disc({disc_tracks}tr,{}sec{})",
                        bus.cdblock.sectors_read,
                        if bus.cdblock.cdda_playing { ",CDDA" } else { "" }
                    )
                } else {
                    String::from("HLE-Smoke")
                };
                let scsp_slots = bus.scsp.slots.iter().filter(|s| s.active).count();
                let scsp_cd_sum = format!(
                    "SCSP:{scsp_slots}/32 MVOL:{} | CD:{cd_lbl} | Cart:{} Pad:{}",
                    bus.scsp.mvol,
                    self.saturn_cart_label,
                    c.pad_mode.as_str(),
                );
                (
                    Some(cpu_sum),
                    Some(vdp1_sum),
                    Some(vdp2_sum),
                    Some(scsp_cd_sum),
                )
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-saturn"))]
        let (
            saturn_cpu_summary,
            saturn_vdp1_summary,
            saturn_vdp2_summary,
            saturn_scsp_cd_summary,
        ): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-32x")]
        let (
            sega32x_cpu_summary,
            sega32x_mars_comm_summary,
            sega32x_vdp_summary,
            sega32x_audio_summary,
        ) = self
            .machine
            .as_any()
            .downcast_ref::<Sega32xMachine>()
            .map(|m32x| {
                let c = m32x.config();
                let bus = m32x.bus();
                self.sega32x_region_label = match m32x.effective_region() {
                    Sega32xEffectiveRegion::NtscU => String::from("NTSC-U"),
                    Sega32xEffectiveRegion::NtscJ => String::from("NTSC-J"),
                    Sega32xEffectiveRegion::Pal => String::from("PAL"),
                };
                self.sega32x_six_button = c.pad_mode.is_six_button();
                self.sega32x_composite_blend = c.video_options.composite_blend;
                self.sega32x_aden = bus.mars.aden;

                #[cfg(feature = "native-jit")]
                let jit_lbl = if m32x.use_native_jit() {
                    format!(
                        "Cranelift({}/{})",
                        m32x.master_native_jit().compilations()
                            + m32x.slave_native_jit().compilations(),
                        m32x.master_native_jit().jit_hits() + m32x.slave_native_jit().jit_hits()
                    )
                } else if c.use_wasm_jit {
                    String::from("WASM-JIT")
                } else {
                    String::from("Stage1-IR")
                };
                #[cfg(not(feature = "native-jit"))]
                let jit_lbl = if c.use_wasm_jit {
                    String::from("WASM-JIT")
                } else {
                    String::from("Stage1-IR")
                };
                let cpu_sum = format!(
                    "68k:${:06X} Z80:${:04X} MSH2:${:08X} SSH2:${:08X} | {jit_lbl}",
                    m32x.m68k().pc & 0x00FF_FFFF,
                    m32x.z80().pc,
                    m32x.master_sh2().pc(),
                    m32x.slave_sh2().pc(),
                );
                let mars = &bus.mars;
                let mars_comm_sum = format!(
                    "COMM:[{:04X} {:04X} {:04X} {:04X} {:04X} {:04X} {:04X} {:04X}] ADEN:{} FM:{} RV:{} B{} FIFO:{}/8",
                    mars.comm[0],
                    mars.comm[1],
                    mars.comm[2],
                    mars.comm[3],
                    mars.comm[4],
                    mars.comm[5],
                    mars.comm[6],
                    mars.comm[7],
                    u8::from(mars.aden),
                    u8::from(mars.fm),
                    u8::from(mars.rv),
                    mars.rom_bank,
                    mars.dreq_fifo.len(),
                );
                let v32 = &bus.vdp32x;
                let vdp_sum = format!(
                    "Mode:{} PRI:{} FS:{} SFT:{} Comp:{} | MD:{}x{} {}",
                    v32.mode.label(),
                    u8::from(v32.pri),
                    v32.front_fb,
                    u8::from(v32.sft),
                    if v32.composite_blend { "ON" } else { "OFF" },
                    bus.md.vdp.active_width(),
                    bus.md.vdp.active_height(),
                    self.sega32x_region_label,
                );
                let pwm = &bus.pwm;
                let audio_sum = format!(
                    "PWM:CTRL=${:04X} CYC={} L:{}/3 R:{}/3 | YM2612+PSG | Pad:{}",
                    pwm.ctrl,
                    pwm.cycle,
                    pwm.left_fifo.len(),
                    pwm.right_fifo.len(),
                    if self.sega32x_six_button { "6B" } else { "3B" },
                );
                (
                    Some(cpu_sum),
                    Some(mars_comm_sum),
                    Some(vdp_sum),
                    Some(audio_sum),
                )
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-32x"))]
        let (
            sega32x_cpu_summary,
            sega32x_mars_comm_summary,
            sega32x_vdp_summary,
            sega32x_audio_summary,
        ): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-neogeo")]
        let (neogeo_cpu_summary, neogeo_lspc2_summary, neogeo_audio_summary) = self
            .machine
            .as_any()
            .downcast_ref::<NeoGeoMachine>()
            .map(|ng| {
                let c = ng.config();
                let bus = ng.bus();
                self.neogeo_mode_label = match c.machine_mode {
                    NeoGeoMachineMode::Aes => String::from("AES"),
                    NeoGeoMachineMode::Mvs => String::from("MVS"),
                };
                self.neogeo_region_label = match c.region {
                    NeoGeoRegion::Us => String::from("US"),
                    NeoGeoRegion::Jp => String::from("JP"),
                    NeoGeoRegion::Eu => String::from("EU"),
                };
                self.neogeo_crop_overscan = c.crop_overscan;
                self.neogeo_sprite_limit = c.sprite_limit;
                self.neogeo_byo_bios = bus.byo_bios.is_some();

                let cpu_sum = format!(
                    "68k:${:06X} Z80:${:04X} | PBnk:{} ZBnk:[{:02X},{:02X},{:02X},{:02X}] WD:{}",
                    ng.m68k().pc & 0x00FF_FFFF,
                    ng.z80().pc,
                    bus.p_bank,
                    bus.z80_banks[0],
                    bus.z80_banks[1],
                    bus.z80_banks[2],
                    bus.z80_banks[3],
                    bus.watchdog_kicks,
                );
                let lspc2_sum = format!(
                    "LSPC2:{}x224 SprLim:{} {} {} DIP:${:02X} BIOS:{}",
                    if c.crop_overscan { 304 } else { 320 },
                    if c.sprite_limit { "96/SL" } else { "Unlim" },
                    self.neogeo_mode_label,
                    self.neogeo_region_label,
                    c.dip_switches,
                    if self.neogeo_byo_bios { "BYO" } else { "HLE" },
                );
                let audio_sum = format!(
                    "YM2610 OPNB (4FM+3SSG+6A+1B) | Cmd:${:02X} Rep:${:02X} NMI:{}",
                    bus.sound_cmd,
                    bus.sound_reply,
                    if bus.z80_nmi_enable { "EN" } else { "OFF" },
                );
                (Some(cpu_sum), Some(lspc2_sum), Some(audio_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-neogeo"))]
        let (neogeo_cpu_summary, neogeo_lspc2_summary, neogeo_audio_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-cps")]
        let (cps_cpu_summary, cps_ppu_summary, cps_audio_summary) = self
            .machine
            .as_any()
            .downcast_ref::<CpsMachine>()
            .map(|cps| {
                let c = cps.config();
                let bus = cps.bus();
                self.cps_board_label = match cps.effective_board() {
                    CpsEffectiveBoard::Cps1 => String::from("CPS-1"),
                    CpsEffectiveBoard::Cps1Qsound => String::from("CPS-1Q"),
                    CpsEffectiveBoard::Cps2 => String::from("CPS-2"),
                };
                self.cps_rotation_label = match c.rotation {
                    CpsRotation::Normal => String::from("0deg"),
                    CpsRotation::TateCw => String::from("TATE-CW"),
                    CpsRotation::TateCcw => String::from("TATE-CCW"),
                };
                self.cps_is_tate = c.rotation.is_vertical();
                self.cps_players = c.players;
                self.cps_qsound_echo = c.qsound_echo;

                let cpu_sum = format!(
                    "68k:${:06X} Z80:${:04X} | {} {}P ZBnk:{}",
                    cps.m68k().pc & 0x00FF_FFFF,
                    cps.z80().pc,
                    self.cps_board_label,
                    c.players,
                    bus.z80_rom_bank,
                );
                let (w, h) = if c.rotation.is_vertical() {
                    (224, 384)
                } else {
                    (384, 224)
                };
                let ppu_sum = format!(
                    "PPU:{w}x{h} Rot:{} CtrlRot:{} DIP:[{:02X},{:02X},{:02X}]",
                    self.cps_rotation_label,
                    if c.tate_rotate_controls { "ON" } else { "OFF" },
                    c.dip_a,
                    c.dip_b,
                    c.dip_c,
                );
                let audio_chip = match cps.effective_board() {
                    CpsEffectiveBoard::Cps1 => "YM2151+OKI6295",
                    CpsEffectiveBoard::Cps1Qsound | CpsEffectiveBoard::Cps2 => {
                        if c.qsound_echo {
                            "HLE QSound(Echo:ON)"
                        } else {
                            "HLE QSound(Echo:OFF)"
                        }
                    }
                };
                let audio_sum = format!(
                    "{audio_chip} | Cmd:${:02X} Fade:${:02X} EEPROM:128B",
                    bus.sound_cmd, bus.sound_fade,
                );
                (Some(cpu_sum), Some(ppu_sum), Some(audio_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-cps"))]
        let (cps_cpu_summary, cps_ppu_summary, cps_audio_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-ws")]
        let (ws_cpu_summary, ws_ppu_summary, ws_audio_summary) = self
            .machine
            .as_any()
            .downcast_ref::<WsMachine>()
            .map(|ws| {
                let c = ws.config();
                self.ws_model_label = ws.effective_model().as_str().to_ascii_uppercase();
                self.ws_orientation_label = c.orientation.as_str().to_string();
                self.ws_is_vertical = ws.effective_vertical();
                self.ws_lcd_cc = c.lcd_color_correction;
                self.ws_lcd_persistence = c.lcd_persistence;
                self.ws_mono_palette_label = c.mono_palette.as_str().to_string();
                let st = ws.cpu().state();
                let (w, h) = if self.ws_is_vertical {
                    (144, 224)
                } else {
                    (224, 144)
                };
                let cpu_sum = format!(
                    "V30MZ IP:${:04X} | {} Boot:{} 64K:{}",
                    st.eip & 0xFFFF,
                    self.ws_model_label,
                    if ws.bus().boot_rom_active() {
                        "ON"
                    } else {
                        "OFF"
                    },
                    if ws.bus().iram_64k_unlocked() {
                        "YES"
                    } else {
                        "NO"
                    },
                );
                let ppu_sum = format!(
                    "LCD:{w}x{h} Ori:{} RotCtrl:{} CC:{} Pers:{} Pal:{}",
                    self.ws_orientation_label,
                    if c.auto_rotate_controls { "ON" } else { "OFF" },
                    if c.lcd_color_correction { "ON" } else { "OFF" },
                    if c.lcd_persistence { "ON" } else { "OFF" },
                    self.ws_mono_palette_label,
                );
                let audio_sum = format!(
                    "WS APU 4-Ch Wavetable + Noise + Sweep + HyperVoice ({})",
                    self.ws_model_label
                );
                (Some(cpu_sum), Some(ppu_sum), Some(audio_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-ws"))]
        let (ws_cpu_summary, ws_ppu_summary, ws_audio_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-ngp")]
        let (ngp_cpu_summary, ngp_ppu_summary, ngp_audio_summary) = self
            .machine
            .as_any()
            .downcast_ref::<NgpMachine>()
            .map(|ngp| {
                let c = ngp.config();
                self.ngp_model_label = if ngp.effective_model().is_color() {
                    String::from("NGPC")
                } else {
                    String::from("NGP")
                };
                self.ngp_lang_label = match c.language {
                    NgpLanguage::En => String::from("EN"),
                    NgpLanguage::Jp => String::from("JP"),
                };
                self.ngp_lcd_cc = c.lcd_color_correction;
                self.ngp_mono_palette_label = c.mono_palette.as_str().to_string();
                self.ngp_byo_bios = ngp.bus().byo_bios.is_some();

                let bios_lbl = if ngp.hle_active() { "HLE" } else { "BYO" };
                let cpu_sum = format!(
                    "TLCS:${:06X} Z80:${:04X} ({}) | {} {} BIOS:{bios_lbl}",
                    ngp.cpu().pc() & 0x00FF_FFFF,
                    ngp.z80().pc,
                    if ngp.bus().z80_enabled { "RUN" } else { "HALT" },
                    self.ngp_model_label,
                    self.ngp_lang_label,
                );
                let ppu_sum = format!(
                    "{} 160x152 CC:{} MonoPal:{} BiosMode:{}",
                    if ngp.effective_model().is_color() {
                        "K2GE"
                    } else {
                        "K1GE"
                    },
                    if c.lcd_color_correction { "ON" } else { "OFF" },
                    self.ngp_mono_palette_label,
                    c.bios_mode.as_str(),
                );
                let audio_sum = format!(
                    "T6W28 Dual-PSG + Dual 8-bit DAC | Z80En:${:02X}",
                    ngp.bus().z80_enable_latch
                );
                (Some(cpu_sum), Some(ppu_sum), Some(audio_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-ngp"))]
        let (ngp_cpu_summary, ngp_ppu_summary, ngp_audio_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-vb")]
        let (vb_cpu_summary, vb_vip_summary, vb_vsu_summary) = self
            .machine
            .as_any()
            .downcast_ref::<VbMachine>()
            .map(|vb| {
                let c = vb.config();
                self.vb_stereo_mode_label = c.stereo_mode.as_str().to_string();
                self.vb_is_sbs = c.stereo_mode == VbStereoMode::SideBySide3d;
                self.vb_eye_label = c.eye_select.as_str().to_string();
                self.vb_anaglyph_ghosting = c.anaglyph_ghosting;
                self.vb_parallax_scale = c.parallax_scale;
                let st = vb.cpu().state();
                let (w, h) = c.stereo_mode.output_dimensions();
                let cpu_sum = format!(
                    "V810 PC:${:08X} PSW:${:08X} SP:${:08X} LP:${:08X}",
                    st.pc, st.psw, st.gpr[3], st.gpr[31],
                );
                let vip_sum = format!(
                    "VIP:{w}x{h} Mode:{} Eye:{} Ghost:{}% Par:{}%",
                    self.vb_stereo_mode_label,
                    self.vb_eye_label,
                    c.anaglyph_ghosting,
                    c.parallax_scale,
                );
                let vsu_sum =
                    String::from("VSU 6-Ch Stereo Wavetable (Ch1-4 + Ch5 Sweep + Ch6 LFSR)");
                (Some(cpu_sum), Some(vip_sum), Some(vsu_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-vb"))]
        let (vb_cpu_summary, vb_vip_summary, vb_vsu_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-dos")]
        let (dos_cpu_summary, dos_video_summary, dos_audio_summary, dos_storage_summary) =
            downcast_dos(&*self.machine)
                .map(|dos| {
                    let c = dos.config();
                    self.dos_profile_label = c.profile.slug().to_ascii_uppercase();
                    self.dos_ram_mb = c.ram_mb;
                    self.dos_cga_composite = c.cga_composite;
                    self.dos_jit_label = {
                        #[cfg(feature = "native-jit")]
                        {
                            if dos.native_jit_enabled() {
                                String::from("NJIT")
                            } else if c.use_wasm_jit {
                                String::from("WJIT")
                            } else {
                                String::from("IR")
                            }
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            if c.use_wasm_jit {
                                String::from("WJIT")
                            } else {
                                String::from("IR")
                            }
                        }
                    };
                    let st = dos.cpu_state();
                    let vid = &dos.bus().video;
                    let cow = dos.cow_stats();
                    let cpu_sum = format!(
                        "{} {}MiB {} | CS:{:04X} EIP:{:08X} CR0:{:08X}",
                        self.dos_profile_label,
                        c.ram_mb,
                        self.dos_jit_label,
                        st.segs[1].selector,
                        st.eip,
                        st.cr0,
                    );
                    let vid_sum = format!(
                        "{:?} {}x{} | CGA-Comp:{} VBE:{}",
                        vid.resolved_mode(),
                        vid.active_width,
                        vid.active_height,
                        if c.cga_composite { "ON" } else { "OFF" },
                        if vid.is_vbe_enabled() { "ON" } else { "OFF" },
                    );
                    let aud_sum = format!(
                        "OPL2/OPL3 + SB16 DMA + PIT Spk | MixVol:{:02X}",
                        dos.bus().audio.opl.read_status(),
                    );
                    let sto_sum = format!(
                        "HDD CoW:{} blk ({}B) | FDD_A:{} CD:{}",
                        cow.dirty_blocks,
                        cow.total_overlay_bytes,
                        if dos.bus().storage.fdd_dirty[0] {
                            "DIRTY"
                        } else {
                            "CLEAN"
                        },
                        if dos.bus().storage.cdrom.has_disc() {
                            "MOUNT"
                        } else {
                            "NONE"
                        },
                    );
                    (Some(cpu_sum), Some(vid_sum), Some(aud_sum), Some(sto_sum))
                })
                .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-dos"))]
        let (dos_cpu_summary, dos_video_summary, dos_audio_summary, dos_storage_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-fmtowns")]
        let (
            fmtowns_cpu_summary,
            fmtowns_video_summary,
            fmtowns_audio_summary,
            fmtowns_storage_summary,
        ) = downcast_fmtowns(&*self.machine)
            .map(|ft| {
                let c = ft.config();
                self.fmtowns_profile_label = c.profile.slug().to_ascii_uppercase();
                self.fmtowns_ram_mb = c.ram_mb;
                self.fmtowns_scanlines_label = c.scanline_mode.slug().to_string();
                self.fmtowns_jit_label = {
                    #[cfg(feature = "native-jit")]
                    {
                        if ft.native_jit().enabled() {
                            String::from("NJIT")
                        } else if c.use_wasm_jit {
                            String::from("WJIT")
                        } else {
                            String::from("IR")
                        }
                    }
                    #[cfg(not(feature = "native-jit"))]
                    {
                        if c.use_wasm_jit {
                            String::from("WJIT")
                        } else {
                            String::from("IR")
                        }
                    }
                };
                let st = ft.cpu_state();
                let v = &ft.bus().video;
                let a = &ft.bus().audio;
                let cow = ft.cow_stats();
                let cpu_sum = format!(
                    "{} {}MiB {} | CS:{:04X} EIP:{:08X} CR0:{:08X}",
                    self.fmtowns_profile_label,
                    c.ram_mb,
                    self.fmtowns_jit_label,
                    st.segs[1].selector,
                    st.eip,
                    st.cr0,
                );
                let vid_sum = format!(
                    "CRTC {}x{} Scan:{} Spr:{} Zoom:{:04X}",
                    v.active_width,
                    v.active_height,
                    self.fmtowns_scanlines_label,
                    v.sprites_rendered_last,
                    v.crtc_regs[27],
                );
                let aud_sum = format!(
                    "YM2612:{:02X} | RF5C68 8Ch Mask:{:02X} | CD-DA",
                    a.ym2612.read_status(),
                    a.rf5c68.active_channel_mask(),
                );
                let sto_sum = format!(
                    "SCSI CoW:{} blk ({}B) | CMOS:{}",
                    cow.dirty_blocks,
                    cow.total_overlay_bytes,
                    if ft.bus().chipset.cmos_dirty {
                        "DIRTY"
                    } else {
                        "CLEAN"
                    },
                );
                (Some(cpu_sum), Some(vid_sum), Some(aud_sum), Some(sto_sum))
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-fmtowns"))]
        let (
            fmtowns_cpu_summary,
            fmtowns_video_summary,
            fmtowns_audio_summary,
            fmtowns_storage_summary,
        ): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-mcd")]
        let (mcd_cpu_summary, mcd_asic_summary, mcd_audio_summary, mcd_storage_summary) = self
            .machine
            .as_any()
            .downcast_ref::<McdMachine>()
            .map(|mcd| {
                let c = mcd.config();
                self.mcd_region_label = match mcd.effective_region() {
                    McdEffectiveRegion::NtscU => String::from("US"),
                    McdEffectiveRegion::NtscJ => String::from("JP"),
                    McdEffectiveRegion::Pal => String::from("EU"),
                };
                self.mcd_six_button = c.pad_mode == McdPadMode::SixButton;
                self.mcd_deinterlace_bob = c.video_options.deinterlace_bob;
                self.mcd_composite_blend = c.video_options.composite_blend;
                self.mcd_bram_cart = c.bram_cart_enabled;
                self.mcd_byo_bios = mcd.using_byo_bios();

                let exp = mcd.expansion();
                let bios_lbl = if self.mcd_byo_bios { "BYO" } else { "HLE" };
                let cpu_sum = format!(
                    "M68k:${:06X} S68k:${:06X} Z80:${:04X} | {} BIOS:{bios_lbl}",
                    mcd.main_m68k().pc & 0x00FF_FFFF,
                    mcd.sub_m68k().pc & 0x00FF_FFFF,
                    mcd.z80().pc,
                    self.mcd_region_label,
                );
                let wram_mode = if exp.gate.word_ram_1m { "1M" } else { "2M" };
                let asic_sum = format!(
                    "GA IPC CF:{:02X}/{:02X} | WRAM:{wram_mode} | Deint:{} Comp:{}",
                    exp.gate.com_flag_main,
                    exp.gate.com_flag_sub,
                    if self.mcd_deinterlace_bob {
                        "Bob"
                    } else {
                        "Weave"
                    },
                    if self.mcd_composite_blend {
                        "ON"
                    } else {
                        "OFF"
                    },
                );
                let aud_sum = format!(
                    "RF5C164 Mask:{:02X} | YM2612 + PSG + CD-DA | Pad:{}",
                    exp.rf5c68.active_channel_mask(),
                    if self.mcd_six_button { "6B" } else { "3B" },
                );
                let sto_sum = format!(
                    "BRAM Int:8KiB({}) Cart:{}({})",
                    if exp.bram.internal_dirty {
                        "DIRTY"
                    } else {
                        "CLEAN"
                    },
                    if c.bram_cart_enabled { "128KiB" } else { "OFF" },
                    if exp.bram.cart_dirty {
                        "DIRTY"
                    } else {
                        "CLEAN"
                    },
                );
                (Some(cpu_sum), Some(asic_sum), Some(aud_sum), Some(sto_sum))
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-mcd"))]
        let (mcd_cpu_summary, mcd_asic_summary, mcd_audio_summary, mcd_storage_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-c64")]
        let (c64_cpu_summary, c64_vic_summary, c64_sid_summary, c64_storage_summary) = self
            .machine
            .as_any()
            .downcast_ref::<C64Machine>()
            .map(|c64| {
                let c = c64.config();
                self.c64_region_label = match c.region {
                    C64Region::Pal => String::from("PAL"),
                    C64Region::Ntsc => String::from("NTSC"),
                };
                self.c64_sid_label = sid_model_slug(c.sid_model).to_string();
                self.c64_digi_boost = c.digi_boost;
                self.c64_show_borders = c.show_borders;
                self.c64_joy_swap = c.joy_swap;
                self.c64_mouse_1351 = c.mouse_1351;
                self.c64_true_drive_1541 = c.true_drive_1541;
                self.c64_byo_rom = c64.bus().has_byo_kernal
                    || c64.bus().has_byo_basic
                    || c64.bus().has_byo_chargen;

                let b = c64.bus();
                let v = &b.vic;
                let cpu_sum = format!(
                    "6510:${:04X} Port:${:02X} | {} ROM:{} | 1541:{}",
                    c64.cpu().pc,
                    b.effective_cpu_port(),
                    self.c64_region_label,
                    if self.c64_byo_rom { "BYO" } else { "HLE" },
                    if c.true_drive_1541 { "TRUE" } else { "FAST" },
                );
                let vic_sum = format!(
                    "VIC-II SL:{:03} D011:${:02X} D016:${:02X} Spr:${:02X} Bord:{}",
                    v.raster,
                    v.regs[0x11],
                    v.regs[0x16],
                    v.regs[0x15],
                    if c.show_borders { "ON" } else { "OFF" },
                );
                let sid_sum = format!(
                    "SID {} {} | OSC3:${:02X} ENV3:${:02X} | JoySwap:{} 1351:{}",
                    self.c64_sid_label,
                    if c.digi_boost { "+Digi" } else { "Std" },
                    b.audio.sid.osc3(),
                    b.audio.sid.env3(),
                    if c.joy_swap { "ON" } else { "OFF" },
                    if c.mouse_1351 { "ON" } else { "OFF" },
                );
                let crt_lbl = if b.cart.mounted {
                    if b.cart.is_easyflash() {
                        if b.cart.dirty {
                            "EF(DIRTY)"
                        } else {
                            "EF"
                        }
                    } else {
                        "CRT"
                    }
                } else {
                    "NONE"
                };
                let sto_sum = format!(
                    "DISK8:{}({}) | CRT:{crt_lbl} | TAPE:{}",
                    if b.disk.is_mounted() { "MNT" } else { "NONE" },
                    if b.disk.dirty { "DIRTY" } else { "CLN" },
                    if b.tape.is_mounted() { "MNT" } else { "NONE" },
                );
                (Some(cpu_sum), Some(vic_sum), Some(sid_sum), Some(sto_sum))
            })
            .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-c64"))]
        let (c64_cpu_summary, c64_vic_summary, c64_sid_summary, c64_storage_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-amiga")]
        let (amiga_cpu_summary, amiga_chipset_summary, amiga_paula_summary, amiga_storage_summary) =
            self.machine
                .as_any()
                .downcast_ref::<AmigaMachine>()
                .map(|am| {
                    let c = am.config();
                    self.amiga_is_a1200 = c.model == AmigaModel::Amiga1200;
                    self.amiga_model_label = if self.amiga_is_a1200 {
                        String::from("A1200")
                    } else {
                        String::from("A500")
                    };
                    self.amiga_region_label = match c.region {
                        AmigaRegion::Pal => String::from("PAL"),
                        AmigaRegion::Ntsc => String::from("NTSC"),
                    };
                    self.amiga_ram_label =
                        format!("{}K/{}K/{}M", c.chip_ram_kb, c.slow_ram_kb, c.fast_ram_mb);
                    self.amiga_deinterlace_bob = c.deinterlace == AmigaDeinterlaceMode::Bob;
                    self.amiga_audio_filter_label = match c.audio_filter {
                        AmigaAudioFilterMode::Auto => String::from("auto"),
                        AmigaAudioFilterMode::On => String::from("on"),
                        AmigaAudioFilterMode::Off => String::from("off"),
                    };
                    self.amiga_stereo_sep = c.stereo_separation;
                    self.amiga_floppy_turbo = c.floppy_turbo;
                    self.amiga_cd32_pad = c.cd32_pad;
                    self.amiga_byo_kickstart = am.bus().using_byo_kickstart;

                    let b = am.bus();
                    let v = &b.video;
                    let cow = b.ide.cow_stats();
                    let cpu_sum = format!(
                        "{} {} {} | PC:${:06X} SR:${:04X} | Kick:{}",
                        self.amiga_model_label,
                        self.amiga_region_label,
                        self.amiga_ram_label,
                        am.cpu().pc() & 0x00FF_FFFF,
                        am.cpu().sr(),
                        if b.using_byo_kickstart { "BYO" } else { "HLE" },
                    );
                    let chip_sum = format!(
                        "{}x{} BPLCON0:${:04X} DMA:${:04X} Deint:{}",
                        v.active_width,
                        v.active_height,
                        v.bplcon0,
                        b.dmacon,
                        if self.amiga_deinterlace_bob {
                            "Bob"
                        } else {
                            "Weave"
                        },
                    );
                    let paula_sum = format!(
                        "Paula 4Ch | Flt:{}(LED:{}) Sep:{}% Pad:{}",
                        self.amiga_audio_filter_label,
                        if b.audio.led_filter_hw_on {
                            "ON"
                        } else {
                            "OFF"
                        },
                        c.stereo_separation,
                        if c.cd32_pad { "CD32" } else { "2B" },
                    );
                    let sto_sum = format!(
                        "DF0:{} DF1:{} Trb:{} | CoW:{}blk({}B)",
                        if b.floppy.drives[0].is_mounted() {
                            "MNT"
                        } else {
                            "-"
                        },
                        if b.floppy.drives[1].is_mounted() {
                            "MNT"
                        } else {
                            "-"
                        },
                        if c.floppy_turbo { "ON" } else { "OFF" },
                        cow.dirty_blocks,
                        cow.total_overlay_bytes,
                    );
                    (
                        Some(cpu_sum),
                        Some(chip_sum),
                        Some(paula_sum),
                        Some(sto_sum),
                    )
                })
                .unwrap_or((None, None, None, None));
        #[cfg(not(feature = "sys-amiga"))]
        let (amiga_cpu_summary, amiga_chipset_summary, amiga_paula_summary, amiga_storage_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None, None);

        #[cfg(feature = "sys-coleco")]
        let (coleco_vdp_summary, coleco_audio_summary, coleco_io_summary) = self
            .machine
            .as_any()
            .downcast_ref::<ColecoMachine>()
            .map(|c| {
                let cfg = c.config();
                self.coleco_region_label = if cfg.region == ColecoRegion::Pal {
                    String::from("PAL")
                } else {
                    String::from("NTSC")
                };
                self.coleco_sgm = cfg.sgm;
                self.coleco_sprite_limit = cfg.sprite_limit;
                self.coleco_overscan_border = cfg.overscan_border;
                self.coleco_controller_label = String::from(cfg.controller.slug());
                self.coleco_byo_bios = c.bus().byo_bios_active();

                let b = c.bus();
                let (w, h) = cfg.display_dimensions();
                let vdp_sum = format!(
                    "TMS9918A {} ({w}x{h}) SL:{:03} ST:${:02X} SprLim:{}",
                    b.vdp.mode().name(),
                    b.vdp.scanline,
                    b.vdp.peek_status(),
                    if cfg.sprite_limit { "4/ln" } else { "OFF" },
                );
                let aud_sum = format!(
                    "SN76489 + SGM:{} (AY:{} 24K:{}) | BIOS:{}",
                    if cfg.sgm { "ON" } else { "OFF" },
                    if cfg.sgm { "ON" } else { "OFF" },
                    if b.sgm_ram_24k_enabled { "ON" } else { "OFF" },
                    if self.coleco_byo_bios { "BYO" } else { "HLE" },
                );
                let bank_info = b
                    .cart
                    .as_ref()
                    .map(|cart| {
                        format!(
                            "Bank:{}/{} Save:{}",
                            cart.fixed_bank,
                            cart.upper_bank,
                            if cart.is_persistent_dirty() {
                                "DIRTY"
                            } else {
                                "CLN"
                            }
                        )
                    })
                    .unwrap_or_else(|| String::from("NoCart"));
                let io_sum = format!("Ctrl:{} | {bank_info}", cfg.controller.slug());
                (Some(vdp_sum), Some(aud_sum), Some(io_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-coleco"))]
        let (coleco_vdp_summary, coleco_audio_summary, coleco_io_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-atari")]
        let (atari_video_summary, atari_audio_summary, atari_io_summary) = self
            .machine
            .as_any()
            .downcast_ref::<AtariMachine>()
            .map(|a| {
                let cfg = a.config();
                self.atari_is_7800 = a.active_hardware() == ActiveAtariHardware::Atari7800;
                self.atari_model_label = if self.atari_is_7800 {
                    String::from("7800")
                } else {
                    String::from("2600")
                };
                self.atari_region_label = if cfg.region == AtariRegion::Pal {
                    String::from("PAL")
                } else {
                    String::from("NTSC")
                };
                self.atari_phosphor_blend = cfg.phosphor_blend;
                self.atari_artifact_colors = cfg.artifact_colors;
                self.atari_controller_label = String::from(cfg.controller.slug());
                self.atari_pokey_label = String::from(cfg.pokey.slug());
                self.atari_hsc_enabled = cfg.hsc_enabled;

                let b = a.bus();
                let vid_sum = if self.atari_is_7800 {
                    let (w, h) = b.maria.active_dimensions();
                    format!(
                        "MARIA {w}x{h} SL:{:03} DLL:${:04X} DMA:{}cyc Art:{}",
                        b.maria.scanline,
                        b.maria.dll_ptr,
                        b.maria.total_frame_dma_cycles,
                        if cfg.artifact_colors { "ON" } else { "OFF" },
                    )
                } else {
                    format!(
                        "TIA 160x{} SL:{:03} CLK:{:03} BK:${:02X} Phos:{}",
                        b.tia.presented_height,
                        b.tia.scanline,
                        b.tia.horiz_clock,
                        b.tia.colubk,
                        if cfg.phosphor_blend { "ON" } else { "OFF" },
                    )
                };
                let aud_sum = format!(
                    "TIA V0:{} V1:{} | POKEY:${:04X} | RIOT INTIM:${:02X}",
                    b.tia.audio_ch[0].audv,
                    b.tia.audio_ch[1].audv,
                    b.effective_pokey_addr(),
                    b.riot.timer,
                );
                let io_sum = format!(
                    "Ctrl:{} SWCHB:${:02X} | HSC:{} BIOS:{}",
                    cfg.controller.slug(),
                    b.riot.effective_swchb(),
                    if cfg.hsc_enabled { "ON" } else { "OFF" },
                    if b.byo_bios.is_some() {
                        "BYO"
                    } else {
                        "DIRECT"
                    },
                );
                (Some(vid_sum), Some(aud_sum), Some(io_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-atari"))]
        let (atari_video_summary, atari_audio_summary, atari_io_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        #[cfg(feature = "sys-lynx")]
        let (lynx_suzy_summary, lynx_mikey_summary, lynx_audio_summary) = self
            .machine
            .as_any()
            .downcast_ref::<LynxMachine>()
            .map(|l| {
                let cfg = l.config();
                let eff = l.effective_orientation();
                self.lynx_model_label = if cfg.model == LynxModel::Lynx1 {
                    String::from("Lynx1")
                } else {
                    String::from("Lynx2")
                };
                self.lynx_orientation_label = String::from(eff.as_str());
                self.lynx_is_vertical = eff.is_vertical();
                self.lynx_auto_rotate_controls = cfg.auto_rotate_controls;
                self.lynx_lcd_cc = cfg.lcd_color_correction;
                self.lynx_lcd_grid = cfg.lcd_grid;
                self.lynx_byo_boot = l.bus().byo_boot_active();

                let b = l.bus();
                let (w, h) = eff.dimensions();
                let suzy_sum = format!(
                    "Suzy SCB:{} px:{} DMA:{}cyc | VID:${:04X} MAPCTL:${:02X}",
                    b.suzy.last_burst.scbs_processed,
                    b.suzy.last_burst.pixels_drawn,
                    b.suzy.last_burst.dma_cycles,
                    b.suzy.vidbas,
                    b.mapctl,
                );
                let mikey_sum = format!(
                    "LCD {w}x{h} ({}) Rot:{} CC:{} Grid:{} | T0:{:02X} T2:{:02X}",
                    eff.as_str(),
                    if cfg.auto_rotate_controls {
                        "Auto"
                    } else {
                        "Raw"
                    },
                    if cfg.lcd_color_correction {
                        "ON"
                    } else {
                        "OFF"
                    },
                    if cfg.lcd_grid { "ON" } else { "OFF" },
                    b.mikey.timers[0].count,
                    b.mikey.timers[2].count,
                );
                let aud_sum = format!(
                    "{} ({}) MPAN:${:02X} MSTEREO:${:02X} | Boot:{}",
                    self.lynx_model_label,
                    if cfg.model.is_stereo() {
                        "Stereo"
                    } else {
                        "Mono"
                    },
                    b.mikey.audio.mpan,
                    b.mikey.audio.mstereo,
                    if self.lynx_byo_boot { "BYO" } else { "HLE" },
                );
                (Some(suzy_sum), Some(mikey_sum), Some(aud_sum))
            })
            .unwrap_or((None, None, None));
        #[cfg(not(feature = "sys-lynx"))]
        let (lynx_suzy_summary, lynx_mikey_summary, lynx_audio_summary): (
            Option<String>,
            Option<String>,
            Option<String>,
        ) = (None, None, None);

        let Some(insp) = self.machine.inspector() else {
            return;
        };
        let cpu_count = insp.cpu_count().max(1);
        if self.selected_cpu_id >= cpu_count {
            self.selected_cpu_id = 0;
        }
        let regs = insp.read_registers(self.selected_cpu_id);
        let pc16 = regs
            .iter()
            .find(|r| {
                r.name.eq_ignore_ascii_case("PC")
                    || r.name.eq_ignore_ascii_case("EIP")
                    || r.name.eq_ignore_ascii_case("IP")
                    || r.name.eq_ignore_ascii_case("SP_PC")
            })
            .map(|r| r.value)
            .unwrap_or(0);
        let pc = if let Some(pbr) = regs.iter().find(|r| r.name.eq_ignore_ascii_case("PBR")) {
            ((pbr.value & 0xFF) << 16) | (pc16 & 0xFFFF)
        } else {
            pc16
        };
        let disasm = insp.disassemble(self.selected_cpu_id, pc, 18);
        let breakpoints = insp.list_breakpoints();
        let regions = insp.memory_regions().to_vec();

        let spc_registers = if system == SystemId::Snes && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let arm7_registers = if system == SystemId::Nds && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let sub_z80_registers = if system == SystemId::Pc88 && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let md_z80_registers = if system == SystemId::Md && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let n64_rsp_registers = if system == SystemId::N64 && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let dc_arm7_registers = if system == SystemId::Dc && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let saturn_slave_registers = if system == SystemId::Saturn && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let saturn_dsp_registers = if system == SystemId::Saturn && cpu_count >= 3 {
            insp.read_registers(2)
        } else {
            Vec::new()
        };
        let saturn_m68k_registers = if system == SystemId::Saturn && cpu_count >= 4 {
            insp.read_registers(3)
        } else {
            Vec::new()
        };
        let sega32x_z80_registers = if system == SystemId::Sega32x && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let sega32x_msh2_registers = if system == SystemId::Sega32x && cpu_count >= 3 {
            insp.read_registers(2)
        } else {
            Vec::new()
        };
        let sega32x_ssh2_registers = if system == SystemId::Sega32x && cpu_count >= 4 {
            insp.read_registers(3)
        } else {
            Vec::new()
        };
        let neogeo_z80_registers = if system == SystemId::NeoGeo && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let cps_z80_registers = if system == SystemId::Cps && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let ngp_z80_registers = if system == SystemId::Ngp && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let mcd_sub68k_registers = if system == SystemId::Mcd && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let mcd_z80_registers = if system == SystemId::Mcd && cpu_count >= 3 {
            insp.read_registers(2)
        } else {
            Vec::new()
        };
        let c64_1541_registers = if system == SystemId::C64 && cpu_count >= 2 {
            insp.read_registers(1)
        } else {
            Vec::new()
        };
        let coproc_registers = if system == SystemId::Snes && cpu_count >= 3 {
            insp.read_registers(2)
        } else {
            Vec::new()
        };

        let cpu_label = match (system, self.selected_cpu_id) {
            (SystemId::Pc88, 0) => String::from("Main Z80"),
            (SystemId::Pc88, 1) => String::from("Sub Z80 (FDD)"),
            (SystemId::Md, 0) => String::from("M68000"),
            (SystemId::Md, 1) => String::from("Z80 (Sound)"),
            (SystemId::Sms, _) => String::from("Z80"),
            (SystemId::X68k, _) => {
                if self.x68k_is_030 {
                    String::from("MC68030+FPU")
                } else {
                    String::from("MC68000")
                }
            }
            (SystemId::Psx, _) => String::from("MIPS R3000A"),
            (SystemId::Psp, _) => String::from("Allegrex MIPS32"),
            (SystemId::Nds, 0) => String::from("ARM946E-S"),
            (SystemId::Nds, 1) => String::from("ARM7TDMI"),
            (SystemId::Gba, _) => String::from("ARM7TDMI"),
            (SystemId::Gb, _) => String::from("SM83"),
            (SystemId::Snes, 0) => String::from("65C816"),
            (SystemId::Snes, 1) => String::from("SPC700"),
            (SystemId::Snes, 2) => coproc_name
                .clone()
                .unwrap_or_else(|| String::from("Coproc")),
            (SystemId::Msx, _) => String::from("Z80"),
            (SystemId::Nes, _) => String::from("6502"),
            (SystemId::Pce, _) => String::from("HuC6280"),
            (SystemId::Pc98, _) => String::from(pc98_cpu_name.unwrap_or("x86")),
            (SystemId::N64, 0) => String::from("VR4300i MIPS64"),
            (SystemId::N64, 1) => String::from("RCP RSP"),
            (SystemId::Dc, 0) => String::from("SH-4 (200 MHz)"),
            (SystemId::Dc, 1) => String::from("ARM7DI (AICA)"),
            (SystemId::Saturn, 0) => String::from("Master SH-2"),
            (SystemId::Saturn, 1) => String::from("Slave SH-2"),
            (SystemId::Saturn, 2) => String::from("SCU DSP"),
            (SystemId::Saturn, 3) => String::from("68EC000 (SCSP)"),
            (SystemId::Sega32x, 0) => String::from("M68000"),
            (SystemId::Sega32x, 1) => String::from("Z80 (Sound)"),
            (SystemId::Sega32x, 2) => String::from("Master SH-2"),
            (SystemId::Sega32x, 3) => String::from("Slave SH-2"),
            (SystemId::NeoGeo, 0) => String::from("M68000"),
            (SystemId::NeoGeo, 1) => String::from("Z80 (Sound)"),
            (SystemId::Cps, 0) => String::from("M68000"),
            (SystemId::Cps, 1) => String::from("Z80 (Sound)"),
            (SystemId::Ws, _) => String::from("V30MZ"),
            (SystemId::Ngp, 0) => String::from("TLCS-900/H"),
            (SystemId::Ngp, 1) => String::from("Z80A (Sound)"),
            (SystemId::Vb, _) => String::from("NEC V810"),
            (SystemId::Dos, _) => {
                #[cfg(feature = "sys-dos")]
                {
                    match self.dos_profile_label.as_str() {
                        "PCXT8086" => String::from("8086 (4.77 MHz)"),
                        "PCAT286" => String::from("80286 (12 MHz)"),
                        _ => String::from("80386DX+387"),
                    }
                }
                #[cfg(not(feature = "sys-dos"))]
                {
                    String::from("x86 CPU")
                }
            }
            (SystemId::FmTowns, _) => String::from("80386DX+387"),
            (SystemId::Mcd, 0) => String::from("Main M68000"),
            (SystemId::Mcd, 1) => String::from("Sub M68000"),
            (SystemId::Mcd, 2) => String::from("Z80 (Sound)"),
            (SystemId::C64, 0) => String::from("MOS 6510"),
            (SystemId::C64, 1) => String::from("1541 6502"),
            (SystemId::Amiga, _) => {
                if self.amiga_is_a1200 {
                    String::from("MC68020 (AGA)")
                } else {
                    String::from("MC68000 (OCS)")
                }
            }
            (SystemId::Coleco, _) => String::from("Z80A (Coleco)"),
            (SystemId::Atari, _) => {
                if self.atari_is_7800 {
                    String::from("6502C SALLY (7800)")
                } else {
                    String::from("MOS 6507 (2600)")
                }
            }
            (SystemId::Lynx, _) => String::from("WDC 65SC02 (Lynx)"),
            _ => format!("CPU{}", self.selected_cpu_id),
        };

        if self.selected_region_idx >= regions.len() {
            self.selected_region_idx = 0;
        }
        let mut memory_slice = vec![0u8; 256];
        if let Some(region) = regions.get(self.selected_region_idx) {
            let max_off = region.size.saturating_sub(16);
            if self.mem_scroll_offset > max_off {
                self.mem_scroll_offset = max_off & !0xF;
            }
            let n = insp.read_memory(region.id, self.mem_scroll_offset, &mut memory_slice);
            memory_slice.truncate(n);
        } else {
            memory_slice.clear();
        }

        let video = insp.inspect_video_state();

        self.inspector_cache = InspectorCache {
            cpu_count,
            selected_cpu_id: self.selected_cpu_id,
            cpu_label,
            registers: regs,
            spc_registers,
            arm7_registers,
            sub_z80_registers,
            md_z80_registers,
            n64_rsp_registers,
            dc_arm7_registers,
            saturn_slave_registers,
            saturn_dsp_registers,
            saturn_m68k_registers,
            sega32x_z80_registers,
            sega32x_msh2_registers,
            sega32x_ssh2_registers,
            neogeo_z80_registers,
            cps_z80_registers,
            ngp_z80_registers,
            mcd_sub68k_registers,
            mcd_z80_registers,
            c64_1541_registers,
            coproc_name,
            coproc_registers,
            pc,
            disassembly: disasm,
            breakpoints,
            regions,
            memory_slice,
            video,
            psp_module_summary,
            psp_ram_blocks,
            psx_vram_summary,
            psx_spu_summary,
            psx_cdrom_summary,
            psx_sio_summary,
            pce_vdc_summary,
            pce_psg_summary,
            pce_cdrom_summary,
            pc88_video_summary,
            pc88_audio_summary,
            pc88_storage_summary,
            md_vdp_summary,
            md_audio_summary,
            sms_vdp_summary,
            sms_audio_summary,
            x68k_video_summary,
            x68k_audio_summary,
            x68k_storage_summary,
            pc98_video_summary,
            pc98_audio_summary,
            pc98_storage_summary,
            n64_cpu_summary,
            n64_rcp_summary,
            n64_vi_ai_summary,
            n64_io_summary,
            dc_cpu_summary,
            dc_pvr2_summary,
            dc_aica_gdrom_summary,
            dc_maple_vmu_summary,
            saturn_cpu_summary,
            saturn_vdp1_summary,
            saturn_vdp2_summary,
            saturn_scsp_cd_summary,
            sega32x_cpu_summary,
            sega32x_mars_comm_summary,
            sega32x_vdp_summary,
            sega32x_audio_summary,
            neogeo_cpu_summary,
            neogeo_lspc2_summary,
            neogeo_audio_summary,
            cps_cpu_summary,
            cps_ppu_summary,
            cps_audio_summary,
            ws_cpu_summary,
            ws_ppu_summary,
            ws_audio_summary,
            ngp_cpu_summary,
            ngp_ppu_summary,
            ngp_audio_summary,
            vb_cpu_summary,
            vb_vip_summary,
            vb_vsu_summary,
            dos_cpu_summary,
            dos_video_summary,
            dos_audio_summary,
            dos_storage_summary,
            fmtowns_cpu_summary,
            fmtowns_video_summary,
            fmtowns_audio_summary,
            fmtowns_storage_summary,
            mcd_cpu_summary,
            mcd_asic_summary,
            mcd_audio_summary,
            mcd_storage_summary,
            c64_cpu_summary,
            c64_vic_summary,
            c64_sid_summary,
            c64_storage_summary,
            amiga_cpu_summary,
            amiga_chipset_summary,
            amiga_paula_summary,
            amiga_storage_summary,
            coleco_vdp_summary,
            coleco_audio_summary,
            coleco_io_summary,
            atari_video_summary,
            atari_audio_summary,
            atari_io_summary,
            lynx_suzy_summary,
            lynx_mikey_summary,
            lynx_audio_summary,
        };
    }

    /// Advances emulation by 1 frame (or multiple frames if `fast_forward` is enabled).
    pub fn step_frame(&mut self) -> Result<(), CliError> {
        let frames_to_run = if self.fast_forward { 4 } else { 1 };
        let t0 = Instant::now();

        for i in 0..frames_to_run {
            let input = self.build_frame_input();
            if self.cheats.table().has_active_cheats() {
                self.machine.sync_cheats(self.cheats.table());
                if self.machine.descriptor().id == SystemId::Psp {
                    if let Some(insp) = self.machine.inspector() {
                        self.cheats.apply_frame_to_inspector(insp);
                    }
                }
            }

            let present = i + 1 == frames_to_run;
            self.framebuffer.begin_frame();
            if let Some(gpu) = self.gpu_commands.as_mut() {
                gpu.clear();
            }
            let mut ctx = FrameContext::new(&input, &mut self.framebuffer, &mut self.audio)
                .with_present_video(present);
            if let Some(gpu) = self.gpu_commands.as_mut() {
                ctx = ctx.with_gpu_commands(gpu);
            }
            let stats = self.machine.run_frame(&mut ctx)?;
            if self.machine.descriptor().id == SystemId::Gb {
                self.gb_rumble_active = stats.rumble[0][0] > 0 || stats.rumble[0][1] > 0;
            }
            if self.machine.descriptor().id == SystemId::Psx {
                self.psx_rumble_active = stats.rumble[0][0] > 0 || stats.rumble[0][1] > 0;
            }
            if self.machine.descriptor().id == SystemId::N64 {
                let mut rmask = 0u8;
                for (p, motor) in stats.rumble.iter().enumerate() {
                    if motor[0] > 0 || motor[1] > 0 {
                        rmask |= 1u8 << p;
                    }
                }
                self.n64_rumble_mask = rmask;
            }
            if self.machine.descriptor().id == SystemId::Dc {
                let mut rmask = 0u8;
                for (p, motor) in stats.rumble.iter().enumerate() {
                    if motor[0] > 0 || motor[1] > 0 {
                        rmask |= 1u8 << p;
                    }
                }
                self.dc_rumble_mask = rmask;
            }
            self.total_frames = self.total_frames.saturating_add(1);

            if let Some(mov) = self.recording_movie.as_mut() {
                mov.push_frame(input);
            }
            let _ = self
                .rewind
                .record_machine_frame(&mut *self.machine, self.total_frames, input);
        }

        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (frames_to_run as f64);
        if self.frame_times_ms.len() >= 60 {
            self.frame_times_ms.pop_front();
        }
        self.frame_times_ms.push_back(ms);
        self.decay_button_holds();
        self.refresh_inspector_cache();
        Ok(())
    }

    /// Executes a single CPU instruction (debugger step-in).
    pub fn step_instruction(&mut self) -> Result<(), CliError> {
        self.running = false;
        let input = self.current_input;
        let mut ctx = FrameContext::new(&input, &mut self.framebuffer, &mut self.audio)
            .with_present_video(true);
        if let Some(gpu) = self.gpu_commands.as_mut() {
            ctx = ctx.with_gpu_commands(gpu);
        }
        let st = self.machine.step_instruction(&mut ctx, None)?;
        self.refresh_inspector_cache();
        let sys = self.machine.descriptor().id;
        let addr_w = if matches!(
            sys,
            SystemId::Nds
                | SystemId::Gba
                | SystemId::Psp
                | SystemId::Psx
                | SystemId::Pc98
                | SystemId::N64
                | SystemId::Dc
                | SystemId::Saturn
                | SystemId::Vb
                | SystemId::Dos
                | SystemId::FmTowns
        ) || (sys == SystemId::Sega32x && matches!(self.selected_cpu_id, 2 | 3))
            || (sys == SystemId::X68k && self.x68k_is_030)
            || (sys == SystemId::Amiga && self.amiga_is_a1200)
        {
            8
        } else if (matches!(
            sys,
            SystemId::Snes
                | SystemId::Md
                | SystemId::Sega32x
                | SystemId::NeoGeo
                | SystemId::Cps
                | SystemId::Ngp
        ) && self.selected_cpu_id != 1)
            || (sys == SystemId::Mcd && matches!(self.selected_cpu_id, 0 | 1))
            || sys == SystemId::X68k
            || sys == SystemId::Amiga
        {
            6
        } else {
            4
        };
        self.status_message = format!(
            "Stepped 1 instr (PC=${:0addr_w$X}, cyc={}, bp={:?})",
            self.inspector_cache.pc, st.cycles_executed, st.hit_breakpoint
        );
        Ok(())
    }

    /// Saves current machine state into `save_slots[active_slot]`.
    pub fn save_active_slot(&mut self) {
        match save_machine_state(&*self.machine, 1, true) {
            Ok(bytes) => {
                let len = bytes.len();
                self.save_slots[self.active_slot] = Some(bytes);
                self.status_message =
                    format!("Saved state to slot {} ({len} bytes)", self.active_slot);
            }
            Err(err) => {
                self.status_message = format!("SaveState error: {err}");
            }
        }
    }

    /// Loads machine state from `save_slots[active_slot]`.
    pub fn load_active_slot(&mut self) {
        let Some(bytes) = self.save_slots[self.active_slot].clone() else {
            self.status_message = format!("Slot {} is empty", self.active_slot);
            return;
        };
        match load_machine_state(
            &mut *self.machine,
            &bytes,
            1,
            SchemaPolicy::StrictExact,
            false,
        ) {
            Ok(_) => {
                self.refresh_inspector_cache();
                self.status_message = format!("Loaded state from slot {}", self.active_slot);
            }
            Err(err) => {
                self.status_message = format!("LoadState error: {err}");
            }
        }
    }

    /// Rewinds by `count` frames using `RewindBuffer`.
    pub fn rewind_step(&mut self, count: usize) {
        match self
            .rewind
            .rewind_frames(count, &mut *self.machine, &mut self.framebuffer)
        {
            Ok(frame) => {
                self.total_frames = frame;
                self.refresh_inspector_cache();
                let st = self.rewind.stats();
                self.status_message = format!(
                    "Rewound to frame {frame} ({} frames buffered, {} KiB)",
                    st.total_frames_rewindable,
                    st.memory_usage_bytes / 1024
                );
            }
            Err(err) => {
                self.status_message = format!("Rewind: {err}");
            }
        }
    }

    /// Starts or stops `.wmov` movie recording (saving file automatically on stop).
    pub fn toggle_movie_recording(&mut self) {
        if let Some(movie) = self.recording_movie.take() {
            let sys = movie.header.system_id.as_str();
            let filename = format!("wasmulator-{sys}-f{}.wmov", self.total_frames);
            let out_path = self.recording_output_dir.join(&filename);
            match save_movie_file(&out_path, &movie) {
                Ok(()) => {
                    self.status_message = format!(
                        "Saved WMOV '{}' ({} frames)",
                        out_path.display(),
                        movie.total_frames()
                    );
                }
                Err(err) => {
                    self.status_message = format!("Failed to save WMOV: {err}");
                }
            }
        } else {
            let sys = self.machine.descriptor().id;
            let mut movie = WmovMovie::new(sys, self.machine.media_fingerprint());
            movie.set_cheat_hash(self.cheats.active_table_hash());
            if self.total_frames > 0 {
                if let Ok(state) = save_machine_state(&*self.machine, 1, true) {
                    movie.set_initial_state(state);
                }
            }
            self.recording_movie = Some(movie);
            self.status_message = String::from("Started .wmov recording (press F10 to stop/save)");
        }
    }

    /// Toggles an execute breakpoint at the current CPU PC.
    pub fn toggle_breakpoint_at_pc(&mut self) {
        let cpu_id = self.selected_cpu_id;
        let pc = self.inspector_cache.pc;
        let sys = self.machine.descriptor().id;
        let addr_w = if matches!(
            sys,
            SystemId::Nds
                | SystemId::Gba
                | SystemId::Psp
                | SystemId::Psx
                | SystemId::Pc98
                | SystemId::N64
                | SystemId::Dc
                | SystemId::Saturn
                | SystemId::Vb
                | SystemId::Dos
                | SystemId::FmTowns
        ) || (sys == SystemId::Sega32x && matches!(cpu_id, 2 | 3))
            || (sys == SystemId::X68k && self.x68k_is_030)
            || (sys == SystemId::Amiga && self.amiga_is_a1200)
        {
            8
        } else if (matches!(
            sys,
            SystemId::Snes
                | SystemId::Md
                | SystemId::Sega32x
                | SystemId::NeoGeo
                | SystemId::Cps
                | SystemId::Ngp
        ) && cpu_id != 1)
            || (sys == SystemId::Mcd && matches!(cpu_id, 0 | 1))
            || sys == SystemId::X68k
            || sys == SystemId::Amiga
        {
            6
        } else {
            4
        };
        let existing_id = self
            .inspector_cache
            .breakpoints
            .iter()
            .find(|bp| bp.cpu_id == cpu_id && bp.addr == pc && bp.kind == BreakpointKind::Execute)
            .map(|bp| bp.id);
        if let Some(insp) = self.machine.inspector() {
            if let Some(id) = existing_id {
                insp.clear_breakpoint(id);
                self.status_message = format!("Cleared breakpoint #{id} at ${pc:0addr_w$X}");
            } else {
                let id = insp.set_breakpoint(cpu_id, pc, BreakpointKind::Execute);
                self.status_message = format!("Set breakpoint #{id} at ${pc:0addr_w$X}");
            }
        }
        self.refresh_inspector_cache();
    }

    /// Cycles the active CPU view in Panel 2 (`65C816 -> SPC700 -> Active Coprocessor` on SNES).
    pub fn cycle_cpu_view(&mut self) {
        let count = self.inspector_cache.cpu_count.max(1);
        if count <= 1 {
            self.status_message = String::from("Single-CPU system (no secondary processor)");
            return;
        }
        self.selected_cpu_id = (self.selected_cpu_id + 1) % count;
        self.refresh_inspector_cache();
        self.status_message = format!(
            "CPU View: {} ({}/{})",
            self.inspector_cache.cpu_label,
            self.selected_cpu_id + 1,
            count
        );
    }

    /// Toggles an individual SNES PPU background/sprite debug visibility layer (`BG1..BG4`/`OBJ`).
    pub fn toggle_snes_layer(&mut self, bit: u8) {
        #[cfg(feature = "sys-snes")]
        {
            let Some(snes) = self.machine.as_any_mut().downcast_mut::<SnesMachine>() else {
                self.status_message =
                    String::from("BG/OBJ layer toggles are only available on SNES");
                return;
            };
            let next = snes.ppu_layer_mask() ^ bit;
            snes.set_ppu_layer_mask(next);
            self.snes_layer_mask = next;
            let label = match bit {
                snes_layer_mask::BG1 => "BG1",
                snes_layer_mask::BG2 => "BG2",
                snes_layer_mask::BG3 => "BG3",
                snes_layer_mask::BG4 => "BG4",
                snes_layer_mask::OBJ => "OBJ",
                _ => "Layer",
            };
            let state = if (next & bit) != 0 { "ON" } else { "OFF" };
            self.refresh_inspector_cache();
            self.status_message = format!("SNES {label} {state} (mask=0x{next:02X})");
        }
        #[cfg(not(feature = "sys-snes"))]
        {
            let _ = bit;
            self.status_message = String::from("BG/OBJ layer toggles are only available on SNES");
        }
    }

    /// Toggles SNES Mouse emulation mode (`Arrows`/`z`/`x` + terminal mouse -> SNES Mouse port).
    pub fn toggle_snes_mouse_mode(&mut self) {
        if !self.has_snes_mouse {
            self.status_message = String::from("SNES Mouse mode is only available on SNES");
            return;
        }
        self.snes_mouse_mode = !self.snes_mouse_mode;
        self.mouse_delta_x = 0;
        self.mouse_delta_y = 0;
        self.mouse_button_hold = [0; 3];
        self.last_mouse_pos = None;
        #[cfg(feature = "sys-snes")]
        if let Some(snes) = self.machine.as_any_mut().downcast_mut::<SnesMachine>() {
            if self.snes_mouse_mode {
                snes.set_mouse_port(Some(self.snes_mouse_port));
            } else {
                snes.set_mouse_port(None);
            }
        }
        self.status_message = if self.snes_mouse_mode {
            format!(
                "SNES Mouse ON (Port {} — Arrows=Move, z=LClick, x=RClick, F11=Port)",
                self.snes_mouse_port + 1
            )
        } else {
            String::from("SNES Mouse OFF (12-button Gamepad active)")
        };
    }

    /// Switches SNES Mouse between Controller Port 1 (`0`) and Port 2 (`1`).
    pub fn toggle_snes_mouse_port(&mut self) {
        if !self.has_snes_mouse {
            return;
        }
        self.snes_mouse_port = if self.snes_mouse_port == 0 { 1 } else { 0 };
        #[cfg(feature = "sys-snes")]
        if self.snes_mouse_mode {
            if let Some(snes) = self.machine.as_any_mut().downcast_mut::<SnesMachine>() {
                snes.set_mouse_port(Some(self.snes_mouse_port));
            }
        }
        self.status_message = format!("SNES Mouse Port -> Port {}", self.snes_mouse_port + 1);
    }

    /// Toggles an individual NDS 2D Engine A (Main) or Engine B (Sub) BG0..BG3/OBJ debug layer.
    pub fn toggle_nds_layer(&mut self, engine_b: bool, bit: u8) {
        #[cfg(feature = "sys-nds")]
        {
            let Some(nds) = self.machine.as_any_mut().downcast_mut::<NdsMachine>() else {
                self.status_message =
                    String::from("NDS BG/OBJ layer toggles are only available on NDS");
                return;
            };
            let next = nds.ppu_layer_mask(engine_b) ^ bit;
            nds.set_ppu_layer_mask(engine_b, next);
            if engine_b {
                self.nds_layer_mask_b = next;
            } else {
                self.nds_layer_mask_a = next;
            }
            let eng = if engine_b { "Sub" } else { "Main" };
            let label = match bit {
                nds_layer_mask::BG0 => "BG0",
                nds_layer_mask::BG1 => "BG1",
                nds_layer_mask::BG2 => "BG2",
                nds_layer_mask::BG3 => "BG3",
                nds_layer_mask::OBJ => "OBJ",
                _ => "Layer",
            };
            let state = if (next & bit) != 0 { "ON" } else { "OFF" };
            self.refresh_inspector_cache();
            self.status_message = format!("NDS {eng} {label} {state} (mask=0x{next:02X})");
        }
        #[cfg(not(feature = "sys-nds"))]
        {
            let _ = (engine_b, bit);
            self.status_message =
                String::from("NDS BG/OBJ layer toggles are only available on NDS");
        }
    }

    /// Toggles an individual GBA PPU background/sprite debug visibility layer (`BG0..BG3`/`OBJ`).
    pub fn toggle_gba_layer(&mut self, bit: u8) {
        #[cfg(feature = "sys-gba")]
        {
            let Some(gba) = self.machine.as_any_mut().downcast_mut::<GbaMachine>() else {
                self.status_message =
                    String::from("GBA BG/OBJ layer toggles are only available on GBA");
                return;
            };
            let next = gba.bus().ppu.debug_layer_mask() ^ bit;
            gba.set_ppu_layer_mask(next);
            self.gba_layer_mask = next;
            let label = match bit {
                gba_layer_mask::BG0 => "BG0",
                gba_layer_mask::BG1 => "BG1",
                gba_layer_mask::BG2 => "BG2",
                gba_layer_mask::BG3 => "BG3",
                gba_layer_mask::OBJ => "OBJ",
                _ => "Layer",
            };
            let state = if (next & bit) != 0 { "ON" } else { "OFF" };
            self.refresh_inspector_cache();
            self.status_message = format!("GBA {label} {state} (mask=0x{next:02X})");
        }
        #[cfg(not(feature = "sys-gba"))]
        {
            let _ = bit;
            self.status_message =
                String::from("GBA BG/OBJ layer toggles are only available on GBA");
        }
    }

    /// Toggles GBA reflective LCD color/gamma correction LUT live inside the PPU.
    pub fn toggle_gba_lcd_color_correction(&mut self) {
        #[cfg(feature = "sys-gba")]
        {
            let Some(gba) = self.machine.as_any_mut().downcast_mut::<GbaMachine>() else {
                return;
            };
            let next = !gba.video_options().lcd_color_correction;
            gba.set_lcd_color_correction(next);
            self.gba_lcd_color_correction = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("GBA LCD Color Correction ON")
            } else {
                String::from("GBA LCD Color Correction OFF (Raw RGB555)")
            };
        }
    }

    /// Toggles CGB reflective TFT LCD color correction live inside `GbMachine`.
    pub fn toggle_gb_color_correction(&mut self) {
        #[cfg(feature = "sys-gb")]
        {
            let Some(gb) = self.machine.as_any_mut().downcast_mut::<GbMachine>() else {
                return;
            };
            let next = !gb.config().color_correction;
            gb.set_color_correction(next);
            self.gb_color_correction = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("GBC LCD Color Correction ON")
            } else {
                String::from("GBC LCD Color Correction OFF (Raw RGB555)")
            };
        }
    }

    /// Cycles the active DMG 4-shade palette preset (`Classic Olive -> Pocket Gray -> Grayscale`).
    pub fn cycle_gb_dmg_palette(&mut self) {
        #[cfg(feature = "sys-gb")]
        {
            let Some(gb) = self.machine.as_any_mut().downcast_mut::<GbMachine>() else {
                return;
            };
            self.gb_palette_preset = (self.gb_palette_preset + 1) % 3;
            let (preset, label) = match self.gb_palette_preset {
                0 => (GbDmgPalettePreset::ClassicOlive, "Classic Olive"),
                1 => (GbDmgPalettePreset::PocketGray, "Pocket Gray"),
                _ => (GbDmgPalettePreset::Grayscale, "Grayscale"),
            };
            gb.set_dmg_palette_preset(preset);
            self.refresh_inspector_cache();
            self.status_message = format!("GB DMG Palette: {label}");
        }
    }

    /// Toggles NDS dual-screen compositing between Stacked (`256×384`) and Side-by-Side (`512×192`).
    pub fn toggle_nds_screen_layout(&mut self) {
        if self.machine.descriptor().id != SystemId::Nds {
            return;
        }
        self.nds_side_by_side = !self.nds_side_by_side;
        self.status_message = if self.nds_side_by_side {
            String::from("NDS Layout: Side-by-Side (512x192)")
        } else {
            String::from("NDS Layout: Stacked (256x384)")
        };
    }

    /// Toggles NDS Lid Close (`button_bits::LID`); opening the lid triggers hardware Hinge Wake IRQ.
    pub fn toggle_nds_lid(&mut self) {
        if self.machine.descriptor().id != SystemId::Nds {
            return;
        }
        self.nds_lid_closed = !self.nds_lid_closed;
        self.status_message = if self.nds_lid_closed {
            String::from("NDS Lid CLOSED (press 'l' again to open)")
        } else {
            String::from("NDS Lid OPEN")
        };
    }

    /// Toggles synthetic NDS Bottom Screen (Display 1) stylus touch at `(nds_touch_x, nds_touch_y)`.
    pub fn toggle_nds_touch(&mut self) {
        if self.machine.descriptor().id != SystemId::Nds {
            return;
        }
        self.nds_touch_active = !self.nds_touch_active;
        self.status_message = if self.nds_touch_active {
            format!(
                "NDS Touch DOWN at ({}, {}) [Shift+Arrows=Move, t=Release]",
                self.nds_touch_x, self.nds_touch_y
            )
        } else {
            String::from("NDS Touch UP")
        };
    }

    /// Pulses synthetic NDS Microphone Blow (`mic_flags::SYNTHETIC_BLOW`, level 200) for 12 frames.
    pub fn pulse_nds_mic_blow(&mut self) {
        if self.machine.descriptor().id != SystemId::Nds {
            return;
        }
        self.nds_mic_blow_frames = 12;
        self.status_message = String::from("NDS Mic: Synthetic Blow (12f pulse; K=latch)");
    }

    /// Toggles continuous latched synthetic NDS Microphone Blow.
    pub fn toggle_nds_mic_blow_latch(&mut self) {
        if self.machine.descriptor().id != SystemId::Nds {
            return;
        }
        self.nds_mic_blow_latched = !self.nds_mic_blow_latched;
        if !self.nds_mic_blow_latched {
            self.nds_mic_blow_frames = 0;
        }
        self.status_message = if self.nds_mic_blow_latched {
            String::from("NDS Mic: Synthetic Blow LATCHED ON")
        } else {
            String::from("NDS Mic: Synthetic Blow OFF")
        };
    }

    /// Returns `true` when relative terminal mouse input (`pointer_flags::ACTIVE | RELATIVE`,
    /// dx/dy, and LMB/RMB/MMB buttons) is active for the loaded system:
    /// SNES Mouse mode, C64 Commodore 1351 mouse (`c64_mouse_1351`), or Amiga Bus Mouse.
    pub fn relative_mouse_active(&self) -> bool {
        let sys = self.machine.descriptor().id;
        (self.has_snes_mouse && self.snes_mouse_mode)
            || (sys == SystemId::C64 && self.c64_mouse_1351)
            || sys == SystemId::Amiga
    }

    /// Translates terminal mouse motion and L/R/M button events into SNES Mouse, C64 1351 Mouse,
    /// Amiga Bus Mouse, or NDS Touch Screen input.
    pub fn handle_mouse(&mut self, ev: MouseEvent) {
        if self.machine.descriptor().id == SystemId::Nds {
            match ev.kind {
                MouseEventKind::Down(MouseButton::Left)
                | MouseEventKind::Drag(MouseButton::Left) => {
                    if let Some((tx, ty)) = self.map_terminal_to_nds_touch(ev.column, ev.row) {
                        self.nds_touch_x = tx;
                        self.nds_touch_y = ty;
                        self.nds_touch_active = true;
                        self.status_message = format!("NDS Touch ({tx}, {ty})");
                    }
                }
                MouseEventKind::Up(MouseButton::Left) => {
                    self.nds_touch_active = false;
                }
                _ => {}
            }
            return;
        }
        if !self.relative_mouse_active() {
            return;
        }
        match ev.kind {
            MouseEventKind::Moved | MouseEventKind::Drag(_) => {
                if let Some((lx, ly)) = self.last_mouse_pos {
                    let dx = (ev.column as i32 - lx as i32) * 4;
                    let dy = (ev.row as i32 - ly as i32) * 8;
                    self.mouse_delta_x = self
                        .mouse_delta_x
                        .saturating_add(dx.clamp(-127, 127) as i16);
                    self.mouse_delta_y = self
                        .mouse_delta_y
                        .saturating_add(dy.clamp(-127, 127) as i16);
                }
                match ev.kind {
                    MouseEventKind::Drag(MouseButton::Left) => self.mouse_button_hold[0] = 6,
                    MouseEventKind::Drag(MouseButton::Right) => self.mouse_button_hold[1] = 6,
                    MouseEventKind::Drag(MouseButton::Middle) => self.mouse_button_hold[2] = 6,
                    _ => {}
                }
                self.last_mouse_pos = Some((ev.column, ev.row));
            }
            MouseEventKind::Down(MouseButton::Left) => {
                self.mouse_button_hold[0] = 6;
                self.last_mouse_pos = Some((ev.column, ev.row));
            }
            MouseEventKind::Down(MouseButton::Right) => {
                self.mouse_button_hold[1] = 6;
                self.last_mouse_pos = Some((ev.column, ev.row));
            }
            MouseEventKind::Down(MouseButton::Middle) => {
                self.mouse_button_hold[2] = 6;
                self.last_mouse_pos = Some((ev.column, ev.row));
            }
            MouseEventKind::Up(MouseButton::Left) => {
                self.mouse_button_hold[0] = 0;
            }
            MouseEventKind::Up(MouseButton::Right) => {
                self.mouse_button_hold[1] = 0;
            }
            MouseEventKind::Up(MouseButton::Middle) => {
                self.mouse_button_hold[2] = 0;
            }
            _ => {}
        }
    }

    fn map_terminal_to_nds_touch(&self, col: u16, row: u16) -> Option<(i16, i16)> {
        let vp = self.last_viewport_rect?;
        let (comp_w, comp_h) = if self.nds_side_by_side {
            (512u32, 192u32)
        } else {
            (256u32, 384u32)
        };
        let target = if self.protocol == GraphicsProtocol::HalfBlock {
            fit_halfblock_rect(vp, comp_w, comp_h)
        } else {
            vp
        };
        if col < target.x
            || row < target.y
            || col >= target.x.saturating_add(target.width)
            || row >= target.y.saturating_add(target.height)
            || target.width == 0
            || target.height == 0
        {
            return None;
        }
        let rel_x = (col - target.x) as f64 / target.width as f64;
        let rel_y = (row - target.y) as f64 / target.height as f64;
        if self.nds_side_by_side {
            if rel_x < 0.5 {
                return None; // Top screen (left half) is not touch-capable
            }
            let tx = (((rel_x - 0.5) * 2.0) * 255.0).round().clamp(0.0, 255.0) as i16;
            let ty = (rel_y * 191.0).round().clamp(0.0, 191.0) as i16;
            Some((tx, ty))
        } else {
            if rel_y < 0.5 {
                return None; // Top screen (upper half) is not touch-capable
            }
            let tx = (rel_x * 255.0).round().clamp(0.0, 255.0) as i16;
            let ty = (((rel_y - 0.5) * 2.0) * 191.0).round().clamp(0.0, 191.0) as i16;
            Some((tx, ty))
        }
    }

    fn read_selected_region_all(&mut self) -> Vec<u8> {
        let Some(region) = self
            .inspector_cache
            .regions
            .get(self.selected_region_idx)
            .copied()
        else {
            return Vec::new();
        };
        let len = (region.size as usize).min(64 * 1024);
        let mut buf = vec![0u8; len];
        if let Some(insp) = self.machine.inspector() {
            let n = insp.read_memory(region.id, 0, &mut buf);
            buf.truncate(n);
        }
        buf
    }

    /// Runs an interactive RAM search filter (`initial` resets candidates, else narrows them).
    pub fn apply_ram_search(&mut self, filter: SearchFilter, reset: bool) {
        let mem = self.read_selected_region_all();
        if mem.is_empty() {
            self.status_message = String::from("RAM search: no readable memory region");
            return;
        }
        if reset || self.ram_searcher.candidates().is_empty() {
            self.ram_searcher.start(&mem, SearchWidth::U8, Some(filter));
        } else {
            self.ram_searcher.filter(&mem, filter);
        }
        self.status_message = format!(
            "RAM search ({filter:?}): {} candidate(s)",
            self.ram_searcher.candidates().len()
        );
    }

    fn press_gamepad_bit(&mut self, bit_index: usize) {
        if bit_index < self.button_hold_frames.len() {
            self.button_hold_frames[bit_index] = 6;
        }
    }

    /// Pulses an MSX physical keyboard matrix key (plus optional Shift) for 6 frames.
    #[cfg(feature = "sys-msx")]
    pub fn press_msx_key(&mut self, key: MsxKey, shift: bool) {
        let (row, col) = key.matrix_position(self.keyboard_layout);
        if (row as usize) < MSX_KB_ROWS && (col as usize) < MSX_KB_COLS {
            self.key_hold_frames[row as usize][col as usize] = 6;
        }
        if shift {
            let (sr, sc) = MsxKey::Shift.matrix_position(self.keyboard_layout);
            self.key_hold_frames[sr as usize][sc as usize] = 6;
        }
    }

    /// Pulses a PC-8801 hardware keyboard matrix coordinate `(row, col)` for 6 frames.
    #[cfg(feature = "sys-pc88")]
    pub fn press_pc88_matrix(&mut self, row: usize, col: usize) {
        if row < KB_MATRIX_ROWS && col < KB_MATRIX_COLS {
            self.key_hold_frames[row][col] = 6;
        }
    }

    /// Pulses a Sharp X68000 / X68030 MFP USART hardware keyboard scan code (`0x01..=0x73`)
    /// into `InputFrame.keyboard_matrix` (`row = code >> 3`, `col = code & 7`) for 6 frames.
    #[cfg(feature = "sys-x68k")]
    pub fn press_x68k_scancode(&mut self, scancode: u8) {
        let code = scancode & 0x7F;
        if code == 0 || code > 0x73 {
            return;
        }
        let row = usize::from(code >> 3);
        let col = usize::from(code & 7);
        if row < KB_MATRIX_ROWS && col < KB_MATRIX_COLS {
            self.key_hold_frames[row][col] = 6;
        }
    }

    /// Pulses a PC-9801 / PC-9821 hardware keyboard scan code (`0x00..=0x7F`) for 6 frames.
    #[cfg(feature = "sys-pc98")]
    pub fn press_pc98_scancode(&mut self, scancode: u8) {
        let row = usize::from((scancode >> 3) & 0x0F);
        let col = usize::from(scancode & 0x07);
        if row < KB_MATRIX_ROWS && col < KB_MATRIX_COLS {
            self.key_hold_frames[row][col] = 6;
        }
    }

    /// Pulses an IBM PC / MS-DOS AT Set 1 keyboard matrix slot (`0x01..=0x7F`) for 6 frames.
    #[cfg(feature = "sys-dos")]
    pub fn press_dos_slot(&mut self, slot: u8) {
        let s = slot & 0x7F;
        if s == 0 {
            return;
        }
        let row = usize::from((s >> 3) & 0x0F);
        let col = usize::from(s & 0x07);
        if row < KB_MATRIX_ROWS && col < KB_MATRIX_COLS {
            self.key_hold_frames[row][col] = 6;
        }
    }

    /// Pulses a Fujitsu FM Towns keyboard scan code (`0x00..=0x7F`) for 6 frames.
    #[cfg(feature = "sys-fmtowns")]
    pub fn press_fmtowns_scancode(&mut self, scancode: u8) {
        let row = usize::from((scancode >> 3) & 0x0F);
        let col = usize::from(scancode & 0x07);
        if row < KB_MATRIX_ROWS && col < KB_MATRIX_COLS {
            self.key_hold_frames[row][col] = 6;
        }
    }

    /// Pulses a Commodore 64 CIA1 8x8 matrix key `(row, col)` for 6 frames.
    #[cfg(feature = "sys-c64")]
    pub fn press_c64_matrix(&mut self, row: usize, col: usize) {
        if row < KB_MATRIX_ROWS && col < KB_MATRIX_COLS {
            self.key_hold_frames[row][col] = 6;
        }
    }

    /// Pulses the Commodore 64 dedicated RESTORE NMI line (`row=8, col=0` + `system_flags` bit 0).
    #[cfg(feature = "sys-c64")]
    pub fn press_c64_restore(&mut self) {
        self.key_hold_frames[usize::from(C64_RESTORE_MATRIX_ROW)]
            [usize::from(C64_RESTORE_MATRIX_COL)] = 6;
        self.c64_restore_hold_frames = 6;
    }

    /// Pulses a Commodore Amiga CIAA rawkey scan code (`0x00..=0x67`) for 6 frames.
    #[cfg(feature = "sys-amiga")]
    pub fn press_amiga_scancode(&mut self, scancode: u8) {
        let sc = scancode & 0x7F;
        if sc > 0x67 {
            return;
        }
        let row = usize::from(sc >> 3);
        let col = usize::from(sc & 7);
        if row < KB_MATRIX_ROWS && col < KB_MATRIX_COLS {
            self.key_hold_frames[row][col] = 6;
        }
    }

    /// Toggles Commodore 64 VIC-II visible borders (`384x272`/`384x242` vs `320x200`) live (`F12`).
    pub fn toggle_c64_borders(&mut self) {
        #[cfg(feature = "sys-c64")]
        {
            let Some(c64) = self.machine.as_any_mut().downcast_mut::<C64Machine>() else {
                return;
            };
            let next = !c64.config().show_borders;
            c64.set_video_options(next);
            self.c64_show_borders = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("C64 VIC-II Borders ON (384x272/242)")
            } else {
                String::from("C64 VIC-II Borders OFF (320x200 cropped)")
            };
        }
    }

    /// Toggles Commodore 64 Port 1 / Port 2 joystick swap live (`J`).
    pub fn toggle_c64_joy_swap(&mut self) {
        #[cfg(feature = "sys-c64")]
        {
            let Some(c64) = self.machine.as_any_mut().downcast_mut::<C64Machine>() else {
                return;
            };
            let next = !c64.config().joy_swap;
            c64.set_joy_swap(next);
            self.c64_joy_swap = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("C64 Joystick Port Swap ON (Port 1 <-> Port 2)")
            } else {
                String::from("C64 Joystick Port Swap OFF (Port 2 default)")
            };
        }
    }

    /// Toggles Commodore 1351 proportional mouse mode live (`M`).
    pub fn toggle_c64_mouse_1351(&mut self) {
        #[cfg(feature = "sys-c64")]
        {
            let Some(c64) = self.machine.as_any_mut().downcast_mut::<C64Machine>() else {
                return;
            };
            let next = !c64.config().mouse_1351;
            c64.set_mouse_1351(next);
            self.c64_mouse_1351 = next;
            self.mouse_delta_x = 0;
            self.mouse_delta_y = 0;
            self.mouse_button_hold = [0; 3];
            self.last_mouse_pos = None;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("C64 1351 Mouse Mode ON")
            } else {
                String::from("C64 1351 Mouse Mode OFF")
            };
        }
    }

    /// Toggles Amiga Bob / Weave deinterlacing live (`F12`).
    pub fn toggle_amiga_deinterlace(&mut self) {
        #[cfg(feature = "sys-amiga")]
        {
            let Some(am) = self.machine.as_any_mut().downcast_mut::<AmigaMachine>() else {
                return;
            };
            let next_bob = am.config().deinterlace != AmigaDeinterlaceMode::Bob;
            am.set_deinterlace(if next_bob {
                AmigaDeinterlaceMode::Bob
            } else {
                AmigaDeinterlaceMode::Weave
            });
            self.amiga_deinterlace_bob = next_bob;
            self.refresh_inspector_cache();
            self.status_message = if next_bob {
                String::from("Amiga Deinterlace: Bob")
            } else {
                String::from("Amiga Deinterlace: Weave")
            };
        }
    }

    /// Toggles Amiga floppy turbo-seek live (`T`).
    pub fn toggle_amiga_floppy_turbo(&mut self) {
        #[cfg(feature = "sys-amiga")]
        {
            let Some(am) = self.machine.as_any_mut().downcast_mut::<AmigaMachine>() else {
                return;
            };
            let next = !am.config().floppy_turbo;
            am.set_floppy_turbo(next);
            self.amiga_floppy_turbo = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("Amiga Floppy Turbo ON")
            } else {
                String::from("Amiga Floppy Turbo OFF (1x)")
            };
        }
    }

    /// Toggles Amiga CD32 7-button pad mode on Port 1 live (`M`).
    pub fn toggle_amiga_cd32_pad(&mut self) {
        #[cfg(feature = "sys-amiga")]
        {
            let Some(am) = self.machine.as_any_mut().downcast_mut::<AmigaMachine>() else {
                return;
            };
            let next = !am.config().cd32_pad;
            am.set_cd32_pad(next);
            self.amiga_cd32_pad = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("Amiga Pad: CD32 7-Button")
            } else {
                String::from("Amiga Pad: 2-Button Joystick")
            };
        }
    }

    /// Cycles ColecoVision controller mode (`standard` -> `super-action` -> `roller`) live (`F6`).
    pub fn cycle_coleco_controller(&mut self) {
        #[cfg(feature = "sys-coleco")]
        {
            let Some(c) = self.machine.as_any_mut().downcast_mut::<ColecoMachine>() else {
                return;
            };
            let next = match c.config().controller {
                ColecoControllerMode::Standard => ColecoControllerMode::SuperAction,
                ColecoControllerMode::SuperAction => ColecoControllerMode::Roller,
                ColecoControllerMode::Roller => ColecoControllerMode::Standard,
            };
            let _ = c.set_controller(next);
            self.coleco_controller_label = String::from(next.slug());
            self.refresh_inspector_cache();
            self.status_message = format!("ColecoVision Controller: {}", next.slug());
        }
    }

    /// Toggles ColecoVision TMS9918A 4-sprites-per-scanline limit live (`F11`).
    pub fn toggle_coleco_sprite_limit(&mut self) {
        #[cfg(feature = "sys-coleco")]
        {
            let Some(c) = self.machine.as_any_mut().downcast_mut::<ColecoMachine>() else {
                return;
            };
            let cfg = c.config();
            let next = !cfg.sprite_limit;
            c.set_video_options(next, cfg.overscan_border);
            self.coleco_sprite_limit = next;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "ColecoVision Sprite Limit: {}",
                if next {
                    "ON (4/line)"
                } else {
                    "OFF (Unlimited)"
                }
            );
        }
    }

    /// Toggles ColecoVision `288x216` overscan border vs `256x192` active viewport live (`F12`).
    pub fn toggle_coleco_overscan_border(&mut self) {
        #[cfg(feature = "sys-coleco")]
        {
            let Some(c) = self.machine.as_any_mut().downcast_mut::<ColecoMachine>() else {
                return;
            };
            let cfg = c.config();
            let next = !cfg.overscan_border;
            c.set_video_options(cfg.sprite_limit, next);
            self.coleco_overscan_border = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("ColecoVision Overscan Border ON (288x216)")
            } else {
                String::from("ColecoVision Overscan Border OFF (256x192)")
            };
        }
    }

    /// Cycles Atari controller mode (`joystick` -> `paddle` -> `proline`) live (`F6`).
    pub fn cycle_atari_controller(&mut self) {
        #[cfg(feature = "sys-atari")]
        {
            let Some(a) = self.machine.as_any_mut().downcast_mut::<AtariMachine>() else {
                return;
            };
            let next = match a.config().controller {
                AtariController::Joystick => AtariController::Paddle,
                AtariController::Paddle => AtariController::ProLine,
                AtariController::ProLine => AtariController::Joystick,
            };
            a.set_controller(next);
            self.atari_controller_label = String::from(next.slug());
            self.refresh_inspector_cache();
            self.status_message = format!("Atari Controller: {}", next.slug());
        }
    }

    /// Toggles Atari 2600 CRT phosphor-persistence frame blend live (`F11`).
    pub fn toggle_atari_phosphor_blend(&mut self) {
        #[cfg(feature = "sys-atari")]
        {
            let Some(a) = self.machine.as_any_mut().downcast_mut::<AtariMachine>() else {
                return;
            };
            let cfg = a.config();
            let next = !cfg.phosphor_blend;
            a.set_video_options(next, cfg.artifact_colors);
            self.atari_phosphor_blend = next;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "Atari 2600 Phosphor Blend: {}",
                if next { "ON" } else { "OFF" }
            );
        }
    }

    /// Toggles Atari 7800 NTSC artifact-color blend live (`F12`).
    pub fn toggle_atari_artifact_colors(&mut self) {
        #[cfg(feature = "sys-atari")]
        {
            let Some(a) = self.machine.as_any_mut().downcast_mut::<AtariMachine>() else {
                return;
            };
            let cfg = a.config();
            let next = !cfg.artifact_colors;
            a.set_video_options(cfg.phosphor_blend, next);
            self.atari_artifact_colors = next;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "Atari 7800 Artifact Colors: {}",
                if next { "ON" } else { "OFF" }
            );
        }
    }

    /// Toggles Atari 2600 Color / B&W console switch live (`B`).
    pub fn toggle_atari_bw_mode(&mut self) {
        self.atari_bw_mode = !self.atari_bw_mode;
        self.status_message = format!(
            "Atari TV Type Switch: {}",
            if self.atari_bw_mode { "B&W" } else { "Color" }
        );
    }

    /// Toggles Atari Left Difficulty console switch (`B`/Novice vs `A`/Expert) live (`L` / `Alt+l`).
    pub fn toggle_atari_left_diff(&mut self) {
        self.atari_left_diff_a = !self.atari_left_diff_a;
        self.status_message = format!(
            "Atari Left Difficulty: {}",
            if self.atari_left_diff_a {
                "A (Expert)"
            } else {
                "B (Novice)"
            }
        );
    }

    /// Toggles Atari Right Difficulty console switch (`B`/Novice vs `A`/Expert) live (`D` / `Alt+r`).
    pub fn toggle_atari_right_diff(&mut self) {
        self.atari_right_diff_a = !self.atari_right_diff_a;
        self.status_message = format!(
            "Atari Right Difficulty: {}",
            if self.atari_right_diff_a {
                "A (Expert)"
            } else {
                "B (Novice)"
            }
        );
    }

    /// Toggles Atari 7800 Console Pause button (`PAUSE_7800`) live (`P`).
    pub fn toggle_atari_pause_7800(&mut self) {
        self.atari_pause_7800 = !self.atari_pause_7800;
        self.status_message = format!(
            "Atari 7800 Pause Switch: {}",
            if self.atari_pause_7800 { "ON" } else { "OFF" }
        );
    }

    /// Pulses Atari Console Game Reset switch (`RESET`, 6 frames) live (`G`).
    pub fn pulse_atari_reset_switch(&mut self) {
        self.atari_reset_hold_frames = 6;
        self.status_message = String::from("Atari Console Switch: GAME RESET");
    }

    /// Pulses Atari Console Game Select switch (`SELECT`, 6 frames) live (`S`).
    pub fn pulse_atari_select_switch(&mut self) {
        self.atari_select_hold_frames = 6;
        self.status_message = String::from("Atari Console Switch: GAME SELECT");
    }

    /// Cycles Atari Lynx orientation (`normal` -> `left-90` -> `right-90` -> `normal`) live (`F6`),
    /// starting from the active `effective_orientation()` so Right-90 carts in `"auto"` mode advance
    /// cleanly to `"normal"`.
    pub fn cycle_lynx_orientation(&mut self) {
        #[cfg(feature = "sys-lynx")]
        {
            let Some(l) = self.machine.as_any_mut().downcast_mut::<LynxMachine>() else {
                return;
            };
            let cfg = l.config();
            let next = match l.effective_orientation() {
                LynxEffectiveOrientation::Normal => LynxOrientation::Left90,
                LynxEffectiveOrientation::Left90 => LynxOrientation::Right90,
                LynxEffectiveOrientation::Right90 => LynxOrientation::Normal,
            };
            l.set_orientation(next, cfg.auto_rotate_controls);
            let eff = l.effective_orientation();
            self.lynx_orientation_label = String::from(eff.as_str());
            self.lynx_is_vertical = eff.is_vertical();
            self.refresh_inspector_cache();
            self.status_message = format!(
                "Atari Lynx Orientation: {} ({})",
                eff.as_str(),
                if self.lynx_is_vertical {
                    "102x160 TATE"
                } else {
                    "160x102"
                }
            );
        }
    }

    /// Toggles Atari Lynx LCD dot-grid overlay live (`F11`).
    pub fn toggle_lynx_lcd_grid(&mut self) {
        #[cfg(feature = "sys-lynx")]
        {
            let Some(l) = self.machine.as_any_mut().downcast_mut::<LynxMachine>() else {
                return;
            };
            let cfg = l.config();
            let next = !cfg.lcd_grid;
            l.set_video_options(cfg.lcd_color_correction, next);
            self.lynx_lcd_grid = next;
            self.refresh_inspector_cache();
            self.status_message =
                format!("Atari Lynx LCD Grid: {}", if next { "ON" } else { "OFF" });
        }
    }

    /// Toggles Atari Lynx backlit STN LCD color correction live (`F12`).
    pub fn toggle_lynx_lcd_color_correction(&mut self) {
        #[cfg(feature = "sys-lynx")]
        {
            let Some(l) = self.machine.as_any_mut().downcast_mut::<LynxMachine>() else {
                return;
            };
            let cfg = l.config();
            let next = !cfg.lcd_color_correction;
            l.set_video_options(next, cfg.lcd_grid);
            self.lynx_lcd_cc = next;
            self.refresh_inspector_cache();
            self.status_message = format!(
                "Atari Lynx LCD Color Correction: {}",
                if next { "ON" } else { "OFF" }
            );
        }
    }

    /// Toggles DOS CGA NTSC composite artifact-color decoding live without resetting (`F12`).
    pub fn toggle_dos_cga_composite(&mut self) {
        #[cfg(feature = "sys-dos")]
        {
            let Some(dos) = downcast_dos_mut(&mut *self.machine) else {
                return;
            };
            let next = !dos.config().cga_composite;
            dos.set_cga_composite(next);
            self.dos_cga_composite = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("DOS CGA NTSC Composite ON")
            } else {
                String::from("DOS CGA NTSC Composite OFF (RGBI)")
            };
        }
    }

    /// Cycles FM Towns CRT scanline mode (`off` -> `15khz` -> `31khz`) live (`F12`).
    pub fn cycle_fmtowns_scanlines(&mut self) {
        #[cfg(feature = "sys-fmtowns")]
        {
            let Some(ft) = downcast_fmtowns_mut(&mut *self.machine) else {
                return;
            };
            let next = match ft.config().scanline_mode {
                FmTownsScanlineMode::Off => FmTownsScanlineMode::Khz15,
                FmTownsScanlineMode::Khz15 => FmTownsScanlineMode::Khz31,
                FmTownsScanlineMode::Khz31 => FmTownsScanlineMode::Off,
            };
            ft.set_scanline_mode(next);
            self.fmtowns_scanlines_label = next.slug().to_string();
            self.refresh_inspector_cache();
            self.status_message = format!("FM Towns Scanlines: {}", next.slug());
        }
    }

    /// Toggles Mega-CD 3-button / 6-button pad mode live (`F6`).
    pub fn toggle_mcd_pad_mode(&mut self) {
        #[cfg(feature = "sys-mcd")]
        {
            let Some(mcd) = self.machine.as_any_mut().downcast_mut::<McdMachine>() else {
                return;
            };
            let next_six = mcd.config().pad_mode != McdPadMode::SixButton;
            mcd.set_pad_mode(next_six);
            self.mcd_six_button = next_six;
            self.refresh_inspector_cache();
            self.status_message = if next_six {
                String::from("Mega-CD Pad: 6-Button")
            } else {
                String::from("Mega-CD Pad: 3-Button")
            };
        }
    }

    /// Toggles Mega-CD Interlace Mode 2 Bob/Weave deinterlacing live (`F11`).
    pub fn toggle_mcd_deinterlace(&mut self) {
        #[cfg(feature = "sys-mcd")]
        {
            let Some(mcd) = self.machine.as_any_mut().downcast_mut::<McdMachine>() else {
                return;
            };
            let cur = mcd.config().video_options;
            let next_bob = !cur.deinterlace_bob;
            mcd.set_video_options(McdVideoOptions {
                deinterlace_bob: next_bob,
                composite_blend: cur.composite_blend,
            });
            self.mcd_deinterlace_bob = next_bob;
            self.refresh_inspector_cache();
            self.status_message = if next_bob {
                String::from("Mega-CD Deinterlace: Bob")
            } else {
                String::from("Mega-CD Deinterlace: Weave")
            };
        }
    }

    /// Toggles Mega-CD horizontal composite/dither pseudo-transparency blending live (`F12`).
    pub fn toggle_mcd_composite_blend(&mut self) {
        #[cfg(feature = "sys-mcd")]
        {
            let Some(mcd) = self.machine.as_any_mut().downcast_mut::<McdMachine>() else {
                return;
            };
            let cur = mcd.config().video_options;
            let next_comp = !cur.composite_blend;
            mcd.set_video_options(McdVideoOptions {
                deinterlace_bob: cur.deinterlace_bob,
                composite_blend: next_comp,
            });
            self.mcd_composite_blend = next_comp;
            self.refresh_inspector_cache();
            self.status_message = if next_comp {
                String::from("Mega-CD Composite Blend ON")
            } else {
                String::from("Mega-CD Composite Blend OFF")
            };
        }
    }

    /// Toggles PC-98 24 kHz CRT scanlines live without resetting the machine (`F12`).
    pub fn toggle_pc98_scanlines(&mut self) {
        #[cfg(feature = "sys-pc98")]
        {
            let Some(pc98) = self.machine.as_any_mut().downcast_mut::<Pc98Machine>() else {
                return;
            };
            let cfg = pc98.config();
            let next = !cfg.scanlines_24k;
            pc98.set_pc98_profile(cfg.profile, cfg.sound_board, next);
            self.pc98_scanlines_24k = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("PC-98 24 kHz Scanlines ON")
            } else {
                String::from("PC-98 24 kHz Scanlines OFF")
            };
        }
    }
    /// Toggles PC-8801 200-line CRT scanlines live without resetting the machine (`F12`).
    pub fn toggle_pc88_scanlines(&mut self) {
        #[cfg(feature = "sys-pc88")]
        {
            let Some(pc88) = self.machine.as_any_mut().downcast_mut::<Pc88Machine>() else {
                return;
            };
            let cfg = pc88.config();
            let next = !cfg.scanlines_200;
            pc88.set_pc88_profile(cfg.profile, cfg.mode, next);
            self.pc88_scanlines_200 = next;
            self.refresh_inspector_cache();
            self.status_message = if next {
                String::from("PC-88 200-line Scanlines ON")
            } else {
                String::from("PC-88 200-line Scanlines OFF")
            };
        }
    }

    /// Cycles the active keyboard layout (`Intl` / `JIS` on PC-88, X68k, PC-98, DOS & FM Towns; `Intl` / `JIS` / `Korean 2-bulsik` on MSX).
    pub fn cycle_keyboard_layout(&mut self) {
        if matches!(
            self.machine.descriptor().id,
            SystemId::Pc88
                | SystemId::X68k
                | SystemId::Pc98
                | SystemId::Dos
                | SystemId::FmTowns
                | SystemId::C64
                | SystemId::Amiga
        ) {
            self.keyboard_layout = match self.keyboard_layout {
                KeyboardLayout::Intl => KeyboardLayout::Jis,
                _ => KeyboardLayout::Intl,
            };
        } else {
            self.keyboard_layout = match self.keyboard_layout {
                KeyboardLayout::Intl => KeyboardLayout::Jis,
                KeyboardLayout::Jis => KeyboardLayout::Korean2Bulsik,
                KeyboardLayout::Korean2Bulsik => KeyboardLayout::Intl,
            };
        }
        self.current_input.keyboard_layout = self.keyboard_layout as u8;
        let label = match self.keyboard_layout {
            KeyboardLayout::Intl => "International",
            KeyboardLayout::Jis => "Japanese JIS",
            KeyboardLayout::Korean2Bulsik => "Korean 2-bulsik",
        };
        self.status_message = format!("Keyboard layout: {label}");
    }

    /// Hot-swaps a writable floppy image into `slot_id` (MSX Floppy A = 2 / Floppy B = 3;
    /// PC-88 Drive 1 = 0 / Drive 2 = 1; X68k/PC-98 FDD0 = 0 / FDD1 = 1), or ejects when `raw_path`
    /// is empty, WITHOUT resetting.
    pub fn swap_or_eject_floppy(&mut self, slot_id: u8, raw_path: &str) {
        let sys = self.machine.descriptor().id;
        let is_pc88 = sys == SystemId::Pc88;
        let is_x68k = sys == SystemId::X68k;
        let is_pc98 = sys == SystemId::Pc98;
        let is_dos = sys == SystemId::Dos;
        let is_fmtowns = sys == SystemId::FmTowns;
        let is_c64 = sys == SystemId::C64;
        let is_amiga = sys == SystemId::Amiga;
        let drive_label = if is_x68k {
            match slot_id {
                x68k_media_slots::FDD0 => "FDD0",
                x68k_media_slots::FDD1 => "FDD1",
                _ => "FDD?",
            }
        } else if is_pc88 {
            match slot_id {
                pc88_media_slots::DRIVE_1 => "Drive 1",
                pc88_media_slots::DRIVE_2 => "Drive 2",
                _ => "Drive ?",
            }
        } else if is_pc98 {
            match slot_id {
                pc98_media_slots::FDD0 => "FDD0",
                pc98_media_slots::FDD1 => "FDD1",
                _ => "FDD?",
            }
        } else if is_dos {
            match slot_id {
                dos_media_slots::FDD_A => "FDD A",
                dos_media_slots::FDD_B => "FDD B",
                _ => "FDD?",
            }
        } else if is_fmtowns {
            match slot_id {
                fmtowns_media_slots::FDD0 => "FDD0",
                fmtowns_media_slots::FDD1 => "FDD1",
                _ => "FDD?",
            }
        } else if is_c64 {
            match slot_id {
                c64_media_slots::DISK8 => "DISK8",
                _ => "DISK?",
            }
        } else if is_amiga {
            match slot_id {
                amiga_media_slots::DF0 => "DF0",
                amiga_media_slots::DF1 => "DF1",
                amiga_media_slots::DF2 => "DF2",
                amiga_media_slots::DF3 => "DF3",
                _ => "DF?",
            }
        } else {
            match slot_id {
                msx_media_slots::FLOPPY_A => "Floppy A",
                msx_media_slots::FLOPPY_B => "Floppy B",
                _ => "Floppy ?",
            }
        };
        let cleaned = raw_path.trim().trim_matches('"').trim_matches('\'').trim();
        if cleaned.is_empty() {
            match self.machine.eject_media(slot_id) {
                Ok(()) => {
                    self.refresh_inspector_cache();
                    self.status_message = format!("Ejected {drive_label}");
                }
                Err(err) => {
                    self.status_message = format!("{drive_label} eject error: {err}");
                }
            }
            return;
        }

        let path = Path::new(cleaned);
        let opened = if is_x68k {
            open_x68k_disk_storage(path, true)
        } else if is_pc88 {
            open_pc88_disk_storage(path, true)
        } else if is_pc98 {
            open_media_storage(path)
        } else {
            open_media_storage_for_slot(path, true, true)
        };
        match opened {
            Ok(storage) => {
                let writable = storage.is_writable();
                let _ = self.machine.flush_persistent_storage();
                match self.machine.mount_media(slot_id, storage) {
                    Ok(()) => {
                        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or(cleaned);
                        let mode = if writable { "RW" } else { "RO" };
                        self.refresh_inspector_cache();
                        self.status_message = format!("Swapped {drive_label} ({mode}): {name}");
                    }
                    Err(err) => {
                        self.status_message = format!("{drive_label} mount error: {err}");
                    }
                }
            }
            Err(err) => {
                self.status_message = format!("{drive_label} open error: {err}");
            }
        }
    }

    /// Rewinds the MSX (`.cas`) or PC-88 (`.t88`/`.cmt`) cassette deck to block 0.
    pub fn cassette_rewind(&mut self) {
        #[cfg(feature = "sys-msx")]
        if let Some(msx) = self.machine.as_any_mut().downcast_mut::<MsxMachine>() {
            if !msx.bus().cassette.is_loaded() {
                self.status_message = String::from("Cassette: no .cas image loaded");
                return;
            }
            msx.cassette_rewind();
            let count = msx.bus().cassette.block_count();
            let total = msx.bus().cassette.total_bytes();
            self.status_message = format!("Cassette rewound: block 0/{count} (0/{total} B)");
            return;
        }
        #[cfg(feature = "sys-pc88")]
        if let Some(pc88) = self.machine.as_any_mut().downcast_mut::<Pc88Machine>() {
            if !pc88.bus().cassette.is_loaded() {
                self.status_message = String::from("Cassette: no .t88/.cmt image loaded");
                return;
            }
            pc88.cassette_rewind();
            let count = pc88.bus().cassette.block_count();
            let total = pc88.bus().cassette.byte_length();
            self.refresh_inspector_cache();
            self.status_message = format!("Cassette rewound: block 0/{count} (0/{total} B)");
            return;
        }
        self.status_message =
            String::from("Cassette controls are only available on MSX and PC-8801");
    }

    /// Fast-forwards the MSX (`.cas`) or PC-88 (`.t88`/`.cmt`) cassette deck to the next block.
    pub fn cassette_fast_forward(&mut self) {
        #[cfg(feature = "sys-msx")]
        if let Some(msx) = self.machine.as_any_mut().downcast_mut::<MsxMachine>() {
            if !msx.bus().cassette.is_loaded() {
                self.status_message = String::from("Cassette: no .cas image loaded");
                return;
            }
            msx.cassette_fast_forward();
            let idx = msx.bus().cassette.current_block_index();
            let count = msx.bus().cassette.block_count();
            let pos = msx.bus().cassette.position_bytes();
            let total = msx.bus().cassette.total_bytes();
            self.status_message = format!("Cassette FF: block {idx}/{count} ({pos}/{total} B)");
            return;
        }
        #[cfg(feature = "sys-pc88")]
        if let Some(pc88) = self.machine.as_any_mut().downcast_mut::<Pc88Machine>() {
            if !pc88.bus().cassette.is_loaded() {
                self.status_message = String::from("Cassette: no .t88/.cmt image loaded");
                return;
            }
            pc88.cassette_fast_forward();
            let idx = pc88.bus().cassette.current_block_index();
            let count = pc88.bus().cassette.block_count();
            let pos = pc88.bus().cassette.byte_offset();
            let total = pc88.bus().cassette.byte_length();
            self.refresh_inspector_cache();
            self.status_message = format!("Cassette FF: block {idx}/{count} ({pos}/{total} B)");
            return;
        }
        self.status_message =
            String::from("Cassette controls are only available on MSX and PC-8801");
    }

    /// Seeks the MSX (`.cas`) or PC-88 (`.t88`/`.cmt`) cassette deck directly to `block_index`.
    pub fn cassette_seek(&mut self, block_index: usize) -> bool {
        #[cfg(feature = "sys-msx")]
        if let Some(msx) = self.machine.as_any_mut().downcast_mut::<MsxMachine>() {
            if !msx.bus().cassette.is_loaded() {
                self.status_message = String::from("Cassette: no .cas image loaded");
                return false;
            }
            let ok = msx.cassette_seek(block_index);
            let idx = msx.bus().cassette.current_block_index();
            let count = msx.bus().cassette.block_count();
            if ok {
                self.status_message = format!("Cassette seek: block {idx}/{count}");
            } else {
                self.status_message =
                    format!("Cassette seek failed: block {block_index} out of range (0..{count})");
            }
            return ok;
        }
        #[cfg(feature = "sys-pc88")]
        if let Some(pc88) = self.machine.as_any_mut().downcast_mut::<Pc88Machine>() {
            if !pc88.bus().cassette.is_loaded() {
                self.status_message = String::from("Cassette: no .t88/.cmt image loaded");
                return false;
            }
            let ok = pc88.cassette_seek(block_index);
            let idx = pc88.bus().cassette.current_block_index();
            let count = pc88.bus().cassette.block_count();
            self.refresh_inspector_cache();
            if ok {
                self.status_message = format!("Cassette seek: block {idx}/{count}");
            } else {
                self.status_message =
                    format!("Cassette seek failed: block {block_index} out of range (0..{count})");
            }
            return ok;
        }
        let _ = block_index;
        self.status_message =
            String::from("Cassette controls are only available on MSX and PC-8801");
        false
    }

    fn toggle_pause(&mut self) {
        self.running = !self.running;
        self.status_message = if self.running {
            String::from("Resumed")
        } else if matches!(
            self.machine.descriptor().id,
            SystemId::Msx
                | SystemId::Pc88
                | SystemId::X68k
                | SystemId::Pc98
                | SystemId::Dos
                | SystemId::FmTowns
                | SystemId::C64
                | SystemId::Amiga
        ) {
            String::from("Paused (F7=step instr, .=step frame)")
        } else {
            String::from("Paused (F7=step instr, F8/.=step frame)")
        };
    }

    fn build_frame_input(&mut self) -> InputFrame {
        let mut mask = 0u32;
        for (bit, &rem) in self.button_hold_frames.iter().enumerate() {
            if rem > 0 {
                mask |= 1u32 << bit;
            }
        }
        if self.machine.descriptor().id == SystemId::Nds && self.nds_lid_closed {
            mask |= button_bits::LID;
        }
        if self.machine.descriptor().id == SystemId::Psp && self.psp_hold_switch {
            mask |= button_bits::HOLD;
        }
        self.current_input.pad_buttons[0] = mask;
        if self.machine.descriptor().id == SystemId::Psp {
            let (ax, ay) = self.psp_analog_xy();
            self.current_input.pad_axes[0] = [ax, ay, 0, 0, 0, 0];
        } else if self.machine.descriptor().id == SystemId::Psx {
            let (ax, ay) = self.psx_analog_xy();
            self.current_input.pad_axes[0] = [ax, ay, 0, 0, 0, 0];
        } else if self.machine.descriptor().id == SystemId::N64 {
            let (ax, ay) = self.n64_analog_xy();
            self.current_input.pad_axes[0] = [ax, ay, 0, 0, 0, 0];
        } else if self.machine.descriptor().id == SystemId::Dc {
            let (ax, ay) = self.dc_analog_xy();
            let lt = if (mask & button_bits::L) != 0 {
                32_767
            } else {
                0
            };
            let rt = if (mask & button_bits::R) != 0 {
                32_767
            } else {
                0
            };
            self.current_input.pad_axes[0] = [ax, ay, 0, 0, lt, rt];
        } else if self.machine.descriptor().id == SystemId::Saturn {
            let (ax, ay) = self.saturn_analog_xy();
            let lt = if (mask & button_bits::L) != 0 {
                32_767
            } else {
                0
            };
            let rt = if (mask & button_bits::R) != 0 {
                32_767
            } else {
                0
            };
            self.current_input.pad_axes[0] = [ax, ay, 0, 0, lt, rt];
        } else {
            self.current_input.pad_axes[0] = [0; 6];
        }
        self.current_input.keyboard_layout = self.keyboard_layout as u8;
        self.current_input.keyboard_matrix = [0u8; 16];
        for (row, cols) in self.key_hold_frames.iter().enumerate() {
            let mut bits = 0u8;
            for (col, &rem) in cols.iter().enumerate() {
                if rem > 0 {
                    bits |= 1u8 << col;
                }
            }
            self.current_input.keyboard_matrix[row] = bits;
        }
        self.current_input.system_flags = 0;
        #[cfg(feature = "sys-c64")]
        if self.machine.descriptor().id == SystemId::C64 && self.c64_restore_hold_frames > 0 {
            self.current_input.keyboard_matrix[usize::from(C64_RESTORE_MATRIX_ROW)] |=
                1u8 << C64_RESTORE_MATRIX_COL;
            self.current_input.system_flags = C64_SYSTEM_FLAG_RESTORE_NMI;
        }
        #[cfg(feature = "sys-atari")]
        if self.machine.descriptor().id == SystemId::Atari {
            if self.atari_reset_hold_frames > 0 {
                self.current_input.system_flags |= atari_system_flags::RESET;
            }
            if self.atari_select_hold_frames > 0 {
                self.current_input.system_flags |= atari_system_flags::SELECT;
            }
            if self.atari_bw_mode {
                self.current_input.system_flags |= atari_system_flags::BW_MODE;
            }
            if self.atari_left_diff_a {
                self.current_input.system_flags |= atari_system_flags::LEFT_DIFF_A;
            }
            if self.atari_right_diff_a {
                self.current_input.system_flags |= atari_system_flags::RIGHT_DIFF_A;
            }
            if self.atari_pause_7800 {
                self.current_input.system_flags |= atari_system_flags::PAUSE_7800;
            }
        }
        if self.relative_mouse_active() {
            self.current_input.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
            self.current_input.pointer_x = self.mouse_delta_x;
            self.current_input.pointer_y = self.mouse_delta_y;
            self.current_input.pointer_buttons = u8::from(self.mouse_button_hold[0] > 0)
                | (u8::from(self.mouse_button_hold[1] > 0) << 1)
                | (u8::from(self.mouse_button_hold[2] > 0) << 2);
            self.mouse_delta_x = 0;
            self.mouse_delta_y = 0;
        } else if self.machine.descriptor().id == SystemId::Nds && self.nds_touch_active {
            self.current_input.pointer_flags =
                pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT);
            self.current_input.pointer_x = self.nds_touch_x.clamp(0, 255);
            self.current_input.pointer_y = self.nds_touch_y.clamp(0, 191);
            self.current_input.pointer_buttons = 1;
        } else {
            self.current_input.pointer_flags = 0;
            self.current_input.pointer_x = 0;
            self.current_input.pointer_y = 0;
            self.current_input.pointer_buttons = 0;
        }
        if self.machine.descriptor().id == SystemId::Nds && self.nds_mic_active() {
            self.current_input.mic_flags = mic_flags::SYNTHETIC_BLOW;
            self.current_input.mic_level = 200;
        } else {
            self.current_input.mic_flags = 0;
            self.current_input.mic_level = 0;
        }
        self.current_input
    }

    fn decay_button_holds(&mut self) {
        for rem in &mut self.button_hold_frames {
            *rem = rem.saturating_sub(1);
        }
        for rem in &mut self.mouse_button_hold {
            *rem = rem.saturating_sub(1);
        }
        self.nds_mic_blow_frames = self.nds_mic_blow_frames.saturating_sub(1);
        self.psp_analog_pulse_frames = self.psp_analog_pulse_frames.saturating_sub(1);
        if self.psp_analog_pulse_frames == 0 {
            self.psp_analog_pulse_x = 0;
            self.psp_analog_pulse_y = 0;
        }
        self.psx_analog_pulse_frames = self.psx_analog_pulse_frames.saturating_sub(1);
        if self.psx_analog_pulse_frames == 0 {
            self.psx_analog_pulse_x = 0;
            self.psx_analog_pulse_y = 0;
        }
        self.n64_analog_pulse_frames = self.n64_analog_pulse_frames.saturating_sub(1);
        if self.n64_analog_pulse_frames == 0 {
            self.n64_analog_pulse_x = 0;
            self.n64_analog_pulse_y = 0;
        }
        self.dc_analog_pulse_frames = self.dc_analog_pulse_frames.saturating_sub(1);
        if self.dc_analog_pulse_frames == 0 {
            self.dc_analog_pulse_x = 0;
            self.dc_analog_pulse_y = 0;
        }
        self.saturn_analog_pulse_frames = self.saturn_analog_pulse_frames.saturating_sub(1);
        if self.saturn_analog_pulse_frames == 0 {
            self.saturn_analog_pulse_x = 0;
            self.saturn_analog_pulse_y = 0;
        }
        for cols in &mut self.key_hold_frames {
            for rem in cols.iter_mut() {
                *rem = rem.saturating_sub(1);
            }
        }
        self.c64_restore_hold_frames = self.c64_restore_hold_frames.saturating_sub(1);
        self.atari_reset_hold_frames = self.atari_reset_hold_frames.saturating_sub(1);
        self.atari_select_hold_frames = self.atari_select_hold_frames.saturating_sub(1);
    }

    #[cfg(feature = "sys-msx")]
    fn handle_msx_captured_key(&mut self, key: KeyEvent) {
        let alt_special = is_alt_special_msx_chord(key.code, key.modifiers);
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            self.press_msx_key(MsxKey::Ctrl, false);
        }
        if key.modifiers.contains(KeyModifiers::ALT) && !alt_special {
            self.press_msx_key(MsxKey::Graph, false);
        }
        if let Some((msx_key, needs_shift)) =
            map_crossterm_to_msx_key(key.code, key.modifiers, self.keyboard_layout)
        {
            // For printable `Char` keys (other than `Space`), `needs_shift` already encodes the
            // exact guest Shift state required by `self.keyboard_layout` (e.g. `:` is unshifted on
            // JIS even though US keyboards emit `Shift+;`).
            let inherit_host_shift = !matches!(key.code, KeyCode::Char(_))
                || (key.code == KeyCode::Char(' ') && !alt_special);
            let shift =
                needs_shift || (inherit_host_shift && key.modifiers.contains(KeyModifiers::SHIFT));
            self.press_msx_key(msx_key, shift);
        }
    }

    #[cfg(feature = "sys-pc88")]
    fn handle_pc88_captured_key(&mut self, key: KeyEvent) {
        let alt_special = is_alt_special_pc88_chord(key.code, key.modifiers);
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            self.press_pc88_matrix(8, 7); // PC-88 CTRL
        }
        if key.modifiers.contains(KeyModifiers::ALT) && !alt_special {
            self.press_pc88_matrix(8, 4); // PC-88 GRPH
        }
        if let Some(m) = map_crossterm_to_pc88_key(key.code, key.modifiers) {
            self.press_pc88_matrix(m.row, m.col);
            if let Some((er, ec)) = m.extra {
                self.press_pc88_matrix(er, ec);
            }
            let inherit_host_shift = !matches!(key.code, KeyCode::Char(_))
                || (key.code == KeyCode::Char(' ') && !alt_special);
            if m.shift || (inherit_host_shift && key.modifiers.contains(KeyModifiers::SHIFT)) {
                self.press_pc88_matrix(8, 6); // PC-88 SHIFT
                self.press_pc88_matrix(14, 2); // SR Left Shift
            }
        }
    }

    #[cfg(feature = "sys-x68k")]
    fn handle_x68k_captured_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            self.press_x68k_scancode(0x71); // X68k CTRL
        }
        if key.modifiers.contains(KeyModifiers::ALT) {
            self.press_x68k_scancode(0x72); // X68k OPT.1
        }
        if let Some((scancode, needs_shift)) =
            map_crossterm_to_x68k_scancode(key.code, self.keyboard_layout)
        {
            self.press_x68k_scancode(scancode);
            let inherit_host_shift =
                !matches!(key.code, KeyCode::Char(_)) || key.code == KeyCode::Char(' ');
            if needs_shift || (inherit_host_shift && key.modifiers.contains(KeyModifiers::SHIFT)) {
                self.press_x68k_scancode(0x70); // X68k SHIFT
            }
        }
    }

    #[cfg(feature = "sys-pc98")]
    fn handle_pc98_captured_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            self.press_pc98_scancode(0x74); // PC-98 CTRL
        }
        if key.modifiers.contains(KeyModifiers::ALT) {
            self.press_pc98_scancode(0x73); // PC-98 GRPH
        }
        if let Some((sc, shift)) = map_crossterm_to_pc98_key(key.code, key.modifiers) {
            self.press_pc98_scancode(sc);
            let inherit_host_shift =
                !matches!(key.code, KeyCode::Char(_)) || key.code == KeyCode::Char(' ');
            if shift || (inherit_host_shift && key.modifiers.contains(KeyModifiers::SHIFT)) {
                self.press_pc98_scancode(0x70); // PC-98 SHIFT
            }
        }
    }

    #[cfg(feature = "sys-dos")]
    fn handle_dos_captured_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            self.press_dos_slot(0x1D); // AT Left Ctrl
        }
        if key.modifiers.contains(KeyModifiers::ALT) {
            self.press_dos_slot(0x38); // AT Left Alt
        }
        if let Some((slot, shift)) = map_crossterm_to_dos_slot(key.code) {
            self.press_dos_slot(slot);
            let inherit_host_shift =
                !matches!(key.code, KeyCode::Char(_)) || key.code == KeyCode::Char(' ');
            if shift || (inherit_host_shift && key.modifiers.contains(KeyModifiers::SHIFT)) {
                self.press_dos_slot(0x2A); // AT Left Shift
            }
        }
    }

    #[cfg(feature = "sys-fmtowns")]
    fn handle_fmtowns_captured_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            self.press_fmtowns_scancode(0x52); // Towns CTRL
        }
        if key.modifiers.contains(KeyModifiers::ALT) {
            self.press_fmtowns_scancode(0x56); // Towns ALT
        }
        if let Some((sc, shift)) = map_crossterm_to_fmtowns_scancode(key.code) {
            self.press_fmtowns_scancode(sc);
            let inherit_host_shift =
                !matches!(key.code, KeyCode::Char(_)) || key.code == KeyCode::Char(' ');
            if shift || (inherit_host_shift && key.modifiers.contains(KeyModifiers::SHIFT)) {
                self.press_fmtowns_scancode(0x53); // Towns SHIFT
            }
        }
    }

    #[cfg(feature = "sys-c64")]
    fn handle_c64_captured_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            self.press_c64_matrix(7, 2); // C64 CTRL
        }
        if key.modifiers.contains(KeyModifiers::ALT) {
            self.press_c64_matrix(7, 5); // C64 CBM
        }
        if let Some((row, col, shift, restore_nmi)) = map_crossterm_to_c64_key(key.code) {
            if restore_nmi {
                self.press_c64_restore();
            } else {
                self.press_c64_matrix(row, col);
                let inherit_host_shift =
                    !matches!(key.code, KeyCode::Char(_)) || key.code == KeyCode::Char(' ');
                if shift || (inherit_host_shift && key.modifiers.contains(KeyModifiers::SHIFT)) {
                    self.press_c64_matrix(6, 4); // C64 RSHIFT
                }
            }
        }
    }

    #[cfg(feature = "sys-amiga")]
    fn handle_amiga_captured_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            self.press_amiga_scancode(0x63); // Amiga CTRL
        }
        if key.modifiers.contains(KeyModifiers::ALT) {
            self.press_amiga_scancode(0x64); // Amiga LALT
        }
        if let Some((sc, shift)) = map_crossterm_to_amiga_scancode(key.code) {
            self.press_amiga_scancode(sc);
            let inherit_host_shift =
                !matches!(key.code, KeyCode::Char(_)) || key.code == KeyCode::Char(' ');
            if shift || (inherit_host_shift && key.modifiers.contains(KeyModifiers::SHIFT)) {
                self.press_amiga_scancode(0x60); // Amiga LSHIFT
            }
        }
    }

    /// Handles a single keyboard event and updates TUI / emulator state.
    pub fn handle_key(&mut self, key: KeyEvent) -> Result<(), CliError> {
        // Ctrl+C always exits cleanly.
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.should_quit = true;
            return Ok(());
        }

        // F6 or Ctrl+K toggles keyboard matrix capture mode on keyboard-equipped systems (MSX, PC-88, X68k, PC-98).
        if self.has_keyboard
            && (key.code == KeyCode::F(6)
                || (key.modifiers.contains(KeyModifiers::CONTROL)
                    && matches!(key.code, KeyCode::Char('k') | KeyCode::Char('K'))))
        {
            let sys_name = match self.machine.descriptor().id {
                SystemId::Pc88 => "PC-88",
                SystemId::X68k => "X68k",
                SystemId::Pc98 => "PC-98",
                SystemId::Dos => "DOS",
                SystemId::FmTowns => "FM Towns",
                SystemId::C64 => "C64",
                SystemId::Amiga => "Amiga",
                _ => "MSX",
            };
            self.keyboard_capture = !self.keyboard_capture;
            self.status_message = if self.keyboard_capture {
                format!("{sys_name} Keyboard Capture ON (F6 or Ctrl+K to return to TUI hotkeys)")
            } else {
                format!("{sys_name} Keyboard Capture OFF (TUI hotkeys active)")
            };
            return Ok(());
        }

        // F11 cycles keyboard matrix layout (Intl / JIS / Korean 2-bulsik) on keyboard systems.
        if self.has_keyboard && key.code == KeyCode::F(11) {
            self.cycle_keyboard_layout();
            return Ok(());
        }

        // Modal text prompt handling (RAM search / add cheat / jump address / floppy swap).
        if let Some(kind) = self.prompt_mode {
            match key.code {
                KeyCode::Esc => {
                    self.prompt_mode = None;
                    self.prompt_input.clear();
                    self.status_message = String::from("Prompt cancelled");
                }
                KeyCode::Backspace => {
                    self.prompt_input.pop();
                }
                KeyCode::Enter => {
                    let entered = self.prompt_input.trim().to_string();
                    self.prompt_mode = None;
                    self.prompt_input.clear();
                    self.submit_prompt(kind, &entered);
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.prompt_input.push(c);
                }
                _ => {}
            }
            return Ok(());
        }

        // Route all keys directly to the guest keyboard matrix when capture mode is active.
        if self.has_keyboard && self.keyboard_capture {
            match self.machine.descriptor().id {
                SystemId::Pc88 => {
                    #[cfg(feature = "sys-pc88")]
                    self.handle_pc88_captured_key(key);
                }
                SystemId::X68k => {
                    #[cfg(feature = "sys-x68k")]
                    self.handle_x68k_captured_key(key);
                }
                SystemId::Pc98 => {
                    #[cfg(feature = "sys-pc98")]
                    self.handle_pc98_captured_key(key);
                }
                SystemId::Dos => {
                    #[cfg(feature = "sys-dos")]
                    self.handle_dos_captured_key(key);
                }
                SystemId::FmTowns => {
                    #[cfg(feature = "sys-fmtowns")]
                    self.handle_fmtowns_captured_key(key);
                }
                SystemId::C64 => {
                    #[cfg(feature = "sys-c64")]
                    self.handle_c64_captured_key(key);
                }
                SystemId::Amiga => {
                    #[cfg(feature = "sys-amiga")]
                    self.handle_amiga_captured_key(key);
                }
                _ => {
                    #[cfg(feature = "sys-msx")]
                    self.handle_msx_captured_key(key);
                }
            }
            return Ok(());
        }

        let is_msx = self.machine.descriptor().id == SystemId::Msx;
        let is_pc88 = self.machine.descriptor().id == SystemId::Pc88;
        let is_pc98 = self.machine.descriptor().id == SystemId::Pc98;
        let is_snes = self.machine.descriptor().id == SystemId::Snes;
        let is_nds = self.machine.descriptor().id == SystemId::Nds;
        let is_psp = self.machine.descriptor().id == SystemId::Psp;
        let is_gba = self.machine.descriptor().id == SystemId::Gba;
        let is_gb = self.machine.descriptor().id == SystemId::Gb;
        let is_psx = self.machine.descriptor().id == SystemId::Psx;
        let is_pce = self.machine.descriptor().id == SystemId::Pce;
        let is_md = self.machine.descriptor().id == SystemId::Md;
        let is_sms = self.machine.descriptor().id == SystemId::Sms;
        let is_x68k = self.machine.descriptor().id == SystemId::X68k;
        let is_n64 = self.machine.descriptor().id == SystemId::N64;
        let is_dc = self.machine.descriptor().id == SystemId::Dc;
        let is_saturn = self.machine.descriptor().id == SystemId::Saturn;
        let is_sega32x = self.machine.descriptor().id == SystemId::Sega32x;
        let is_neogeo = self.machine.descriptor().id == SystemId::NeoGeo;
        let is_cps = self.machine.descriptor().id == SystemId::Cps;
        let is_ws = self.machine.descriptor().id == SystemId::Ws;
        let is_ngp = self.machine.descriptor().id == SystemId::Ngp;
        let is_vb = self.machine.descriptor().id == SystemId::Vb;
        let is_dos = self.machine.descriptor().id == SystemId::Dos;
        let is_fmtowns = self.machine.descriptor().id == SystemId::FmTowns;
        let is_mcd = self.machine.descriptor().id == SystemId::Mcd;
        let is_c64 = self.machine.descriptor().id == SystemId::C64;
        let is_amiga = self.machine.descriptor().id == SystemId::Amiga;
        let is_coleco = self.machine.descriptor().id == SystemId::Coleco;
        let is_atari = self.machine.descriptor().id == SystemId::Atari;
        let is_lynx = self.machine.descriptor().id == SystemId::Lynx;

        if is_coleco {
            if key.modifiers.contains(KeyModifiers::ALT) {
                match key.code {
                    KeyCode::Char('1') => {
                        self.toggle_panel(0);
                        return Ok(());
                    }
                    KeyCode::Char('2') => {
                        self.toggle_panel(1);
                        return Ok(());
                    }
                    KeyCode::Char('3') => {
                        self.toggle_panel(2);
                        return Ok(());
                    }
                    KeyCode::Char('4') => {
                        self.toggle_panel(3);
                        return Ok(());
                    }
                    _ => {}
                }
            }
            match key.code {
                KeyCode::F(6) => {
                    self.cycle_coleco_controller();
                    return Ok(());
                }
                KeyCode::F(11) => {
                    self.toggle_coleco_sprite_limit();
                    return Ok(());
                }
                KeyCode::F(12) => {
                    self.toggle_coleco_overscan_border();
                    return Ok(());
                }
                KeyCode::Char('a') => {
                    self.press_gamepad_bit(6); // Super Action Purple
                    return Ok(());
                }
                KeyCode::Char('d') => {
                    self.press_gamepad_bit(7); // Super Action Blue
                    return Ok(());
                }
                KeyCode::Char('0') => {
                    self.press_gamepad_bit(8);
                    return Ok(());
                }
                KeyCode::Char('1') | KeyCode::Enter => {
                    self.press_gamepad_bit(9); // Keypad 1 (standard game start)
                    return Ok(());
                }
                KeyCode::Char('2') => {
                    self.press_gamepad_bit(10); // Keypad 2
                    return Ok(());
                }
                KeyCode::Char('3') => {
                    self.press_gamepad_bit(11); // Keypad 3
                    return Ok(());
                }
                KeyCode::Char('4') => {
                    self.press_gamepad_bit(12); // Keypad 4
                    return Ok(());
                }
                KeyCode::Char('5') => {
                    self.press_gamepad_bit(13);
                    return Ok(());
                }
                KeyCode::Char('6') => {
                    self.press_gamepad_bit(14);
                    return Ok(());
                }
                KeyCode::Char('7') => {
                    self.press_gamepad_bit(15);
                    return Ok(());
                }
                KeyCode::Char('8') => {
                    self.press_gamepad_bit(16);
                    return Ok(());
                }
                KeyCode::Char('9') => {
                    self.press_gamepad_bit(17);
                    return Ok(());
                }
                KeyCode::Char('*') => {
                    self.press_gamepad_bit(18);
                    return Ok(());
                }
                KeyCode::Char('#') => {
                    self.press_gamepad_bit(19);
                    return Ok(());
                }
                _ => {}
            }
        }

        if is_atari {
            if key.modifiers.contains(KeyModifiers::ALT) {
                match key.code {
                    KeyCode::Char('l') | KeyCode::Char('L') => {
                        self.toggle_atari_left_diff();
                        return Ok(());
                    }
                    KeyCode::Char('r') | KeyCode::Char('R') => {
                        self.toggle_atari_right_diff();
                        return Ok(());
                    }
                    _ => {}
                }
            }
            match key.code {
                KeyCode::F(6) => {
                    self.cycle_atari_controller();
                    return Ok(());
                }
                KeyCode::F(11) => {
                    self.toggle_atari_phosphor_blend();
                    return Ok(());
                }
                KeyCode::F(12) => {
                    self.toggle_atari_artifact_colors();
                    return Ok(());
                }
                KeyCode::Char('B') => {
                    self.toggle_atari_bw_mode();
                    return Ok(());
                }
                KeyCode::Char('L') => {
                    self.toggle_atari_left_diff();
                    return Ok(());
                }
                KeyCode::Char('D') => {
                    self.toggle_atari_right_diff();
                    return Ok(());
                }
                KeyCode::Char('P') => {
                    self.toggle_atari_pause_7800();
                    return Ok(());
                }
                KeyCode::Char('G') => {
                    self.pulse_atari_reset_switch();
                    return Ok(());
                }
                KeyCode::Char('S') => {
                    self.pulse_atari_select_switch();
                    return Ok(());
                }
                _ => {}
            }
        }

        if is_lynx {
            match key.code {
                KeyCode::F(6) => {
                    self.cycle_lynx_orientation();
                    return Ok(());
                }
                KeyCode::F(11) => {
                    self.toggle_lynx_lcd_grid();
                    return Ok(());
                }
                KeyCode::F(12) => {
                    self.toggle_lynx_lcd_color_correction();
                    return Ok(());
                }
                KeyCode::Up => {
                    self.press_gamepad_bit(0);
                    return Ok(());
                }
                KeyCode::Down => {
                    self.press_gamepad_bit(1);
                    return Ok(());
                }
                KeyCode::Left => {
                    self.press_gamepad_bit(2);
                    return Ok(());
                }
                KeyCode::Right => {
                    self.press_gamepad_bit(3);
                    return Ok(());
                }
                KeyCode::Char('z') => {
                    self.press_gamepad_bit(4);
                    return Ok(());
                }
                KeyCode::Char('x') => {
                    self.press_gamepad_bit(5);
                    return Ok(());
                }
                KeyCode::Char('w') | KeyCode::Char('a') => {
                    self.press_gamepad_bit(6); // OPT1
                    return Ok(());
                }
                KeyCode::Char('e') | KeyCode::Char('s') => {
                    self.press_gamepad_bit(7); // OPT2
                    return Ok(());
                }
                KeyCode::Enter => {
                    self.press_gamepad_bit(8); // PAUSE
                    return Ok(());
                }
                _ => {}
            }
        }

        if is_c64 {
            if key.code == KeyCode::F(3) || key.code == KeyCode::Char('C') {
                self.cycle_cpu_view();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.toggle_c64_borders();
                return Ok(());
            }
            if key.code == KeyCode::Char('J') {
                self.toggle_c64_joy_swap();
                return Ok(());
            }
            if key.code == KeyCode::Char('M') {
                self.toggle_c64_mouse_1351();
                return Ok(());
            }
        }

        if is_amiga {
            if key.code == KeyCode::F(12) {
                self.toggle_amiga_deinterlace();
                return Ok(());
            }
            if key.code == KeyCode::Char('T') {
                self.toggle_amiga_floppy_turbo();
                return Ok(());
            }
            if key.code == KeyCode::Char('M') {
                self.toggle_amiga_cd32_pad();
                return Ok(());
            }
        }

        if is_dos && key.code == KeyCode::F(12) {
            self.toggle_dos_cga_composite();
            return Ok(());
        }

        if is_fmtowns && key.code == KeyCode::F(12) {
            self.cycle_fmtowns_scanlines();
            return Ok(());
        }

        if is_mcd {
            if key.code == KeyCode::F(3) || key.code == KeyCode::Char('C') {
                self.cycle_cpu_view();
                return Ok(());
            }
            if key.code == KeyCode::F(6) {
                self.toggle_mcd_pad_mode();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_mcd_deinterlace();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.toggle_mcd_composite_blend();
                return Ok(());
            }
        }

        if is_ws {
            match key.code {
                KeyCode::F(6) => {
                    self.cycle_ws_orientation();
                    return Ok(());
                }
                KeyCode::F(11) => {
                    self.cycle_ws_mono_palette();
                    return Ok(());
                }
                KeyCode::F(12) => {
                    self.toggle_ws_lcd_color_correction();
                    return Ok(());
                }
                // WonderSwan X1..X4 (bits 0..3: Up, Right, Down, Left), Y1..Y4 (bits 4..7), A=8, B=9, Start=10.
                KeyCode::Up => {
                    self.press_gamepad_bit(0);
                    return Ok(());
                }
                KeyCode::Right => {
                    self.press_gamepad_bit(1);
                    return Ok(());
                }
                KeyCode::Down => {
                    self.press_gamepad_bit(2);
                    return Ok(());
                }
                KeyCode::Left => {
                    self.press_gamepad_bit(3);
                    return Ok(());
                }
                KeyCode::Char('w') => {
                    self.press_gamepad_bit(4);
                    return Ok(());
                }
                KeyCode::Char('d') => {
                    self.press_gamepad_bit(5);
                    return Ok(());
                }
                KeyCode::Char('s') => {
                    self.press_gamepad_bit(6);
                    return Ok(());
                }
                KeyCode::Char('a') => {
                    self.press_gamepad_bit(7);
                    return Ok(());
                }
                KeyCode::Char('z') => {
                    self.press_gamepad_bit(8);
                    return Ok(());
                }
                KeyCode::Char('x') => {
                    self.press_gamepad_bit(9);
                    return Ok(());
                }
                KeyCode::Enter => {
                    self.press_gamepad_bit(10);
                    return Ok(());
                }
                _ => {}
            }
        }

        if is_ngp {
            match key.code {
                KeyCode::F(3) | KeyCode::Char('C') => {
                    self.cycle_cpu_view();
                    return Ok(());
                }
                KeyCode::F(6) => {
                    self.toggle_ngp_lcd_color_correction();
                    return Ok(());
                }
                KeyCode::F(11) => {
                    self.cycle_ngp_mono_palette();
                    return Ok(());
                }
                // NGP handheld inputs: Up=0, Down=1, Left=2, Right=3, A=4, B=5, Option=6.
                KeyCode::Up => {
                    self.press_gamepad_bit(0);
                    return Ok(());
                }
                KeyCode::Down => {
                    self.press_gamepad_bit(1);
                    return Ok(());
                }
                KeyCode::Left => {
                    self.press_gamepad_bit(2);
                    return Ok(());
                }
                KeyCode::Right => {
                    self.press_gamepad_bit(3);
                    return Ok(());
                }
                KeyCode::Char('z') => {
                    self.press_gamepad_bit(4);
                    return Ok(());
                }
                KeyCode::Char('x') => {
                    self.press_gamepad_bit(5);
                    return Ok(());
                }
                KeyCode::Enter => {
                    self.press_gamepad_bit(6);
                    return Ok(());
                }
                _ => {}
            }
        }

        if is_vb {
            match key.code {
                KeyCode::F(6) => {
                    self.cycle_vb_stereo_mode();
                    return Ok(());
                }
                KeyCode::F(11) => {
                    self.toggle_vb_eye_select();
                    return Ok(());
                }
                KeyCode::F(12) => {
                    self.cycle_vb_parallax_scale();
                    return Ok(());
                }
                // Virtual Boy Dual-D-Pad: L-Pad=0..3, R-Pad=4..7 (i/k/j/l), A=8, B=9, L=10 (w), R=11 (e), Start=12, Select=13 (s).
                KeyCode::Up => {
                    self.press_gamepad_bit(0);
                    return Ok(());
                }
                KeyCode::Down => {
                    self.press_gamepad_bit(1);
                    return Ok(());
                }
                KeyCode::Left => {
                    self.press_gamepad_bit(2);
                    return Ok(());
                }
                KeyCode::Right => {
                    self.press_gamepad_bit(3);
                    return Ok(());
                }
                KeyCode::Char('i') => {
                    self.press_gamepad_bit(4);
                    return Ok(());
                }
                KeyCode::Char('k') => {
                    self.press_gamepad_bit(5);
                    return Ok(());
                }
                KeyCode::Char('j') => {
                    self.press_gamepad_bit(6);
                    return Ok(());
                }
                KeyCode::Char('l') => {
                    self.press_gamepad_bit(7);
                    return Ok(());
                }
                KeyCode::Char('z') => {
                    self.press_gamepad_bit(8);
                    return Ok(());
                }
                KeyCode::Char('x') => {
                    self.press_gamepad_bit(9);
                    return Ok(());
                }
                KeyCode::Char('w') => {
                    self.press_gamepad_bit(10);
                    return Ok(());
                }
                KeyCode::Char('e') => {
                    self.press_gamepad_bit(11);
                    return Ok(());
                }
                KeyCode::Enter => {
                    self.press_gamepad_bit(12);
                    return Ok(());
                }
                KeyCode::Char('s') => {
                    self.press_gamepad_bit(13);
                    return Ok(());
                }
                _ => {}
            }
        }

        if is_saturn {
            if key.code == KeyCode::F(3) || key.code == KeyCode::Char('C') {
                self.cycle_cpu_view();
                return Ok(());
            }
            if key.code == KeyCode::F(6) {
                self.toggle_saturn_mesh_smooth();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_saturn_deinterlace();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.cycle_saturn_scale();
                return Ok(());
            }
            if key.code == KeyCode::Char('M') {
                self.toggle_saturn_pad_mode();
                return Ok(());
            }
            if key.modifiers.contains(KeyModifiers::SHIFT) {
                match key.code {
                    KeyCode::Up => {
                        self.nudge_saturn_analog(0, -8_192);
                        return Ok(());
                    }
                    KeyCode::Down => {
                        self.nudge_saturn_analog(0, 8_192);
                        return Ok(());
                    }
                    KeyCode::Left => {
                        self.nudge_saturn_analog(-8_192, 0);
                        return Ok(());
                    }
                    KeyCode::Right => {
                        self.nudge_saturn_analog(8_192, 0);
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        if is_sega32x {
            if key.code == KeyCode::F(3) || key.code == KeyCode::Char('C') {
                self.cycle_cpu_view();
                return Ok(());
            }
            if key.code == KeyCode::F(6) {
                self.toggle_sega32x_pad_mode();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.toggle_sega32x_composite_blend();
                return Ok(());
            }
        }

        if is_neogeo {
            match key.code {
                KeyCode::F(3) | KeyCode::Char('C') => {
                    self.cycle_cpu_view();
                    return Ok(());
                }
                KeyCode::F(6) => {
                    self.toggle_neogeo_crop_overscan();
                    return Ok(());
                }
                KeyCode::F(11) => {
                    self.toggle_neogeo_sprite_limit();
                    return Ok(());
                }
                // Locked Neo Geo P1 arcade buttons (bits 4..=12: A,B,C,D,Start,Select,Coin,Service,Test)
                KeyCode::Char('z') => {
                    self.press_gamepad_bit(4);
                    return Ok(());
                }
                KeyCode::Char('x') => {
                    self.press_gamepad_bit(5);
                    return Ok(());
                }
                KeyCode::Char('a') => {
                    self.press_gamepad_bit(6);
                    return Ok(());
                }
                KeyCode::Char('d') => {
                    self.press_gamepad_bit(7);
                    return Ok(());
                }
                KeyCode::Enter => {
                    self.press_gamepad_bit(8);
                    return Ok(());
                }
                KeyCode::Char('s') => {
                    self.press_gamepad_bit(9);
                    return Ok(());
                }
                KeyCode::Char('w') => {
                    self.press_gamepad_bit(10);
                    return Ok(());
                }
                KeyCode::Char('e') => {
                    self.press_gamepad_bit(11);
                    return Ok(());
                }
                KeyCode::Char('5') => {
                    self.press_gamepad_bit(12);
                    return Ok(());
                }
                _ => {}
            }
        }

        if is_cps {
            match key.code {
                KeyCode::F(3) | KeyCode::Char('C') => {
                    self.cycle_cpu_view();
                    return Ok(());
                }
                KeyCode::F(6) => {
                    self.cycle_cps_rotation();
                    return Ok(());
                }
                KeyCode::F(11) => {
                    self.toggle_cps_qsound_echo();
                    return Ok(());
                }
                // Locked CPS P1 6-button arcade inputs (bits 4..=13: LP,MP,HP,LK,MK,HK,Start,Coin,Service,Test)
                KeyCode::Char('z') => {
                    self.press_gamepad_bit(4);
                    return Ok(());
                }
                KeyCode::Char('x') => {
                    self.press_gamepad_bit(5);
                    return Ok(());
                }
                KeyCode::Char('e') => {
                    self.press_gamepad_bit(6);
                    return Ok(());
                }
                KeyCode::Char('a') => {
                    self.press_gamepad_bit(7);
                    return Ok(());
                }
                KeyCode::Char('s') => {
                    self.press_gamepad_bit(8);
                    return Ok(());
                }
                KeyCode::Char('d') => {
                    self.press_gamepad_bit(9);
                    return Ok(());
                }
                KeyCode::Enter => {
                    self.press_gamepad_bit(10);
                    return Ok(());
                }
                KeyCode::Char('w') => {
                    self.press_gamepad_bit(11);
                    return Ok(());
                }
                KeyCode::Char('5') => {
                    self.press_gamepad_bit(12);
                    return Ok(());
                }
                KeyCode::Char('6') => {
                    self.press_gamepad_bit(13);
                    return Ok(());
                }
                _ => {}
            }
        }

        if is_dc {
            if key.code == KeyCode::F(3) || key.code == KeyCode::Char('C') {
                self.cycle_dc_reg_bank();
                return Ok(());
            }
            if key.code == KeyCode::F(6) {
                self.toggle_dc_oit();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_dc_modifier_volumes();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.cycle_dc_scale();
                return Ok(());
            }
            if key.code == KeyCode::Char('V') {
                self.toggle_dc_vmu_lcd();
                return Ok(());
            }
            if key.code == KeyCode::Char('M') {
                self.cycle_dc_p1_maple();
                return Ok(());
            }
            if key.modifiers.contains(KeyModifiers::SHIFT) {
                match key.code {
                    KeyCode::Up => {
                        self.nudge_dc_analog(0, -8_192);
                        return Ok(());
                    }
                    KeyCode::Down => {
                        self.nudge_dc_analog(0, 8_192);
                        return Ok(());
                    }
                    KeyCode::Left => {
                        self.nudge_dc_analog(-8_192, 0);
                        return Ok(());
                    }
                    KeyCode::Right => {
                        self.nudge_dc_analog(8_192, 0);
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        if is_n64 {
            if key.code == KeyCode::F(3) || key.code == KeyCode::Char('C') {
                self.cycle_n64_reg_bank();
                return Ok(());
            }
            if key.code == KeyCode::F(6) {
                self.toggle_n64_rsp_mode();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_n64_rdp_mode();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.cycle_n64_scale();
                return Ok(());
            }
            if key.code == KeyCode::Char('M') {
                self.cycle_n64_p1_pak();
                return Ok(());
            }
            if key.modifiers.contains(KeyModifiers::SHIFT) {
                match key.code {
                    KeyCode::Up => {
                        self.nudge_n64_analog(0, -8_192);
                        return Ok(());
                    }
                    KeyCode::Down => {
                        self.nudge_n64_analog(0, 8_192);
                        return Ok(());
                    }
                    KeyCode::Left => {
                        self.nudge_n64_analog(-8_192, 0);
                        return Ok(());
                    }
                    KeyCode::Right => {
                        self.nudge_n64_analog(8_192, 0);
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        if is_md {
            if key.code == KeyCode::F(6) {
                self.toggle_md_pad_mode();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_md_sprite_limit();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.toggle_md_composite_blend();
                return Ok(());
            }
        }

        if is_sms {
            if key.code == KeyCode::F(6) {
                self.cycle_sms_fm_mode();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_sms_sprite_limit();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.toggle_sms_gg_lcd_cc();
                return Ok(());
            }
        }

        if is_pce {
            if key.code == KeyCode::F(6) {
                self.toggle_pce_color_space();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_pce_sprite_limit();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.toggle_pce_pad_mode();
                return Ok(());
            }
        }

        if is_psx {
            if key.code == KeyCode::F(3) || key.code == KeyCode::Char('C') {
                self.cycle_psx_reg_bank();
                return Ok(());
            }
            if key.code == KeyCode::F(6) {
                self.toggle_psx_pgxp();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_psx_dithering();
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.cycle_psx_scale();
                return Ok(());
            }
            if key.code == KeyCode::Char('M') {
                self.toggle_psx_controller_mode();
                return Ok(());
            }
            if key.modifiers.contains(KeyModifiers::SHIFT) {
                match key.code {
                    KeyCode::Up => {
                        self.nudge_psx_analog(0, -8_192);
                        return Ok(());
                    }
                    KeyCode::Down => {
                        self.nudge_psx_analog(0, 8_192);
                        return Ok(());
                    }
                    KeyCode::Left => {
                        self.nudge_psx_analog(-8_192, 0);
                        return Ok(());
                    }
                    KeyCode::Right => {
                        self.nudge_psx_analog(8_192, 0);
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        if is_gba && key.code == KeyCode::F(6) {
            self.toggle_gba_lcd_color_correction();
            return Ok(());
        }

        if is_gb {
            if key.code == KeyCode::F(6) {
                self.toggle_gb_color_correction();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.cycle_gb_dmg_palette();
                return Ok(());
            }
        }

        // Multi-CPU view toggle (`F3`/`C`) on SNES (65C816/SPC700/Coproc), NDS (ARM9/ARM7),
        // PC-8801 (Main Z80 / Sub Z80), and Mega Drive (M68000 / Z80), or MIPS32/FPU/VFPU register bank cycle on PSP.
        if (is_snes || is_nds || is_pc88 || is_md)
            && (key.code == KeyCode::F(3) || key.code == KeyCode::Char('C'))
        {
            self.cycle_cpu_view();
            return Ok(());
        }
        if is_pc88 && key.code == KeyCode::F(12) {
            self.toggle_pc88_scanlines();
            return Ok(());
        }
        if is_x68k && (key.code == KeyCode::F(3) || key.code == KeyCode::Char('C')) {
            self.cycle_x68k_reg_bank();
            return Ok(());
        }
        if is_pc98 && key.code == KeyCode::F(12) {
            self.toggle_pc98_scanlines();
            return Ok(());
        }
        if is_psp && (key.code == KeyCode::F(3) || key.code == KeyCode::Char('C')) {
            self.cycle_psp_reg_bank();
            return Ok(());
        }
        if is_psp && key.modifiers.contains(KeyModifiers::SHIFT) {
            match key.code {
                KeyCode::Up => {
                    self.nudge_psp_analog(0, -8_192);
                    return Ok(());
                }
                KeyCode::Down => {
                    self.nudge_psp_analog(0, 8_192);
                    return Ok(());
                }
                KeyCode::Left => {
                    self.nudge_psp_analog(-8_192, 0);
                    return Ok(());
                }
                KeyCode::Right => {
                    self.nudge_psp_analog(8_192, 0);
                    return Ok(());
                }
                _ => {}
            }
        }

        // NDS-specific hotkeys: Dual-Screen Layout (`F6`/`L`), Layer engine target (`F11`),
        // Sub-engine layers (`Alt+1..Alt+5`), Synthetic Mic Blow (`F12`/`k`/`K`),
        // Synthetic Touch (`t` + `Shift+Arrows`), and Lid Close (`l`).
        if is_nds {
            if key.code == KeyCode::F(6) || key.code == KeyCode::Char('L') {
                self.toggle_nds_screen_layout();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.nds_layer_target_sub = !self.nds_layer_target_sub;
                self.status_message = if self.nds_layer_target_sub {
                    String::from("NDS Layer Keys [5-9] -> Sub Engine B (BG0..BG3/OBJ)")
                } else {
                    String::from("NDS Layer Keys [5-9] -> Main Engine A (BG0..BG3/OBJ)")
                };
                return Ok(());
            }
            if key.code == KeyCode::F(12) {
                self.pulse_nds_mic_blow();
                return Ok(());
            }
            if key.modifiers.contains(KeyModifiers::ALT) {
                match key.code {
                    KeyCode::Char('1') => {
                        self.toggle_nds_layer(true, nds_layer_mask::BG0);
                        return Ok(());
                    }
                    KeyCode::Char('2') => {
                        self.toggle_nds_layer(true, nds_layer_mask::BG1);
                        return Ok(());
                    }
                    KeyCode::Char('3') => {
                        self.toggle_nds_layer(true, nds_layer_mask::BG2);
                        return Ok(());
                    }
                    KeyCode::Char('4') => {
                        self.toggle_nds_layer(true, nds_layer_mask::BG3);
                        return Ok(());
                    }
                    KeyCode::Char('5') => {
                        self.toggle_nds_layer(true, nds_layer_mask::OBJ);
                        return Ok(());
                    }
                    _ => {}
                }
            }
            if key.modifiers.contains(KeyModifiers::SHIFT) {
                match key.code {
                    KeyCode::Up => {
                        self.nds_touch_y = (self.nds_touch_y - 8).clamp(0, 191);
                        self.status_message = format!(
                            "NDS Touch cursor: ({}, {})",
                            self.nds_touch_x, self.nds_touch_y
                        );
                        return Ok(());
                    }
                    KeyCode::Down => {
                        self.nds_touch_y = (self.nds_touch_y + 8).clamp(0, 191);
                        self.status_message = format!(
                            "NDS Touch cursor: ({}, {})",
                            self.nds_touch_x, self.nds_touch_y
                        );
                        return Ok(());
                    }
                    KeyCode::Left => {
                        self.nds_touch_x = (self.nds_touch_x - 8).clamp(0, 255);
                        self.status_message = format!(
                            "NDS Touch cursor: ({}, {})",
                            self.nds_touch_x, self.nds_touch_y
                        );
                        return Ok(());
                    }
                    KeyCode::Right => {
                        self.nds_touch_x = (self.nds_touch_x + 8).clamp(0, 255);
                        self.status_message = format!(
                            "NDS Touch cursor: ({}, {})",
                            self.nds_touch_x, self.nds_touch_y
                        );
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        // SNES-specific modifier / function shortcuts: Mouse mode (`F6`/`M`),
        // Mouse port (`F11`), and BG1..BG4/OBJ layer toggles (`5..9` or `Alt+1..Alt+5`).
        if is_snes {
            if key.code == KeyCode::F(6) || key.code == KeyCode::Char('M') {
                self.toggle_snes_mouse_mode();
                return Ok(());
            }
            if key.code == KeyCode::F(11) {
                self.toggle_snes_mouse_port();
                return Ok(());
            }
            if key.modifiers.contains(KeyModifiers::ALT) {
                match key.code {
                    KeyCode::Char('1') => {
                        self.toggle_snes_layer(snes_layer_mask::BG1);
                        return Ok(());
                    }
                    KeyCode::Char('2') => {
                        self.toggle_snes_layer(snes_layer_mask::BG2);
                        return Ok(());
                    }
                    KeyCode::Char('3') => {
                        self.toggle_snes_layer(snes_layer_mask::BG3);
                        return Ok(());
                    }
                    KeyCode::Char('4') => {
                        self.toggle_snes_layer(snes_layer_mask::BG4);
                        return Ok(());
                    }
                    KeyCode::Char('5') => {
                        self.toggle_snes_layer(snes_layer_mask::OBJ);
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        // MSX & PC-8801 normal-mode modifier hotkeys: Cassette transport (Ctrl+R / Ctrl+F) and Drive 2 / Floppy B swap (Shift+F8 / Alt+8).
        if (is_msx || is_pc88) && key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('r') | KeyCode::Char('R') => {
                    self.cassette_rewind();
                    return Ok(());
                }
                KeyCode::Char('f') | KeyCode::Char('F') => {
                    self.cassette_fast_forward();
                    return Ok(());
                }
                _ => {}
            }
        }
        if (is_msx || is_pc88 || is_x68k || is_pc98 || is_dos || is_fmtowns || is_amiga)
            && ((key.code == KeyCode::F(8) && key.modifiers.contains(KeyModifiers::SHIFT))
                || (key.code == KeyCode::Char('8') && key.modifiers.contains(KeyModifiers::ALT)))
        {
            self.prompt_mode = Some(PromptKind::SwapFloppyB);
            self.prompt_input.clear();
            self.status_message = if is_x68k {
                String::from("Swap FDD1 (.xdf/.dim) path (empty = eject): ")
            } else if is_pc88 {
                String::from("Swap Drive 2 path (empty = eject): ")
            } else if is_pc98 || is_fmtowns {
                String::from("Swap FDD1 path (empty = eject): ")
            } else if is_dos {
                String::from("Swap FDD B path (empty = eject): ")
            } else if is_amiga {
                String::from("Swap DF1 (.adf) path (empty = eject): ")
            } else {
                String::from("Swap Floppy B path (empty = eject): ")
            };
            return Ok(());
        }

        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => {
                if self.show_help {
                    self.show_help = false;
                } else {
                    self.should_quit = true;
                }
            }
            KeyCode::Char('?') | KeyCode::F(1) => {
                self.show_help = !self.show_help;
            }
            // Panel visibility toggles (1..4) and SNES PPU layer toggles (5..9)
            KeyCode::Char('1') => self.toggle_panel(0),
            KeyCode::Char('2') => self.toggle_panel(1),
            KeyCode::Char('3') => self.toggle_panel(2),
            KeyCode::Char('4') => self.toggle_panel(3),
            KeyCode::Char('5') if is_snes => self.toggle_snes_layer(snes_layer_mask::BG1),
            KeyCode::Char('6') if is_snes => self.toggle_snes_layer(snes_layer_mask::BG2),
            KeyCode::Char('7') if is_snes => self.toggle_snes_layer(snes_layer_mask::BG3),
            KeyCode::Char('8') if is_snes => self.toggle_snes_layer(snes_layer_mask::BG4),
            KeyCode::Char('9') if is_snes => self.toggle_snes_layer(snes_layer_mask::OBJ),
            KeyCode::Char('5') if is_nds => {
                self.toggle_nds_layer(self.nds_layer_target_sub, nds_layer_mask::BG0)
            }
            KeyCode::Char('6') if is_nds => {
                self.toggle_nds_layer(self.nds_layer_target_sub, nds_layer_mask::BG1)
            }
            KeyCode::Char('7') if is_nds => {
                self.toggle_nds_layer(self.nds_layer_target_sub, nds_layer_mask::BG2)
            }
            KeyCode::Char('8') if is_nds => {
                self.toggle_nds_layer(self.nds_layer_target_sub, nds_layer_mask::BG3)
            }
            KeyCode::Char('9') if is_nds => {
                self.toggle_nds_layer(self.nds_layer_target_sub, nds_layer_mask::OBJ)
            }
            KeyCode::Char('5') if is_gba => self.toggle_gba_layer(gba_layer_mask::BG0),
            KeyCode::Char('6') if is_gba => self.toggle_gba_layer(gba_layer_mask::BG1),
            KeyCode::Char('7') if is_gba => self.toggle_gba_layer(gba_layer_mask::BG2),
            KeyCode::Char('8') if is_gba => self.toggle_gba_layer(gba_layer_mask::BG3),
            KeyCode::Char('9') if is_gba => self.toggle_gba_layer(gba_layer_mask::OBJ),
            KeyCode::Char('5') if is_psx => {
                self.press_gamepad_bit(button_bits::L2.trailing_zeros() as usize)
            }
            KeyCode::Char('6') if is_psx => {
                self.press_gamepad_bit(button_bits::R2.trailing_zeros() as usize)
            }
            KeyCode::Char('7') if is_psx => {
                self.press_gamepad_bit(button_bits::L3.trailing_zeros() as usize)
            }
            KeyCode::Char('8') if is_psx => {
                self.press_gamepad_bit(button_bits::R3.trailing_zeros() as usize)
            }
            KeyCode::Char('5') if is_n64 => {
                self.press_gamepad_bit(button_bits::C_UP.trailing_zeros() as usize)
            }
            KeyCode::Char('6') if is_n64 => {
                self.press_gamepad_bit(button_bits::C_DOWN.trailing_zeros() as usize)
            }
            KeyCode::Char('7') if is_n64 => {
                self.press_gamepad_bit(button_bits::C_LEFT.trailing_zeros() as usize)
            }
            KeyCode::Char('8') if is_n64 => {
                self.press_gamepad_bit(button_bits::C_RIGHT.trailing_zeros() as usize)
            }
            KeyCode::Char('5') if is_x68k => self.toggle_x68k_layer(0),
            KeyCode::Char('6') if is_x68k => self.toggle_x68k_layer(1),
            KeyCode::Char('7') if is_x68k => self.toggle_x68k_layer(2),
            KeyCode::Char('8') if is_x68k => self.toggle_x68k_layer(3),
            KeyCode::Char('9') if is_x68k => self.toggle_x68k_layer(4),
            KeyCode::Char('5') if is_saturn => {
                self.press_gamepad_bit(button_bits::C_RIGHT.trailing_zeros() as usize)
            }
            KeyCode::Char('6') if is_saturn => {
                self.press_gamepad_bit(button_bits::Z.trailing_zeros() as usize)
            }
            // Execution controls: Space passes through to Space key on MSX/PC-88/X68k/PC-98, pauses on consoles; `p`/F2 pause everywhere.
            KeyCode::Char(' ') => {
                if is_msx {
                    #[cfg(feature = "sys-msx")]
                    self.press_msx_key(MsxKey::Space, false);
                } else if is_pc88 {
                    #[cfg(feature = "sys-pc88")]
                    self.press_pc88_matrix(9, 6);
                } else if is_x68k {
                    #[cfg(feature = "sys-x68k")]
                    self.press_x68k_scancode(0x35);
                } else if is_pc98 {
                    #[cfg(feature = "sys-pc98")]
                    self.press_pc98_scancode(0x34);
                } else if is_dos {
                    #[cfg(feature = "sys-dos")]
                    self.press_dos_slot(0x39);
                } else if is_fmtowns {
                    #[cfg(feature = "sys-fmtowns")]
                    self.press_fmtowns_scancode(0x35);
                } else if is_c64 {
                    #[cfg(feature = "sys-c64")]
                    self.press_c64_matrix(7, 4);
                } else if is_amiga {
                    #[cfg(feature = "sys-amiga")]
                    self.press_amiga_scancode(0x40);
                } else {
                    self.toggle_pause();
                }
            }
            KeyCode::Char('p') | KeyCode::F(2) => {
                self.toggle_pause();
            }
            KeyCode::F(7) | KeyCode::Char('n') => {
                self.step_instruction()?;
            }
            KeyCode::F(8) => {
                if is_msx
                    || is_pc88
                    || is_x68k
                    || is_pc98
                    || is_dos
                    || is_fmtowns
                    || is_c64
                    || is_amiga
                {
                    self.prompt_mode = Some(PromptKind::SwapFloppyA);
                    self.prompt_input.clear();
                    self.status_message = if is_x68k {
                        String::from("Swap FDD0 (.xdf/.dim) path (empty = eject): ")
                    } else if is_pc88 {
                        String::from("Swap Drive 1 path (empty = eject): ")
                    } else if is_pc98 || is_fmtowns {
                        String::from("Swap FDD0 path (empty = eject): ")
                    } else if is_dos {
                        String::from("Swap FDD A path (empty = eject): ")
                    } else if is_c64 {
                        String::from("Swap DISK8 (.d64/.g64) path (empty = eject): ")
                    } else if is_amiga {
                        String::from("Swap DF0 (.adf) path (empty = eject): ")
                    } else {
                        String::from("Swap Floppy A path (empty = eject): ")
                    };
                } else {
                    self.running = false;
                    self.step_frame()?;
                    self.status_message = format!("Stepped 1 frame (#{})", self.total_frames);
                }
            }
            KeyCode::Char('.') => {
                self.running = false;
                self.step_frame()?;
                self.status_message = format!("Stepped 1 frame (#{})", self.total_frames);
            }
            KeyCode::Tab => {
                self.fast_forward = !self.fast_forward;
                self.status_message = if self.fast_forward {
                    String::from("Fast-Forward ON (4x)")
                } else {
                    String::from("Fast-Forward OFF (1x)")
                };
            }
            // SaveState / LoadState / Slot cycle
            KeyCode::F(5) => self.save_active_slot(),
            KeyCode::F(9) => self.load_active_slot(),
            KeyCode::Char('[') => {
                self.active_slot = (self.active_slot + 9) % 10;
                self.status_message = format!("Selected SaveState slot {}", self.active_slot);
            }
            KeyCode::Char(']') => {
                self.active_slot = (self.active_slot + 1) % 10;
                self.status_message = format!("Selected SaveState slot {}", self.active_slot);
            }
            // Rewind step
            KeyCode::Char('r') | KeyCode::Backspace => {
                self.rewind_step(1);
            }
            KeyCode::Char('R') => {
                self.rewind_step(10);
            }
            // Movie record toggle
            KeyCode::F(10) => {
                self.toggle_movie_recording();
            }
            // Audio mute toggle
            KeyCode::Char('m') => {
                let muted = self.audio.toggle_mute();
                self.status_message = if muted {
                    String::from("Audio muted")
                } else if self.audio.has_live_backend() {
                    String::from("Audio unmuted (live)")
                } else {
                    String::from("Audio unmuted (silent stub; build with --features tui-audio)")
                };
            }
            // Reset
            KeyCode::F(4) => {
                self.machine.reset(ResetKind::Soft);
                self.refresh_inspector_cache();
                self.status_message = String::from("Soft reset issued");
            }
            // Debugger & Memory / Cheat controls
            KeyCode::Char('b') => self.toggle_breakpoint_at_pc(),
            KeyCode::Char('v') => {
                if !self.inspector_cache.regions.is_empty() {
                    self.selected_region_idx =
                        (self.selected_region_idx + 1) % self.inspector_cache.regions.len();
                    self.mem_scroll_offset = 0;
                    self.refresh_inspector_cache();
                    let name = self.inspector_cache.regions[self.selected_region_idx].name;
                    self.status_message = format!("Memory region: {name}");
                }
            }
            KeyCode::PageDown => {
                self.mem_scroll_offset = self.mem_scroll_offset.saturating_add(128);
                self.refresh_inspector_cache();
            }
            KeyCode::PageUp => {
                self.mem_scroll_offset = self.mem_scroll_offset.saturating_sub(128);
                self.refresh_inspector_cache();
            }
            KeyCode::Char('=') => {
                self.prompt_mode = Some(PromptKind::RamExactSearch);
                self.prompt_input.clear();
                self.status_message = String::from("RAM Exact Search (dec or 0xHEX): ");
            }
            KeyCode::Char('c') => {
                self.prompt_mode = Some(PromptKind::AddCheatCode);
                self.prompt_input.clear();
                self.status_message = String::from("Add Cheat (Game Genie / PAR / ADDR:VAL): ");
            }
            KeyCode::Char('g') => {
                self.prompt_mode = Some(PromptKind::GotoMemoryAddr);
                self.prompt_input.clear();
                self.status_message = String::from("Memory hex address (e.g. 0200): ");
            }
            KeyCode::Char('+') => self.apply_ram_search(SearchFilter::Increased, false),
            KeyCode::Char('-') => self.apply_ram_search(SearchFilter::Decreased, false),
            KeyCode::Char('!') => self.apply_ram_search(SearchFilter::Changed, false),
            KeyCode::Char('0') => {
                let mem = self.read_selected_region_all();
                self.ram_searcher.start(&mem, SearchWidth::U8, None);
                self.status_message = format!(
                    "RAM search reset ({} addresses snapshotted)",
                    self.ram_searcher.candidates().len()
                );
            }
            // Gamepad P1 controls (+ SNES 12-button & Mouse mode, + MSX cursor/Return convenience)
            KeyCode::Up => {
                if is_snes && self.snes_mouse_mode {
                    let step = if key.modifiers.contains(KeyModifiers::SHIFT) {
                        2
                    } else {
                        8
                    };
                    self.mouse_delta_y = self.mouse_delta_y.saturating_sub(step);
                } else {
                    self.press_gamepad_bit(button_bits::UP.trailing_zeros() as usize);
                    #[cfg(feature = "sys-msx")]
                    if is_msx {
                        self.press_msx_key(MsxKey::Up, false);
                    }
                    #[cfg(feature = "sys-pc88")]
                    if is_pc88 {
                        self.press_pc88_matrix(8, 1);
                    }
                    #[cfg(feature = "sys-x68k")]
                    if is_x68k {
                        self.press_x68k_scancode(0x3C);
                    }
                    #[cfg(feature = "sys-pc98")]
                    if is_pc98 {
                        self.press_pc98_scancode(0x3A);
                    }
                    #[cfg(feature = "sys-dos")]
                    if is_dos {
                        self.press_dos_slot(0x60);
                    }
                    #[cfg(feature = "sys-fmtowns")]
                    if is_fmtowns {
                        self.press_fmtowns_scancode(0x4D);
                    }
                    #[cfg(feature = "sys-c64")]
                    if is_c64 {
                        self.press_c64_matrix(0, 7);
                        self.press_c64_matrix(6, 4);
                    }
                    #[cfg(feature = "sys-amiga")]
                    if is_amiga {
                        self.press_amiga_scancode(0x4C);
                    }
                }
            }
            KeyCode::Down => {
                if is_snes && self.snes_mouse_mode {
                    let step = if key.modifiers.contains(KeyModifiers::SHIFT) {
                        2
                    } else {
                        8
                    };
                    self.mouse_delta_y = self.mouse_delta_y.saturating_add(step);
                } else {
                    self.press_gamepad_bit(button_bits::DOWN.trailing_zeros() as usize);
                    #[cfg(feature = "sys-msx")]
                    if is_msx {
                        self.press_msx_key(MsxKey::Down, false);
                    }
                    #[cfg(feature = "sys-pc88")]
                    if is_pc88 {
                        self.press_pc88_matrix(10, 1);
                    }
                    #[cfg(feature = "sys-x68k")]
                    if is_x68k {
                        self.press_x68k_scancode(0x3E);
                    }
                    #[cfg(feature = "sys-pc98")]
                    if is_pc98 {
                        self.press_pc98_scancode(0x3D);
                    }
                    #[cfg(feature = "sys-dos")]
                    if is_dos {
                        self.press_dos_slot(0x61);
                    }
                    #[cfg(feature = "sys-fmtowns")]
                    if is_fmtowns {
                        self.press_fmtowns_scancode(0x50);
                    }
                    #[cfg(feature = "sys-c64")]
                    if is_c64 {
                        self.press_c64_matrix(0, 7);
                    }
                    #[cfg(feature = "sys-amiga")]
                    if is_amiga {
                        self.press_amiga_scancode(0x4D);
                    }
                }
            }
            KeyCode::Left => {
                if is_snes && self.snes_mouse_mode {
                    let step = if key.modifiers.contains(KeyModifiers::SHIFT) {
                        2
                    } else {
                        8
                    };
                    self.mouse_delta_x = self.mouse_delta_x.saturating_sub(step);
                } else {
                    self.press_gamepad_bit(button_bits::LEFT.trailing_zeros() as usize);
                    #[cfg(feature = "sys-msx")]
                    if is_msx {
                        self.press_msx_key(MsxKey::Left, false);
                    }
                    #[cfg(feature = "sys-pc88")]
                    if is_pc88 {
                        self.press_pc88_matrix(10, 2);
                    }
                    #[cfg(feature = "sys-x68k")]
                    if is_x68k {
                        self.press_x68k_scancode(0x3B);
                    }
                    #[cfg(feature = "sys-pc98")]
                    if is_pc98 {
                        self.press_pc98_scancode(0x3B);
                    }
                    #[cfg(feature = "sys-dos")]
                    if is_dos {
                        self.press_dos_slot(0x62);
                    }
                    #[cfg(feature = "sys-fmtowns")]
                    if is_fmtowns {
                        self.press_fmtowns_scancode(0x4F);
                    }
                    #[cfg(feature = "sys-c64")]
                    if is_c64 {
                        self.press_c64_matrix(0, 2);
                        self.press_c64_matrix(6, 4);
                    }
                    #[cfg(feature = "sys-amiga")]
                    if is_amiga {
                        self.press_amiga_scancode(0x4F);
                    }
                }
            }
            KeyCode::Right => {
                if is_snes && self.snes_mouse_mode {
                    let step = if key.modifiers.contains(KeyModifiers::SHIFT) {
                        2
                    } else {
                        8
                    };
                    self.mouse_delta_x = self.mouse_delta_x.saturating_add(step);
                } else {
                    self.press_gamepad_bit(button_bits::RIGHT.trailing_zeros() as usize);
                    #[cfg(feature = "sys-msx")]
                    if is_msx {
                        self.press_msx_key(MsxKey::Right, false);
                    }
                    #[cfg(feature = "sys-pc88")]
                    if is_pc88 {
                        self.press_pc88_matrix(8, 2);
                    }
                    #[cfg(feature = "sys-x68k")]
                    if is_x68k {
                        self.press_x68k_scancode(0x3D);
                    }
                    #[cfg(feature = "sys-pc98")]
                    if is_pc98 {
                        self.press_pc98_scancode(0x3C);
                    }
                    #[cfg(feature = "sys-dos")]
                    if is_dos {
                        self.press_dos_slot(0x63);
                    }
                    #[cfg(feature = "sys-fmtowns")]
                    if is_fmtowns {
                        self.press_fmtowns_scancode(0x51);
                    }
                    #[cfg(feature = "sys-c64")]
                    if is_c64 {
                        self.press_c64_matrix(0, 2);
                    }
                    #[cfg(feature = "sys-amiga")]
                    if is_amiga {
                        self.press_amiga_scancode(0x4E);
                    }
                }
            }
            KeyCode::Char('z') => {
                if is_snes && self.snes_mouse_mode {
                    self.mouse_button_hold[0] = 6;
                } else {
                    self.press_gamepad_bit(button_bits::A.trailing_zeros() as usize);
                }
            }
            KeyCode::Char('x') => {
                if is_snes && self.snes_mouse_mode {
                    self.mouse_button_hold[1] = 6;
                } else {
                    self.press_gamepad_bit(button_bits::B.trailing_zeros() as usize);
                }
            }
            KeyCode::Char('a')
                if is_snes
                    || is_nds
                    || is_psp
                    || is_psx
                    || is_pce
                    || is_md
                    || is_x68k
                    || is_dc
                    || is_saturn
                    || is_sega32x
                    || is_fmtowns
                    || is_mcd
                    || is_amiga =>
            {
                self.press_gamepad_bit(button_bits::Y.trailing_zeros() as usize);
            }
            KeyCode::Char('d')
                if is_snes
                    || is_nds
                    || is_psp
                    || is_psx
                    || is_pce
                    || is_md
                    || is_x68k
                    || is_dc
                    || is_saturn
                    || is_sega32x
                    || is_fmtowns
                    || is_mcd
                    || is_amiga =>
            {
                self.press_gamepad_bit(button_bits::X.trailing_zeros() as usize);
            }
            KeyCode::Char('a') if is_n64 => {
                self.press_gamepad_bit(button_bits::Z.trailing_zeros() as usize);
            }
            KeyCode::Char('w') if is_md || is_x68k || is_sega32x || is_fmtowns || is_mcd => {
                self.press_gamepad_bit(button_bits::Z.trailing_zeros() as usize);
            }
            KeyCode::Char('w')
                if is_snes
                    || is_nds
                    || is_psp
                    || is_gba
                    || is_psx
                    || is_pce
                    || is_n64
                    || is_dc
                    || is_saturn
                    || is_amiga =>
            {
                self.press_gamepad_bit(button_bits::L.trailing_zeros() as usize);
            }
            KeyCode::Char('e')
                if is_snes
                    || is_nds
                    || is_psp
                    || is_gba
                    || is_psx
                    || is_pce
                    || is_md
                    || is_x68k
                    || is_n64
                    || is_dc
                    || is_saturn
                    || is_sega32x
                    || is_fmtowns
                    || is_mcd
                    || is_amiga =>
            {
                self.press_gamepad_bit(button_bits::R.trailing_zeros() as usize);
            }
            KeyCode::Char('h') if is_psp => {
                self.press_gamepad_bit(button_bits::HOME.trailing_zeros() as usize);
            }
            KeyCode::Char('H') if is_psp => self.toggle_psp_hold(),
            KeyCode::Char('i') if is_psp => self.pulse_psp_analog(0, -28_000),
            KeyCode::Char('k') if is_psp => self.pulse_psp_analog(0, 28_000),
            KeyCode::Char('j') if is_psp => self.pulse_psp_analog(-28_000, 0),
            KeyCode::Char('l') if is_psp => self.pulse_psp_analog(28_000, 0),
            KeyCode::Char('o') if is_psp => self.center_psp_analog(),
            KeyCode::Char('i') if is_psx => self.pulse_psx_analog(0, -28_000),
            KeyCode::Char('k') if is_psx => self.pulse_psx_analog(0, 28_000),
            KeyCode::Char('j') if is_psx => self.pulse_psx_analog(-28_000, 0),
            KeyCode::Char('l') if is_psx => self.pulse_psx_analog(28_000, 0),
            KeyCode::Char('o') if is_psx => self.center_psx_analog(),
            KeyCode::Char('i') if is_n64 => self.pulse_n64_analog(0, -28_000),
            KeyCode::Char('k') if is_n64 => self.pulse_n64_analog(0, 28_000),
            KeyCode::Char('j') if is_n64 => self.pulse_n64_analog(-28_000, 0),
            KeyCode::Char('l') if is_n64 => self.pulse_n64_analog(28_000, 0),
            KeyCode::Char('o') if is_n64 => self.center_n64_analog(),
            KeyCode::Char('i') if is_dc => self.pulse_dc_analog(0, -28_000),
            KeyCode::Char('k') if is_dc => self.pulse_dc_analog(0, 28_000),
            KeyCode::Char('j') if is_dc => self.pulse_dc_analog(-28_000, 0),
            KeyCode::Char('l') if is_dc => self.pulse_dc_analog(28_000, 0),
            KeyCode::Char('o') if is_dc => self.center_dc_analog(),
            KeyCode::Char('i') if is_saturn => self.pulse_saturn_analog(0, -28_000),
            KeyCode::Char('k') if is_saturn => self.pulse_saturn_analog(0, 28_000),
            KeyCode::Char('j') if is_saturn => self.pulse_saturn_analog(-28_000, 0),
            KeyCode::Char('l') if is_saturn => self.pulse_saturn_analog(28_000, 0),
            KeyCode::Char('o') if is_saturn => self.center_saturn_analog(),
            KeyCode::Char('l') if is_nds => self.toggle_nds_lid(),
            KeyCode::Char('t') if is_nds => self.toggle_nds_touch(),
            KeyCode::Char('k') if is_nds => self.pulse_nds_mic_blow(),
            KeyCode::Char('K') if is_nds => self.toggle_nds_mic_blow_latch(),
            KeyCode::Enter => {
                self.press_gamepad_bit(button_bits::START.trailing_zeros() as usize);
                #[cfg(feature = "sys-msx")]
                if is_msx {
                    self.press_msx_key(MsxKey::Return, false);
                }
                #[cfg(feature = "sys-pc88")]
                if is_pc88 {
                    self.press_pc88_matrix(1, 7);
                    self.press_pc88_matrix(14, 0);
                }
                #[cfg(feature = "sys-x68k")]
                if is_x68k {
                    self.press_x68k_scancode(0x1D);
                }
                #[cfg(feature = "sys-pc98")]
                if is_pc98 {
                    self.press_pc98_scancode(0x1C);
                }
                #[cfg(feature = "sys-dos")]
                if is_dos {
                    self.press_dos_slot(0x1C);
                }
                #[cfg(feature = "sys-fmtowns")]
                if is_fmtowns {
                    self.press_fmtowns_scancode(0x1D);
                }
                #[cfg(feature = "sys-c64")]
                if is_c64 {
                    self.press_c64_matrix(0, 1);
                }
                #[cfg(feature = "sys-amiga")]
                if is_amiga {
                    self.press_amiga_scancode(0x44);
                }
            }
            KeyCode::Char('s') => {
                if is_md || is_sega32x || is_mcd {
                    self.press_gamepad_bit(button_bits::MODE.trailing_zeros() as usize)
                } else {
                    self.press_gamepad_bit(button_bits::SELECT.trailing_zeros() as usize)
                }
            }
            _ => {}
        }

        Ok(())
    }

    fn toggle_panel(&mut self, idx: usize) {
        self.panels_visible[idx] = !self.panels_visible[idx];
        // Ensure at least one panel remains visible.
        if !self.panels_visible.iter().any(|&v| v) {
            self.panels_visible[0] = true;
        }
        let labels = ["Viewport", "CPU/Disasm", "Memory/Cheats", "PPU/Video"];
        self.status_message = format!(
            "Panel {} ({}) {}",
            idx + 1,
            labels[idx],
            if self.panels_visible[idx] {
                "ON"
            } else {
                "OFF"
            }
        );
    }

    fn submit_prompt(&mut self, kind: PromptKind, input: &str) {
        match kind {
            PromptKind::RamExactSearch => {
                let parsed = if let Some(hex) = input
                    .strip_prefix("0x")
                    .or_else(|| input.strip_prefix("0X"))
                {
                    u32::from_str_radix(hex, 16).ok()
                } else {
                    input.parse::<u32>().ok()
                };
                if let Some(val) = parsed {
                    self.apply_ram_search(SearchFilter::Exact(val), false);
                } else {
                    self.status_message = format!("Invalid RAM search value '{input}'");
                }
            }
            PromptKind::AddCheatCode => {
                let sys = self.machine.descriptor().id;
                match add_cli_cheat(&mut self.cheats, sys, format!("TUI Cheat ({input})"), input) {
                    Ok(id) => {
                        self.machine.sync_cheats(self.cheats.table());
                        self.status_message = format!("Added & synced cheat #{id}: {input}");
                    }
                    Err(err) => {
                        self.status_message = format!("Cheat error: {err}");
                    }
                }
            }
            PromptKind::GotoMemoryAddr => {
                let cleaned = input
                    .trim_start_matches("0x")
                    .trim_start_matches("0X")
                    .trim_start_matches('$');
                if let Ok(raw_addr) = u32::from_str_radix(cleaned, 16) {
                    let offset = self
                        .inspector_cache
                        .regions
                        .get(self.selected_region_idx)
                        .map(|r| {
                            if raw_addr >= r.base_addr
                                && raw_addr < r.base_addr.saturating_add(r.size)
                            {
                                raw_addr - r.base_addr
                            } else {
                                raw_addr
                            }
                        })
                        .unwrap_or(raw_addr);
                    self.mem_scroll_offset = offset & !0xF;
                    self.refresh_inspector_cache();
                    self.status_message =
                        format!("Memory view jumped to ${:04X}", self.mem_scroll_offset);
                } else {
                    self.status_message = format!("Invalid hex address '{input}'");
                }
            }
            PromptKind::SwapFloppyA => {
                let slot = match self.machine.descriptor().id {
                    SystemId::Pc88 => pc88_media_slots::DRIVE_1,
                    SystemId::X68k => x68k_media_slots::FDD0,
                    SystemId::Pc98 => pc98_media_slots::FDD0,
                    SystemId::Dos => dos_media_slots::FDD_A,
                    SystemId::FmTowns => fmtowns_media_slots::FDD0,
                    SystemId::C64 => c64_media_slots::DISK8,
                    SystemId::Amiga => amiga_media_slots::DF0,
                    _ => msx_media_slots::FLOPPY_A,
                };
                self.swap_or_eject_floppy(slot, input);
            }
            PromptKind::SwapFloppyB => {
                let slot = match self.machine.descriptor().id {
                    SystemId::Pc88 => pc88_media_slots::DRIVE_2,
                    SystemId::X68k => x68k_media_slots::FDD1,
                    SystemId::Pc98 => pc98_media_slots::FDD1,
                    SystemId::Dos => dos_media_slots::FDD_B,
                    SystemId::FmTowns => fmtowns_media_slots::FDD1,
                    SystemId::Amiga => amiga_media_slots::DF1,
                    _ => msx_media_slots::FLOPPY_B,
                };
                self.swap_or_eject_floppy(slot, input);
            }
        }
    }
}

#[cfg(feature = "sys-msx")]
fn is_alt_special_msx_chord(code: KeyCode, modifiers: KeyModifiers) -> bool {
    modifiers.contains(KeyModifiers::ALT)
        && matches!(
            code,
            KeyCode::Char(' ' | 'h' | 'H' | 'c' | 'C' | 'x' | 'X' | 's' | 'S')
        )
}

/// Maps a terminal [`KeyCode`] + [`KeyModifiers`] under `layout` to an MSX matrix [`MsxKey`] and
/// whether MSX Shift must be held.
///
/// Supports layout-aware punctuation for [`KeyboardLayout::Jis`] vs [`KeyboardLayout::Intl`] /
/// [`KeyboardLayout::Korean2Bulsik`], plus terminal bindings for MSX special keys:
/// - `CodeKanaHangul` (`CODE` / `かな` / `한/영`): `F12`, `Alt+Space`, `Alt+H`
/// - `Caps`: `CapsLock`, `Alt+C`
/// - `Stop`: `Pause`, `Alt+X`
/// - `Select`: `End`, `Alt+S`
#[cfg(feature = "sys-msx")]
pub fn map_crossterm_to_msx_key(
    code: KeyCode,
    modifiers: KeyModifiers,
    layout: KeyboardLayout,
) -> Option<(MsxKey, bool)> {
    if modifiers.contains(KeyModifiers::ALT) {
        match code {
            KeyCode::Char(' ' | 'h' | 'H') => return Some((MsxKey::CodeKanaHangul, false)),
            KeyCode::Char('c' | 'C') => return Some((MsxKey::Caps, false)),
            KeyCode::Char('x' | 'X') => return Some((MsxKey::Stop, false)),
            KeyCode::Char('s' | 'S') => return Some((MsxKey::Select, false)),
            _ => {}
        }
    }

    match code {
        KeyCode::Char(c) => match c {
            '0' => Some((MsxKey::Digit0, false)),
            '1' => Some((MsxKey::Digit1, false)),
            '!' => Some((MsxKey::Digit1, true)),
            '2' => Some((MsxKey::Digit2, false)),
            '3' => Some((MsxKey::Digit3, false)),
            '#' => Some((MsxKey::Digit3, true)),
            '4' => Some((MsxKey::Digit4, false)),
            '$' => Some((MsxKey::Digit4, true)),
            '5' => Some((MsxKey::Digit5, false)),
            '%' => Some((MsxKey::Digit5, true)),
            '6' => Some((MsxKey::Digit6, false)),
            '7' => Some((MsxKey::Digit7, false)),
            '8' => Some((MsxKey::Digit8, false)),
            '9' => Some((MsxKey::Digit9, false)),
            '-' => Some((MsxKey::Minus, false)),
            '\\' | '\u{00A5}' | '\u{20A9}' => Some((MsxKey::Backslash, false)),
            '|' => Some((MsxKey::Backslash, true)),
            ';' => Some((MsxKey::Semicolon, false)),
            ',' => Some((MsxKey::Comma, false)),
            '<' => Some((MsxKey::Comma, true)),
            '.' => Some((MsxKey::Period, false)),
            '>' => Some((MsxKey::Period, true)),
            '/' => Some((MsxKey::Slash, false)),
            '?' => Some((MsxKey::Slash, true)),
            ' ' => Some((MsxKey::Space, false)),
            // Layout-dependent punctuation (Japanese JIS vs International / Korean 2-bulsik).
            '"' | '\'' | '&' | '(' | ')' | '*' | '+' | ':' | '=' | '^' | '_' | '@' | '[' | '{'
            | ']' | '}' | '`' | '~' => match layout {
                KeyboardLayout::Jis => match c {
                    '"' => Some((MsxKey::Digit2, true)),
                    '&' => Some((MsxKey::Digit6, true)),
                    '\'' => Some((MsxKey::Digit7, true)),
                    '(' => Some((MsxKey::Digit8, true)),
                    ')' => Some((MsxKey::Digit9, true)),
                    '=' => Some((MsxKey::Minus, true)),
                    '^' => Some((MsxKey::Equal, false)),
                    '~' => Some((MsxKey::Equal, true)),
                    '@' => Some((MsxKey::BracketLeft, false)),
                    '`' => Some((MsxKey::BracketLeft, true)),
                    '[' => Some((MsxKey::BracketRight, false)),
                    '{' => Some((MsxKey::BracketRight, true)),
                    '+' => Some((MsxKey::Semicolon, true)),
                    ':' => Some((MsxKey::Quote, false)),
                    '*' => Some((MsxKey::Quote, true)),
                    ']' => Some((MsxKey::Backquote, false)),
                    '}' => Some((MsxKey::Backquote, true)),
                    '_' => Some((MsxKey::DeadOrRo, true)),
                    _ => None,
                },
                KeyboardLayout::Intl | KeyboardLayout::Korean2Bulsik => match c {
                    ')' => Some((MsxKey::Digit0, true)),
                    '@' => Some((MsxKey::Digit2, true)),
                    '^' => Some((MsxKey::Digit6, true)),
                    '&' => Some((MsxKey::Digit7, true)),
                    '*' => Some((MsxKey::Digit8, true)),
                    '(' => Some((MsxKey::Digit9, true)),
                    '_' => Some((MsxKey::Minus, true)),
                    '=' => Some((MsxKey::Equal, false)),
                    '+' => Some((MsxKey::Equal, true)),
                    '[' => Some((MsxKey::BracketLeft, false)),
                    '{' => Some((MsxKey::BracketLeft, true)),
                    ']' => Some((MsxKey::BracketRight, false)),
                    '}' => Some((MsxKey::BracketRight, true)),
                    ':' => Some((MsxKey::Semicolon, true)),
                    '\'' => Some((MsxKey::Quote, false)),
                    '"' => Some((MsxKey::Quote, true)),
                    '`' => Some((MsxKey::Backquote, false)),
                    '~' => Some((MsxKey::Backquote, true)),
                    _ => None,
                },
            },
            'a'..='z' | 'A'..='Z' => {
                let shift = c.is_ascii_uppercase();
                let key = match c.to_ascii_lowercase() {
                    'a' => MsxKey::A,
                    'b' => MsxKey::B,
                    'c' => MsxKey::C,
                    'd' => MsxKey::D,
                    'e' => MsxKey::E,
                    'f' => MsxKey::F,
                    'g' => MsxKey::G,
                    'h' => MsxKey::H,
                    'i' => MsxKey::I,
                    'j' => MsxKey::J,
                    'k' => MsxKey::K,
                    'l' => MsxKey::L,
                    'm' => MsxKey::M,
                    'n' => MsxKey::N,
                    'o' => MsxKey::O,
                    'p' => MsxKey::P,
                    'q' => MsxKey::Q,
                    'r' => MsxKey::R,
                    's' => MsxKey::S,
                    't' => MsxKey::T,
                    'u' => MsxKey::U,
                    'v' => MsxKey::V,
                    'w' => MsxKey::W,
                    'x' => MsxKey::X,
                    'y' => MsxKey::Y,
                    _ => MsxKey::Z,
                };
                Some((key, shift))
            }
            _ => None,
        },
        KeyCode::Enter => Some((MsxKey::Return, false)),
        KeyCode::Backspace => Some((MsxKey::Backspace, false)),
        KeyCode::Tab => Some((MsxKey::Tab, false)),
        KeyCode::Esc => Some((MsxKey::Esc, false)),
        KeyCode::Home => Some((MsxKey::Home, false)),
        KeyCode::Insert => Some((MsxKey::Insert, false)),
        KeyCode::Delete => Some((MsxKey::Delete, false)),
        KeyCode::Left => Some((MsxKey::Left, false)),
        KeyCode::Up => Some((MsxKey::Up, false)),
        KeyCode::Down => Some((MsxKey::Down, false)),
        KeyCode::Right => Some((MsxKey::Right, false)),
        KeyCode::F(1) => Some((MsxKey::F1, false)),
        KeyCode::F(2) => Some((MsxKey::F2, false)),
        KeyCode::F(3) => Some((MsxKey::F3, false)),
        KeyCode::F(4) => Some((MsxKey::F4, false)),
        KeyCode::F(5) => Some((MsxKey::F5, false)),
        KeyCode::F(12) => Some((MsxKey::CodeKanaHangul, false)),
        KeyCode::CapsLock => Some((MsxKey::Caps, false)),
        KeyCode::Pause => Some((MsxKey::Stop, false)),
        KeyCode::End => Some((MsxKey::Select, false)),
        _ => None,
    }
}

#[cfg(feature = "sys-pc88")]
fn is_alt_special_pc88_chord(code: KeyCode, modifiers: KeyModifiers) -> bool {
    modifiers.contains(KeyModifiers::ALT)
        && matches!(
            code,
            KeyCode::Char(' ' | 'h' | 'H' | 'c' | 'C' | 'x' | 'X' | 'p' | 'P' | 'l' | 'L')
        )
}

/// Decoded NEC PC-8801 hardware keyboard matrix press (`12×8` base + `$0C..=$0E` SR extended).
#[cfg(feature = "sys-pc88")]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Pc88KeyMapping {
    pub row: usize,
    pub col: usize,
    pub extra: Option<(usize, usize)>,
    pub shift: bool,
}

#[cfg(feature = "sys-pc88")]
impl Pc88KeyMapping {
    const fn new(row: usize, col: usize, extra: Option<(usize, usize)>, shift: bool) -> Self {
        Self {
            row,
            col,
            extra,
            shift,
        }
    }
}

/// Maps a terminal [`KeyCode`] + [`KeyModifiers`] to a NEC PC-8801 `12×8` (+ SR extended
/// `$0C..=$0E`) keyboard matrix entry.
///
/// Aligned with `apps/web/src/input/pc88-keyboard.ts` and `crates/systems/sys-pc88/src/hle.rs`.
#[cfg(feature = "sys-pc88")]
pub fn map_crossterm_to_pc88_key(code: KeyCode, modifiers: KeyModifiers) -> Option<Pc88KeyMapping> {
    if modifiers.contains(KeyModifiers::ALT) {
        match code {
            KeyCode::Char(' ' | 'h' | 'H') => return Some(Pc88KeyMapping::new(8, 5, None, false)),
            KeyCode::Char('c' | 'C') => return Some(Pc88KeyMapping::new(10, 7, None, false)),
            KeyCode::Char('x' | 'X') => return Some(Pc88KeyMapping::new(9, 0, None, false)),
            KeyCode::Char('p' | 'P') => return Some(Pc88KeyMapping::new(10, 4, None, false)),
            KeyCode::Char('l' | 'L') => return Some(Pc88KeyMapping::new(10, 3, None, false)),
            _ => {}
        }
    }

    let (row, col, extra, shift) = match code {
        KeyCode::Char(c) => match c {
            '0' => (6, 0, None, false),
            '1' => (6, 1, None, false),
            '!' => (6, 1, None, true),
            '2' => (6, 2, None, false),
            '"' => (6, 2, None, true),
            '3' => (6, 3, None, false),
            '#' => (6, 3, None, true),
            '4' => (6, 4, None, false),
            '$' => (6, 4, None, true),
            '5' => (6, 5, None, false),
            '%' => (6, 5, None, true),
            '6' => (6, 6, None, false),
            '&' => (6, 6, None, true),
            '7' => (6, 7, None, false),
            '\'' => (6, 7, None, true),
            '8' => (7, 0, None, false),
            '(' => (7, 0, None, true),
            '9' => (7, 1, None, false),
            ')' => (7, 1, None, true),
            '@' => (2, 0, None, false),
            '`' => (2, 0, None, true),
            '[' => (5, 3, None, false),
            '{' => (5, 3, None, true),
            '\\' | '\u{00A5}' => (5, 4, None, false),
            '|' => (5, 4, None, true),
            ']' => (5, 5, None, false),
            '}' => (5, 5, None, true),
            '^' => (5, 6, None, false),
            '~' => (5, 6, None, true),
            '-' => (5, 7, None, false),
            '=' => (5, 7, None, true),
            ':' => (7, 2, None, false),
            '*' => (7, 2, None, true),
            ';' => (7, 3, None, false),
            '+' => (7, 3, None, true),
            ',' => (7, 4, None, false),
            '<' => (7, 4, None, true),
            '.' => (7, 5, None, false),
            '>' => (7, 5, None, true),
            '/' => (7, 6, None, false),
            '?' => (7, 6, None, true),
            '_' => (7, 7, None, false),
            ' ' => (9, 6, None, false),
            'a'..='z' | 'A'..='Z' => {
                let shift = c.is_ascii_uppercase();
                let lower = c.to_ascii_lowercase() as u8;
                let (row, col) = match lower {
                    b'a'..=b'g' => (2, usize::from(lower - b'a') + 1),
                    b'h'..=b'o' => (3, usize::from(lower - b'h')),
                    b'p'..=b'w' => (4, usize::from(lower - b'p')),
                    _ => (5, usize::from(lower - b'x')),
                };
                (row, col, None, shift)
            }
            _ => return None,
        },
        KeyCode::Enter => (1, 7, Some((14, 0)), false),
        KeyCode::Home => (8, 0, None, false),
        KeyCode::Up => (8, 1, None, false),
        KeyCode::Right => (8, 2, None, false),
        KeyCode::Backspace => (8, 3, Some((12, 5)), false),
        KeyCode::Insert => (8, 3, Some((12, 6)), false),
        KeyCode::Delete => (8, 3, Some((12, 7)), false),
        KeyCode::Pause | KeyCode::End => (9, 0, None, false),
        KeyCode::F(1) => (9, 1, Some((13, 0)), false),
        KeyCode::F(2) => (9, 2, Some((13, 1)), false),
        KeyCode::F(3) => (9, 3, Some((13, 2)), false),
        KeyCode::F(4) => (9, 4, Some((13, 3)), false),
        KeyCode::F(5) => (9, 5, Some((13, 4)), false),
        KeyCode::F(7) => (9, 2, Some((12, 1)), true),
        KeyCode::F(8) => (9, 3, Some((12, 2)), true),
        KeyCode::F(9) => (9, 4, Some((12, 3)), true),
        KeyCode::F(10) => (9, 5, Some((12, 4)), true),
        KeyCode::F(12) => (10, 4, None, false), // COPY
        KeyCode::Esc => (9, 7, None, false),
        KeyCode::Tab => (10, 0, None, false),
        KeyCode::Down => (10, 1, None, false),
        KeyCode::Left => (10, 2, None, false),
        KeyCode::CapsLock => (10, 7, None, false),
        KeyCode::PageUp => (11, 0, None, false),   // ROLL UP
        KeyCode::PageDown => (11, 1, None, false), // ROLL DOWN
        _ => return None,
    };
    Some(Pc88KeyMapping::new(row, col, extra, shift))
}

/// Maps a terminal [`KeyCode`] under `layout` (`Intl` or `Jis`) to a Sharp X68000 MFP USART
/// hardware make scan code (`0x01..=0x73`) and whether X68k `SHIFT` (`$70`) must be held.
///
/// Aligned 1:1 with `apps/web/src/input/x68k-keyboard.ts` and `sys-x68k::mfp::update_keyboard_matrix`.
#[cfg(feature = "sys-x68k")]
pub fn map_crossterm_to_x68k_scancode(code: KeyCode, layout: KeyboardLayout) -> Option<(u8, bool)> {
    match code {
        KeyCode::Char(c) => match c {
            '1' => Some((0x02, false)),
            '!' => Some((0x02, true)),
            '2' => Some((0x03, false)),
            '3' => Some((0x04, false)),
            '#' => Some((0x04, true)),
            '4' => Some((0x05, false)),
            '$' => Some((0x05, true)),
            '5' => Some((0x06, false)),
            '%' => Some((0x06, true)),
            '6' => Some((0x07, false)),
            '7' => Some((0x08, false)),
            '8' => Some((0x09, false)),
            '9' => Some((0x0A, false)),
            '0' => Some((0x0B, false)),
            '-' => Some((0x0C, false)),
            '=' => Some((0x0C, true)),
            '^' => Some((0x0D, false)),
            '~' => Some((0x0D, true)),
            '\\' | '\u{00A5}' => Some((0x0E, false)),
            '|' => Some((0x0E, true)),
            '@' => Some((0x1B, false)),
            '`' => Some((
                if layout == KeyboardLayout::Jis {
                    0x60 // 全角
                } else {
                    0x1B
                },
                layout != KeyboardLayout::Jis,
            )),
            '[' => Some((0x1C, false)),
            '{' => Some((0x1C, true)),
            ';' => Some((0x27, false)),
            '+' => Some((0x27, true)),
            ':' => Some((0x28, false)),
            '*' => Some((0x28, true)),
            ']' => Some((0x29, false)),
            '}' => Some((0x29, true)),
            ',' => Some((0x31, false)),
            '<' => Some((0x31, true)),
            '.' => Some((0x32, false)),
            '>' => Some((0x32, true)),
            '/' => Some((0x33, false)),
            '?' => Some((0x33, true)),
            '_' => Some((0x34, true)),
            ' ' => Some((0x35, false)),
            '"' => Some((0x03, true)),
            '&' => Some((0x07, true)),
            '\'' => Some((0x08, true)),
            '(' => Some((0x09, true)),
            ')' => Some((0x0A, true)),
            'a'..='z' | 'A'..='Z' => {
                let shift = c.is_ascii_uppercase();
                let sc = match c.to_ascii_lowercase() {
                    'q' => 0x11,
                    'w' => 0x12,
                    'e' => 0x13,
                    'r' => 0x14,
                    't' => 0x15,
                    'y' => 0x16,
                    'u' => 0x17,
                    'i' => 0x18,
                    'o' => 0x19,
                    'p' => 0x1A,
                    'a' => 0x1E,
                    's' => 0x1F,
                    'd' => 0x20,
                    'f' => 0x21,
                    'g' => 0x22,
                    'h' => 0x23,
                    'j' => 0x24,
                    'k' => 0x25,
                    'l' => 0x26,
                    'z' => 0x2A,
                    'x' => 0x2B,
                    'c' => 0x2C,
                    'v' => 0x2D,
                    'b' => 0x2E,
                    'n' => 0x2F,
                    'm' => 0x30,
                    _ => return None,
                };
                Some((sc, shift))
            }
            _ => None,
        },
        KeyCode::Esc => Some((0x01, false)),
        KeyCode::Backspace => Some((0x0F, false)),
        KeyCode::Tab => Some((0x10, false)),
        KeyCode::Enter => Some((0x1D, false)),
        KeyCode::Home => Some((0x36, false)),
        KeyCode::Delete => Some((0x37, false)),
        KeyCode::PageUp => Some((0x38, false)),
        KeyCode::PageDown => Some((0x39, false)),
        KeyCode::End => Some((0x3A, false)),
        KeyCode::Left => Some((0x3B, false)),
        KeyCode::Up => Some((0x3C, false)),
        KeyCode::Right => Some((0x3D, false)),
        KeyCode::Down => Some((0x3E, false)),
        KeyCode::CapsLock => Some((0x5D, false)),
        KeyCode::Insert => Some((0x5E, false)),
        KeyCode::Pause => Some((0x61, false)),
        KeyCode::F(n @ 1..=10) => Some((0x62 + n, false)),
        KeyCode::F(12) => Some((0x62, false)), // COPY
        _ => None,
    }
}

/// Maps a terminal [`KeyCode`] + [`KeyModifiers`] to an authentic NEC PC-9801 / PC-9821
/// scan code (`0x00..=0x74`, matching `crates/systems/sys-pc98/src/chipset.rs::pc98_scancode_to_ascii`)
/// and whether PC-98 SHIFT (`0x70`) must be held.
#[cfg(feature = "sys-pc98")]
pub fn map_crossterm_to_pc98_key(code: KeyCode, modifiers: KeyModifiers) -> Option<(u8, bool)> {
    let _ = modifiers;
    let pair = match code {
        KeyCode::Esc => (0x00, false),
        KeyCode::Char(c) => match c {
            '1' => (0x01, false),
            '!' => (0x01, true),
            '2' => (0x02, false),
            '"' => (0x02, true),
            '3' => (0x03, false),
            '#' => (0x03, true),
            '4' => (0x04, false),
            '$' => (0x04, true),
            '5' => (0x05, false),
            '%' => (0x05, true),
            '6' => (0x06, false),
            '&' => (0x06, true),
            '7' => (0x07, false),
            '\'' => (0x07, true),
            '8' => (0x08, false),
            '(' => (0x08, true),
            '9' => (0x09, false),
            ')' => (0x09, true),
            '0' => (0x0A, false),
            '-' => (0x0B, false),
            '=' => (0x0B, true),
            '^' => (0x0C, false),
            '~' => (0x0C, true),
            '\\' | '\u{00A5}' => (0x0D, false),
            '|' => (0x0D, true),
            '@' => (0x1A, false),
            '`' => (0x1A, true),
            '[' => (0x1B, false),
            '{' => (0x1B, true),
            ';' => (0x26, false),
            '+' => (0x26, true),
            ':' => (0x27, false),
            '*' => (0x27, true),
            ']' => (0x28, false),
            '}' => (0x28, true),
            ',' => (0x30, false),
            '<' => (0x30, true),
            '.' => (0x31, false),
            '>' => (0x31, true),
            '/' => (0x32, false),
            '?' => (0x32, true),
            '_' => (0x33, false),
            ' ' => (0x34, false),
            'a'..='z' | 'A'..='Z' => {
                let shift = c.is_ascii_uppercase();
                let sc = match c.to_ascii_lowercase() {
                    'q' => 0x10,
                    'w' => 0x11,
                    'e' => 0x12,
                    'r' => 0x13,
                    't' => 0x14,
                    'y' => 0x15,
                    'u' => 0x16,
                    'i' => 0x17,
                    'o' => 0x18,
                    'p' => 0x19,
                    'a' => 0x1D,
                    's' => 0x1E,
                    'd' => 0x1F,
                    'f' => 0x20,
                    'g' => 0x21,
                    'h' => 0x22,
                    'j' => 0x23,
                    'k' => 0x24,
                    'l' => 0x25,
                    'z' => 0x29,
                    'x' => 0x2A,
                    'c' => 0x2B,
                    'v' => 0x2C,
                    'b' => 0x2D,
                    'n' => 0x2E,
                    _ => 0x2F,
                };
                (sc, shift)
            }
            _ => return None,
        },
        KeyCode::Backspace => (0x0E, false),
        KeyCode::Tab => (0x0F, false),
        KeyCode::Enter => (0x1C, false),
        KeyCode::PageUp => (0x36, false),   // ROLL UP
        KeyCode::PageDown => (0x37, false), // ROLL DOWN
        KeyCode::Insert => (0x38, false),
        KeyCode::Delete => (0x39, false),
        KeyCode::Up => (0x3A, false),
        KeyCode::Left => (0x3B, false),
        KeyCode::Right => (0x3C, false),
        KeyCode::Down => (0x3D, false),
        KeyCode::Home => (0x3E, false),
        KeyCode::End => (0x3F, false),   // HELP
        KeyCode::Pause => (0x60, false), // STOP
        KeyCode::F(1) => (0x62, false),
        KeyCode::F(2) => (0x63, false),
        KeyCode::F(3) => (0x64, false),
        KeyCode::F(4) => (0x65, false),
        KeyCode::F(5) => (0x66, false),
        KeyCode::F(7) => (0x68, false),
        KeyCode::F(8) => (0x69, false),
        KeyCode::F(9) => (0x6A, false),
        KeyCode::F(10) => (0x6B, false),
        KeyCode::CapsLock => (0x71, false),
        _ => return None,
    };
    Some(pair)
}

/// Maps a terminal [`KeyCode`] to an IBM PC / MS-DOS AT Set 1 keyboard matrix slot (`0x01..=0x6F`)
/// and whether Shift (`0x2A`) must be held.
#[cfg(feature = "sys-dos")]
pub fn map_crossterm_to_dos_slot(code: KeyCode) -> Option<(u8, bool)> {
    let pair = match code {
        KeyCode::Esc => (0x01, false),
        KeyCode::Char(c) => match c {
            '1' => (0x02, false),
            '!' => (0x02, true),
            '2' => (0x03, false),
            '@' => (0x03, true),
            '3' => (0x04, false),
            '#' => (0x04, true),
            '4' => (0x05, false),
            '$' => (0x05, true),
            '5' => (0x06, false),
            '%' => (0x06, true),
            '6' => (0x07, false),
            '^' => (0x07, true),
            '7' => (0x08, false),
            '&' => (0x08, true),
            '8' => (0x09, false),
            '*' => (0x09, true),
            '9' => (0x0A, false),
            '(' => (0x0A, true),
            '0' => (0x0B, false),
            ')' => (0x0B, true),
            '-' => (0x0C, false),
            '_' => (0x0C, true),
            '=' => (0x0D, false),
            '+' => (0x0D, true),
            '[' => (0x1A, false),
            '{' => (0x1A, true),
            ']' => (0x1B, false),
            '}' => (0x1B, true),
            ';' => (0x27, false),
            ':' => (0x27, true),
            '\'' => (0x28, false),
            '"' => (0x28, true),
            '`' => (0x29, false),
            '~' => (0x29, true),
            '\\' => (0x2B, false),
            '|' => (0x2B, true),
            ',' => (0x33, false),
            '<' => (0x33, true),
            '.' => (0x34, false),
            '>' => (0x34, true),
            '/' => (0x35, false),
            '?' => (0x35, true),
            ' ' => (0x39, false),
            'a'..='z' | 'A'..='Z' => {
                let shift = c.is_ascii_uppercase();
                let sc = match c.to_ascii_lowercase() {
                    'q' => 0x10,
                    'w' => 0x11,
                    'e' => 0x12,
                    'r' => 0x13,
                    't' => 0x14,
                    'y' => 0x15,
                    'u' => 0x16,
                    'i' => 0x17,
                    'o' => 0x18,
                    'p' => 0x19,
                    'a' => 0x1E,
                    's' => 0x1F,
                    'd' => 0x20,
                    'f' => 0x21,
                    'g' => 0x22,
                    'h' => 0x23,
                    'j' => 0x24,
                    'k' => 0x25,
                    'l' => 0x26,
                    'z' => 0x2C,
                    'x' => 0x2D,
                    'c' => 0x2E,
                    'v' => 0x2F,
                    'b' => 0x30,
                    'n' => 0x31,
                    _ => 0x32,
                };
                (sc, shift)
            }
            _ => return None,
        },
        KeyCode::Backspace => (0x0E, false),
        KeyCode::Tab => (0x0F, false),
        KeyCode::Enter => (0x1C, false),
        KeyCode::CapsLock => (0x3A, false),
        KeyCode::F(1) => (0x3B, false),
        KeyCode::F(2) => (0x3C, false),
        KeyCode::F(3) => (0x3D, false),
        KeyCode::F(4) => (0x3E, false),
        KeyCode::F(5) => (0x3F, false),
        KeyCode::F(7) => (0x41, false),
        KeyCode::F(8) => (0x42, false),
        KeyCode::F(9) => (0x43, false),
        KeyCode::F(10) => (0x44, false),
        KeyCode::Up => (0x60, false),
        KeyCode::Down => (0x61, false),
        KeyCode::Left => (0x62, false),
        KeyCode::Right => (0x63, false),
        KeyCode::Insert => (0x64, false),
        KeyCode::Delete => (0x65, false),
        KeyCode::Home => (0x66, false),
        KeyCode::End => (0x67, false),
        KeyCode::PageUp => (0x68, false),
        KeyCode::PageDown => (0x69, false),
        KeyCode::Pause => (0x6F, false),
        _ => return None,
    };
    Some(pair)
}

/// Maps a terminal [`KeyCode`] to a Fujitsu FM Towns hardware scan code (`0x01..=0x7F`)
/// and whether Towns SHIFT (`0x53`) must be held.
#[cfg(feature = "sys-fmtowns")]
pub fn map_crossterm_to_fmtowns_scancode(code: KeyCode) -> Option<(u8, bool)> {
    let pair = match code {
        KeyCode::Esc => (0x01, false),
        KeyCode::Char(c) => match c {
            '1' => (0x02, false),
            '!' => (0x02, true),
            '2' => (0x03, false),
            '"' => (0x03, true),
            '3' => (0x04, false),
            '#' => (0x04, true),
            '4' => (0x05, false),
            '$' => (0x05, true),
            '5' => (0x06, false),
            '%' => (0x06, true),
            '6' => (0x07, false),
            '&' => (0x07, true),
            '7' => (0x08, false),
            '\'' => (0x08, true),
            '8' => (0x09, false),
            '(' => (0x09, true),
            '9' => (0x0A, false),
            ')' => (0x0A, true),
            '0' => (0x0B, false),
            '-' => (0x0C, false),
            '=' => (0x0C, true),
            '^' => (0x0D, false),
            '~' => (0x0D, true),
            '\\' | '\u{00A5}' => (0x0E, false),
            '|' => (0x0E, true),
            '@' => (0x1B, false),
            '`' => (0x1B, true),
            '[' => (0x1C, false),
            '{' => (0x1C, true),
            ';' => (0x27, false),
            '+' => (0x27, true),
            ':' => (0x28, false),
            '*' => (0x28, true),
            ']' => (0x29, false),
            '}' => (0x29, true),
            ',' => (0x31, false),
            '<' => (0x31, true),
            '.' => (0x32, false),
            '>' => (0x32, true),
            '/' => (0x33, false),
            '?' => (0x33, true),
            '_' => (0x34, false),
            ' ' => (0x35, false),
            'a'..='z' | 'A'..='Z' => {
                let shift = c.is_ascii_uppercase();
                let sc = match c.to_ascii_lowercase() {
                    'q' => 0x11,
                    'w' => 0x12,
                    'e' => 0x13,
                    'r' => 0x14,
                    't' => 0x15,
                    'y' => 0x16,
                    'u' => 0x17,
                    'i' => 0x18,
                    'o' => 0x19,
                    'p' => 0x1A,
                    'a' => 0x1E,
                    's' => 0x1F,
                    'd' => 0x20,
                    'f' => 0x21,
                    'g' => 0x22,
                    'h' => 0x23,
                    'j' => 0x24,
                    'k' => 0x25,
                    'l' => 0x26,
                    'z' => 0x2A,
                    'x' => 0x2B,
                    'c' => 0x2C,
                    'v' => 0x2D,
                    'b' => 0x2E,
                    'n' => 0x2F,
                    _ => 0x30,
                };
                (sc, shift)
            }
            _ => return None,
        },
        KeyCode::Backspace => (0x0F, false),
        KeyCode::Tab => (0x10, false),
        KeyCode::Enter => (0x1D, false),
        KeyCode::Up => (0x4D, false),
        KeyCode::Home => (0x4E, false),
        KeyCode::Left => (0x4F, false),
        KeyCode::Down => (0x50, false),
        KeyCode::Right => (0x51, false),
        KeyCode::CapsLock => (0x54, false),
        KeyCode::F(1) => (0x5D, false),
        KeyCode::F(2) => (0x5E, false),
        KeyCode::F(3) => (0x5F, false),
        KeyCode::F(4) => (0x60, false),
        KeyCode::F(5) => (0x61, false),
        KeyCode::F(7) => (0x63, false),
        KeyCode::F(8) => (0x64, false),
        KeyCode::F(9) => (0x65, false),
        KeyCode::F(10) => (0x66, false),
        _ => return None,
    };
    Some(pair)
}

/// Maps a terminal [`KeyCode`] to a Commodore 64 CIA1 8x8 matrix `(row, col, shift, restore_nmi)`
/// matching `apps/web/src/input/c64-keyboard.ts` 1:1.
#[cfg(feature = "sys-c64")]
pub fn map_crossterm_to_c64_key(code: KeyCode) -> Option<(usize, usize, bool, bool)> {
    let entry = match code {
        KeyCode::Esc => (7, 7, false, false),       // RUN/STOP
        KeyCode::Backspace => (0, 0, false, false), // INST/DEL
        KeyCode::Enter => (0, 1, false, false),     // RETURN
        KeyCode::Home => (6, 3, false, false),      // CLR/HOME
        KeyCode::Tab => (7, 2, false, false),       // CTRL
        KeyCode::Insert => (6, 0, false, false),    // POUND
        KeyCode::Delete | KeyCode::End => (6, 6, false, false), // UP_ARROW
        KeyCode::Down => (0, 7, false, false),      // CRSR_UD
        KeyCode::Up => (0, 7, true, false),         // RSHIFT + CRSR_UD
        KeyCode::Right => (0, 2, false, false),     // CRSR_LR
        KeyCode::Left => (0, 2, true, false),       // RSHIFT + CRSR_LR
        KeyCode::F(1) => (0, 4, false, false),
        KeyCode::F(2) => (0, 4, true, false),
        KeyCode::F(3) => (0, 5, false, false),
        KeyCode::F(4) => (0, 5, true, false),
        KeyCode::F(5) => (0, 6, false, false),
        KeyCode::F(7) => (0, 3, false, false),
        KeyCode::F(8) => (0, 3, true, false),
        KeyCode::PageUp | KeyCode::Pause | KeyCode::F(12) => (
            usize::from(C64_RESTORE_MATRIX_ROW),
            usize::from(C64_RESTORE_MATRIX_COL),
            false,
            true,
        ),
        KeyCode::Char(c) => match c {
            '1' => (7, 0, false, false),
            '!' => (7, 0, true, false),
            '2' => (7, 3, false, false),
            '"' => (7, 3, true, false),
            '3' => (1, 0, false, false),
            '#' => (1, 0, true, false),
            '4' => (1, 3, false, false),
            '$' => (1, 3, true, false),
            '5' => (2, 0, false, false),
            '%' => (2, 0, true, false),
            '6' => (2, 3, false, false),
            '&' => (2, 3, true, false),
            '7' => (3, 0, false, false),
            '\'' => (3, 0, true, false),
            '8' => (3, 3, false, false),
            '(' => (3, 3, true, false),
            '9' => (4, 0, false, false),
            ')' => (4, 0, true, false),
            '0' => (4, 3, false, false),
            '+' => (5, 0, false, false),
            '-' => (5, 3, false, false),
            '=' => (6, 5, false, false),
            '@' => (5, 6, false, false),
            '*' => (6, 1, false, false),
            ':' => (5, 5, false, false),
            '[' => (5, 5, true, false),
            ';' => (6, 2, false, false),
            ']' => (6, 2, true, false),
            ',' => (5, 7, false, false),
            '<' => (5, 7, true, false),
            '.' => (5, 4, false, false),
            '>' => (5, 4, true, false),
            '/' => (6, 7, false, false),
            '?' => (6, 7, true, false),
            '`' => (7, 1, false, false), // LEFT_ARROW
            '^' => (6, 6, false, false), // UP_ARROW
            ' ' => (7, 4, false, false),
            'a'..='z' | 'A'..='Z' => {
                let shift = c.is_ascii_uppercase();
                let (r, col) = match c.to_ascii_lowercase() {
                    'w' => (1, 1),
                    'a' => (1, 2),
                    'z' => (1, 4),
                    's' => (1, 5),
                    'e' => (1, 6),
                    'r' => (2, 1),
                    'd' => (2, 2),
                    'c' => (2, 4),
                    'f' => (2, 5),
                    't' => (2, 6),
                    'x' => (2, 7),
                    'y' => (3, 1),
                    'g' => (3, 2),
                    'b' => (3, 4),
                    'h' => (3, 5),
                    'u' => (3, 6),
                    'v' => (3, 7),
                    'i' => (4, 1),
                    'j' => (4, 2),
                    'm' => (4, 4),
                    'k' => (4, 5),
                    'o' => (4, 6),
                    'n' => (4, 7),
                    'p' => (5, 1),
                    'l' => (5, 2),
                    _ => (7, 6), // 'q'
                };
                (r, col, shift, false)
            }
            _ => return None,
        },
        _ => return None,
    };
    Some(entry)
}

/// Maps a terminal [`KeyCode`] to a Commodore Amiga CIAA rawkey scan code (`0x00..=0x67`)
/// and whether Amiga Left Shift (`0x60`) must be held, matching `apps/web/src/input/amiga-keyboard.ts`.
#[cfg(feature = "sys-amiga")]
pub fn map_crossterm_to_amiga_scancode(code: KeyCode) -> Option<(u8, bool)> {
    let pair = match code {
        KeyCode::Esc => (0x45, false),
        KeyCode::Backspace => (0x41, false),
        KeyCode::Tab => (0x42, false),
        KeyCode::Enter => (0x44, false),
        KeyCode::Delete => (0x46, false),
        KeyCode::Up => (0x4C, false),
        KeyCode::Down => (0x4D, false),
        KeyCode::Right => (0x4E, false),
        KeyCode::Left => (0x4F, false),
        KeyCode::F(1) => (0x50, false),
        KeyCode::F(2) => (0x51, false),
        KeyCode::F(3) => (0x52, false),
        KeyCode::F(4) => (0x53, false),
        KeyCode::F(5) => (0x54, false),
        KeyCode::F(7) => (0x56, false),
        KeyCode::F(8) => (0x57, false),
        KeyCode::F(9) => (0x58, false),
        KeyCode::F(10) => (0x59, false),
        KeyCode::Insert | KeyCode::PageDown => (0x5F, false), // HELP
        KeyCode::CapsLock => (0x62, false),
        KeyCode::Home => (0x66, false), // L-AMIGA
        KeyCode::End => (0x67, false),  // R-AMIGA
        KeyCode::Char(c) => match c {
            '`' => (0x00, false),
            '~' => (0x00, true),
            '1' => (0x01, false),
            '!' => (0x01, true),
            '2' => (0x02, false),
            '@' => (0x02, true),
            '3' => (0x03, false),
            '#' => (0x03, true),
            '4' => (0x04, false),
            '$' => (0x04, true),
            '5' => (0x05, false),
            '%' => (0x05, true),
            '6' => (0x06, false),
            '^' => (0x06, true),
            '7' => (0x07, false),
            '&' => (0x07, true),
            '8' => (0x08, false),
            '*' => (0x08, true),
            '9' => (0x09, false),
            '(' => (0x09, true),
            '0' => (0x0A, false),
            ')' => (0x0A, true),
            '-' => (0x0B, false),
            '_' => (0x0B, true),
            '=' => (0x0C, false),
            '+' => (0x0C, true),
            '\\' => (0x0D, false),
            '|' => (0x0D, true),
            '[' => (0x1A, false),
            '{' => (0x1A, true),
            ']' => (0x1B, false),
            '}' => (0x1B, true),
            ';' => (0x29, false),
            ':' => (0x29, true),
            '\'' => (0x2A, false),
            '"' => (0x2A, true),
            ',' => (0x38, false),
            '<' => (0x38, true),
            '.' => (0x39, false),
            '>' => (0x39, true),
            '/' => (0x3A, false),
            '?' => (0x3A, true),
            ' ' => (0x40, false),
            'a'..='z' | 'A'..='Z' => {
                let shift = c.is_ascii_uppercase();
                let sc = match c.to_ascii_lowercase() {
                    'q' => 0x10,
                    'w' => 0x11,
                    'e' => 0x12,
                    'r' => 0x13,
                    't' => 0x14,
                    'y' => 0x15,
                    'u' => 0x16,
                    'i' => 0x17,
                    'o' => 0x18,
                    'p' => 0x19,
                    'a' => 0x20,
                    's' => 0x21,
                    'd' => 0x22,
                    'f' => 0x23,
                    'g' => 0x24,
                    'h' => 0x25,
                    'j' => 0x26,
                    'k' => 0x27,
                    'l' => 0x28,
                    'z' => 0x31,
                    'x' => 0x32,
                    'c' => 0x33,
                    'v' => 0x34,
                    'b' => 0x35,
                    'n' => 0x36,
                    _ => 0x37, // 'm'
                };
                (sc, shift)
            }
            _ => return None,
        },
        _ => return None,
    };
    Some(pair)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockMachine;

    #[test]
    fn tui_app_hotkeys_savestate_rewind_panels_and_ram_search() {
        let mut app = TuiApp::new(
            Box::new(MockMachine::new()),
            String::from("mock.nes"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();

        // Step 5 frames
        for _ in 0..5 {
            app.step_frame().unwrap();
        }
        assert_eq!(app.total_frames, 5);

        // Save slot 0, advance 3 frames, load slot 0
        app.handle_key(KeyEvent::from(KeyCode::F(5))).unwrap();
        assert!(app.save_slots[0].is_some());
        for _ in 0..3 {
            app.step_frame().unwrap();
        }
        assert_eq!(app.total_frames, 8);

        // Rewind 2 frames
        app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
        assert_eq!(app.total_frames, 6);

        // Toggle panels 2, 3, 4 off and back on
        app.handle_key(KeyEvent::from(KeyCode::Char('2'))).unwrap();
        assert!(!app.panels_visible[1]);
        app.handle_key(KeyEvent::from(KeyCode::Char('2'))).unwrap();
        assert!(app.panels_visible[1]);

        // Toggle breakpoint at PC
        app.handle_key(KeyEvent::from(KeyCode::Char('b'))).unwrap();
        assert_eq!(app.inspector_cache.breakpoints.len(), 1);
        app.handle_key(KeyEvent::from(KeyCode::Char('b'))).unwrap();
        assert!(app.inspector_cache.breakpoints.is_empty());

        // Pause & single step instruction
        app.handle_key(KeyEvent::from(KeyCode::Char(' '))).unwrap();
        assert!(!app.running);
        let old_pc = app.inspector_cache.pc;
        app.handle_key(KeyEvent::from(KeyCode::F(7))).unwrap();
        assert_ne!(app.inspector_cache.pc, old_pc);

        // Load slot 0 restores cleanly
        app.handle_key(KeyEvent::from(KeyCode::F(9))).unwrap();
        assert!(app.status_message.contains("Loaded state"));

        // Movie recording toggle saves valid .wmov into temp dir
        let tmp = std::env::temp_dir().join(format!("wasmulator-tui-rec-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        app.recording_output_dir = tmp.clone();
        app.handle_key(KeyEvent::from(KeyCode::F(10))).unwrap();
        assert!(app.recording_movie.is_some());
        app.step_frame().unwrap();
        app.step_frame().unwrap();
        app.handle_key(KeyEvent::from(KeyCode::F(10))).unwrap();
        assert!(app.recording_movie.is_none());
        assert!(app.status_message.contains("Saved WMOV"));

        // Interactive RAM search & cheat prompt
        app.handle_key(KeyEvent::from(KeyCode::Char('0'))).unwrap();
        assert!(!app.ram_searcher.candidates().is_empty());
        app.step_frame().unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Char('!'))).unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Char('c'))).unwrap();
        for ch in "0020:8:77".chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        }
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert_eq!(app.cheats.table().entries().len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(feature = "sys-msx")]
    #[test]
    fn msx_tui_space_passthrough_pause_and_korean_default_layout() {
        use wasmulator_msx::{MsxConfig, MsxProfile};

        // TUI-4: Korean profiles initialize automatically to Korean2Bulsik; others to Intl.
        for (profile, expected_layout) in [
            (MsxProfile::Msx1, KeyboardLayout::Intl),
            (MsxProfile::Msx2, KeyboardLayout::Intl),
            (MsxProfile::Msx2Plus, KeyboardLayout::Intl),
            (MsxProfile::KoreanMsx2, KeyboardLayout::Korean2Bulsik),
            (MsxProfile::KoreanMsx2Plus, KeyboardLayout::Korean2Bulsik),
        ] {
            let msx = MsxMachine::with_config(MsxConfig::for_profile(profile));
            let app = TuiApp::new(
                Box::new(msx),
                String::from("msx.rom"),
                GraphicsProtocol::HalfBlock,
                false,
                CheatEngine::new(),
            )
            .unwrap();
            assert_eq!(app.keyboard_layout, expected_layout);
            assert_eq!(app.current_input.layout(), expected_layout);
        }

        // TUI-1: On MSX in normal mode, Space passes through to MsxKey::Space and does NOT pause;
        // `p` and `F2` toggle pause.
        let mut app = TuiApp::new(
            Box::new(MsxMachine::with_config(MsxConfig::for_profile(
                MsxProfile::Msx2Plus,
            ))),
            String::from("msx2p.rom"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert!(app.running);
        app.handle_key(KeyEvent::from(KeyCode::Char(' '))).unwrap();
        assert!(app.running, "Space must NOT pause emulation on MSX");
        app.step_frame().unwrap();
        let (sp_r, sp_c) = MsxKey::Space.matrix_position(KeyboardLayout::Intl);
        assert!(
            app.current_input.matrix_key_pressed(sp_r, sp_c),
            "Space in MSX normal mode must press MsxKey::Space"
        );

        // `p` pauses and resumes MSX cleanly.
        app.handle_key(KeyEvent::from(KeyCode::Char('p'))).unwrap();
        assert!(!app.running);
        assert!(app.status_message.contains("Paused"));
        app.handle_key(KeyEvent::from(KeyCode::Char('p'))).unwrap();
        assert!(app.running);

        // `F2` also toggles pause on MSX.
        app.handle_key(KeyEvent::from(KeyCode::F(2))).unwrap();
        assert!(!app.running);
        app.handle_key(KeyEvent::from(KeyCode::F(2))).unwrap();
        assert!(app.running);
    }

    #[cfg(feature = "sys-msx")]
    #[test]
    fn msx_tui_special_keys_and_jis_punctuation_mapping() {
        use wasmulator_msx::{MsxConfig, MsxProfile};

        // TUI-3: Direct and Alt-chord mappings for CodeKanaHangul, Caps, Stop, Select.
        for layout in [
            KeyboardLayout::Intl,
            KeyboardLayout::Jis,
            KeyboardLayout::Korean2Bulsik,
        ] {
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::F(12), KeyModifiers::NONE, layout),
                Some((MsxKey::CodeKanaHangul, false))
            );
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::Char(' '), KeyModifiers::ALT, layout),
                Some((MsxKey::CodeKanaHangul, false))
            );
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::Char('h'), KeyModifiers::ALT, layout),
                Some((MsxKey::CodeKanaHangul, false))
            );
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::CapsLock, KeyModifiers::NONE, layout),
                Some((MsxKey::Caps, false))
            );
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::Char('c'), KeyModifiers::ALT, layout),
                Some((MsxKey::Caps, false))
            );
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::Pause, KeyModifiers::NONE, layout),
                Some((MsxKey::Stop, false))
            );
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::Char('x'), KeyModifiers::ALT, layout),
                Some((MsxKey::Stop, false))
            );
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::End, KeyModifiers::NONE, layout),
                Some((MsxKey::Select, false))
            );
            assert_eq!(
                map_crossterm_to_msx_key(KeyCode::Char('s'), KeyModifiers::ALT, layout),
                Some((MsxKey::Select, false))
            );
        }

        // TUI-5: JIS punctuation table matches Japanese MSX BIOS matrix positions.
        let jis_cases = [
            ('"', MsxKey::Digit2, true),
            ('&', MsxKey::Digit6, true),
            ('\'', MsxKey::Digit7, true),
            ('(', MsxKey::Digit8, true),
            (')', MsxKey::Digit9, true),
            ('-', MsxKey::Minus, false),
            ('=', MsxKey::Minus, true),
            ('^', MsxKey::Equal, false),
            ('~', MsxKey::Equal, true),
            ('\\', MsxKey::Backslash, false),
            ('\u{00A5}', MsxKey::Backslash, false),
            ('|', MsxKey::Backslash, true),
            ('@', MsxKey::BracketLeft, false),
            ('`', MsxKey::BracketLeft, true),
            ('[', MsxKey::BracketRight, false),
            ('{', MsxKey::BracketRight, true),
            (';', MsxKey::Semicolon, false),
            ('+', MsxKey::Semicolon, true),
            (':', MsxKey::Quote, false),
            ('*', MsxKey::Quote, true),
            (']', MsxKey::Backquote, false),
            ('}', MsxKey::Backquote, true),
            ('_', MsxKey::DeadOrRo, true),
        ];
        for (ch, expected_key, expected_shift) in jis_cases {
            assert_eq!(
                map_crossterm_to_msx_key(
                    KeyCode::Char(ch),
                    KeyModifiers::NONE,
                    KeyboardLayout::Jis
                ),
                Some((expected_key, expected_shift)),
                "JIS mapping mismatch for '{ch}'"
            );
        }

        // Intl layout retains standard QWERTY punctuation positions.
        assert_eq!(
            map_crossterm_to_msx_key(KeyCode::Char('"'), KeyModifiers::NONE, KeyboardLayout::Intl),
            Some((MsxKey::Quote, true))
        );
        assert_eq!(
            map_crossterm_to_msx_key(KeyCode::Char(':'), KeyModifiers::NONE, KeyboardLayout::Intl),
            Some((MsxKey::Semicolon, true))
        );
        assert_eq!(
            map_crossterm_to_msx_key(KeyCode::Char('='), KeyModifiers::NONE, KeyboardLayout::Intl),
            Some((MsxKey::Equal, false))
        );

        // Verify capture mode delivers Alt+'h' -> CodeKanaHangul WITHOUT asserting Graph,
        // and delivers Shift+':' on JIS -> Quote WITHOUT asserting MSX Shift.
        let mut app = TuiApp::new(
            Box::new(MsxMachine::with_config(MsxConfig::for_profile(
                MsxProfile::KoreanMsx2,
            ))),
            String::from("kor.rom"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert_eq!(app.keyboard_layout, KeyboardLayout::Korean2Bulsik);
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(app.keyboard_capture);

        app.handle_key(KeyEvent::new(KeyCode::Char('h'), KeyModifiers::ALT))
            .unwrap();
        app.step_frame().unwrap();
        let (han_r, han_c) = MsxKey::CodeKanaHangul.matrix_position(KeyboardLayout::Korean2Bulsik);
        let (gr_r, gr_c) = MsxKey::Graph.matrix_position(KeyboardLayout::Korean2Bulsik);
        assert!(app.current_input.matrix_key_pressed(han_r, han_c));
        assert!(
            !app.current_input.matrix_key_pressed(gr_r, gr_c),
            "Alt+H must NOT spuriously hold MSX GRAPH"
        );

        // Decay hold frames, switch to JIS, and type ':' with host SHIFT modifier (US QWERTY Shift+;).
        for _ in 0..8 {
            app.step_frame().unwrap();
        }
        app.keyboard_layout = KeyboardLayout::Jis;
        app.handle_key(KeyEvent::new(KeyCode::Char(':'), KeyModifiers::SHIFT))
            .unwrap();
        app.step_frame().unwrap();
        let (q_r, q_c) = MsxKey::Quote.matrix_position(KeyboardLayout::Jis);
        let (sh_r, sh_c) = MsxKey::Shift.matrix_position(KeyboardLayout::Jis);
        assert!(app.current_input.matrix_key_pressed(q_r, q_c));
        assert!(
            !app.current_input.matrix_key_pressed(sh_r, sh_c),
            "JIS ':' must NOT hold MSX Shift even when host keyboard reports KeyModifiers::SHIFT"
        );
    }

    #[cfg(feature = "sys-msx")]
    #[test]
    fn msx_tui_floppy_hotswap_eject_and_cassette_controls() {
        use wasmulator_core_api::Machine;
        use wasmulator_msx::cassette::CAS_HEADER;
        use wasmulator_msx::{MsxConfig, MsxProfile};

        let tmp =
            std::env::temp_dir().join(format!("wasmulator-tui-msx-io-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let dsk_a = tmp.join("disk_a.dsk");
        let dsk_b = tmp.join("disk_b.dsk");
        std::fs::write(&dsk_a, vec![0u8; 720 * 1024]).unwrap();
        std::fs::write(&dsk_b, vec![0u8; 720 * 1024]).unwrap();

        let mut cas = Vec::new();
        cas.extend_from_slice(&CAS_HEADER);
        cas.extend_from_slice(&[0xD0; 10]);
        cas.extend_from_slice(b"BLOCK0");
        cas.extend_from_slice(&CAS_HEADER);
        cas.extend_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x00, 0x00, 0x00, 0x00]);
        cas.extend_from_slice(&CAS_HEADER);
        cas.extend_from_slice(&[0x55, 0x66, 0x77, 0x88, 0x00, 0x00, 0x00, 0x00]);

        let mut msx = MsxMachine::with_config(MsxConfig::for_profile(MsxProfile::Msx2Plus));
        msx.mount_media(
            msx_media_slots::CASSETTE,
            Box::new(wasmulator_core_api::MemoryBlockStorage::new_read_only(cas)),
        )
        .unwrap();

        let mut app = TuiApp::new(
            Box::new(msx),
            String::from("msx.rom"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        for _ in 0..3 {
            app.step_frame().unwrap();
        }
        let frames_before = app.total_frames;

        // F8 opens Floppy A prompt; Esc cancels cleanly.
        app.handle_key(KeyEvent::from(KeyCode::F(8))).unwrap();
        assert_eq!(app.prompt_mode, Some(PromptKind::SwapFloppyA));
        app.handle_key(KeyEvent::from(KeyCode::Esc)).unwrap();
        assert_eq!(app.prompt_mode, None);
        assert_eq!(app.status_message, "Prompt cancelled");

        // F8 -> type path + Enter hot-swaps Floppy A WITHOUT resetting.
        app.handle_key(KeyEvent::from(KeyCode::F(8))).unwrap();
        for ch in dsk_a.to_str().unwrap().chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        }
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert_eq!(app.prompt_mode, None);
        assert!(app.status_message.contains("Swapped Floppy A"));
        assert_eq!(app.total_frames, frames_before);
        {
            let m = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
            assert!(m.bus().fdc.is_disk_mounted(0));
            assert!(!m.bus().fdc.is_disk_mounted(1));
        }

        // Shift+F8 -> type path + Enter hot-swaps Floppy B WITHOUT resetting.
        app.handle_key(KeyEvent::new(KeyCode::F(8), KeyModifiers::SHIFT))
            .unwrap();
        assert_eq!(app.prompt_mode, Some(PromptKind::SwapFloppyB));
        for ch in dsk_b.to_str().unwrap().chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        }
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert!(app.status_message.contains("Swapped Floppy B"));
        {
            let m = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
            assert!(m.bus().fdc.is_disk_mounted(1));
        }

        // Alt+8 + empty Enter ejects Floppy B; F8 + empty Enter ejects Floppy A.
        app.handle_key(KeyEvent::new(KeyCode::Char('8'), KeyModifiers::ALT))
            .unwrap();
        assert_eq!(app.prompt_mode, Some(PromptKind::SwapFloppyB));
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert!(app.status_message.contains("Ejected Floppy B"));

        app.handle_key(KeyEvent::from(KeyCode::F(8))).unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert!(app.status_message.contains("Ejected Floppy A"));
        {
            let m = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
            assert!(!m.bus().fdc.is_disk_mounted(0));
            assert!(!m.bus().fdc.is_disk_mounted(1));
        }
        assert_eq!(app.total_frames, frames_before);

        // Cassette Fast-Forward (Ctrl+F) & Rewind (Ctrl+R) operate on MsxMachine cassette deck.
        {
            let m = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
            assert_eq!(m.bus().cassette.current_block_index(), 0);
            assert_eq!(m.bus().cassette.block_count(), 3);
        }
        app.handle_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL))
            .unwrap();
        assert!(app.status_message.contains("Cassette FF: block 1/3"));
        app.handle_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL))
            .unwrap();
        assert!(app.status_message.contains("Cassette FF: block 2/3"));
        {
            let m = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
            assert_eq!(m.bus().cassette.current_block_index(), 2);
        }
        app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL))
            .unwrap();
        assert!(app.status_message.contains("Cassette rewound: block 0/3"));
        {
            let m = app.machine.as_any().downcast_ref::<MsxMachine>().unwrap();
            assert_eq!(m.bus().cassette.current_block_index(), 0);
        }

        // Plain `r` (no Ctrl) still triggers Dirty-Page Rewind on MSX.
        app.handle_key(KeyEvent::from(KeyCode::Char('r'))).unwrap();
        assert_eq!(app.total_frames, frames_before - 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(feature = "sys-gb")]
    #[test]
    fn gb_tui_hotkeys_palette_color_correction_breakpoints_and_regions() {
        let mut gb = GbMachine::new();
        gb.load_rom_bytes(&crate::factory::build_gb_bench_smoke_rom())
            .unwrap();
        let mut app = TuiApp::new(
            Box::new(gb),
            String::from("smoke.gb"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();

        assert_eq!(app.inspector_cache.cpu_label, "SM83");
        assert!(app.gb_color_correction);
        assert_eq!(app.inspector_cache.regions.len(), 8);
        assert_eq!(app.inspector_cache.regions[0].name, "WRAM");

        // F6 toggles CGB LCD color correction; F11 cycles DMG 4-shade palette presets.
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(!app.gb_color_correction);
        app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
        assert_eq!(app.gb_palette_preset, 1);
        assert!(app.status_message.contains("Pocket Gray"));

        // Step frames, toggle breakpoint, single-step SM83 instruction, and cycle memory regions.
        app.step_frame().unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Char('b'))).unwrap();
        assert_eq!(app.inspector_cache.breakpoints.len(), 1);
        app.handle_key(KeyEvent::from(KeyCode::F(7))).unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Char('v'))).unwrap();
        assert_eq!(app.selected_region_idx, 1);
    }

    #[cfg(feature = "sys-pc88")]
    #[test]
    fn pc88_tui_dual_z80_keyboard_capture_drives_cassette_and_scanlines() {
        use wasmulator_core_api::{Machine, MemoryBlockStorage};
        use wasmulator_pc88::{build_synthetic_smoke_d88, build_t88_image};

        let tmp =
            std::env::temp_dir().join(format!("wasmulator-tui-pc88-io-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let d88_1 = tmp.join("drive1.d88");
        let d88_2 = tmp.join("drive2.d88");
        std::fs::write(&d88_1, build_synthetic_smoke_d88()).unwrap();
        std::fs::write(&d88_2, build_synthetic_smoke_d88()).unwrap();

        let t88 = build_t88_image(&[b"BLOCK0_PAYLOAD", b"BLOCK1_PAYLOAD", b"BLOCK2_PAYLOAD"]);

        let mut pc88 = Pc88Machine::new();
        pc88.mount_media(
            pc88_media_slots::DRIVE_1,
            Box::new(MemoryBlockStorage::new_writable(build_synthetic_smoke_d88())),
        )
        .unwrap();
        pc88.mount_media(
            pc88_media_slots::CASSETTE,
            Box::new(MemoryBlockStorage::new_read_only(t88)),
        )
        .unwrap();
        pc88.reset(ResetKind::Hard);

        let mut app = TuiApp::new(
            Box::new(pc88),
            String::from("smoke.d88"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert!(app.has_keyboard);
        assert!(!app.has_snes_mouse);
        assert_eq!(app.inspector_cache.cpu_count, 2);
        assert_eq!(app.inspector_cache.cpu_label, "Main Z80");
        assert!(!app.inspector_cache.sub_z80_registers.is_empty());

        for _ in 0..3 {
            app.step_frame().unwrap();
        }

        // F3 cycles Dual-Z80 CPU view (Main Z80 <-> Sub Z80)
        app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
        assert_eq!(app.inspector_cache.selected_cpu_id, 1);
        assert_eq!(app.inspector_cache.cpu_label, "Sub Z80 (FDD)");
        app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
        assert_eq!(app.inspector_cache.selected_cpu_id, 0);
        assert_eq!(app.inspector_cache.cpu_label, "Main Z80");

        // F12 toggles 200-line CRT scanlines live without reset
        assert!(!app.pc88_scanlines_200);
        app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
        assert!(app.pc88_scanlines_200);
        app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
        assert!(!app.pc88_scanlines_200);

        // Space passes through to PC-88 Space (Row 9 Col 6) without pausing
        app.handle_key(KeyEvent::from(KeyCode::Char(' '))).unwrap();
        assert!(app.running);
        app.step_frame().unwrap();
        assert!(app.current_input.matrix_key_pressed(9, 6));

        // F11 cycles PC-88 layout between Intl and JIS only
        assert_eq!(app.keyboard_layout, KeyboardLayout::Intl);
        app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
        assert_eq!(app.keyboard_layout, KeyboardLayout::Jis);
        app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
        assert_eq!(app.keyboard_layout, KeyboardLayout::Intl);

        // F6 enters 12x8 capture mode; typing 'A' sets Row 2 Col 1 + Shift (Row 8 Col 6);
        // PageUp sets ROLL UP (Row 11 Col 0)
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(app.keyboard_capture);
        app.handle_key(KeyEvent::new(KeyCode::Char('A'), KeyModifiers::SHIFT))
            .unwrap();
        app.handle_key(KeyEvent::from(KeyCode::PageUp)).unwrap();
        app.step_frame().unwrap();
        assert!(app.current_input.matrix_key_pressed(2, 1));
        assert!(app.current_input.matrix_key_pressed(8, 6));
        assert!(app.current_input.matrix_key_pressed(11, 0));
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(!app.keyboard_capture);

        // Drive 1 (`F8`) & Drive 2 (`Shift+F8`) hot-swap and eject without reset
        let frames_before = app.total_frames;
        app.handle_key(KeyEvent::from(KeyCode::F(8))).unwrap();
        for ch in d88_1.to_str().unwrap().chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        }
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert!(app.status_message.contains("Swapped Drive 1"));

        app.handle_key(KeyEvent::new(KeyCode::F(8), KeyModifiers::SHIFT))
            .unwrap();
        for ch in d88_2.to_str().unwrap().chars() {
            app.handle_key(KeyEvent::from(KeyCode::Char(ch))).unwrap();
        }
        app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        assert!(app.status_message.contains("Swapped Drive 2"));
        assert_eq!(app.total_frames, frames_before);
        {
            let m = app.machine.as_any().downcast_ref::<Pc88Machine>().unwrap();
            assert!(m.bus().sub.fdc.is_disk_mounted(0));
            assert!(m.bus().sub.fdc.is_disk_mounted(1));
        }

        // Cassette Fast-Forward (`Ctrl+F`) & Rewind (`Ctrl+R`)
        app.handle_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::CONTROL))
            .unwrap();
        assert!(app.status_message.contains("Cassette FF: block 1/3"));
        app.handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL))
            .unwrap();
        assert!(app.status_message.contains("Cassette rewound: block 0/3"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(feature = "sys-fmtowns")]
    #[test]
    fn fmtowns_tui_capslock_scancode_and_writable_floppy_swap() {
        use crate::factory::FmTownsCliMachine;
        use wasmulator_fmtowns::{build_synthetic_floppy_bin, FmTownsMachine};

        // WH-18: FM Towns CapsLock maps to `0x54` (CAPS), never `0x55` (KANA).
        assert_eq!(
            map_crossterm_to_fmtowns_scancode(KeyCode::CapsLock),
            Some((0x54, false))
        );

        // WH-03d: TUI `swap_or_eject_floppy` opens FM Towns FDD0 writable (`RW`), not write-protected.
        let tmp =
            std::env::temp_dir().join(format!("wasmulator-tui-fmtowns-fdd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let fdd_path = tmp.join("fmtowns_rw.fdi");
        std::fs::write(&fdd_path, build_synthetic_floppy_bin()).unwrap();

        let mut app = TuiApp::new(
            Box::new(FmTownsCliMachine(FmTownsMachine::new())),
            String::from("fmtowns.iso"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();

        app.swap_or_eject_floppy(fmtowns_media_slots::FDD0, fdd_path.to_str().unwrap());
        assert!(
            app.status_message.contains("Swapped FDD0 (RW)"),
            "expected writable swap status, got '{}'",
            app.status_message
        );
        let ft = downcast_fmtowns(&*app.machine).unwrap();
        assert!(ft.bus().storage.fdc.is_disk_mounted(0));
        assert!(
            !ft.bus().storage.fdc.is_write_protected(0),
            "TUI FM Towns FDD0 swap must mount writable (not write-protected)"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(feature = "sys-c64")]
    #[test]
    fn c64_tui_keyboard_capture_restore_nmi_hotkeys_and_writable_d64_swap() {
        use wasmulator_c64::{build_synthetic_d64, C64Config, C64Machine};

        let tmp =
            std::env::temp_dir().join(format!("wasmulator-tui-c64-io-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let d64_path = tmp.join("work.d64");
        std::fs::write(&d64_path, build_synthetic_d64()).unwrap();

        let cfg = C64Config {
            true_drive_1541: true,
            ..Default::default()
        };
        let mut app = TuiApp::new(
            Box::new(C64Machine::with_config(cfg)),
            String::from("c64-synthetic-smoke.prg"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert!(app.has_keyboard);
        assert_eq!(app.inspector_cache.cpu_count, 2);
        assert_eq!(app.inspector_cache.cpu_label, "MOS 6510");

        // F3 cycles 6510 <-> 1541 6502 when True Drive is enabled
        app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
        assert_eq!(app.inspector_cache.cpu_label, "1541 6502");
        app.handle_key(KeyEvent::from(KeyCode::F(3))).unwrap();
        assert_eq!(app.inspector_cache.cpu_label, "MOS 6510");

        // Normal-mode toggles: F12 borders, J joy swap, M 1351 mouse
        assert!(app.c64_show_borders);
        app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
        assert!(!app.c64_show_borders);
        app.handle_key(KeyEvent::from(KeyCode::Char('J'))).unwrap();
        assert!(app.c64_joy_swap);
        app.handle_key(KeyEvent::from(KeyCode::Char('M'))).unwrap();
        assert!(app.c64_mouse_1351);

        // Space passes through to C64 Space (row 7, col 4) without pausing
        app.handle_key(KeyEvent::from(KeyCode::Char(' '))).unwrap();
        assert!(app.running);
        app.step_frame().unwrap();
        assert!(app.current_input.matrix_key_pressed(7, 4));

        // F6 enters capture mode; PageUp pulses RESTORE NMI (row 8 col 0 + system_flags bit 0)
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(app.keyboard_capture);
        app.handle_key(KeyEvent::from(KeyCode::PageUp)).unwrap();
        app.step_frame().unwrap();
        assert!(app
            .current_input
            .matrix_key_pressed(C64_RESTORE_MATRIX_ROW, C64_RESTORE_MATRIX_COL));
        assert_ne!(
            app.current_input.system_flags & C64_SYSTEM_FLAG_RESTORE_NMI,
            0
        );
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(!app.keyboard_capture);

        // F8 writable DISK8 swap + eject
        app.swap_or_eject_floppy(c64_media_slots::DISK8, d64_path.to_str().unwrap());
        assert!(app.status_message.contains("Swapped DISK8 (RW)"));
        let c64 = app.machine.as_any().downcast_ref::<C64Machine>().unwrap();
        assert!(c64.bus().disk.is_mounted());
        assert!(!c64.bus().disk.write_protected);

        app.swap_or_eject_floppy(c64_media_slots::DISK8, "");
        assert!(app.status_message.contains("Ejected DISK8"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(feature = "sys-amiga")]
    #[test]
    fn amiga_tui_keyboard_capture_hotkeys_and_writable_adf_swap() {
        use wasmulator_amiga::{build_data_adf, AmigaMachine};

        let tmp =
            std::env::temp_dir().join(format!("wasmulator-tui-amiga-io-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let adf_path = tmp.join("work.adf");
        std::fs::write(&adf_path, build_data_adf("WORK")).unwrap();

        let mut app = TuiApp::new(
            Box::new(AmigaMachine::new()),
            String::from("amiga-synthetic-smoke.adf"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert!(app.has_keyboard);
        assert_eq!(app.inspector_cache.cpu_label, "MC68000 (OCS)");

        // Normal-mode toggles: F12 deinterlace, T floppy turbo, M CD32 pad
        assert!(!app.amiga_deinterlace_bob);
        app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
        assert!(app.amiga_deinterlace_bob);
        app.handle_key(KeyEvent::from(KeyCode::Char('T'))).unwrap();
        assert!(app.amiga_floppy_turbo);
        app.handle_key(KeyEvent::from(KeyCode::Char('M'))).unwrap();
        assert!(app.amiga_cd32_pad);

        // Space passes through to Amiga rawkey 0x40 (row 8, col 0) without pausing
        app.handle_key(KeyEvent::from(KeyCode::Char(' '))).unwrap();
        assert!(app.running);
        app.step_frame().unwrap();
        assert!(app.current_input.matrix_key_pressed(8, 0));

        // F6 capture mode maps Insert -> HELP (0x5F: row 11, col 7) and Delete -> DEL (0x46: row 8, col 6)
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(app.keyboard_capture);
        app.handle_key(KeyEvent::from(KeyCode::Insert)).unwrap();
        app.handle_key(KeyEvent::from(KeyCode::Delete)).unwrap();
        app.step_frame().unwrap();
        assert!(app.current_input.matrix_key_pressed(0x5F >> 3, 0x5F & 7));
        assert!(app.current_input.matrix_key_pressed(0x46 >> 3, 0x46 & 7));
        app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(!app.keyboard_capture);

        // F8 writable DF0 swap + eject
        app.swap_or_eject_floppy(amiga_media_slots::DF0, adf_path.to_str().unwrap());
        assert!(app.status_message.contains("Swapped DF0 (RW)"));
        let am = app.machine.as_any().downcast_ref::<AmigaMachine>().unwrap();
        assert!(am.bus().floppy.drives[0].is_mounted());
        assert!(!am.bus().floppy.drives[0].write_protected);

        app.swap_or_eject_floppy(amiga_media_slots::DF0, "");
        assert!(app.status_message.contains("Ejected DF0"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(all(feature = "sys-coleco", feature = "sys-atari", feature = "sys-lynx"))]
    #[test]
    fn phase21_tui_coleco_atari_lynx_hotkeys_and_controls() {
        // 1. ColecoVision: F6 controller, F11 sprite limit, F12 overscan border, keypad `*`/`#`
        let mut coleco_app = TuiApp::new(
            Box::new(ColecoMachine::new()),
            String::from("coleco-synthetic-smoke.col"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert_eq!(coleco_app.inspector_cache.cpu_label, "Z80A (Coleco)");
        assert!(coleco_app.coleco_sprite_limit);
        assert!(!coleco_app.coleco_overscan_border);
        coleco_app
            .handle_key(KeyEvent::from(KeyCode::F(6)))
            .unwrap();
        assert_eq!(coleco_app.coleco_controller_label, "super-action");
        coleco_app
            .handle_key(KeyEvent::from(KeyCode::F(11)))
            .unwrap();
        assert!(!coleco_app.coleco_sprite_limit);
        coleco_app
            .handle_key(KeyEvent::from(KeyCode::F(12)))
            .unwrap();
        assert!(coleco_app.coleco_overscan_border);
        coleco_app
            .handle_key(KeyEvent::from(KeyCode::Char('*')))
            .unwrap();
        coleco_app.step_frame().unwrap();
        assert_ne!(coleco_app.current_input.pad_buttons[0] & (1 << 18), 0);

        // 2. Atari 2600/7800: F6 controller, F11 phosphor, F12 artifact, B TV switch
        let mut atari_app = TuiApp::new(
            Box::new(AtariMachine::new()),
            String::from("atari2600-synthetic-smoke.a26"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert_eq!(atari_app.inspector_cache.cpu_label, "MOS 6507 (2600)");
        atari_app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert_eq!(atari_app.atari_controller_label, "paddle");
        atari_app
            .handle_key(KeyEvent::from(KeyCode::F(11)))
            .unwrap();
        assert!(atari_app.atari_phosphor_blend);
        atari_app
            .handle_key(KeyEvent::from(KeyCode::F(12)))
            .unwrap();
        assert!(atari_app.atari_artifact_colors);
        atari_app
            .handle_key(KeyEvent::from(KeyCode::Char('B')))
            .unwrap();
        atari_app.step_frame().unwrap();
        assert_ne!(
            atari_app.current_input.system_flags & atari_system_flags::BW_MODE,
            0
        );

        // 3. Atari Lynx: F6 TATE rotation (left-90 -> right-90 -> normal), F11 grid, F12 LCD CC, OPT1/OPT2/PAUSE
        let mut lynx_app = TuiApp::new(
            Box::new(LynxMachine::new()),
            String::from("lynx-synthetic-smoke.lnx"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert_eq!(lynx_app.inspector_cache.cpu_label, "WDC 65SC02 (Lynx)");
        assert!(!lynx_app.lynx_is_vertical);
        lynx_app.handle_key(KeyEvent::from(KeyCode::F(6))).unwrap();
        assert!(lynx_app.lynx_is_vertical);
        assert_eq!(lynx_app.lynx_orientation_label, "left-90");
        lynx_app.handle_key(KeyEvent::from(KeyCode::F(11))).unwrap();
        assert!(lynx_app.lynx_lcd_grid);
        lynx_app.handle_key(KeyEvent::from(KeyCode::F(12))).unwrap();
        assert!(!lynx_app.lynx_lcd_cc);
        lynx_app.handle_key(KeyEvent::from(KeyCode::Enter)).unwrap();
        lynx_app.step_frame().unwrap();
        assert_ne!(lynx_app.current_input.pad_buttons[0] & (1 << 8), 0);
    }

    #[cfg(all(feature = "sys-coleco", feature = "sys-atari"))]
    #[test]
    fn p21hw_05_tui_coleco_keypad_1_to_4_and_atari_console_switches() {
        // 1. ColecoVision: '1'..'4' map directly to KEY_1..KEY_4 (bits 9..12) without toggling panels,
        //    while Alt+1..Alt+4 toggle panel visibility cleanly.
        let mut coleco_app = TuiApp::new(
            Box::new(ColecoMachine::new()),
            String::from("coleco-synthetic-smoke.col"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();
        assert_eq!(coleco_app.panels_visible, [true, true, true, true]);
        for (ch, bit) in [('1', 9u32), ('2', 10), ('3', 11), ('4', 12)] {
            coleco_app
                .handle_key(KeyEvent::from(KeyCode::Char(ch)))
                .unwrap();
            coleco_app.step_frame().unwrap();
            assert_ne!(
                coleco_app.current_input.pad_buttons[0] & (1 << bit),
                0,
                "Coleco keypad '{ch}' must assert bit {bit}"
            );
            assert_eq!(
                coleco_app.panels_visible,
                [true, true, true, true],
                "Coleco keypad '{ch}' must not toggle panels"
            );
        }
        // Alt+2 toggles panel 1 (CPU/Disasm) off and back on.
        coleco_app
            .handle_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::ALT))
            .unwrap();
        assert!(!coleco_app.panels_visible[1]);
        coleco_app
            .handle_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::ALT))
            .unwrap();
        assert!(coleco_app.panels_visible[1]);

        // 2. Atari 2600/7800: LEFT_DIFF_A ('L' / Alt+l), RIGHT_DIFF_A ('D' / Alt+r),
        //    PAUSE_7800 ('P'), RESET ('G'), and SELECT ('S') console switch flags.
        let mut atari_app = TuiApp::new(
            Box::new(AtariMachine::new()),
            String::from("atari7800-synthetic-smoke.a78"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();

        atari_app
            .handle_key(KeyEvent::from(KeyCode::Char('L')))
            .unwrap();
        atari_app
            .handle_key(KeyEvent::from(KeyCode::Char('D')))
            .unwrap();
        atari_app
            .handle_key(KeyEvent::from(KeyCode::Char('P')))
            .unwrap();
        atari_app
            .handle_key(KeyEvent::from(KeyCode::Char('G')))
            .unwrap();
        atari_app
            .handle_key(KeyEvent::from(KeyCode::Char('S')))
            .unwrap();
        atari_app.step_frame().unwrap();

        let flags = atari_app.current_input.system_flags;
        assert_ne!(flags & atari_system_flags::LEFT_DIFF_A, 0);
        assert_ne!(flags & atari_system_flags::RIGHT_DIFF_A, 0);
        assert_ne!(flags & atari_system_flags::PAUSE_7800, 0);
        assert_ne!(flags & atari_system_flags::RESET, 0);
        assert_ne!(flags & atari_system_flags::SELECT, 0);

        // Toggling L, D, P again clears LEFT_DIFF_A, RIGHT_DIFF_A, PAUSE_7800.
        atari_app
            .handle_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::ALT))
            .unwrap();
        atari_app
            .handle_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::ALT))
            .unwrap();
        atari_app
            .handle_key(KeyEvent::from(KeyCode::Char('P')))
            .unwrap();
        atari_app.step_frame().unwrap();
        let flags_after = atari_app.current_input.system_flags;
        assert_eq!(flags_after & atari_system_flags::LEFT_DIFF_A, 0);
        assert_eq!(flags_after & atari_system_flags::RIGHT_DIFF_A, 0);
        assert_eq!(flags_after & atari_system_flags::PAUSE_7800, 0);
    }

    #[cfg(feature = "sys-c64")]
    #[test]
    fn c64_tui_relative_mouse_1351_routes_motion_and_buttons_only_when_enabled() {
        use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
        use wasmulator_c64::C64Machine;

        let mut app = TuiApp::new(
            Box::new(C64Machine::new()),
            String::from("c64-synthetic-smoke.prg"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();

        let mk_mouse = |kind: MouseEventKind, col: u16, row: u16| MouseEvent {
            kind,
            column: col,
            row,
            modifiers: KeyModifiers::NONE,
        };

        // With c64_mouse_1351 = false (default), mouse events must be ignored
        assert!(!app.c64_mouse_1351);
        assert!(!app.relative_mouse_active());
        app.handle_mouse(mk_mouse(MouseEventKind::Moved, 10, 10));
        app.handle_mouse(mk_mouse(MouseEventKind::Moved, 14, 12));
        app.handle_mouse(mk_mouse(MouseEventKind::Down(MouseButton::Left), 14, 12));
        app.step_frame().unwrap();
        assert_eq!(app.current_input.pointer_flags, 0);
        assert_eq!(app.current_input.pointer_x, 0);
        assert_eq!(app.current_input.pointer_y, 0);
        assert_eq!(app.current_input.pointer_buttons, 0);

        // Toggle 1351 mouse ON via 'M' hotkey
        app.handle_key(KeyEvent::from(KeyCode::Char('M'))).unwrap();
        assert!(app.c64_mouse_1351);
        assert!(app.relative_mouse_active());

        // Seed position then move (+3 cols = +12 dx, +2 rows = +16 dy) + press LMB & RMB
        app.handle_mouse(mk_mouse(MouseEventKind::Moved, 10, 10));
        app.handle_mouse(mk_mouse(MouseEventKind::Moved, 13, 12));
        app.handle_mouse(mk_mouse(MouseEventKind::Down(MouseButton::Left), 13, 12));
        app.handle_mouse(mk_mouse(MouseEventKind::Down(MouseButton::Right), 13, 12));
        app.step_frame().unwrap();
        assert_eq!(
            app.current_input.pointer_flags,
            pointer_flags::ACTIVE | pointer_flags::RELATIVE
        );
        assert_eq!(app.current_input.pointer_x, 12);
        assert_eq!(app.current_input.pointer_y, 16);
        assert_eq!(app.current_input.pointer_buttons & 0x03, 0x03);

        // Release LMB -> only RMB remains held
        app.handle_mouse(mk_mouse(MouseEventKind::Up(MouseButton::Left), 13, 12));
        app.step_frame().unwrap();
        assert_eq!(app.current_input.pointer_x, 0);
        assert_eq!(app.current_input.pointer_y, 0);
        assert_eq!(app.current_input.pointer_buttons & 0x03, 0x02);
    }

    #[cfg(feature = "sys-amiga")]
    #[test]
    fn amiga_tui_relative_mouse_routes_motion_and_lmb_rmb_mmb() {
        use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
        use wasmulator_amiga::AmigaMachine;

        let mut app = TuiApp::new(
            Box::new(AmigaMachine::new()),
            String::from("amiga-synthetic-smoke.adf"),
            GraphicsProtocol::HalfBlock,
            false,
            CheatEngine::new(),
        )
        .unwrap();

        let mk_mouse = |kind: MouseEventKind, col: u16, row: u16| MouseEvent {
            kind,
            column: col,
            row,
            modifiers: KeyModifiers::NONE,
        };

        assert!(app.relative_mouse_active());

        // Seed position then move (+5 cols = +20 dx, -1 row = -8 dy) + press LMB, RMB, MMB
        app.handle_mouse(mk_mouse(MouseEventKind::Moved, 20, 20));
        app.handle_mouse(mk_mouse(MouseEventKind::Moved, 25, 19));
        app.handle_mouse(mk_mouse(MouseEventKind::Down(MouseButton::Left), 25, 19));
        app.handle_mouse(mk_mouse(MouseEventKind::Down(MouseButton::Right), 25, 19));
        app.handle_mouse(mk_mouse(MouseEventKind::Down(MouseButton::Middle), 25, 19));
        app.step_frame().unwrap();

        assert_eq!(
            app.current_input.pointer_flags,
            pointer_flags::ACTIVE | pointer_flags::RELATIVE
        );
        assert_eq!(app.current_input.pointer_x, 20);
        assert_eq!(app.current_input.pointer_y, -8);
        assert_eq!(app.current_input.pointer_buttons, 0x07);

        let am = app.machine.as_any().downcast_ref::<AmigaMachine>().unwrap();
        assert!(am.bus().input.mouse_active);
        assert_eq!(am.bus().input.mouse_buttons, 0x07);

        // Release MMB & LMB -> only RMB (bit 1) stays active
        app.handle_mouse(mk_mouse(MouseEventKind::Up(MouseButton::Middle), 25, 19));
        app.handle_mouse(mk_mouse(MouseEventKind::Up(MouseButton::Left), 25, 19));
        app.step_frame().unwrap();
        assert_eq!(app.current_input.pointer_buttons, 0x02);
        let am = app.machine.as_any().downcast_ref::<AmigaMachine>().unwrap();
        assert_eq!(am.bus().input.mouse_buttons, 0x02);
    }
}
