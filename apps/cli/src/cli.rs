// SPDX-License-Identifier: MIT
//! Command-line interface definitions for `wasmulator`.

use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand, ValueEnum};
use wasmulator_core_api::SystemId;

use crate::error::CliError;

/// Native CLI, headless verification harness, oracle comparator, GDB stub, and Full Terminal TUI.
#[derive(Parser, Debug)]
#[command(
    name = "wasmulator",
    version,
    about = "Clean-room multi-system emulator CLI, verifier, oracle comparator, and Full Terminal TUI"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Run a system headlessly for N frames with optional movie, trace, frame, and audio dumps.
    Run(RunArgs),

    /// Execute a declarative open-source test-suite manifest (`tests/suites/<sys>.toml`).
    TestSuite(TestSuiteArgs),

    /// Benchmark native headless emulation throughput and emit structured JSON metrics.
    Bench(BenchArgs),

    /// Compare black-box oracle artifacts (CPU trace JSONL, PNG frame, or WAV audio).
    Compare(CompareArgs),

    /// Convert deterministic `.wmov` binary movies to/from human-editable `.wmov.jsonl`.
    Movie(MovieArgs),

    /// Launch interactive CLI debugger or clean-room GDB Remote Serial Protocol stub.
    Debug(DebugArgs),

    /// Launch Full Terminal TUI with auto-detected Kitty/Sixel/Half-Block graphics & 4 panels.
    Tui(TuiArgs),

    /// Launch the Local Native Server (`LocalServerProtocol v1`) for `apps/web`.
    Serve(ServeArgs),
}

#[derive(Args, Debug, Clone, Default)]
pub struct RunArgs {
    /// Target system identifier (`nes`, `msx`, `snes`, `nds`, `psp`, `gba`, `gb`, `psx`, `pce`, `pc88`, `md`, `32x`, `sms`, `x68k`, `pc98`, `n64`, `dc`, `saturn`, `neogeo`, `cps`, `ws`, `ngp`, `vb`, `dos`, `fmtowns`, `mcd`, `c64`, `amiga`, `coleco`, `atari`, `lynx`).
    /// May be omitted when `--media` uses a recognizable extension (e.g. `.sfc`/`.smc`/`.fig`/`.swc` -> `snes`, `.nds`/`.srl`/`.ids` -> `nds`, `.iso`/`.cso`/`.pbp`/`.elf`/`.prx` -> `psp`, `.gba` -> `gba`, `.gb`/`.gbc` -> `gb`, `.cue`/`.chd`/`.psexe`/`.psx`/`.m3u` -> `psx`, `.pce`/`.sgx` -> `pce`, `.d88`/`.d77`/`.t88`/`.cmt` -> `pc88`, `.md`/`.gen`/`.smd` -> `md`, `.32x` -> `32x`, `.sms`/`.gg`/`.sg` -> `sms`, `.xdf`/`.dim`/`.hdf`/`.hds` -> `x68k`, `.fdi`/`.d98`/`.hdm`/`.nfd`/`.hdi`/`.nhd`/`.thd` -> `pc98`, `.z64`/`.v64`/`.n64` -> `n64`, `.gdi`/`.cdi`/`.vmu` -> `dc`, `.bup`/Saturn `.cue`/`.iso`/SH-2 BE `.elf` -> `saturn`, `.neo` -> `neogeo`, `.cps`/`.cps1`/`.cps2` -> `cps`, `.ws`/`.wsc` -> `ws`, `.ngp`/`.ngc`/`.npc` -> `ngp`, `.vb`/`.vboy` -> `vb`, `.com`/`.exe`/`.img`/`.ima`/`.vhd` -> `dos`, `.hd0`/`.cmos`/FM Towns `.cue`/`.iso`/`.fdi`/`.hdi` -> `fmtowns`, Mega-CD `.cue`/`.iso`/`.bin` -> `mcd`, `.prg`/`.crt`/`.d64`/`.g64`/`.t64`/`.tap` -> `c64`, `.adf`/Amiga `.hdf` -> `amiga`, `.col` -> `coleco`, `.a26`/`.a78`/`.hsc` -> `atari`, `.lnx`/`.lyx`/`.o` -> `lynx`).
    #[arg(long)]
    pub system: Option<String>,

    /// Path to ROM / disc / cartridge / floppy / HDD image (repeatable; accepts `<path>` or `<slot>=<path>`,
    /// e.g. `--media game.sfc --media 1=game.srm`, `--media game.nds --media 1=game.sav`,
    /// `--media game.iso --media 1=ms0.img`, `--media game.gba --media 1=game.sav`,
    /// `--media game.gb --media 1=game.sav`, `--media game.chd --media 1=mc0.mcr --media 2=mc1.mcr`,
    /// `--media game.pce --media 2=bram.brm`,
    /// `--media disk1.d88 --media 1=disk2.d88 --media 2=tape.t88`,
    /// `--media boot.fdi --hdd drive.hdi`,
    /// `--media demo.com --hdd drivec.vhd`,
    /// `--media towns.cue --hdd towns.hd0`,
    /// or `--media segacd.cue --save bram.brm`).
    /// On MSX, `.dsk` routes to Floppy A (slot 2), `.cas` routes to Cassette (slot 4),
    /// and `.rom`/`.mx1`/`.mx2` route to Cartridge A (slot 0).
    /// On PC-88, `.d88`/`.d77`/`.dsk` route to Drive 1 (slot 0) and `.t88`/`.cmt` route to Cassette (slot 2).
    /// On PC-98, `.fdi`/`.d88`/`.d98`/`.hdm`/`.nfd`/`.xdf`/`.flp` route to FDD0 (slot 0), `.hdi`/`.nhd`/`.thd` route to HDD0 (slot 2), and `.cue`/`.iso`/`.chd` route to CD-ROM (slot 3).
    /// On DOS, `.img`/`.ima`/`.flp` route to FDD_A (slot 0), `.vhd`/`.hdd` route to HDD_C (slot 2), `.cue`/`.iso`/`.chd` route to CDROM (slot 3), and `.com`/`.exe` route to EXEC (slot 4).
    /// On FM Towns, `.cue`/`.iso`/`.chd` route to CDROM (slot 0), `.fdi`/`.d88`/`.bin` route to FDD0 (slot 1), `.hdi`/`.hd0`/`.hdd` route to HDD0 (slot 3), and `.cmos` routes to CMOS (slot 4).
    /// On Mega-CD, `.cue`/`.iso`/`.chd`/`.m3u` route to DISC (slot 0), `.brm`/`.sav` route to Internal 8 KiB BRAM (slot 1), and `.crm`/`.cart` route to 128 KiB BRAM Cart (slot 2).
    #[arg(long, visible_alias = "rom")]
    pub media: Vec<String>,

    /// Optional writable Save / Memory Stick / PSX Memory Card 1 / PCE BRAM / DC VMU / Saturn Backup RAM / 32X SRAM / Neo Geo Memory Card or MVS NVRAM / CPS EEPROM / DOS CoW overlay / FM Towns CoW or CMOS / Mega-CD BRAM file (SNES `.srm`/`.sav` slot 1, NDS `.sav`/`.dsv` slot 1, PSP `.sav`/`.img`/`.ms0` slot 1, GBA `.sav` slot 1, GB/GBC `.sav`/`.rtc` slot 1, PSX `mc0` `.mcr`/`.mcd` slot 1, PCE 2 KiB BRAM `.brm`/`.sav` slot 2, DC 128 KiB VMU A1 `.vmu`/`.vms`/`.dci` slot 1, Saturn 32 KiB Internal Backup RAM `.bup`/`.sav` slot 1, 32X Battery SRAM/EEPROM `.srm`/`.sav`/`.eep` slot 1, Neo Geo 2 KiB Memory Card `.mem`/`.mcr`/`.sav` slot 1 or 64 KiB MVS NVRAM `.nv`/`.nvram`/`.srm` slot 2, CPS 128 B 93C46 EEPROM `.eep`/`.nv`/`.sav` slot 1, DOS CoW `.wcov` sidecar, FM Towns CoW `.wcov` or 8 KiB `.cmos`, Mega-CD 8 KiB Internal `.brm`/`.sav` slot 1 or 128 KiB Cart `.crm` slot 2; auto-flushed on exit).
    #[arg(long)]
    pub save: Option<PathBuf>,

    /// Optional writable PSX Memory Card 1 (`mc0`, slot 1, 128 KiB `.mcr`/`.mcd`).
    #[arg(long)]
    pub mc0: Option<PathBuf>,

    /// Optional writable PSX Memory Card 2 (`mc1`, slot 2, 128 KiB `.mcr`/`.mcd`).
    #[arg(long)]
    pub mc1: Option<PathBuf>,

    /// Optional Cartridge Slot B image (MSX slot 1).
    #[arg(long)]
    pub cart_b: Option<PathBuf>,

    /// Optional Floppy Drive A / Drive 1 / FDD0 image (MSX `.dsk` slot 2; PC-88/X68k/PC-98/DOS slot 0; FM Towns slot 1, mounted writable when permitted).
    #[arg(long)]
    pub floppy_a: Option<PathBuf>,

    /// Optional Floppy Drive B / Drive 2 / FDD1 image (MSX `.dsk` slot 3; PC-88/X68k/PC-98/DOS slot 1; FM Towns slot 2, mounted writable when permitted).
    #[arg(long, visible_alias = "disk2")]
    pub floppy_b: Option<PathBuf>,

    /// Optional Hard Disk Drive image (X68k `.hdf`/`.hds`, PC-98 `.hdi`/`.nhd`/`.thd`, or DOS `.vhd`/`.img` slot 2; FM Towns `.hdi`/`.hd0` slot 3; Amiga `.hdf` slot 4; behind sparse CoW `WCOV` overlay).
    #[arg(long)]
    pub hdd: Option<PathBuf>,

    /// Optional Cassette Deck image (MSX `.cas` slot 4; PC-88 `.t88`/`.cmt` slot 2).
    #[arg(long)]
    pub cassette: Option<PathBuf>,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

    /// Optional BYO coprocessor/system firmware image (repeatable, e.g. `snes-dsp1=dsp1.bin`,
    /// `snes-dsp-lle=...`, `nds-bios7=bios7.bin`, `nds-bios9=bios9.bin`, `nds-firmware=firmware.bin`,
    /// `psp-font=font.pgf`, `gba-bios=gba_bios.bin`, `gb-boot=dmg_boot.bin`, `gbc-boot=cgb_boot.bin`,
    /// `psx-bios=psx_bios.bin`, `pce-syscard=syscard3.pce`,
    /// `pc88-n88=n88.rom`, `pc88-n88-0..3=...`, `pc88-disk=disk.rom`, `pc88-kanji=kanji.rom`,
    /// `pc98-bios=bios.rom`, `pc98-font=font.rom`, `pc98-sound=sound.rom`, `pc98-itf=itf.rom`,
    /// `dc-bios=dc_boot.bin`, `dc-flash=dc_flash.bin`, `saturn-bios=saturn_bios.bin`,
    /// `32x-g=32x_g_bios.bin`, `32x-m=32x_m_bios.bin`, `32x-s=32x_s_bios.bin`,
    /// `neogeo-bios=neogeo_bios.bin`, `ws-boot=ws_boot.rom`, `ngp-bios=ngp_bios.rom`,
    /// `dos-bios=pc_bios.bin`, `dos-vgabios=vgabios.bin`,
    /// `fmtowns-sys=fmt_sys.rom`, `fmtowns-dos=fmt_dos.rom`, `fmtowns-f20=fmt_f20.rom`, `fmtowns-fnt=fmt_fnt.rom`,
    /// `mcd-bios-jp=mcd_jp.bin`, `mcd-bios-us=mcd_us.bin`, `mcd-bios-eu=mcd_eu.bin`).
    #[arg(long)]
    pub firmware: Vec<String>,

    /// Optional hardware machine profile (MSX: `msx1`, `msx2`, `msx2plus`, `korean-msx2`, `korean-msx2plus`; GB/GBC: `auto`, `dmg`, `cgb`; PCE: `auto`, `pce`, `supergrafx`, `cdrom2`, `super-cdrom2`, `arcade-card`; PC-88: `pc8801mk2sr`/`mk2sr`, `pc8801ma`/`ma`; WS: `auto`, `mono`, `color`, `swancrystal`; NGP: `auto`, `mono`, `color`; DOS: `pcxt8086`, `pcat286`, `pc386dx`; FM Towns: `fmtowns16`, `fmtowns20`, `fmtowns33`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional MSX Cartridge Slot A MegaROM mapper override (e.g. `plain`, `konami`, `konamiscc`, `ascii8`, `ascii16`, `linear`, `gamemaster2`).
    #[arg(long)]
    pub mapper: Option<String>,

    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub msx_audio: bool,

    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub moonsound: bool,

    /// Enable SNES Pseudo-HiRes horizontal pixel blending.
    #[arg(long, visible_alias = "pseudo-hires", default_value_t = false)]
    pub snes_pseudo_hires: bool,

    /// SNES interlace deinterlacing strategy (`weave` or `bob`).
    #[arg(long, visible_alias = "deinterlace")]
    pub snes_deinterlace: Option<String>,

    /// SNES Mouse port assignment (`-1` = auto, `0` = Port 1, `1` = Port 2).
    #[arg(long, visible_alias = "mouse-port", allow_hyphen_values = true)]
    pub snes_mouse_port: Option<i8>,

    /// Internal NDS hardware 3D resolution scale factor (`1..=4`, default `1`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub nds_3d_scale: Option<u8>,

    /// Enable NDS LCD color/gamma correction LUT.
    #[arg(long, default_value_t = false)]
    pub nds_lcd_correction: bool,

    /// Internal PSP GU hardware 3D resolution scale factor (`1..=4`, default `1`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub psp_3d_scale: Option<u8>,

    /// Enable Stage 2 dynamic WASM-JIT CPU backend on PSP (defaults to Stage 1 IR+SIMD).
    #[arg(long, default_value_t = false)]
    pub psp_wasm_jit: bool,

    /// Enable Stage 2B native Cranelift JIT CPU backend on supported systems (e.g. PSP on x86_64/aarch64).
    #[arg(
        long,
        visible_alias = "psp-native-jit",
        default_value_t = false,
        conflicts_with = "psp_wasm_jit"
    )]
    pub native_jit: bool,

    /// Enable PSP LCD color/gamma correction LUT.
    #[arg(long, default_value_t = false)]
    pub psp_lcd_correction: bool,

    /// Enable GBA reflective LCD color/gamma correction LUT.
    #[arg(long, visible_alias = "gba-lcd-correction", default_value_t = false)]
    pub gba_lcd_color_correction: bool,

    /// DMG 4-shade palette preset (`classic-olive`, `pocket-gray`, `grayscale`, or 4 comma-separated `#RRGGBB` triples).
    #[arg(long, visible_alias = "dmg-palette")]
    pub gb_palette: Option<String>,

    /// Enable or disable CGB reflective TFT LCD color correction (`true`/`false`; defaults to `true`).
    #[arg(
        long,
        visible_alias = "gb-lcd-correction",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub gb_color_correction: Option<bool>,

    /// Disable CGB reflective TFT LCD color correction (emit raw RGB555 colors).
    #[arg(
        long,
        visible_alias = "no-gb-lcd-correction",
        default_value_t = false,
        conflicts_with = "gb_color_correction"
    )]
    pub no_gb_color_correction: bool,

    /// Internal PSX hardware 3D (`SHADER_PSX_3D`) resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "psx-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub psx_scale: Option<u8>,

    /// Enable or disable PSX PGXP sub-pixel perspective-correct vertices (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub psx_pgxp: Option<bool>,

    /// Disable PSX PGXP sub-pixel perspective correction (authentic PS1 affine coordinates).
    #[arg(long, default_value_t = false, conflicts_with = "psx_pgxp")]
    pub no_psx_pgxp: bool,

    /// Enable or disable PSX 4×4 Bayer dithering (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub psx_dither: Option<bool>,

    /// Disable PSX 4×4 Bayer dithering.
    #[arg(long, default_value_t = false, conflicts_with = "psx_dither")]
    pub no_psx_dither: bool,

    /// PSX SIO0 controller mode (`digital` or `dualshock`; defaults to `dualshock`).
    #[arg(long)]
    pub psx_controller: Option<String>,

    /// PC Engine HuC6260 VCE color space (`rgb` or `composite`; defaults to `rgb`).
    #[arg(long)]
    pub pce_color_space: Option<String>,

    /// Enable or disable authentic 16-sprite/scanline HuC6270 hardware limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub pce_sprite_limit: Option<bool>,

    /// Disable authentic 16-sprite/scanline HuC6270 limit (reduces sprite flicker).
    #[arg(long, default_value_t = false, conflicts_with = "pce_sprite_limit")]
    pub no_pce_sprite_limit: bool,

    /// PC Engine controller pad mode (`2-button` or `6-button`; defaults to `2-button`).
    #[arg(long)]
    pub pce_pad_mode: Option<String>,

    /// Enable Turbo rapid-fire switch for PC Engine Button I.
    #[arg(long, default_value_t = false)]
    pub pce_turbo_i: bool,

    /// Enable Turbo rapid-fire switch for PC Engine Button II.
    #[arg(long, default_value_t = false)]
    pub pce_turbo_ii: bool,

    /// PC-8801 hardware boot mode (`v2` [default], `v1h`, `v1s`, `n`).
    #[arg(long)]
    pub pc88_mode: Option<String>,

    /// Enable 200-line CRT scanlines in PC-8801 `640×400` output.
    #[arg(long, default_value_t = false)]
    pub pc88_scanlines: bool,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-8801 Drive 1.
    #[arg(long)]
    pub pc88_disk_index: Option<usize>,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-8801 Drive 2.
    #[arg(long)]
    pub pc88_disk2_index: Option<usize>,

    /// Mega Drive controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    #[arg(long)]
    pub md_pad_mode: Option<String>,

    /// Mega Drive Interlace Mode 2 deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub md_deinterlace: Option<String>,

    /// Enable Mega Drive horizontal composite/dither pseudo-transparency blending.
    #[arg(long, default_value_t = false)]
    pub md_composite_blend: bool,

    /// Enable or disable authentic YM7101 per-scanline sprite limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub md_sprite_limit: Option<bool>,

    /// Disable authentic YM7101 per-scanline sprite limit.
    #[arg(long, default_value_t = false, conflicts_with = "md_sprite_limit")]
    pub no_md_sprite_limit: bool,

    /// Enable or disable YM2612 9-bit DAC crossover ladder quantization (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub md_ym2612_ladder: Option<bool>,

    /// Disable YM2612 9-bit DAC crossover ladder quantization.
    #[arg(long, default_value_t = false, conflicts_with = "md_ym2612_ladder")]
    pub no_md_ym2612_ladder: bool,

    /// SMS YM2413 FM Sound Unit mode (`auto` [default], `on`, `off`).
    #[arg(long)]
    pub sms_fm_mode: Option<String>,

    /// Enable or disable SMS/GG VDP hardware sprite-per-line limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub sms_sprite_limit: Option<bool>,

    /// Disable SMS/GG VDP hardware sprite-per-line limit.
    #[arg(long, default_value_t = false, conflicts_with = "sms_sprite_limit")]
    pub no_sms_sprite_limit: bool,

    /// Enable or disable Game Gear backlit TFT LCD color correction (`true`/`false`; defaults to `true`).
    #[arg(
        long,
        visible_alias = "gg-lcd-correction",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub sms_gg_lcd_cc: Option<bool>,

    /// Disable Game Gear backlit TFT LCD color correction (emit raw 12-bit CRAM colors).
    #[arg(
        long,
        visible_alias = "no-gg-lcd-correction",
        default_value_t = false,
        conflicts_with = "sms_gg_lcd_cc"
    )]
    pub no_sms_gg_lcd_cc: bool,

    /// Sharp X68000 / X68030 Main RAM capacity in MiB (`2..=12`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=12))]
    pub x68k_ram_mb: Option<u8>,

    /// Enable or disable Sharp X68k Text Plane (TVRAM) visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_text: Option<bool>,

    /// Disable Sharp X68k Text Plane (TVRAM) visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_text")]
    pub no_x68k_text: bool,

    /// Enable or disable Sharp X68k Graphics Plane (GVRAM) visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_gvram: Option<bool>,

    /// Disable Sharp X68k Graphics Plane (GVRAM) visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_gvram")]
    pub no_x68k_gvram: bool,

    /// Enable or disable Sharp X68k Cynthia Sprites visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_sprites: Option<bool>,

    /// Disable Sharp X68k Cynthia Sprites visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_sprites")]
    pub no_x68k_sprites: bool,

    /// Enable or disable Sharp X68k Cynthia BG0/BG1 visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_bg: Option<bool>,

    /// Disable Sharp X68k Cynthia BG0/BG1 visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_bg")]
    pub no_x68k_bg: bool,

    /// Raise Sharp X68k Cynthia per-scanline sprite limit from authentic 32 to 128.
    #[arg(long, default_value_t = false)]
    pub x68k_extended_sprites: bool,

    /// PC-98 hardware machine profile (`pc9801vm`, `pc9801vx`, `pc9821` [default]).
    #[arg(long)]
    pub pc98_profile: Option<String>,

    /// PC-98 sound board override (`auto` [default], `26k`, `86`, `86-cs4231`).
    #[arg(long)]
    pub pc98_sound: Option<String>,

    /// Enable 24 kHz CRT scanlines in PC-98 `640×400` output.
    #[arg(long, default_value_t = false)]
    pub pc98_scanlines: bool,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-98 FDD0.
    #[arg(long)]
    pub pc98_disk_index: Option<usize>,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-98 FDD1.
    #[arg(long)]
    pub pc98_disk2_index: Option<usize>,

    /// Internal N64 RDP resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "n64-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub n64_scale: Option<u8>,

    /// N64 RSP execution mode (`lle` [default] or `hle`).
    #[arg(long)]
    pub n64_rsp: Option<String>,

    /// N64 RDP presentation mode (`webgpu-lle` [default] or `hle`).
    #[arg(long)]
    pub n64_rdp: Option<String>,

    /// Enable or disable N64 8 MiB Expansion Pak RDRAM (`true`/`false`; defaults to `true` [8 MiB]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_expansion_pak: Option<bool>,

    /// Disable N64 Expansion Pak (use standard 4 MiB RDRAM).
    #[arg(long, default_value_t = false, conflicts_with = "n64_expansion_pak")]
    pub no_n64_expansion_pak: bool,

    /// Enable or disable N64 VI anti-aliasing & divot filter (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_vi_aa_divot: Option<bool>,

    /// Disable N64 VI anti-aliasing & divot filter.
    #[arg(long, default_value_t = false, conflicts_with = "n64_vi_aa_divot")]
    pub no_n64_vi_aa_divot: bool,

    /// Enable or disable N64 VI hardware gamma curve (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_vi_gamma: Option<bool>,

    /// Disable N64 VI hardware gamma curve.
    #[arg(long, default_value_t = false, conflicts_with = "n64_vi_gamma")]
    pub no_n64_vi_gamma: bool,

    /// Enable optional N64 16:9 widescreen aspect hack.
    #[arg(long, default_value_t = false)]
    pub n64_widescreen: bool,

    /// N64 controller accessory pak (repeatable; accepts `<kind>` for Port 1 or `<port>=<kind>` for ports `1..=4`, where `<kind>` is `mempak` [default], `rumble`, or `none`; e.g. `--n64-pak 1=rumble --n64-pak 2=mempak`).
    #[arg(long)]
    pub n64_pak: Vec<String>,

    /// Enable Stage 2A WASM-JIT CPU backend on N64 (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub n64_wasm_jit: bool,

    /// Internal Sega Dreamcast PowerVR2 resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "dc-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub dc_scale: Option<u8>,

    /// Dreamcast AV cable mode (`vga` [default, 60 Hz 480p], `ntsc`, `pal`, `rgb`, or `composite`).
    #[arg(long)]
    pub dc_cable: Option<String>,

    /// Enable or disable Dreamcast PowerVR2 Order-Independent Transparency (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_oit: Option<bool>,

    /// Disable Dreamcast PowerVR2 Order-Independent Transparency.
    #[arg(long, default_value_t = false, conflicts_with = "dc_oit")]
    pub no_dc_oit: bool,

    /// Enable or disable Dreamcast PowerVR2 2-volume Modifier Volumes (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_modifier_volumes: Option<bool>,

    /// Disable Dreamcast PowerVR2 2-volume Modifier Volumes.
    #[arg(long, default_value_t = false, conflicts_with = "dc_modifier_volumes")]
    pub no_dc_modifier_volumes: bool,

    /// Enable or disable Dreamcast Maple VMU `48×32` monochrome LCD on `display_id = 1` (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_vmu_lcd: Option<bool>,

    /// Disable Dreamcast Maple VMU `48×32` monochrome LCD on `display_id = 1`.
    #[arg(long, default_value_t = false, conflicts_with = "dc_vmu_lcd")]
    pub no_dc_vmu_lcd: bool,

    /// Enable optional Dreamcast 16:9 widescreen aspect hack.
    #[arg(long, default_value_t = false)]
    pub dc_widescreen: bool,

    /// Dreamcast Maple Bus sub-slot accessory (repeatable; accepts `<kind>` for Port 1 or `<1..=4>=<kind>`, where `<kind>` is `vmu+rumble` [default], `vmu`, `rumble`, or `none`; e.g. `--dc-maple 1=vmu+rumble --dc-maple 2=vmu --dc-maple 3=rumble --dc-maple 4=none`).
    #[arg(long)]
    pub dc_maple: Vec<String>,

    /// Enable Stage 2A WASM-JIT SH-4 CPU backend on Dreamcast (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub dc_wasm_jit: bool,

    /// Internal Sega Saturn VDP1 resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "saturn-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub saturn_scale: Option<u8>,

    /// Enable or disable Sega Saturn VDP1 smooth 50% mesh alpha (`true`/`false`; defaults to `false` [hardware checkerboard dither]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_mesh_smooth: Option<bool>,

    /// Disable Sega Saturn VDP1 smooth mesh alpha (use authentic checkerboard dither).
    #[arg(long, default_value_t = false, conflicts_with = "saturn_mesh_smooth")]
    pub no_saturn_mesh_smooth: bool,

    /// Enable or disable Sega Saturn VDP2 Bob deinterlacing (`true` = Bob, `false` = Weave [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_deinterlace_bob: Option<bool>,

    /// Disable Sega Saturn VDP2 Bob deinterlacing (use Weave deinterlacing).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "saturn_deinterlace_bob"
    )]
    pub no_saturn_deinterlace_bob: bool,

    /// Sega Saturn Expansion Cartridge Slot (`auto` [default], `none`, `ram-1m`, `ram-4m`, `bup-512k`, `bup-4m`, `rom`).
    #[arg(long)]
    pub saturn_cart: Option<String>,

    /// Enable or disable Sega Saturn 3D Control Pad analog mode (`true` = 3D Pad, `false` = Standard 6-Button [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_3d_pad: Option<bool>,

    /// Disable Sega Saturn 3D Control Pad mode (use Standard 6-Button Control Pad).
    #[arg(long, default_value_t = false, conflicts_with = "saturn_3d_pad")]
    pub no_saturn_3d_pad: bool,

    /// Enable Stage 2A WASM-JIT Dual SH-2 CPU backend on Sega Saturn (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub saturn_wasm_jit: bool,

    /// Enable or disable Sega 32X 6-Button controller mode (`true` = 6-Button [default], `false` = 3-Button).
    #[arg(long = "32x-six-button", num_args = 0..=1, default_missing_value = "true")]
    pub sega32x_six_button: Option<bool>,

    /// Disable Sega 32X 6-Button controller mode (use 3-Button Mega Drive pad).
    #[arg(
        long = "no-32x-six-button",
        default_value_t = false,
        conflicts_with = "sega32x_six_button"
    )]
    pub no_sega32x_six_button: bool,

    /// Enable or disable Sega 32X horizontal composite/dither pseudo-transparency blend (`true`/`false`; defaults to `false`).
    #[arg(long = "32x-composite", num_args = 0..=1, default_missing_value = "true")]
    pub sega32x_composite: Option<bool>,

    /// Disable Sega 32X horizontal composite/dither pseudo-transparency blend.
    #[arg(
        long = "no-32x-composite",
        default_value_t = false,
        conflicts_with = "sega32x_composite"
    )]
    pub no_sega32x_composite: bool,

    /// Enable Stage 2A WASM-JIT Dual SH-2 CPU backend on Sega 32X (defaults to Stage 1 IR).
    #[arg(
        long = "32x-wasm-jit",
        default_value_t = false,
        conflicts_with = "native_jit"
    )]
    pub sega32x_wasm_jit: bool,

    /// Neo Geo hardware mode (`aes` [default, 59.60 Hz] or `mvs` [59.19 Hz arcade]).
    #[arg(long)]
    pub neogeo_mode: Option<String>,

    /// Enable or disable Neo Geo `304×224` horizontal overscan crop (`true` = `304×224`, `false` = full `320×224` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub neogeo_crop_overscan: Option<bool>,

    /// Disable Neo Geo horizontal overscan crop (emit full `320×224` LSPC2 frame).
    #[arg(long, default_value_t = false, conflicts_with = "neogeo_crop_overscan")]
    pub no_neogeo_crop_overscan: bool,

    /// Enable or disable authentic LSPC2 96-sprite/scanline hardware limit (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub neogeo_sprite_limit: Option<bool>,

    /// Disable authentic LSPC2 96-sprite/scanline limit (render all active sprites).
    #[arg(long, default_value_t = false, conflicts_with = "neogeo_sprite_limit")]
    pub no_neogeo_sprite_limit: bool,

    /// Neo Geo BIOS execution mode (`auto` [default: BYO if mounted else HLE], `hle`, or `bios`).
    #[arg(long)]
    pub neogeo_bios_mode: Option<String>,

    /// Neo Geo MVS 8-bit hardware DIP switch bitmask (`0..=255` or `0x00..=0xFF`, default `0x00`).
    #[arg(long, value_parser = parse_u8_radix)]
    pub neogeo_dip: Option<u8>,

    /// Capcom CPS board profile override (`auto` [default], `cps1`, `cps1-qsound`, `cps2`).
    #[arg(long)]
    pub cps_board: Option<String>,

    /// Capcom CPS screen rotation (`normal` [default, `384×224`], `tate-cw` [90 deg CW `224×384`], `tate-ccw` [270 deg CCW `224×384`]).
    #[arg(long)]
    pub cps_rotation: Option<String>,

    /// Enable or disable CPS automatic D-pad rotation in TATE mode (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub cps_tate_rotate_controls: Option<bool>,

    /// Disable CPS automatic D-pad rotation in TATE mode (keep raw hardware directional bits).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "cps_tate_rotate_controls"
    )]
    pub no_cps_tate_rotate_controls: bool,

    /// Capcom CPS cabinet player layout (`2` [2P 6-button, default] or `4` [4P arcade]).
    #[arg(long)]
    pub cps_players: Option<u8>,

    /// Enable or disable clean-room HLE QSound spatial echo/reverb (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub cps_qsound_echo: Option<bool>,

    /// Disable clean-room HLE QSound spatial echo/reverb.
    #[arg(long, default_value_t = false, conflicts_with = "cps_qsound_echo")]
    pub no_cps_qsound_echo: bool,

    /// Capcom CPS-1 DIP switches A,B,C as 3 comma-separated bytes (decimal or `0x` hex, e.g. `0xFF,0xFF,0xFF`).
    #[arg(long)]
    pub cps_dips: Option<String>,

    /// WonderSwan screen orientation (`auto` [default], `horizontal` [`224×144`], `vertical` [TATE `144×224`]).
    #[arg(long)]
    pub ws_orientation: Option<String>,

    /// Enable or disable WonderSwan automatic X/Y directional rotation in vertical TATE mode (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_auto_rotate_controls: Option<bool>,

    /// Disable WonderSwan automatic X/Y directional rotation in vertical TATE mode.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ws_auto_rotate_controls"
    )]
    pub no_ws_auto_rotate_controls: bool,

    /// Enable or disable WonderSwan Color / SwanCrystal reflective TFT LCD color correction (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_lcd_color_correction: Option<bool>,

    /// Disable WonderSwan Color / SwanCrystal reflective TFT LCD color correction.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ws_lcd_color_correction"
    )]
    pub no_ws_lcd_color_correction: bool,

    /// Enable or disable WonderSwan passive STN/FSTN LCD frame-persistence ghosting (`true` or `false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_lcd_persistence: Option<bool>,

    /// Disable WonderSwan passive STN/FSTN LCD frame-persistence ghosting.
    #[arg(long, default_value_t = false, conflicts_with = "ws_lcd_persistence")]
    pub no_ws_lcd_persistence: bool,

    /// WonderSwan Mono 8-shade LCD palette preset (`classic` [default], `grayscale`, `amber`).
    #[arg(long)]
    pub ws_mono_palette: Option<String>,

    /// Neo Geo Pocket BIOS / HLE system language (`en` [default] or `jp`).
    #[arg(long)]
    pub ngp_language: Option<String>,

    /// Enable or disable Neo Geo Pocket Color reflective TFT LCD color correction (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ngp_lcd_color_correction: Option<bool>,

    /// Disable Neo Geo Pocket Color reflective TFT LCD color correction.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ngp_lcd_color_correction"
    )]
    pub no_ngp_lcd_color_correction: bool,

    /// Neo Geo Pocket Monochrome K1GE 8-shade palette (`grayscale` [default], `k1ge-green`, `k1ge-amber`, `k1ge-red`).
    #[arg(long)]
    pub ngp_mono_palette: Option<String>,

    /// Neo Geo Pocket BIOS execution mode (`auto` [default: BYO if mounted else HLE], `hle`, `bios`).
    #[arg(long)]
    pub ngp_bios_mode: Option<String>,

    /// Virtual Boy stereoscopic presentation mode (`anaglyph-red-cyan` [default, `384×224`], `2d-red`, `2d-grayscale`, `sbs-3d` [`768×224`], `anaglyph-red-blue`).
    #[arg(long)]
    pub vb_stereo_mode: Option<String>,

    /// Virtual Boy 2D single-eye selection (`left` [default] or `right`).
    #[arg(long)]
    pub vb_eye_select: Option<String>,

    /// Virtual Boy anaglyph red/cyan crosstalk suppression percentage (`0..=100`, default `0`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub vb_anaglyph_ghosting: Option<u8>,

    /// Virtual Boy stereoscopic parallax depth scale percentage (`0..=200`, default `100`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(0..=200))]
    pub vb_parallax_scale: Option<u16>,

    /// IBM PC / MS-DOS Main RAM capacity in MiB (`1..=64`; clamped to profile limits).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub dos_ram_mb: Option<u8>,

    /// Enable or disable IBM PC / MS-DOS CGA NTSC composite artifact-color decoder (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dos_cga_composite: Option<bool>,

    /// Disable IBM PC / MS-DOS CGA NTSC composite artifact-color decoder.
    #[arg(long, default_value_t = false, conflicts_with = "dos_cga_composite")]
    pub no_dos_cga_composite: bool,

    /// Enable Stage 2A WASM-JIT x86 CPU backend on IBM PC / MS-DOS (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub dos_wasm_jit: bool,

    /// Fujitsu FM Towns Main RAM capacity in MiB (`2..=32`; clamped to profile limits).
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=32))]
    pub fmtowns_ram_mb: Option<u8>,

    /// Fujitsu FM Towns CRT scanline mode (`off` [default], `15khz`, `31khz`).
    #[arg(long)]
    pub fmtowns_scanlines: Option<String>,

    /// Enable Stage 2A WASM-JIT 80386DX CPU backend on Fujitsu FM Towns (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub fmtowns_wasm_jit: bool,

    /// Sega Mega-CD controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    #[arg(long)]
    pub mcd_pad_mode: Option<String>,

    /// Sega Mega-CD Interlace Mode 2 deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub mcd_deinterlace: Option<String>,

    /// Enable or disable Sega Mega-CD horizontal composite/dither pseudo-transparency blending (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub mcd_composite_blend: Option<bool>,

    /// Disable Sega Mega-CD horizontal composite/dither pseudo-transparency blending.
    #[arg(long, default_value_t = false, conflicts_with = "mcd_composite_blend")]
    pub no_mcd_composite_blend: bool,

    /// Enable or disable Sega Mega-CD 128 KiB Backup RAM Cartridge (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub mcd_bram_cart: Option<bool>,

    /// Disable Sega Mega-CD 128 KiB Backup RAM Cartridge (use Internal 8 KiB BRAM standalone).
    #[arg(long, default_value_t = false, conflicts_with = "mcd_bram_cart")]
    pub no_mcd_bram_cart: bool,

    /// Commodore 64 SID chip model (`6581` [default] or `8580`).
    #[arg(long)]
    pub c64_sid_model: Option<String>,

    /// Enable or disable Commodore 64 MOS 8580 SID digi-boost (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_digi_boost: Option<bool>,

    /// Disable Commodore 64 MOS 8580 SID digi-boost.
    #[arg(long, default_value_t = false, conflicts_with = "c64_digi_boost")]
    pub no_c64_digi_boost: bool,

    /// Enable or disable Commodore 64 VIC-II overscan borders (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_show_borders: Option<bool>,

    /// Crop Commodore 64 VIC-II borders to active `320x200` viewport.
    #[arg(long, default_value_t = false, conflicts_with = "c64_show_borders")]
    pub no_c64_show_borders: bool,

    /// Swap Commodore 64 Joystick Ports 1 and 2 (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_joy_swap: Option<bool>,

    /// Disable Commodore 64 Joystick Port 1/2 swap.
    #[arg(long, default_value_t = false, conflicts_with = "c64_joy_swap")]
    pub no_c64_joy_swap: bool,

    /// Enable or disable Commodore 1351 proportional mouse mode (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_mouse_1351: Option<bool>,

    /// Disable Commodore 1351 proportional mouse mode.
    #[arg(long, default_value_t = false, conflicts_with = "c64_mouse_1351")]
    pub no_c64_mouse_1351: bool,

    /// Enable or disable cycle-synced Commodore 1541 floppy drive emulation (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_true_drive_1541: Option<bool>,

    /// Disable cycle-synced Commodore 1541 floppy drive emulation (use fast HLE IEC).
    #[arg(long, default_value_t = false, conflicts_with = "c64_true_drive_1541")]
    pub no_c64_true_drive_1541: bool,

    /// Commodore Amiga Chip RAM capacity in KiB (`512`, `1024`, or `2048`; fixed `2048` on `a1200`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(512..=2048))]
    pub amiga_chip_ram_kb: Option<u16>,

    /// Commodore Amiga Slow (Ranger) RAM capacity in KiB (`0` or `512`; fixed `0` on `a1200`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(0..=512))]
    pub amiga_slow_ram_kb: Option<u16>,

    /// Commodore Amiga Zorro II Fast RAM capacity in MiB (`0`, `2`, `4`, or `8`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=8))]
    pub amiga_fast_ram_mb: Option<u8>,

    /// Commodore Amiga interlaced display deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub amiga_deinterlace: Option<String>,

    /// Commodore Amiga A500 RC/LED audio low-pass filter mode (`auto` [default], `on`, `off`).
    #[arg(long)]
    pub amiga_audio_filter: Option<String>,

    /// Commodore Amiga Paula stereo separation percentage (`0..=100`, default `70`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub amiga_stereo_sep: Option<u8>,

    /// Enable or disable Commodore Amiga Paula floppy turbo-seek (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub amiga_floppy_turbo: Option<bool>,

    /// Disable Commodore Amiga Paula floppy turbo-seek.
    #[arg(long, default_value_t = false, conflicts_with = "amiga_floppy_turbo")]
    pub no_amiga_floppy_turbo: bool,

    /// Enable or disable Commodore Amiga CD32 7-button pad mode on Port 1 (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub amiga_cd32_pad: Option<bool>,

    /// Disable Commodore Amiga CD32 7-button pad mode on Port 1.
    #[arg(long, default_value_t = false, conflicts_with = "amiga_cd32_pad")]
    pub no_amiga_cd32_pad: bool,

    /// Enable or disable ColecoVision Super Game Module (32 KiB RAM + AY-3-8910 PSG; default `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_sgm: Option<bool>,

    /// Disable ColecoVision Super Game Module.
    #[arg(long, default_value_t = false, conflicts_with = "coleco_sgm")]
    pub no_coleco_sgm: bool,

    /// Enable or disable ColecoVision TMS9918A 4-sprites-per-scanline hardware limit (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_sprite_limit: Option<bool>,

    /// Disable ColecoVision TMS9918A 4-sprites-per-scanline hardware limit.
    #[arg(long, default_value_t = false, conflicts_with = "coleco_sprite_limit")]
    pub no_coleco_sprite_limit: bool,

    /// Enable or disable ColecoVision `288x216` overscan border rendering (`false` [default] = `256x192`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_overscan_border: Option<bool>,

    /// Disable ColecoVision overscan border rendering (crop to active `256x192`).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "coleco_overscan_border"
    )]
    pub no_coleco_overscan_border: bool,

    /// ColecoVision OS7 BIOS execution policy (`auto` [default], `hle`, `bios`).
    #[arg(long)]
    pub coleco_bios_mode: Option<String>,

    /// ColecoVision attached controller mode (`standard` [default], `super-action`, `roller`).
    #[arg(long)]
    pub coleco_controller: Option<String>,

    /// Atari console hardware model (`auto` [default], `atari2600`, `atari7800`).
    #[arg(long)]
    pub atari_model: Option<String>,

    /// Enable or disable Atari 2600 CRT phosphor-persistence frame blending (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_phosphor_blend: Option<bool>,

    /// Disable Atari 2600 CRT phosphor-persistence frame blending.
    #[arg(long, default_value_t = false, conflicts_with = "atari_phosphor_blend")]
    pub no_atari_phosphor_blend: bool,

    /// Enable or disable Atari 7800 NTSC 320-mode artifact color blending (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_artifact_colors: Option<bool>,

    /// Disable Atari 7800 NTSC artifact color blending.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "atari_artifact_colors"
    )]
    pub no_atari_artifact_colors: bool,

    /// Atari attached controller mode (`joystick` [default], `paddle`, `proline`).
    #[arg(long)]
    pub atari_controller: Option<String>,

    /// Atari 7800 cartridge POKEY audio expansion mode (`auto` [default], `off`, `4000`, `0450`).
    #[arg(long)]
    pub atari_pokey: Option<String>,

    /// Enable or disable Atari 7800 High Score Cart 4 KiB NVRAM (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_hsc: Option<bool>,

    /// Disable Atari 7800 High Score Cart 4 KiB NVRAM.
    #[arg(long, default_value_t = false, conflicts_with = "atari_hsc")]
    pub no_atari_hsc: bool,

    /// Atari Lynx hardware model (`lynx1` Mono or `lynx2` [default] Stereo).
    #[arg(long)]
    pub lynx_model: Option<String>,

    /// Atari Lynx LCD orientation (`auto` [default], `normal`, `left-90`, `right-90`).
    #[arg(long)]
    pub lynx_orientation: Option<String>,

    /// Enable or disable Atari Lynx automatic TATE D-Pad axis remapping (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_auto_rotate_controls: Option<bool>,

    /// Disable Atari Lynx automatic TATE D-Pad axis remapping.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "lynx_auto_rotate_controls"
    )]
    pub no_lynx_auto_rotate_controls: bool,

    /// Enable or disable Atari Lynx backlit STN LCD color calibration (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_lcd_color_correction: Option<bool>,

    /// Disable Atari Lynx backlit STN LCD color calibration (raw linear RGB444).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "lynx_lcd_color_correction"
    )]
    pub no_lynx_lcd_color_correction: bool,

    /// Enable or disable Atari Lynx subtle LCD pixel dot-grid (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_lcd_grid: Option<bool>,

    /// Disable Atari Lynx subtle LCD pixel dot-grid.
    #[arg(long, default_value_t = false, conflicts_with = "lynx_lcd_grid")]
    pub no_lynx_lcd_grid: bool,

    /// Atari Lynx Boot ROM execution policy (`auto` [default], `hle`, `bios`).
    #[arg(long)]
    pub lynx_bios_mode: Option<String>,

    /// Number of video frames to execute (defaults to movie length when `--movie` is set, else 60).
    #[arg(long)]
    pub frames: Option<u64>,

    /// Optional input movie (`.wmov` binary or `.wmov.jsonl`) to replay.
    #[arg(long)]
    pub movie: Option<PathBuf>,

    /// Optional output path to record executed inputs as `.wmov` (or `.wmov.jsonl`).
    #[arg(long)]
    pub record_movie: Option<PathBuf>,

    /// Optional output PNG path for the final rendered framebuffer (stacked `256×384` on NDS).
    #[arg(long)]
    pub dump_frame: Option<PathBuf>,

    /// Optional output WAV path for captured 48 kHz stereo PCM audio.
    #[arg(long)]
    pub dump_audio: Option<PathBuf>,

    /// Optional output JSONL path for instruction-level CPU trace records.
    #[arg(long)]
    pub dump_trace: Option<PathBuf>,

    /// Optional output binary path for the final frame's `WGP1` 3D `GpuCommandBuffer` stream.
    #[arg(long)]
    pub dump_gpu: Option<PathBuf>,

    /// Optional cheat specification(s) (Game Genie, PAR, Action Replay DS, GBA GameShark/AR, GB/GBC Game Genie/GameShark, Raw `addr:size:val`, comma-separated or `@file`).
    #[arg(long)]
    pub cheats: Vec<String>,

    /// Optional region hint (`ntsc` or `pal`).
    #[arg(long)]
    pub region: Option<String>,
}

#[derive(Args, Debug, Clone)]
pub struct TestSuiteArgs {
    /// Path to declarative suite manifest TOML (e.g. `tests/suites/nes.toml`).
    #[arg(long)]
    pub manifest: PathBuf,

    /// Optional substring filter matched against case name, suite, or category.
    #[arg(long)]
    pub filter: Option<String>,

    /// Skip `[determinism]` SaveState & Rewind checks even when present in manifest.
    #[arg(long, default_value_t = false)]
    pub skip_determinism: bool,

    /// Optional JSON output path for machine-readable test-suite results.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
pub struct BenchArgs {
    /// Target system identifier (`nes`, `msx`, `snes`, `nds`, `psp`, `gba`, `gb`, `psx`, `pce`, `pc88`, `md`, `32x`, `sms`, `x68k`, `pc98`, `n64`, `dc`, `saturn`, `neogeo`, `cps`, `ws`, `ngp`, `vb`, `dos`, `fmtowns`, `mcd`, `c64`, `amiga`, `coleco`, `atari`, `lynx`).
    /// May be omitted when `--media` uses a recognizable extension (e.g. `.sfc`/`.smc`/`.fig`/`.swc` -> `snes`, `.nds`/`.srl`/`.ids` -> `nds`, `.iso`/`.cso`/`.pbp`/`.elf`/`.prx` -> `psp`, `.gba` -> `gba`, `.gb`/`.gbc` -> `gb`, `.cue`/`.chd`/`.psexe`/`.psx`/`.m3u` -> `psx`, `.pce`/`.sgx` -> `pce`, `.d88`/`.d77`/`.t88`/`.cmt` -> `pc88`, `.md`/`.gen`/`.smd` -> `md`, `.32x` -> `32x`, `.sms`/`.gg`/`.sg` -> `sms`, `.xdf`/`.dim`/`.hdf`/`.hds` -> `x68k`, `.fdi`/`.d98`/`.hdm`/`.nfd`/`.hdi`/`.nhd`/`.thd` -> `pc98`, `.z64`/`.v64`/`.n64` -> `n64`, `.gdi`/`.cdi`/`.vmu` -> `dc`, `.bup`/Saturn `.cue`/`.iso`/SH-2 BE `.elf` -> `saturn`, `.neo` -> `neogeo`, `.cps`/`.cps1`/`.cps2` -> `cps`, `.ws`/`.wsc` -> `ws`, `.ngp`/`.ngc`/`.npc` -> `ngp`, `.vb`/`.vboy` -> `vb`, `.com`/`.exe`/`.img`/`.ima`/`.vhd` -> `dos`, `.hd0`/`.cmos`/FM Towns `.cue`/`.iso`/`.fdi`/`.hdi` -> `fmtowns`, Mega-CD `.cue`/`.iso`/`.bin` -> `mcd`, `.prg`/`.crt`/`.d64`/`.g64`/`.t64`/`.tap` -> `c64`, `.adf`/Amiga `.hdf` -> `amiga`, `.col` -> `coleco`, `.a26`/`.a78`/`.hsc` -> `atari`, `.lnx`/`.lyx`/`.o` -> `lynx`).
    #[arg(long)]
    pub system: Option<String>,

    /// Path to benchmark ROM / media image (optional for systems with clean-room synthetic smoke workloads).
    /// Repeatable; accepts `<path>` or `<slot>=<path>`.
    #[arg(long, visible_alias = "rom")]
    pub media: Vec<String>,

    /// Optional writable Save / Memory Card / VMU / Backup RAM / CoW / CMOS / BRAM file (`.srm`/`.sav`/`.mcr`/`.vmu`/`.bup`/`.mem`/`.nv`/`.eep`/`.wcov`/`.cmos`/`.brm`/`.crm`).
    #[arg(long)]
    pub save: Option<PathBuf>,

    /// Optional writable PSX Memory Card 1 (`mc0`, slot 1, 128 KiB `.mcr`/`.mcd`).
    #[arg(long)]
    pub mc0: Option<PathBuf>,

    /// Optional writable PSX Memory Card 2 (`mc1`, slot 2, 128 KiB `.mcr`/`.mcd`).
    #[arg(long)]
    pub mc1: Option<PathBuf>,

    /// Optional Cartridge Slot B image (MSX slot 1).
    #[arg(long)]
    pub cart_b: Option<PathBuf>,

    /// Optional Floppy Drive A image (MSX slot 2; PC-88/X68k/PC-98/DOS slot 0; FM Towns slot 1, mounted writable when permitted).
    #[arg(long)]
    pub floppy_a: Option<PathBuf>,

    /// Optional Floppy Drive B image (MSX slot 3; PC-88/X68k/PC-98/DOS slot 1; FM Towns slot 2, mounted writable when permitted).
    #[arg(long, visible_alias = "disk2")]
    pub floppy_b: Option<PathBuf>,

    /// Optional Hard Disk Drive image (X68k `.hdf`/`.hds`, PC-98 `.hdi`/`.nhd`/`.thd`, or DOS `.vhd`/`.img` slot 2; FM Towns `.hdi`/`.hd0` slot 3; Amiga `.hdf` slot 4; behind sparse CoW `WCOV` overlay).
    #[arg(long)]
    pub hdd: Option<PathBuf>,

    /// Optional Cassette Deck `.cas` image (MSX slot 4).
    #[arg(long)]
    pub cassette: Option<PathBuf>,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

    /// Optional BYO coprocessor/system firmware image (repeatable, `slot=path`, e.g. `dc-bios=dc_boot.bin`, `dc-flash=dc_flash.bin`, `saturn-bios=saturn_bios.bin`, `32x-g=32x_g.bin`, `32x-m=32x_m.bin`, `32x-s=32x_s.bin`, `neogeo-bios=neogeo_bios.bin`, `ws-boot=ws_boot.rom`, `ngp-bios=ngp_bios.rom`, `dos-bios=pc_bios.bin`, `dos-vgabios=vgabios.bin`, `fmtowns-sys=fmt_sys.rom`, `fmtowns-dos=fmt_dos.rom`, `fmtowns-f20=fmt_f20.rom`, `fmtowns-fnt=fmt_fnt.rom`, `mcd-bios-jp=mcd_jp.bin`, `mcd-bios-us=mcd_us.bin`, `mcd-bios-eu=mcd_eu.bin`).
    #[arg(long)]
    pub firmware: Vec<String>,

    /// Optional hardware machine profile (MSX: `msx1`, `msx2`, `msx2plus`, `korean-msx2`, `korean-msx2plus`; WS: `auto`, `mono`, `color`, `swancrystal`; NGP: `auto`, `mono`, `color`; DOS: `pcxt8086`, `pcat286`, `pc386dx`; FM Towns: `fmtowns16`, `fmtowns20`, `fmtowns33`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional MSX Cartridge Slot A MegaROM mapper override (e.g. `plain`, `konami`, `konamiscc`, `ascii8`, `ascii16`, `linear`, `gamemaster2`).
    #[arg(long)]
    pub mapper: Option<String>,

    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub msx_audio: bool,

    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub moonsound: bool,

    /// Enable SNES Pseudo-HiRes horizontal pixel blending.
    #[arg(long, visible_alias = "pseudo-hires", default_value_t = false)]
    pub snes_pseudo_hires: bool,

    /// SNES interlace deinterlacing strategy (`weave` or `bob`).
    #[arg(long, visible_alias = "deinterlace")]
    pub snes_deinterlace: Option<String>,

    /// SNES Mouse port assignment (`-1` = auto, `0` = Port 1, `1` = Port 2).
    #[arg(long, visible_alias = "mouse-port", allow_hyphen_values = true)]
    pub snes_mouse_port: Option<i8>,

    /// Internal NDS hardware 3D resolution scale factor (`1..=4`, default `1`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub nds_3d_scale: Option<u8>,

    /// Enable NDS LCD color/gamma correction LUT.
    #[arg(long, default_value_t = false)]
    pub nds_lcd_correction: bool,

    /// Internal PSP GU hardware 3D resolution scale factor (`1..=4`, default `1`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub psp_3d_scale: Option<u8>,

    /// Enable Stage 2 dynamic WASM-JIT CPU backend on PSP (defaults to Stage 1 IR+SIMD).
    #[arg(long, default_value_t = false)]
    pub psp_wasm_jit: bool,

    /// Enable Stage 2B native Cranelift JIT CPU backend on supported systems (e.g. PSP on x86_64/aarch64).
    #[arg(
        long,
        visible_alias = "psp-native-jit",
        default_value_t = false,
        conflicts_with = "psp_wasm_jit"
    )]
    pub native_jit: bool,

    /// Enable PSP LCD color/gamma correction LUT.
    #[arg(long, default_value_t = false)]
    pub psp_lcd_correction: bool,

    /// Enable GBA reflective LCD color/gamma correction LUT.
    #[arg(long, visible_alias = "gba-lcd-correction", default_value_t = false)]
    pub gba_lcd_color_correction: bool,

    /// DMG 4-shade palette preset (`classic-olive`, `pocket-gray`, `grayscale`, or 4 comma-separated `#RRGGBB` triples).
    #[arg(long, visible_alias = "dmg-palette")]
    pub gb_palette: Option<String>,

    /// Enable or disable CGB reflective TFT LCD color correction (`true`/`false`; defaults to `true`).
    #[arg(
        long,
        visible_alias = "gb-lcd-correction",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub gb_color_correction: Option<bool>,

    /// Disable CGB reflective TFT LCD color correction (emit raw RGB555 colors).
    #[arg(
        long,
        visible_alias = "no-gb-lcd-correction",
        default_value_t = false,
        conflicts_with = "gb_color_correction"
    )]
    pub no_gb_color_correction: bool,

    /// Internal PSX hardware 3D (`SHADER_PSX_3D`) resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "psx-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub psx_scale: Option<u8>,

    /// Enable or disable PSX PGXP sub-pixel perspective-correct vertices (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub psx_pgxp: Option<bool>,

    /// Disable PSX PGXP sub-pixel perspective correction (authentic PS1 affine coordinates).
    #[arg(long, default_value_t = false, conflicts_with = "psx_pgxp")]
    pub no_psx_pgxp: bool,

    /// Enable or disable PSX 4×4 Bayer dithering (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub psx_dither: Option<bool>,

    /// Disable PSX 4×4 Bayer dithering.
    #[arg(long, default_value_t = false, conflicts_with = "psx_dither")]
    pub no_psx_dither: bool,

    /// PSX SIO0 controller mode (`digital` or `dualshock`; defaults to `dualshock`).
    #[arg(long)]
    pub psx_controller: Option<String>,

    /// PC Engine HuC6260 VCE color space (`rgb` or `composite`; defaults to `rgb`).
    #[arg(long)]
    pub pce_color_space: Option<String>,

    /// Enable or disable authentic 16-sprite/scanline HuC6270 hardware limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub pce_sprite_limit: Option<bool>,

    /// Disable authentic 16-sprite/scanline HuC6270 limit (reduces sprite flicker).
    #[arg(long, default_value_t = false, conflicts_with = "pce_sprite_limit")]
    pub no_pce_sprite_limit: bool,

    /// PC Engine controller pad mode (`2-button` or `6-button`; defaults to `2-button`).
    #[arg(long)]
    pub pce_pad_mode: Option<String>,

    /// Enable Turbo rapid-fire switch for PC Engine Button I.
    #[arg(long, default_value_t = false)]
    pub pce_turbo_i: bool,

    /// Enable Turbo rapid-fire switch for PC Engine Button II.
    #[arg(long, default_value_t = false)]
    pub pce_turbo_ii: bool,

    /// PC-8801 hardware boot mode (`v2` [default], `v1h`, `v1s`, `n`).
    #[arg(long)]
    pub pc88_mode: Option<String>,

    /// Enable 200-line CRT scanlines in PC-8801 `640×400` output.
    #[arg(long, default_value_t = false)]
    pub pc88_scanlines: bool,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-8801 Drive 1.
    #[arg(long)]
    pub pc88_disk_index: Option<usize>,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-8801 Drive 2.
    #[arg(long)]
    pub pc88_disk2_index: Option<usize>,

    /// Mega Drive controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    #[arg(long)]
    pub md_pad_mode: Option<String>,

    /// Mega Drive Interlace Mode 2 deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub md_deinterlace: Option<String>,

    /// Enable Mega Drive horizontal composite/dither pseudo-transparency blending.
    #[arg(long, default_value_t = false)]
    pub md_composite_blend: bool,

    /// Enable or disable authentic YM7101 per-scanline sprite limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub md_sprite_limit: Option<bool>,

    /// Disable authentic YM7101 per-scanline sprite limit.
    #[arg(long, default_value_t = false, conflicts_with = "md_sprite_limit")]
    pub no_md_sprite_limit: bool,

    /// Enable or disable YM2612 9-bit DAC crossover ladder quantization (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub md_ym2612_ladder: Option<bool>,

    /// Disable YM2612 9-bit DAC crossover ladder quantization.
    #[arg(long, default_value_t = false, conflicts_with = "md_ym2612_ladder")]
    pub no_md_ym2612_ladder: bool,

    /// SMS YM2413 FM Sound Unit mode (`auto` [default], `on`, `off`).
    #[arg(long)]
    pub sms_fm_mode: Option<String>,

    /// Enable or disable SMS/GG VDP hardware sprite-per-line limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub sms_sprite_limit: Option<bool>,

    /// Disable SMS/GG VDP hardware sprite-per-line limit.
    #[arg(long, default_value_t = false, conflicts_with = "sms_sprite_limit")]
    pub no_sms_sprite_limit: bool,

    /// Enable or disable Game Gear backlit TFT LCD color correction (`true`/`false`; defaults to `true`).
    #[arg(
        long,
        visible_alias = "gg-lcd-correction",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub sms_gg_lcd_cc: Option<bool>,

    /// Disable Game Gear backlit TFT LCD color correction (emit raw 12-bit CRAM colors).
    #[arg(
        long,
        visible_alias = "no-gg-lcd-correction",
        default_value_t = false,
        conflicts_with = "sms_gg_lcd_cc"
    )]
    pub no_sms_gg_lcd_cc: bool,

    /// Sharp X68000 / X68030 Main RAM capacity in MiB (`2..=12`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=12))]
    pub x68k_ram_mb: Option<u8>,

    /// Enable or disable Sharp X68k Text Plane (TVRAM) visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_text: Option<bool>,

    /// Disable Sharp X68k Text Plane (TVRAM) visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_text")]
    pub no_x68k_text: bool,

    /// Enable or disable Sharp X68k Graphics Plane (GVRAM) visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_gvram: Option<bool>,

    /// Disable Sharp X68k Graphics Plane (GVRAM) visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_gvram")]
    pub no_x68k_gvram: bool,

    /// Enable or disable Sharp X68k Cynthia Sprites visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_sprites: Option<bool>,

    /// Disable Sharp X68k Cynthia Sprites visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_sprites")]
    pub no_x68k_sprites: bool,

    /// Enable or disable Sharp X68k Cynthia BG0/BG1 visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_bg: Option<bool>,

    /// Disable Sharp X68k Cynthia BG0/BG1 visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_bg")]
    pub no_x68k_bg: bool,

    /// Raise Sharp X68k Cynthia per-scanline sprite limit from authentic 32 to 128.
    #[arg(long, default_value_t = false)]
    pub x68k_extended_sprites: bool,

    /// PC-98 hardware machine profile (`pc9801vm`, `pc9801vx`, `pc9821` [default]).
    #[arg(long)]
    pub pc98_profile: Option<String>,

    /// PC-98 sound board override (`auto` [default], `26k`, `86`, `86-cs4231`).
    #[arg(long)]
    pub pc98_sound: Option<String>,

    /// Enable 24 kHz CRT scanlines in PC-98 `640×400` output.
    #[arg(long, default_value_t = false)]
    pub pc98_scanlines: bool,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-98 FDD0.
    #[arg(long)]
    pub pc98_disk_index: Option<usize>,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-98 FDD1.
    #[arg(long)]
    pub pc98_disk2_index: Option<usize>,

    /// Internal N64 RDP resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "n64-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub n64_scale: Option<u8>,

    /// N64 RSP execution mode (`lle` [default] or `hle`).
    #[arg(long)]
    pub n64_rsp: Option<String>,

    /// N64 RDP presentation mode (`webgpu-lle` [default] or `hle`).
    #[arg(long)]
    pub n64_rdp: Option<String>,

    /// Enable or disable N64 8 MiB Expansion Pak RDRAM (`true`/`false`; defaults to `true` [8 MiB]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_expansion_pak: Option<bool>,

    /// Disable N64 Expansion Pak (use standard 4 MiB RDRAM).
    #[arg(long, default_value_t = false, conflicts_with = "n64_expansion_pak")]
    pub no_n64_expansion_pak: bool,

    /// Enable or disable N64 VI anti-aliasing & divot filter (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_vi_aa_divot: Option<bool>,

    /// Disable N64 VI anti-aliasing & divot filter.
    #[arg(long, default_value_t = false, conflicts_with = "n64_vi_aa_divot")]
    pub no_n64_vi_aa_divot: bool,

    /// Enable or disable N64 VI hardware gamma curve (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_vi_gamma: Option<bool>,

    /// Disable N64 VI hardware gamma curve.
    #[arg(long, default_value_t = false, conflicts_with = "n64_vi_gamma")]
    pub no_n64_vi_gamma: bool,

    /// Enable optional N64 16:9 widescreen aspect hack.
    #[arg(long, default_value_t = false)]
    pub n64_widescreen: bool,

    /// N64 controller accessory pak (repeatable; accepts `<kind>` for Port 1 or `<port>=<kind>` for ports `1..=4`, where `<kind>` is `mempak` [default], `rumble`, or `none`; e.g. `--n64-pak 1=rumble --n64-pak 2=mempak`).
    #[arg(long)]
    pub n64_pak: Vec<String>,

    /// Enable Stage 2A WASM-JIT CPU backend on N64 (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub n64_wasm_jit: bool,

    /// Internal Sega Dreamcast PowerVR2 resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "dc-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub dc_scale: Option<u8>,

    /// Dreamcast AV cable mode (`vga` [default, 60 Hz 480p], `ntsc`, `pal`, `rgb`, or `composite`).
    #[arg(long)]
    pub dc_cable: Option<String>,

    /// Enable or disable Dreamcast PowerVR2 Order-Independent Transparency (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_oit: Option<bool>,

    /// Disable Dreamcast PowerVR2 Order-Independent Transparency.
    #[arg(long, default_value_t = false, conflicts_with = "dc_oit")]
    pub no_dc_oit: bool,

    /// Enable or disable Dreamcast PowerVR2 2-volume Modifier Volumes (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_modifier_volumes: Option<bool>,

    /// Disable Dreamcast PowerVR2 2-volume Modifier Volumes.
    #[arg(long, default_value_t = false, conflicts_with = "dc_modifier_volumes")]
    pub no_dc_modifier_volumes: bool,

    /// Enable or disable Dreamcast Maple VMU `48×32` monochrome LCD on `display_id = 1` (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_vmu_lcd: Option<bool>,

    /// Disable Dreamcast Maple VMU `48×32` monochrome LCD on `display_id = 1`.
    #[arg(long, default_value_t = false, conflicts_with = "dc_vmu_lcd")]
    pub no_dc_vmu_lcd: bool,

    /// Enable optional Dreamcast 16:9 widescreen aspect hack.
    #[arg(long, default_value_t = false)]
    pub dc_widescreen: bool,

    /// Dreamcast Maple Bus sub-slot accessory (repeatable; accepts `<kind>` for Port 1 or `<1..=4>=<kind>`, where `<kind>` is `vmu+rumble` [default], `vmu`, `rumble`, or `none`; e.g. `--dc-maple 1=vmu+rumble --dc-maple 2=vmu --dc-maple 3=rumble --dc-maple 4=none`).
    #[arg(long)]
    pub dc_maple: Vec<String>,

    /// Enable Stage 2A WASM-JIT SH-4 CPU backend on Dreamcast (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub dc_wasm_jit: bool,

    /// Internal Sega Saturn VDP1 resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "saturn-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub saturn_scale: Option<u8>,

    /// Enable or disable Sega Saturn VDP1 smooth 50% mesh alpha (`true`/`false`; defaults to `false` [hardware checkerboard dither]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_mesh_smooth: Option<bool>,

    /// Disable Sega Saturn VDP1 smooth mesh alpha (use authentic checkerboard dither).
    #[arg(long, default_value_t = false, conflicts_with = "saturn_mesh_smooth")]
    pub no_saturn_mesh_smooth: bool,

    /// Enable or disable Sega Saturn VDP2 Bob deinterlacing (`true` = Bob, `false` = Weave [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_deinterlace_bob: Option<bool>,

    /// Disable Sega Saturn VDP2 Bob deinterlacing (use Weave deinterlacing).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "saturn_deinterlace_bob"
    )]
    pub no_saturn_deinterlace_bob: bool,

    /// Sega Saturn Expansion Cartridge Slot (`auto` [default], `none`, `ram-1m`, `ram-4m`, `bup-512k`, `bup-4m`, `rom`).
    #[arg(long)]
    pub saturn_cart: Option<String>,

    /// Enable or disable Sega Saturn 3D Control Pad analog mode (`true` = 3D Pad, `false` = Standard 6-Button [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_3d_pad: Option<bool>,

    /// Disable Sega Saturn 3D Control Pad mode (use Standard 6-Button Control Pad).
    #[arg(long, default_value_t = false, conflicts_with = "saturn_3d_pad")]
    pub no_saturn_3d_pad: bool,

    /// Enable Stage 2A WASM-JIT Dual SH-2 CPU backend on Sega Saturn (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub saturn_wasm_jit: bool,

    /// Enable or disable Sega 32X 6-Button controller mode (`true` = 6-Button [default], `false` = 3-Button).
    #[arg(long = "32x-six-button", num_args = 0..=1, default_missing_value = "true")]
    pub sega32x_six_button: Option<bool>,

    /// Disable Sega 32X 6-Button controller mode (use 3-Button Mega Drive pad).
    #[arg(
        long = "no-32x-six-button",
        default_value_t = false,
        conflicts_with = "sega32x_six_button"
    )]
    pub no_sega32x_six_button: bool,

    /// Enable or disable Sega 32X horizontal composite/dither pseudo-transparency blend (`true`/`false`; defaults to `false`).
    #[arg(long = "32x-composite", num_args = 0..=1, default_missing_value = "true")]
    pub sega32x_composite: Option<bool>,

    /// Disable Sega 32X horizontal composite/dither pseudo-transparency blend.
    #[arg(
        long = "no-32x-composite",
        default_value_t = false,
        conflicts_with = "sega32x_composite"
    )]
    pub no_sega32x_composite: bool,

    /// Enable Stage 2A WASM-JIT Dual SH-2 CPU backend on Sega 32X (defaults to Stage 1 IR).
    #[arg(
        long = "32x-wasm-jit",
        default_value_t = false,
        conflicts_with = "native_jit"
    )]
    pub sega32x_wasm_jit: bool,

    /// Neo Geo hardware mode (`aes` [default, 59.60 Hz] or `mvs` [59.19 Hz arcade]).
    #[arg(long)]
    pub neogeo_mode: Option<String>,

    /// Enable or disable Neo Geo `304×224` horizontal overscan crop (`true` = `304×224`, `false` = full `320×224` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub neogeo_crop_overscan: Option<bool>,

    /// Disable Neo Geo horizontal overscan crop (emit full `320×224` LSPC2 frame).
    #[arg(long, default_value_t = false, conflicts_with = "neogeo_crop_overscan")]
    pub no_neogeo_crop_overscan: bool,

    /// Enable or disable authentic LSPC2 96-sprite/scanline hardware limit (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub neogeo_sprite_limit: Option<bool>,

    /// Disable authentic LSPC2 96-sprite/scanline limit (render all active sprites).
    #[arg(long, default_value_t = false, conflicts_with = "neogeo_sprite_limit")]
    pub no_neogeo_sprite_limit: bool,

    /// Neo Geo BIOS execution mode (`auto` [default: BYO if mounted else HLE], `hle`, or `bios`).
    #[arg(long)]
    pub neogeo_bios_mode: Option<String>,

    /// Neo Geo MVS 8-bit hardware DIP switch bitmask (`0..=255` or `0x00..=0xFF`, default `0x00`).
    #[arg(long, value_parser = parse_u8_radix)]
    pub neogeo_dip: Option<u8>,

    /// Capcom CPS board profile override (`auto` [default], `cps1`, `cps1-qsound`, `cps2`).
    #[arg(long)]
    pub cps_board: Option<String>,

    /// Capcom CPS screen rotation (`normal` [default, `384×224`], `tate-cw` [90 deg CW `224×384`], `tate-ccw` [270 deg CCW `224×384`]).
    #[arg(long)]
    pub cps_rotation: Option<String>,

    /// Enable or disable CPS automatic D-pad rotation in TATE mode (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub cps_tate_rotate_controls: Option<bool>,

    /// Disable CPS automatic D-pad rotation in TATE mode (keep raw hardware directional bits).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "cps_tate_rotate_controls"
    )]
    pub no_cps_tate_rotate_controls: bool,

    /// Capcom CPS cabinet player layout (`2` [2P 6-button, default] or `4` [4P arcade]).
    #[arg(long)]
    pub cps_players: Option<u8>,

    /// Enable or disable clean-room HLE QSound spatial echo/reverb (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub cps_qsound_echo: Option<bool>,

    /// Disable clean-room HLE QSound spatial echo/reverb.
    #[arg(long, default_value_t = false, conflicts_with = "cps_qsound_echo")]
    pub no_cps_qsound_echo: bool,

    /// Capcom CPS-1 DIP switches A,B,C as 3 comma-separated bytes (decimal or `0x` hex, e.g. `0xFF,0xFF,0xFF`).
    #[arg(long)]
    pub cps_dips: Option<String>,

    /// WonderSwan screen orientation (`auto` [default], `horizontal` [`224×144`], `vertical` [TATE `144×224`]).
    #[arg(long)]
    pub ws_orientation: Option<String>,

    /// Enable or disable WonderSwan automatic X/Y directional rotation in vertical TATE mode (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_auto_rotate_controls: Option<bool>,

    /// Disable WonderSwan automatic X/Y directional rotation in vertical TATE mode.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ws_auto_rotate_controls"
    )]
    pub no_ws_auto_rotate_controls: bool,

    /// Enable or disable WonderSwan Color / SwanCrystal reflective TFT LCD color correction (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_lcd_color_correction: Option<bool>,

    /// Disable WonderSwan Color / SwanCrystal reflective TFT LCD color correction.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ws_lcd_color_correction"
    )]
    pub no_ws_lcd_color_correction: bool,

    /// Enable or disable WonderSwan passive STN/FSTN LCD frame-persistence ghosting (`true` or `false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_lcd_persistence: Option<bool>,

    /// Disable WonderSwan passive STN/FSTN LCD frame-persistence ghosting.
    #[arg(long, default_value_t = false, conflicts_with = "ws_lcd_persistence")]
    pub no_ws_lcd_persistence: bool,

    /// WonderSwan Mono 8-shade LCD palette preset (`classic` [default], `grayscale`, `amber`).
    #[arg(long)]
    pub ws_mono_palette: Option<String>,

    /// Neo Geo Pocket BIOS / HLE system language (`en` [default] or `jp`).
    #[arg(long)]
    pub ngp_language: Option<String>,

    /// Enable or disable Neo Geo Pocket Color reflective TFT LCD color correction (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ngp_lcd_color_correction: Option<bool>,

    /// Disable Neo Geo Pocket Color reflective TFT LCD color correction.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ngp_lcd_color_correction"
    )]
    pub no_ngp_lcd_color_correction: bool,

    /// Neo Geo Pocket Monochrome K1GE 8-shade palette (`grayscale` [default], `k1ge-green`, `k1ge-amber`, `k1ge-red`).
    #[arg(long)]
    pub ngp_mono_palette: Option<String>,

    /// Neo Geo Pocket BIOS execution mode (`auto` [default: BYO if mounted else HLE], `hle`, `bios`).
    #[arg(long)]
    pub ngp_bios_mode: Option<String>,

    /// Virtual Boy stereoscopic presentation mode (`anaglyph-red-cyan` [default, `384×224`], `2d-red`, `2d-grayscale`, `sbs-3d` [`768×224`], `anaglyph-red-blue`).
    #[arg(long)]
    pub vb_stereo_mode: Option<String>,

    /// Virtual Boy 2D single-eye selection (`left` [default] or `right`).
    #[arg(long)]
    pub vb_eye_select: Option<String>,

    /// Virtual Boy anaglyph red/cyan crosstalk suppression percentage (`0..=100`, default `0`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub vb_anaglyph_ghosting: Option<u8>,

    /// Virtual Boy stereoscopic parallax depth scale percentage (`0..=200`, default `100`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(0..=200))]
    pub vb_parallax_scale: Option<u16>,

    /// IBM PC / MS-DOS Main RAM capacity in MiB (`1..=64`; clamped to profile limits).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub dos_ram_mb: Option<u8>,

    /// Enable or disable IBM PC / MS-DOS CGA NTSC composite artifact-color decoder (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dos_cga_composite: Option<bool>,

    /// Disable IBM PC / MS-DOS CGA NTSC composite artifact-color decoder.
    #[arg(long, default_value_t = false, conflicts_with = "dos_cga_composite")]
    pub no_dos_cga_composite: bool,

    /// Enable Stage 2A WASM-JIT x86 CPU backend on IBM PC / MS-DOS (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub dos_wasm_jit: bool,

    /// Fujitsu FM Towns Main RAM capacity in MiB (`2..=32`; clamped to profile limits).
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=32))]
    pub fmtowns_ram_mb: Option<u8>,

    /// Fujitsu FM Towns CRT scanline mode (`off` [default], `15khz`, `31khz`).
    #[arg(long)]
    pub fmtowns_scanlines: Option<String>,

    /// Enable Stage 2A WASM-JIT 80386DX CPU backend on Fujitsu FM Towns (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub fmtowns_wasm_jit: bool,

    /// Sega Mega-CD controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    #[arg(long)]
    pub mcd_pad_mode: Option<String>,

    /// Sega Mega-CD Interlace Mode 2 deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub mcd_deinterlace: Option<String>,

    /// Enable or disable Sega Mega-CD horizontal composite/dither pseudo-transparency blending (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub mcd_composite_blend: Option<bool>,

    /// Disable Sega Mega-CD horizontal composite/dither pseudo-transparency blending.
    #[arg(long, default_value_t = false, conflicts_with = "mcd_composite_blend")]
    pub no_mcd_composite_blend: bool,

    /// Enable or disable Sega Mega-CD 128 KiB Backup RAM Cartridge (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub mcd_bram_cart: Option<bool>,

    /// Disable Sega Mega-CD 128 KiB Backup RAM Cartridge (use Internal 8 KiB BRAM standalone).
    #[arg(long, default_value_t = false, conflicts_with = "mcd_bram_cart")]
    pub no_mcd_bram_cart: bool,

    /// Commodore 64 SID chip model (`6581` [default] or `8580`).
    #[arg(long)]
    pub c64_sid_model: Option<String>,

    /// Enable or disable Commodore 64 MOS 8580 SID digi-boost (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_digi_boost: Option<bool>,

    /// Disable Commodore 64 MOS 8580 SID digi-boost.
    #[arg(long, default_value_t = false, conflicts_with = "c64_digi_boost")]
    pub no_c64_digi_boost: bool,

    /// Enable or disable Commodore 64 VIC-II overscan borders (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_show_borders: Option<bool>,

    /// Crop Commodore 64 VIC-II borders to active `320x200` viewport.
    #[arg(long, default_value_t = false, conflicts_with = "c64_show_borders")]
    pub no_c64_show_borders: bool,

    /// Swap Commodore 64 Joystick Ports 1 and 2 (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_joy_swap: Option<bool>,

    /// Disable Commodore 64 Joystick Port 1/2 swap.
    #[arg(long, default_value_t = false, conflicts_with = "c64_joy_swap")]
    pub no_c64_joy_swap: bool,

    /// Enable or disable Commodore 1351 proportional mouse mode (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_mouse_1351: Option<bool>,

    /// Disable Commodore 1351 proportional mouse mode.
    #[arg(long, default_value_t = false, conflicts_with = "c64_mouse_1351")]
    pub no_c64_mouse_1351: bool,

    /// Enable or disable cycle-synced Commodore 1541 floppy drive emulation (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_true_drive_1541: Option<bool>,

    /// Disable cycle-synced Commodore 1541 floppy drive emulation (use fast HLE IEC).
    #[arg(long, default_value_t = false, conflicts_with = "c64_true_drive_1541")]
    pub no_c64_true_drive_1541: bool,

    /// Commodore Amiga Chip RAM capacity in KiB (`512`, `1024`, or `2048`; fixed `2048` on `a1200`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(512..=2048))]
    pub amiga_chip_ram_kb: Option<u16>,

    /// Commodore Amiga Slow (Ranger) RAM capacity in KiB (`0` or `512`; fixed `0` on `a1200`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(0..=512))]
    pub amiga_slow_ram_kb: Option<u16>,

    /// Commodore Amiga Zorro II Fast RAM capacity in MiB (`0`, `2`, `4`, or `8`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=8))]
    pub amiga_fast_ram_mb: Option<u8>,

    /// Commodore Amiga interlaced display deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub amiga_deinterlace: Option<String>,

    /// Commodore Amiga A500 RC/LED audio low-pass filter mode (`auto` [default], `on`, `off`).
    #[arg(long)]
    pub amiga_audio_filter: Option<String>,

    /// Commodore Amiga Paula stereo separation percentage (`0..=100`, default `70`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub amiga_stereo_sep: Option<u8>,

    /// Enable or disable Commodore Amiga Paula floppy turbo-seek (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub amiga_floppy_turbo: Option<bool>,

    /// Disable Commodore Amiga Paula floppy turbo-seek.
    #[arg(long, default_value_t = false, conflicts_with = "amiga_floppy_turbo")]
    pub no_amiga_floppy_turbo: bool,

    /// Enable or disable Commodore Amiga CD32 7-button pad mode on Port 1 (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub amiga_cd32_pad: Option<bool>,

    /// Disable Commodore Amiga CD32 7-button pad mode on Port 1.
    #[arg(long, default_value_t = false, conflicts_with = "amiga_cd32_pad")]
    pub no_amiga_cd32_pad: bool,

    /// Enable or disable ColecoVision Super Game Module (32 KiB RAM + AY-3-8910 PSG; default `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_sgm: Option<bool>,

    /// Disable ColecoVision Super Game Module.
    #[arg(long, default_value_t = false, conflicts_with = "coleco_sgm")]
    pub no_coleco_sgm: bool,

    /// Enable or disable ColecoVision TMS9918A 4-sprites-per-scanline hardware limit (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_sprite_limit: Option<bool>,

    /// Disable ColecoVision TMS9918A 4-sprites-per-scanline hardware limit.
    #[arg(long, default_value_t = false, conflicts_with = "coleco_sprite_limit")]
    pub no_coleco_sprite_limit: bool,

    /// Enable or disable ColecoVision `288x216` overscan border rendering (`false` [default] = `256x192`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_overscan_border: Option<bool>,

    /// Disable ColecoVision overscan border rendering (crop to active `256x192`).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "coleco_overscan_border"
    )]
    pub no_coleco_overscan_border: bool,

    /// ColecoVision OS7 BIOS execution policy (`auto` [default], `hle`, `bios`).
    #[arg(long)]
    pub coleco_bios_mode: Option<String>,

    /// ColecoVision attached controller mode (`standard` [default], `super-action`, `roller`).
    #[arg(long)]
    pub coleco_controller: Option<String>,

    /// Atari console hardware model (`auto` [default], `atari2600`, `atari7800`).
    #[arg(long)]
    pub atari_model: Option<String>,

    /// Enable or disable Atari 2600 CRT phosphor-persistence frame blending (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_phosphor_blend: Option<bool>,

    /// Disable Atari 2600 CRT phosphor-persistence frame blending.
    #[arg(long, default_value_t = false, conflicts_with = "atari_phosphor_blend")]
    pub no_atari_phosphor_blend: bool,

    /// Enable or disable Atari 7800 NTSC 320-mode artifact color blending (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_artifact_colors: Option<bool>,

    /// Disable Atari 7800 NTSC artifact color blending.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "atari_artifact_colors"
    )]
    pub no_atari_artifact_colors: bool,

    /// Atari attached controller mode (`joystick` [default], `paddle`, `proline`).
    #[arg(long)]
    pub atari_controller: Option<String>,

    /// Atari 7800 cartridge POKEY audio expansion mode (`auto` [default], `off`, `4000`, `0450`).
    #[arg(long)]
    pub atari_pokey: Option<String>,

    /// Enable or disable Atari 7800 High Score Cart 4 KiB NVRAM (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_hsc: Option<bool>,

    /// Disable Atari 7800 High Score Cart 4 KiB NVRAM.
    #[arg(long, default_value_t = false, conflicts_with = "atari_hsc")]
    pub no_atari_hsc: bool,

    /// Atari Lynx hardware model (`lynx1` Mono or `lynx2` [default] Stereo).
    #[arg(long)]
    pub lynx_model: Option<String>,

    /// Atari Lynx LCD orientation (`auto` [default], `normal`, `left-90`, `right-90`).
    #[arg(long)]
    pub lynx_orientation: Option<String>,

    /// Enable or disable Atari Lynx automatic TATE D-Pad axis remapping (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_auto_rotate_controls: Option<bool>,

    /// Disable Atari Lynx automatic TATE D-Pad axis remapping.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "lynx_auto_rotate_controls"
    )]
    pub no_lynx_auto_rotate_controls: bool,

    /// Enable or disable Atari Lynx backlit STN LCD color calibration (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_lcd_color_correction: Option<bool>,

    /// Disable Atari Lynx backlit STN LCD color calibration (raw linear RGB444).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "lynx_lcd_color_correction"
    )]
    pub no_lynx_lcd_color_correction: bool,

    /// Enable or disable Atari Lynx subtle LCD pixel dot-grid (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_lcd_grid: Option<bool>,

    /// Disable Atari Lynx subtle LCD pixel dot-grid.
    #[arg(long, default_value_t = false, conflicts_with = "lynx_lcd_grid")]
    pub no_lynx_lcd_grid: bool,

    /// Atari Lynx Boot ROM execution policy (`auto` [default], `hle`, `bios`).
    #[arg(long)]
    pub lynx_bios_mode: Option<String>,

    /// Optional region hint (`ntsc` or `pal`).
    #[arg(long)]
    pub region: Option<String>,

    /// Disable Stage 2B native Cranelift JIT CPU backend (explicitly benchmark Stage 1 IR on N64/DC/Saturn/32X/PSP/DOS/FM Towns).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub no_native_jit: bool,

    /// Number of measured video frames.
    #[arg(long, default_value_t = 1200)]
    pub frames: u64,

    /// Number of unmeasured warm-up frames before timing begins.
    #[arg(long, default_value_t = 120)]
    pub warmup: u64,

    /// Optional output path for structured benchmark JSON metrics.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
}

impl Default for BenchArgs {
    fn default() -> Self {
        Self {
            system: None,
            media: Vec::new(),
            save: None,
            mc0: None,
            mc1: None,
            cart_b: None,
            floppy_a: None,
            floppy_b: None,
            hdd: None,
            cassette: None,
            bios: Vec::new(),
            firmware: Vec::new(),
            profile: None,
            mapper: None,
            msx_audio: false,
            moonsound: false,
            snes_pseudo_hires: false,
            snes_deinterlace: None,
            snes_mouse_port: None,
            nds_3d_scale: None,
            nds_lcd_correction: false,
            psp_3d_scale: None,
            psp_wasm_jit: false,
            native_jit: false,
            no_native_jit: false,
            psp_lcd_correction: false,
            gba_lcd_color_correction: false,
            gb_palette: None,
            gb_color_correction: None,
            no_gb_color_correction: false,
            psx_scale: None,
            psx_pgxp: None,
            no_psx_pgxp: false,
            psx_dither: None,
            no_psx_dither: false,
            psx_controller: None,
            pce_color_space: None,
            pce_sprite_limit: None,
            no_pce_sprite_limit: false,
            pce_pad_mode: None,
            pce_turbo_i: false,
            pce_turbo_ii: false,
            pc88_mode: None,
            pc88_scanlines: false,
            pc88_disk_index: None,
            pc88_disk2_index: None,
            md_pad_mode: None,
            md_deinterlace: None,
            md_composite_blend: false,
            md_sprite_limit: None,
            no_md_sprite_limit: false,
            md_ym2612_ladder: None,
            no_md_ym2612_ladder: false,
            sms_fm_mode: None,
            sms_sprite_limit: None,
            no_sms_sprite_limit: false,
            sms_gg_lcd_cc: None,
            no_sms_gg_lcd_cc: false,
            x68k_ram_mb: None,
            x68k_text: None,
            no_x68k_text: false,
            x68k_gvram: None,
            no_x68k_gvram: false,
            x68k_sprites: None,
            no_x68k_sprites: false,
            x68k_bg: None,
            no_x68k_bg: false,
            x68k_extended_sprites: false,
            pc98_profile: None,
            pc98_sound: None,
            pc98_scanlines: false,
            pc98_disk_index: None,
            pc98_disk2_index: None,
            n64_scale: None,
            n64_rsp: None,
            n64_rdp: None,
            n64_expansion_pak: None,
            no_n64_expansion_pak: false,
            n64_vi_aa_divot: None,
            no_n64_vi_aa_divot: false,
            n64_vi_gamma: None,
            no_n64_vi_gamma: false,
            n64_widescreen: false,
            n64_pak: Vec::new(),
            n64_wasm_jit: false,
            dc_scale: None,
            dc_cable: None,
            dc_oit: None,
            no_dc_oit: false,
            dc_modifier_volumes: None,
            no_dc_modifier_volumes: false,
            dc_vmu_lcd: None,
            no_dc_vmu_lcd: false,
            dc_widescreen: false,
            dc_maple: Vec::new(),
            dc_wasm_jit: false,
            saturn_scale: None,
            saturn_mesh_smooth: None,
            no_saturn_mesh_smooth: false,
            saturn_deinterlace_bob: None,
            no_saturn_deinterlace_bob: false,
            saturn_cart: None,
            saturn_3d_pad: None,
            no_saturn_3d_pad: false,
            saturn_wasm_jit: false,
            sega32x_six_button: None,
            no_sega32x_six_button: false,
            sega32x_composite: None,
            no_sega32x_composite: false,
            sega32x_wasm_jit: false,
            neogeo_mode: None,
            neogeo_crop_overscan: None,
            no_neogeo_crop_overscan: false,
            neogeo_sprite_limit: None,
            no_neogeo_sprite_limit: false,
            neogeo_bios_mode: None,
            neogeo_dip: None,
            cps_board: None,
            cps_rotation: None,
            cps_tate_rotate_controls: None,
            no_cps_tate_rotate_controls: false,
            cps_players: None,
            cps_qsound_echo: None,
            no_cps_qsound_echo: false,
            cps_dips: None,
            ws_orientation: None,
            ws_auto_rotate_controls: None,
            no_ws_auto_rotate_controls: false,
            ws_lcd_color_correction: None,
            no_ws_lcd_color_correction: false,
            ws_lcd_persistence: None,
            no_ws_lcd_persistence: false,
            ws_mono_palette: None,
            ngp_language: None,
            ngp_lcd_color_correction: None,
            no_ngp_lcd_color_correction: false,
            ngp_mono_palette: None,
            ngp_bios_mode: None,
            vb_stereo_mode: None,
            vb_eye_select: None,
            vb_anaglyph_ghosting: None,
            vb_parallax_scale: None,
            dos_ram_mb: None,
            dos_cga_composite: None,
            no_dos_cga_composite: false,
            dos_wasm_jit: false,
            fmtowns_ram_mb: None,
            fmtowns_scanlines: None,
            fmtowns_wasm_jit: false,
            mcd_pad_mode: None,
            mcd_deinterlace: None,
            mcd_composite_blend: None,
            no_mcd_composite_blend: false,
            mcd_bram_cart: None,
            no_mcd_bram_cart: false,
            c64_sid_model: None,
            c64_digi_boost: None,
            no_c64_digi_boost: false,
            c64_show_borders: None,
            no_c64_show_borders: false,
            c64_joy_swap: None,
            no_c64_joy_swap: false,
            c64_mouse_1351: None,
            no_c64_mouse_1351: false,
            c64_true_drive_1541: None,
            no_c64_true_drive_1541: false,
            amiga_chip_ram_kb: None,
            amiga_slow_ram_kb: None,
            amiga_fast_ram_mb: None,
            amiga_deinterlace: None,
            amiga_audio_filter: None,
            amiga_stereo_sep: None,
            amiga_floppy_turbo: None,
            no_amiga_floppy_turbo: false,
            amiga_cd32_pad: None,
            no_amiga_cd32_pad: false,
            coleco_sgm: None,
            no_coleco_sgm: false,
            coleco_sprite_limit: None,
            no_coleco_sprite_limit: false,
            coleco_overscan_border: None,
            no_coleco_overscan_border: false,
            coleco_bios_mode: None,
            coleco_controller: None,
            atari_model: None,
            atari_phosphor_blend: None,
            no_atari_phosphor_blend: false,
            atari_artifact_colors: None,
            no_atari_artifact_colors: false,
            atari_controller: None,
            atari_pokey: None,
            atari_hsc: None,
            no_atari_hsc: false,
            lynx_model: None,
            lynx_orientation: None,
            lynx_auto_rotate_controls: None,
            no_lynx_auto_rotate_controls: false,
            lynx_lcd_color_correction: None,
            no_lynx_lcd_color_correction: false,
            lynx_lcd_grid: None,
            no_lynx_lcd_grid: false,
            lynx_bios_mode: None,
            region: None,
            frames: 1200,
            warmup: 120,
            json_out: None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum CompareMode {
    Trace,
    Frame,
    Audio,
    Gpu,
}

#[derive(Args, Debug, Clone)]
pub struct CompareArgs {
    /// Comparison mode (`trace`, `frame`, `audio`, `gpu`).
    #[arg(long, value_enum)]
    pub mode: CompareMode,

    /// Path to wasmulator output artifact.
    #[arg(long)]
    pub actual: PathBuf,

    /// Path to black-box reference oracle artifact.
    #[arg(long)]
    pub oracle: PathBuf,

    /// Optional tolerance configuration (`key=val,...` or JSON object).
    #[arg(long)]
    pub tolerance: Option<String>,

    /// Optional output path for visual diff heatmap PNG (frame mode).
    #[arg(long)]
    pub diff_out: Option<PathBuf>,

    /// Emit machine-readable JSON summary to stdout.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum MovieAction {
    /// Export binary `.wmov` to human-editable `.wmov.jsonl`.
    Export,
    /// Import human-editable `.wmov.jsonl` to compact binary `.wmov`.
    Import,
}

#[derive(Args, Debug, Clone)]
pub struct MovieArgs {
    /// Conversion direction (`export` or `import`).
    #[arg(value_enum)]
    pub action: MovieAction,

    /// Input movie path.
    pub input: PathBuf,

    /// Output movie path.
    pub output: PathBuf,
}

#[derive(Args, Debug, Clone, Default)]
pub struct DebugArgs {
    /// Target system identifier (`nes`, `msx`, `snes`, `nds`, `psp`, `gba`, `gb`, `psx`, `pce`, `pc88`, `md`, `32x`, `sms`, `x68k`, `pc98`, `n64`, `dc`, `saturn`, `neogeo`, `cps`, `ws`, `ngp`, `vb`, `dos`, `fmtowns`, `mcd`, `c64`, `amiga`, `coleco`, `atari`, `lynx`).
    /// May be omitted when `--media` uses a recognizable extension (e.g. `.sfc`/`.smc`/`.fig`/`.swc` -> `snes`, `.nds`/`.srl`/`.ids` -> `nds`, `.iso`/`.cso`/`.pbp`/`.elf`/`.prx` -> `psp`, `.gba` -> `gba`, `.gb`/`.gbc` -> `gb`, `.cue`/`.chd`/`.psexe`/`.psx`/`.m3u` -> `psx`, `.pce`/`.sgx` -> `pce`, `.d88`/`.d77`/`.t88`/`.cmt` -> `pc88`, `.md`/`.gen`/`.smd` -> `md`, `.32x` -> `32x`, `.sms`/`.gg`/`.sg` -> `sms`, `.xdf`/`.dim`/`.hdf`/`.hds` -> `x68k`, `.fdi`/`.d98`/`.hdm`/`.nfd`/`.hdi`/`.nhd`/`.thd` -> `pc98`, `.z64`/`.v64`/`.n64` -> `n64`, `.gdi`/`.cdi`/`.vmu` -> `dc`, `.bup`/Saturn `.cue`/`.iso`/SH-2 BE `.elf` -> `saturn`, `.neo` -> `neogeo`, `.cps`/`.cps1`/`.cps2` -> `cps`, `.ws`/`.wsc` -> `ws`, `.ngp`/`.ngc`/`.npc` -> `ngp`, `.vb`/`.vboy` -> `vb`, `.com`/`.exe`/`.img`/`.ima`/`.vhd` -> `dos`, `.hd0`/`.cmos`/FM Towns `.cue`/`.iso`/`.fdi`/`.hdi` -> `fmtowns`, Mega-CD `.cue`/`.iso`/`.bin` -> `mcd`, `.prg`/`.crt`/`.d64`/`.g64`/`.t64`/`.tap` -> `c64`, `.adf`/Amiga `.hdf` -> `amiga`, `.col` -> `coleco`, `.a26`/`.a78`/`.hsc` -> `atari`, `.lnx`/`.lyx`/`.o` -> `lynx`).
    #[arg(long)]
    pub system: Option<String>,

    /// Path to ROM / media image (repeatable; accepts `<path>` or `<slot>=<path>`).
    #[arg(long, visible_alias = "rom")]
    pub media: Vec<String>,

    /// Optional writable Save / Memory Card / VMU / Backup RAM / CoW / CMOS / BRAM file (`.srm`/`.sav`/`.mcr`/`.vmu`/`.bup`/`.mem`/`.nv`/`.eep`/`.wcov`/`.cmos`/`.brm`/`.crm`).
    #[arg(long)]
    pub save: Option<PathBuf>,

    /// Optional writable PSX Memory Card 1 (`mc0`, slot 1, 128 KiB `.mcr`/`.mcd`).
    #[arg(long)]
    pub mc0: Option<PathBuf>,

    /// Optional writable PSX Memory Card 2 (`mc1`, slot 2, 128 KiB `.mcr`/`.mcd`).
    #[arg(long)]
    pub mc1: Option<PathBuf>,

    /// Optional Cartridge Slot B image (MSX slot 1).
    #[arg(long)]
    pub cart_b: Option<PathBuf>,

    /// Optional Floppy Drive A image (MSX slot 2; PC-88/X68k/PC-98/DOS slot 0; FM Towns slot 1, mounted writable when permitted).
    #[arg(long)]
    pub floppy_a: Option<PathBuf>,

    /// Optional Floppy Drive B image (MSX slot 3; PC-88/X68k/PC-98/DOS slot 1; FM Towns slot 2, mounted writable when permitted).
    #[arg(long, visible_alias = "disk2")]
    pub floppy_b: Option<PathBuf>,

    /// Optional Hard Disk Drive image (X68k `.hdf`/`.hds`, PC-98 `.hdi`/`.nhd`/`.thd`, or DOS `.vhd`/`.img` slot 2; FM Towns `.hdi`/`.hd0` slot 3; Amiga `.hdf` slot 4; behind sparse CoW `WCOV` overlay).
    #[arg(long)]
    pub hdd: Option<PathBuf>,

    /// Optional Cassette Deck `.cas` image (MSX slot 4).
    #[arg(long)]
    pub cassette: Option<PathBuf>,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

    /// Optional BYO coprocessor/system firmware image (repeatable, `slot=path`, e.g. `dc-bios=dc_boot.bin`, `dc-flash=dc_flash.bin`, `saturn-bios=saturn_bios.bin`, `32x-g=32x_g.bin`, `32x-m=32x_m.bin`, `32x-s=32x_s.bin`, `neogeo-bios=neogeo_bios.bin`, `ws-boot=ws_boot.rom`, `ngp-bios=ngp_bios.rom`, `dos-bios=pc_bios.bin`, `dos-vgabios=vgabios.bin`, `fmtowns-sys=fmt_sys.rom`, `fmtowns-dos=fmt_dos.rom`, `fmtowns-f20=fmt_f20.rom`, `fmtowns-fnt=fmt_fnt.rom`, `mcd-bios-jp=mcd_jp.bin`, `mcd-bios-us=mcd_us.bin`, `mcd-bios-eu=mcd_eu.bin`).
    #[arg(long)]
    pub firmware: Vec<String>,

    /// Optional hardware machine profile (MSX: `msx1`, `msx2`, `msx2plus`, `korean-msx2`, `korean-msx2plus`; WS: `auto`, `mono`, `color`, `swancrystal`; NGP: `auto`, `mono`, `color`; DOS: `pcxt8086`, `pcat286`, `pc386dx`; FM Towns: `fmtowns16`, `fmtowns20`, `fmtowns33`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional MSX Cartridge Slot A MegaROM mapper override (e.g. `plain`, `konami`, `konamiscc`, `ascii8`, `ascii16`, `linear`, `gamemaster2`).
    #[arg(long)]
    pub mapper: Option<String>,

    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub msx_audio: bool,

    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub moonsound: bool,

    /// Enable SNES Pseudo-HiRes horizontal pixel blending.
    #[arg(long, visible_alias = "pseudo-hires", default_value_t = false)]
    pub snes_pseudo_hires: bool,

    /// SNES interlace deinterlacing strategy (`weave` or `bob`).
    #[arg(long, visible_alias = "deinterlace")]
    pub snes_deinterlace: Option<String>,

    /// SNES Mouse port assignment (`-1` = auto, `0` = Port 1, `1` = Port 2).
    #[arg(long, visible_alias = "mouse-port", allow_hyphen_values = true)]
    pub snes_mouse_port: Option<i8>,

    /// Internal NDS hardware 3D resolution scale factor (`1..=4`, default `1`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub nds_3d_scale: Option<u8>,

    /// Enable NDS LCD color/gamma correction LUT.
    #[arg(long, default_value_t = false)]
    pub nds_lcd_correction: bool,

    /// Internal PSP GU hardware 3D resolution scale factor (`1..=4`, default `1`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub psp_3d_scale: Option<u8>,

    /// Enable Stage 2 dynamic WASM-JIT CPU backend on PSP (defaults to Stage 1 IR+SIMD).
    #[arg(long, default_value_t = false)]
    pub psp_wasm_jit: bool,

    /// Enable Stage 2B native Cranelift JIT CPU backend on supported systems (e.g. PSP on x86_64/aarch64).
    #[arg(
        long,
        visible_alias = "psp-native-jit",
        default_value_t = false,
        conflicts_with = "psp_wasm_jit"
    )]
    pub native_jit: bool,

    /// Enable PSP LCD color/gamma correction LUT.
    #[arg(long, default_value_t = false)]
    pub psp_lcd_correction: bool,

    /// Enable GBA reflective LCD color/gamma correction LUT.
    #[arg(long, visible_alias = "gba-lcd-correction", default_value_t = false)]
    pub gba_lcd_color_correction: bool,

    /// DMG 4-shade palette preset (`classic-olive`, `pocket-gray`, `grayscale`, or 4 comma-separated `#RRGGBB` triples).
    #[arg(long, visible_alias = "dmg-palette")]
    pub gb_palette: Option<String>,

    /// Enable or disable CGB reflective TFT LCD color correction (`true`/`false`; defaults to `true`).
    #[arg(
        long,
        visible_alias = "gb-lcd-correction",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub gb_color_correction: Option<bool>,

    /// Disable CGB reflective TFT LCD color correction (emit raw RGB555 colors).
    #[arg(
        long,
        visible_alias = "no-gb-lcd-correction",
        default_value_t = false,
        conflicts_with = "gb_color_correction"
    )]
    pub no_gb_color_correction: bool,

    /// Internal PSX hardware 3D (`SHADER_PSX_3D`) resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "psx-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub psx_scale: Option<u8>,

    /// Enable or disable PSX PGXP sub-pixel perspective-correct vertices (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub psx_pgxp: Option<bool>,

    /// Disable PSX PGXP sub-pixel perspective correction (authentic PS1 affine coordinates).
    #[arg(long, default_value_t = false, conflicts_with = "psx_pgxp")]
    pub no_psx_pgxp: bool,

    /// Enable or disable PSX 4×4 Bayer dithering (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub psx_dither: Option<bool>,

    /// Disable PSX 4×4 Bayer dithering.
    #[arg(long, default_value_t = false, conflicts_with = "psx_dither")]
    pub no_psx_dither: bool,

    /// PSX SIO0 controller mode (`digital` or `dualshock`; defaults to `dualshock`).
    #[arg(long)]
    pub psx_controller: Option<String>,

    /// PC Engine HuC6260 VCE color space (`rgb` or `composite`; defaults to `rgb`).
    #[arg(long)]
    pub pce_color_space: Option<String>,

    /// Enable or disable authentic 16-sprite/scanline HuC6270 hardware limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub pce_sprite_limit: Option<bool>,

    /// Disable authentic 16-sprite/scanline HuC6270 limit (reduces sprite flicker).
    #[arg(long, default_value_t = false, conflicts_with = "pce_sprite_limit")]
    pub no_pce_sprite_limit: bool,

    /// PC Engine controller pad mode (`2-button` or `6-button`; defaults to `2-button`).
    #[arg(long)]
    pub pce_pad_mode: Option<String>,

    /// Enable Turbo rapid-fire switch for PC Engine Button I.
    #[arg(long, default_value_t = false)]
    pub pce_turbo_i: bool,

    /// Enable Turbo rapid-fire switch for PC Engine Button II.
    #[arg(long, default_value_t = false)]
    pub pce_turbo_ii: bool,

    /// PC-8801 hardware boot mode (`v2` [default], `v1h`, `v1s`, `n`).
    #[arg(long)]
    pub pc88_mode: Option<String>,

    /// Enable 200-line CRT scanlines in PC-8801 `640×400` output.
    #[arg(long, default_value_t = false)]
    pub pc88_scanlines: bool,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-8801 Drive 1.
    #[arg(long)]
    pub pc88_disk_index: Option<usize>,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-8801 Drive 2.
    #[arg(long)]
    pub pc88_disk2_index: Option<usize>,

    /// Mega Drive controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    #[arg(long)]
    pub md_pad_mode: Option<String>,

    /// Mega Drive Interlace Mode 2 deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub md_deinterlace: Option<String>,

    /// Enable Mega Drive horizontal composite/dither pseudo-transparency blending.
    #[arg(long, default_value_t = false)]
    pub md_composite_blend: bool,

    /// Enable or disable authentic YM7101 per-scanline sprite limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub md_sprite_limit: Option<bool>,

    /// Disable authentic YM7101 per-scanline sprite limit.
    #[arg(long, default_value_t = false, conflicts_with = "md_sprite_limit")]
    pub no_md_sprite_limit: bool,

    /// Enable or disable YM2612 9-bit DAC crossover ladder quantization (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub md_ym2612_ladder: Option<bool>,

    /// Disable YM2612 9-bit DAC crossover ladder quantization.
    #[arg(long, default_value_t = false, conflicts_with = "md_ym2612_ladder")]
    pub no_md_ym2612_ladder: bool,

    /// SMS YM2413 FM Sound Unit mode (`auto` [default], `on`, `off`).
    #[arg(long)]
    pub sms_fm_mode: Option<String>,

    /// Enable or disable SMS/GG VDP hardware sprite-per-line limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub sms_sprite_limit: Option<bool>,

    /// Disable SMS/GG VDP hardware sprite-per-line limit.
    #[arg(long, default_value_t = false, conflicts_with = "sms_sprite_limit")]
    pub no_sms_sprite_limit: bool,

    /// Enable or disable Game Gear backlit TFT LCD color correction (`true`/`false`; defaults to `true`).
    #[arg(
        long,
        visible_alias = "gg-lcd-correction",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub sms_gg_lcd_cc: Option<bool>,

    /// Disable Game Gear backlit TFT LCD color correction (emit raw 12-bit CRAM colors).
    #[arg(
        long,
        visible_alias = "no-gg-lcd-correction",
        default_value_t = false,
        conflicts_with = "sms_gg_lcd_cc"
    )]
    pub no_sms_gg_lcd_cc: bool,

    /// Sharp X68000 / X68030 Main RAM capacity in MiB (`2..=12`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=12))]
    pub x68k_ram_mb: Option<u8>,

    /// Enable or disable Sharp X68k Text Plane (TVRAM) visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_text: Option<bool>,

    /// Disable Sharp X68k Text Plane (TVRAM) visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_text")]
    pub no_x68k_text: bool,

    /// Enable or disable Sharp X68k Graphics Plane (GVRAM) visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_gvram: Option<bool>,

    /// Disable Sharp X68k Graphics Plane (GVRAM) visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_gvram")]
    pub no_x68k_gvram: bool,

    /// Enable or disable Sharp X68k Cynthia Sprites visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_sprites: Option<bool>,

    /// Disable Sharp X68k Cynthia Sprites visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_sprites")]
    pub no_x68k_sprites: bool,

    /// Enable or disable Sharp X68k Cynthia BG0/BG1 visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_bg: Option<bool>,

    /// Disable Sharp X68k Cynthia BG0/BG1 visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_bg")]
    pub no_x68k_bg: bool,

    /// Raise Sharp X68k Cynthia per-scanline sprite limit from authentic 32 to 128.
    #[arg(long, default_value_t = false)]
    pub x68k_extended_sprites: bool,

    /// PC-98 hardware machine profile (`pc9801vm`, `pc9801vx`, `pc9821` [default]).
    #[arg(long)]
    pub pc98_profile: Option<String>,

    /// PC-98 sound board override (`auto` [default], `26k`, `86`, `86-cs4231`).
    #[arg(long)]
    pub pc98_sound: Option<String>,

    /// Enable 24 kHz CRT scanlines in PC-98 `640×400` output.
    #[arg(long, default_value_t = false)]
    pub pc98_scanlines: bool,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-98 FDD0.
    #[arg(long)]
    pub pc98_disk_index: Option<usize>,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-98 FDD1.
    #[arg(long)]
    pub pc98_disk2_index: Option<usize>,

    /// Internal N64 RDP resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "n64-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub n64_scale: Option<u8>,

    /// N64 RSP execution mode (`lle` [default] or `hle`).
    #[arg(long)]
    pub n64_rsp: Option<String>,

    /// N64 RDP presentation mode (`webgpu-lle` [default] or `hle`).
    #[arg(long)]
    pub n64_rdp: Option<String>,

    /// Enable or disable N64 8 MiB Expansion Pak RDRAM (`true`/`false`; defaults to `true` [8 MiB]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_expansion_pak: Option<bool>,

    /// Disable N64 Expansion Pak (use standard 4 MiB RDRAM).
    #[arg(long, default_value_t = false, conflicts_with = "n64_expansion_pak")]
    pub no_n64_expansion_pak: bool,

    /// Enable or disable N64 VI anti-aliasing & divot filter (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_vi_aa_divot: Option<bool>,

    /// Disable N64 VI anti-aliasing & divot filter.
    #[arg(long, default_value_t = false, conflicts_with = "n64_vi_aa_divot")]
    pub no_n64_vi_aa_divot: bool,

    /// Enable or disable N64 VI hardware gamma curve (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_vi_gamma: Option<bool>,

    /// Disable N64 VI hardware gamma curve.
    #[arg(long, default_value_t = false, conflicts_with = "n64_vi_gamma")]
    pub no_n64_vi_gamma: bool,

    /// Enable optional N64 16:9 widescreen aspect hack.
    #[arg(long, default_value_t = false)]
    pub n64_widescreen: bool,

    /// N64 controller accessory pak (repeatable; accepts `<kind>` for Port 1 or `<port>=<kind>` for ports `1..=4`, where `<kind>` is `mempak` [default], `rumble`, or `none`; e.g. `--n64-pak 1=rumble --n64-pak 2=mempak`).
    #[arg(long)]
    pub n64_pak: Vec<String>,

    /// Enable Stage 2A WASM-JIT CPU backend on N64 (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub n64_wasm_jit: bool,

    /// Internal Sega Dreamcast PowerVR2 resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "dc-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub dc_scale: Option<u8>,

    /// Dreamcast AV cable mode (`vga` [default, 60 Hz 480p], `ntsc`, `pal`, `rgb`, or `composite`).
    #[arg(long)]
    pub dc_cable: Option<String>,

    /// Enable or disable Dreamcast PowerVR2 Order-Independent Transparency (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_oit: Option<bool>,

    /// Disable Dreamcast PowerVR2 Order-Independent Transparency.
    #[arg(long, default_value_t = false, conflicts_with = "dc_oit")]
    pub no_dc_oit: bool,

    /// Enable or disable Dreamcast PowerVR2 2-volume Modifier Volumes (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_modifier_volumes: Option<bool>,

    /// Disable Dreamcast PowerVR2 2-volume Modifier Volumes.
    #[arg(long, default_value_t = false, conflicts_with = "dc_modifier_volumes")]
    pub no_dc_modifier_volumes: bool,

    /// Enable or disable Dreamcast Maple VMU `48×32` monochrome LCD on `display_id = 1` (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_vmu_lcd: Option<bool>,

    /// Disable Dreamcast Maple VMU `48×32` monochrome LCD on `display_id = 1`.
    #[arg(long, default_value_t = false, conflicts_with = "dc_vmu_lcd")]
    pub no_dc_vmu_lcd: bool,

    /// Enable optional Dreamcast 16:9 widescreen aspect hack.
    #[arg(long, default_value_t = false)]
    pub dc_widescreen: bool,

    /// Dreamcast Maple Bus sub-slot accessory (repeatable; accepts `<kind>` for Port 1 or `<1..=4>=<kind>`, where `<kind>` is `vmu+rumble` [default], `vmu`, `rumble`, or `none`; e.g. `--dc-maple 1=vmu+rumble --dc-maple 2=vmu --dc-maple 3=rumble --dc-maple 4=none`).
    #[arg(long)]
    pub dc_maple: Vec<String>,

    /// Enable Stage 2A WASM-JIT SH-4 CPU backend on Dreamcast (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub dc_wasm_jit: bool,

    /// Internal Sega Saturn VDP1 resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "saturn-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub saturn_scale: Option<u8>,

    /// Enable or disable Sega Saturn VDP1 smooth 50% mesh alpha (`true`/`false`; defaults to `false` [hardware checkerboard dither]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_mesh_smooth: Option<bool>,

    /// Disable Sega Saturn VDP1 smooth mesh alpha (use authentic checkerboard dither).
    #[arg(long, default_value_t = false, conflicts_with = "saturn_mesh_smooth")]
    pub no_saturn_mesh_smooth: bool,

    /// Enable or disable Sega Saturn VDP2 Bob deinterlacing (`true` = Bob, `false` = Weave [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_deinterlace_bob: Option<bool>,

    /// Disable Sega Saturn VDP2 Bob deinterlacing (use Weave deinterlacing).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "saturn_deinterlace_bob"
    )]
    pub no_saturn_deinterlace_bob: bool,

    /// Sega Saturn Expansion Cartridge Slot (`auto` [default], `none`, `ram-1m`, `ram-4m`, `bup-512k`, `bup-4m`, `rom`).
    #[arg(long)]
    pub saturn_cart: Option<String>,

    /// Enable or disable Sega Saturn 3D Control Pad analog mode (`true` = 3D Pad, `false` = Standard 6-Button [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_3d_pad: Option<bool>,

    /// Disable Sega Saturn 3D Control Pad mode (use Standard 6-Button Control Pad).
    #[arg(long, default_value_t = false, conflicts_with = "saturn_3d_pad")]
    pub no_saturn_3d_pad: bool,

    /// Enable Stage 2A WASM-JIT Dual SH-2 CPU backend on Sega Saturn (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub saturn_wasm_jit: bool,

    /// Enable or disable Sega 32X 6-Button controller mode (`true` = 6-Button [default], `false` = 3-Button).
    #[arg(long = "32x-six-button", num_args = 0..=1, default_missing_value = "true")]
    pub sega32x_six_button: Option<bool>,

    /// Disable Sega 32X 6-Button controller mode (use 3-Button Mega Drive pad).
    #[arg(
        long = "no-32x-six-button",
        default_value_t = false,
        conflicts_with = "sega32x_six_button"
    )]
    pub no_sega32x_six_button: bool,

    /// Enable or disable Sega 32X horizontal composite/dither pseudo-transparency blend (`true`/`false`; defaults to `false`).
    #[arg(long = "32x-composite", num_args = 0..=1, default_missing_value = "true")]
    pub sega32x_composite: Option<bool>,

    /// Disable Sega 32X horizontal composite/dither pseudo-transparency blend.
    #[arg(
        long = "no-32x-composite",
        default_value_t = false,
        conflicts_with = "sega32x_composite"
    )]
    pub no_sega32x_composite: bool,

    /// Enable Stage 2A WASM-JIT Dual SH-2 CPU backend on Sega 32X (defaults to Stage 1 IR).
    #[arg(
        long = "32x-wasm-jit",
        default_value_t = false,
        conflicts_with = "native_jit"
    )]
    pub sega32x_wasm_jit: bool,

    /// Neo Geo hardware mode (`aes` [default, 59.60 Hz] or `mvs` [59.19 Hz arcade]).
    #[arg(long)]
    pub neogeo_mode: Option<String>,

    /// Enable or disable Neo Geo `304×224` horizontal overscan crop (`true` = `304×224`, `false` = full `320×224` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub neogeo_crop_overscan: Option<bool>,

    /// Disable Neo Geo horizontal overscan crop (emit full `320×224` LSPC2 frame).
    #[arg(long, default_value_t = false, conflicts_with = "neogeo_crop_overscan")]
    pub no_neogeo_crop_overscan: bool,

    /// Enable or disable authentic LSPC2 96-sprite/scanline hardware limit (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub neogeo_sprite_limit: Option<bool>,

    /// Disable authentic LSPC2 96-sprite/scanline limit (render all active sprites).
    #[arg(long, default_value_t = false, conflicts_with = "neogeo_sprite_limit")]
    pub no_neogeo_sprite_limit: bool,

    /// Neo Geo BIOS execution mode (`auto` [default: BYO if mounted else HLE], `hle`, or `bios`).
    #[arg(long)]
    pub neogeo_bios_mode: Option<String>,

    /// Neo Geo MVS 8-bit hardware DIP switch bitmask (`0..=255` or `0x00..=0xFF`, default `0x00`).
    #[arg(long, value_parser = parse_u8_radix)]
    pub neogeo_dip: Option<u8>,

    /// Capcom CPS board profile override (`auto` [default], `cps1`, `cps1-qsound`, `cps2`).
    #[arg(long)]
    pub cps_board: Option<String>,

    /// Capcom CPS screen rotation (`normal` [default, `384×224`], `tate-cw` [90 deg CW `224×384`], `tate-ccw` [270 deg CCW `224×384`]).
    #[arg(long)]
    pub cps_rotation: Option<String>,

    /// Enable or disable CPS automatic D-pad rotation in TATE mode (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub cps_tate_rotate_controls: Option<bool>,

    /// Disable CPS automatic D-pad rotation in TATE mode (keep raw hardware directional bits).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "cps_tate_rotate_controls"
    )]
    pub no_cps_tate_rotate_controls: bool,

    /// Capcom CPS cabinet player layout (`2` [2P 6-button, default] or `4` [4P arcade]).
    #[arg(long)]
    pub cps_players: Option<u8>,

    /// Enable or disable clean-room HLE QSound spatial echo/reverb (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub cps_qsound_echo: Option<bool>,

    /// Disable clean-room HLE QSound spatial echo/reverb.
    #[arg(long, default_value_t = false, conflicts_with = "cps_qsound_echo")]
    pub no_cps_qsound_echo: bool,

    /// Capcom CPS-1 DIP switches A,B,C as 3 comma-separated bytes (decimal or `0x` hex, e.g. `0xFF,0xFF,0xFF`).
    #[arg(long)]
    pub cps_dips: Option<String>,

    /// WonderSwan screen orientation (`auto` [default], `horizontal` [`224×144`], `vertical` [TATE `144×224`]).
    #[arg(long)]
    pub ws_orientation: Option<String>,

    /// Enable or disable WonderSwan automatic X/Y directional rotation in vertical TATE mode (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_auto_rotate_controls: Option<bool>,

    /// Disable WonderSwan automatic X/Y directional rotation in vertical TATE mode.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ws_auto_rotate_controls"
    )]
    pub no_ws_auto_rotate_controls: bool,

    /// Enable or disable WonderSwan Color / SwanCrystal reflective TFT LCD color correction (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_lcd_color_correction: Option<bool>,

    /// Disable WonderSwan Color / SwanCrystal reflective TFT LCD color correction.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ws_lcd_color_correction"
    )]
    pub no_ws_lcd_color_correction: bool,

    /// Enable or disable WonderSwan passive STN/FSTN LCD frame-persistence ghosting (`true` or `false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_lcd_persistence: Option<bool>,

    /// Disable WonderSwan passive STN/FSTN LCD frame-persistence ghosting.
    #[arg(long, default_value_t = false, conflicts_with = "ws_lcd_persistence")]
    pub no_ws_lcd_persistence: bool,

    /// WonderSwan Mono 8-shade LCD palette preset (`classic` [default], `grayscale`, `amber`).
    #[arg(long)]
    pub ws_mono_palette: Option<String>,

    /// Neo Geo Pocket BIOS / HLE system language (`en` [default] or `jp`).
    #[arg(long)]
    pub ngp_language: Option<String>,

    /// Enable or disable Neo Geo Pocket Color reflective TFT LCD color correction (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ngp_lcd_color_correction: Option<bool>,

    /// Disable Neo Geo Pocket Color reflective TFT LCD color correction.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ngp_lcd_color_correction"
    )]
    pub no_ngp_lcd_color_correction: bool,

    /// Neo Geo Pocket Monochrome K1GE 8-shade palette (`grayscale` [default], `k1ge-green`, `k1ge-amber`, `k1ge-red`).
    #[arg(long)]
    pub ngp_mono_palette: Option<String>,

    /// Neo Geo Pocket BIOS execution mode (`auto` [default: BYO if mounted else HLE], `hle`, `bios`).
    #[arg(long)]
    pub ngp_bios_mode: Option<String>,

    /// Virtual Boy stereoscopic presentation mode (`anaglyph-red-cyan` [default, `384×224`], `2d-red`, `2d-grayscale`, `sbs-3d` [`768×224`], `anaglyph-red-blue`).
    #[arg(long)]
    pub vb_stereo_mode: Option<String>,

    /// Virtual Boy 2D single-eye selection (`left` [default] or `right`).
    #[arg(long)]
    pub vb_eye_select: Option<String>,

    /// Virtual Boy anaglyph red/cyan crosstalk suppression percentage (`0..=100`, default `0`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub vb_anaglyph_ghosting: Option<u8>,

    /// Virtual Boy stereoscopic parallax depth scale percentage (`0..=200`, default `100`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(0..=200))]
    pub vb_parallax_scale: Option<u16>,

    /// IBM PC / MS-DOS Main RAM capacity in MiB (`1..=64`; clamped to profile limits).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub dos_ram_mb: Option<u8>,

    /// Enable or disable IBM PC / MS-DOS CGA NTSC composite artifact-color decoder (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dos_cga_composite: Option<bool>,

    /// Disable IBM PC / MS-DOS CGA NTSC composite artifact-color decoder.
    #[arg(long, default_value_t = false, conflicts_with = "dos_cga_composite")]
    pub no_dos_cga_composite: bool,

    /// Enable Stage 2A WASM-JIT x86 CPU backend on IBM PC / MS-DOS (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub dos_wasm_jit: bool,

    /// Fujitsu FM Towns Main RAM capacity in MiB (`2..=32`; clamped to profile limits).
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=32))]
    pub fmtowns_ram_mb: Option<u8>,

    /// Fujitsu FM Towns CRT scanline mode (`off` [default], `15khz`, `31khz`).
    #[arg(long)]
    pub fmtowns_scanlines: Option<String>,

    /// Enable Stage 2A WASM-JIT 80386DX CPU backend on Fujitsu FM Towns (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub fmtowns_wasm_jit: bool,

    /// Sega Mega-CD controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    #[arg(long)]
    pub mcd_pad_mode: Option<String>,

    /// Sega Mega-CD Interlace Mode 2 deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub mcd_deinterlace: Option<String>,

    /// Enable or disable Sega Mega-CD horizontal composite/dither pseudo-transparency blending (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub mcd_composite_blend: Option<bool>,

    /// Disable Sega Mega-CD horizontal composite/dither pseudo-transparency blending.
    #[arg(long, default_value_t = false, conflicts_with = "mcd_composite_blend")]
    pub no_mcd_composite_blend: bool,

    /// Enable or disable Sega Mega-CD 128 KiB Backup RAM Cartridge (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub mcd_bram_cart: Option<bool>,

    /// Disable Sega Mega-CD 128 KiB Backup RAM Cartridge (use Internal 8 KiB BRAM standalone).
    #[arg(long, default_value_t = false, conflicts_with = "mcd_bram_cart")]
    pub no_mcd_bram_cart: bool,

    /// Commodore 64 SID chip model (`6581` [default] or `8580`).
    #[arg(long)]
    pub c64_sid_model: Option<String>,

    /// Enable or disable Commodore 64 MOS 8580 SID digi-boost (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_digi_boost: Option<bool>,

    /// Disable Commodore 64 MOS 8580 SID digi-boost.
    #[arg(long, default_value_t = false, conflicts_with = "c64_digi_boost")]
    pub no_c64_digi_boost: bool,

    /// Enable or disable Commodore 64 VIC-II overscan borders (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_show_borders: Option<bool>,

    /// Crop Commodore 64 VIC-II borders to active `320x200` viewport.
    #[arg(long, default_value_t = false, conflicts_with = "c64_show_borders")]
    pub no_c64_show_borders: bool,

    /// Swap Commodore 64 Joystick Ports 1 and 2 (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_joy_swap: Option<bool>,

    /// Disable Commodore 64 Joystick Port 1/2 swap.
    #[arg(long, default_value_t = false, conflicts_with = "c64_joy_swap")]
    pub no_c64_joy_swap: bool,

    /// Enable or disable Commodore 1351 proportional mouse mode (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_mouse_1351: Option<bool>,

    /// Disable Commodore 1351 proportional mouse mode.
    #[arg(long, default_value_t = false, conflicts_with = "c64_mouse_1351")]
    pub no_c64_mouse_1351: bool,

    /// Enable or disable cycle-synced Commodore 1541 floppy drive emulation (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_true_drive_1541: Option<bool>,

    /// Disable cycle-synced Commodore 1541 floppy drive emulation (use fast HLE IEC).
    #[arg(long, default_value_t = false, conflicts_with = "c64_true_drive_1541")]
    pub no_c64_true_drive_1541: bool,

    /// Commodore Amiga Chip RAM capacity in KiB (`512`, `1024`, or `2048`; fixed `2048` on `a1200`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(512..=2048))]
    pub amiga_chip_ram_kb: Option<u16>,

    /// Commodore Amiga Slow (Ranger) RAM capacity in KiB (`0` or `512`; fixed `0` on `a1200`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(0..=512))]
    pub amiga_slow_ram_kb: Option<u16>,

    /// Commodore Amiga Zorro II Fast RAM capacity in MiB (`0`, `2`, `4`, or `8`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=8))]
    pub amiga_fast_ram_mb: Option<u8>,

    /// Commodore Amiga interlaced display deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub amiga_deinterlace: Option<String>,

    /// Commodore Amiga A500 RC/LED audio low-pass filter mode (`auto` [default], `on`, `off`).
    #[arg(long)]
    pub amiga_audio_filter: Option<String>,

    /// Commodore Amiga Paula stereo separation percentage (`0..=100`, default `70`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub amiga_stereo_sep: Option<u8>,

    /// Enable or disable Commodore Amiga Paula floppy turbo-seek (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub amiga_floppy_turbo: Option<bool>,

    /// Disable Commodore Amiga Paula floppy turbo-seek.
    #[arg(long, default_value_t = false, conflicts_with = "amiga_floppy_turbo")]
    pub no_amiga_floppy_turbo: bool,

    /// Enable or disable Commodore Amiga CD32 7-button pad mode on Port 1 (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub amiga_cd32_pad: Option<bool>,

    /// Disable Commodore Amiga CD32 7-button pad mode on Port 1.
    #[arg(long, default_value_t = false, conflicts_with = "amiga_cd32_pad")]
    pub no_amiga_cd32_pad: bool,

    /// Enable or disable ColecoVision Super Game Module (32 KiB RAM + AY-3-8910 PSG; default `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_sgm: Option<bool>,

    /// Disable ColecoVision Super Game Module.
    #[arg(long, default_value_t = false, conflicts_with = "coleco_sgm")]
    pub no_coleco_sgm: bool,

    /// Enable or disable ColecoVision TMS9918A 4-sprites-per-scanline hardware limit (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_sprite_limit: Option<bool>,

    /// Disable ColecoVision TMS9918A 4-sprites-per-scanline hardware limit.
    #[arg(long, default_value_t = false, conflicts_with = "coleco_sprite_limit")]
    pub no_coleco_sprite_limit: bool,

    /// Enable or disable ColecoVision `288x216` overscan border rendering (`false` [default] = `256x192`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_overscan_border: Option<bool>,

    /// Disable ColecoVision overscan border rendering (crop to active `256x192`).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "coleco_overscan_border"
    )]
    pub no_coleco_overscan_border: bool,

    /// ColecoVision OS7 BIOS execution policy (`auto` [default], `hle`, `bios`).
    #[arg(long)]
    pub coleco_bios_mode: Option<String>,

    /// ColecoVision attached controller mode (`standard` [default], `super-action`, `roller`).
    #[arg(long)]
    pub coleco_controller: Option<String>,

    /// Atari console hardware model (`auto` [default], `atari2600`, `atari7800`).
    #[arg(long)]
    pub atari_model: Option<String>,

    /// Enable or disable Atari 2600 CRT phosphor-persistence frame blending (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_phosphor_blend: Option<bool>,

    /// Disable Atari 2600 CRT phosphor-persistence frame blending.
    #[arg(long, default_value_t = false, conflicts_with = "atari_phosphor_blend")]
    pub no_atari_phosphor_blend: bool,

    /// Enable or disable Atari 7800 NTSC 320-mode artifact color blending (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_artifact_colors: Option<bool>,

    /// Disable Atari 7800 NTSC artifact color blending.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "atari_artifact_colors"
    )]
    pub no_atari_artifact_colors: bool,

    /// Atari attached controller mode (`joystick` [default], `paddle`, `proline`).
    #[arg(long)]
    pub atari_controller: Option<String>,

    /// Atari 7800 cartridge POKEY audio expansion mode (`auto` [default], `off`, `4000`, `0450`).
    #[arg(long)]
    pub atari_pokey: Option<String>,

    /// Enable or disable Atari 7800 High Score Cart 4 KiB NVRAM (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_hsc: Option<bool>,

    /// Disable Atari 7800 High Score Cart 4 KiB NVRAM.
    #[arg(long, default_value_t = false, conflicts_with = "atari_hsc")]
    pub no_atari_hsc: bool,

    /// Atari Lynx hardware model (`lynx1` Mono or `lynx2` [default] Stereo).
    #[arg(long)]
    pub lynx_model: Option<String>,

    /// Atari Lynx LCD orientation (`auto` [default], `normal`, `left-90`, `right-90`).
    #[arg(long)]
    pub lynx_orientation: Option<String>,

    /// Enable or disable Atari Lynx automatic TATE D-Pad axis remapping (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_auto_rotate_controls: Option<bool>,

    /// Disable Atari Lynx automatic TATE D-Pad axis remapping.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "lynx_auto_rotate_controls"
    )]
    pub no_lynx_auto_rotate_controls: bool,

    /// Enable or disable Atari Lynx backlit STN LCD color calibration (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_lcd_color_correction: Option<bool>,

    /// Disable Atari Lynx backlit STN LCD color calibration (raw linear RGB444).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "lynx_lcd_color_correction"
    )]
    pub no_lynx_lcd_color_correction: bool,

    /// Enable or disable Atari Lynx subtle LCD pixel dot-grid (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_lcd_grid: Option<bool>,

    /// Disable Atari Lynx subtle LCD pixel dot-grid.
    #[arg(long, default_value_t = false, conflicts_with = "lynx_lcd_grid")]
    pub no_lynx_lcd_grid: bool,

    /// Atari Lynx Boot ROM execution policy (`auto` [default], `hle`, `bios`).
    #[arg(long)]
    pub lynx_bios_mode: Option<String>,

    /// Optional region hint (`ntsc` or `pal`).
    #[arg(long)]
    pub region: Option<String>,

    /// Optional GDB Remote Serial Protocol listen address (`host:port`, e.g. `127.0.0.1:2345`).
    #[arg(long)]
    pub gdb: Option<String>,

    /// Optional cheat specification(s).
    #[arg(long)]
    pub cheats: Vec<String>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum GraphicsModeArg {
    #[default]
    Auto,
    Kitty,
    Sixel,
    Halfblock,
}

#[derive(Args, Debug, Clone, Default)]
pub struct TuiArgs {
    /// Target system identifier (`nes`, `msx`, `snes`, `nds`, `psp`, `gba`, `gb`, `psx`, `pce`, `pc88`, `md`, `32x`, `sms`, `x68k`, `pc98`, `n64`, `dc`, `saturn`, `neogeo`, `cps`, `ws`, `ngp`, `vb`, `dos`, `fmtowns`, `mcd`, `c64`, `amiga`, `coleco`, `atari`, `lynx`).
    /// May be omitted when `--media` uses a recognizable extension (e.g. `.sfc`/`.smc`/`.fig`/`.swc` -> `snes`, `.nds`/`.srl`/`.ids` -> `nds`, `.iso`/`.cso`/`.pbp`/`.elf`/`.prx` -> `psp`, `.gba` -> `gba`, `.gb`/`.gbc` -> `gb`, `.cue`/`.chd`/`.psexe`/`.psx`/`.m3u` -> `psx`, `.pce`/`.sgx` -> `pce`, `.d88`/`.d77`/`.t88`/`.cmt` -> `pc88`, `.md`/`.gen`/`.smd` -> `md`, `.32x` -> `32x`, `.sms`/`.gg`/`.sg` -> `sms`, `.xdf`/`.dim`/`.hdf`/`.hds` -> `x68k`, `.fdi`/`.d98`/`.hdm`/`.nfd`/`.hdi`/`.nhd`/`.thd` -> `pc98`, `.z64`/`.v64`/`.n64` -> `n64`, `.gdi`/`.cdi`/`.vmu` -> `dc`, `.bup`/Saturn `.cue`/`.iso`/SH-2 BE `.elf` -> `saturn`, `.neo` -> `neogeo`, `.cps`/`.cps1`/`.cps2` -> `cps`, `.ws`/`.wsc` -> `ws`, `.ngp`/`.ngc`/`.npc` -> `ngp`, `.vb`/`.vboy` -> `vb`, `.com`/`.exe`/`.img`/`.ima`/`.vhd` -> `dos`, `.hd0`/`.cmos`/FM Towns `.cue`/`.iso`/`.fdi`/`.hdi` -> `fmtowns`, Mega-CD `.cue`/`.iso`/`.bin` -> `mcd`, `.prg`/`.crt`/`.d64`/`.g64`/`.t64`/`.tap` -> `c64`, `.adf`/Amiga `.hdf` -> `amiga`, `.col` -> `coleco`, `.a26`/`.a78`/`.hsc` -> `atari`, `.lnx`/`.lyx`/`.o` -> `lynx`).
    #[arg(long)]
    pub system: Option<String>,

    /// Path to ROM / media image (repeatable; accepts `<path>` or `<slot>=<path>`).
    #[arg(long, visible_alias = "rom")]
    pub media: Vec<String>,

    /// Optional writable Save / Memory Card / VMU / Backup RAM / CoW / CMOS / BRAM file (`.srm`/`.sav`/`.mcr`/`.vmu`/`.bup`/`.mem`/`.nv`/`.eep`/`.wcov`/`.cmos`/`.brm`/`.crm`).
    #[arg(long)]
    pub save: Option<PathBuf>,

    /// Optional writable PSX Memory Card 1 (`mc0`, slot 1, 128 KiB `.mcr`/`.mcd`).
    #[arg(long)]
    pub mc0: Option<PathBuf>,

    /// Optional writable PSX Memory Card 2 (`mc1`, slot 2, 128 KiB `.mcr`/`.mcd`).
    #[arg(long)]
    pub mc1: Option<PathBuf>,

    /// Optional Cartridge Slot B image (MSX slot 1).
    #[arg(long)]
    pub cart_b: Option<PathBuf>,

    /// Optional Floppy Drive A image (MSX slot 2; PC-88/X68k/PC-98/DOS slot 0; FM Towns slot 1, mounted writable when permitted).
    #[arg(long)]
    pub floppy_a: Option<PathBuf>,

    /// Optional Floppy Drive B image (MSX slot 3; PC-88/X68k/PC-98/DOS slot 1; FM Towns slot 2, mounted writable when permitted).
    #[arg(long, visible_alias = "disk2")]
    pub floppy_b: Option<PathBuf>,

    /// Optional Hard Disk Drive image (X68k `.hdf`/`.hds`, PC-98 `.hdi`/`.nhd`/`.thd`, or DOS `.vhd`/`.img` slot 2; FM Towns `.hdi`/`.hd0` slot 3; Amiga `.hdf` slot 4; behind sparse CoW `WCOV` overlay).
    #[arg(long)]
    pub hdd: Option<PathBuf>,

    /// Optional Cassette Deck `.cas` image (MSX slot 4).
    #[arg(long)]
    pub cassette: Option<PathBuf>,

    /// Optional path to user-supplied BIOS / firmware image (repeatable, `path` or `slot=path`).
    #[arg(long)]
    pub bios: Vec<String>,

    /// Optional BYO coprocessor/system firmware image (repeatable, `slot=path`, e.g. `dc-bios=dc_boot.bin`, `dc-flash=dc_flash.bin`, `saturn-bios=saturn_bios.bin`, `32x-g=32x_g.bin`, `32x-m=32x_m.bin`, `32x-s=32x_s.bin`, `neogeo-bios=neogeo_bios.bin`, `ws-boot=ws_boot.rom`, `ngp-bios=ngp_bios.rom`, `dos-bios=pc_bios.bin`, `dos-vgabios=vgabios.bin`, `fmtowns-sys=fmt_sys.rom`, `fmtowns-dos=fmt_dos.rom`, `fmtowns-f20=fmt_f20.rom`, `fmtowns-fnt=fmt_fnt.rom`, `mcd-bios-jp=mcd_jp.bin`, `mcd-bios-us=mcd_us.bin`, `mcd-bios-eu=mcd_eu.bin`).
    #[arg(long)]
    pub firmware: Vec<String>,

    /// Optional hardware machine profile (MSX: `msx1`, `msx2`, `msx2plus`, `korean-msx2`, `korean-msx2plus`; WS: `auto`, `mono`, `color`, `swancrystal`; NGP: `auto`, `mono`, `color`; DOS: `pcxt8086`, `pcat286`, `pc386dx`; FM Towns: `fmtowns16`, `fmtowns20`, `fmtowns33`).
    #[arg(long)]
    pub profile: Option<String>,

    /// Optional MSX Cartridge Slot A MegaROM mapper override (e.g. `plain`, `konami`, `konamiscc`, `ascii8`, `ascii16`, `linear`, `gamemaster2`).
    #[arg(long)]
    pub mapper: Option<String>,

    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub msx_audio: bool,

    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    #[arg(long, default_value_t = false)]
    pub moonsound: bool,

    /// Enable SNES Pseudo-HiRes horizontal pixel blending.
    #[arg(long, visible_alias = "pseudo-hires", default_value_t = false)]
    pub snes_pseudo_hires: bool,

    /// SNES interlace deinterlacing strategy (`weave` or `bob`).
    #[arg(long, visible_alias = "deinterlace")]
    pub snes_deinterlace: Option<String>,

    /// SNES Mouse port assignment (`-1` = auto, `0` = Port 1, `1` = Port 2).
    #[arg(long, visible_alias = "mouse-port", allow_hyphen_values = true)]
    pub snes_mouse_port: Option<i8>,

    /// Internal NDS hardware 3D resolution scale factor (`1..=4`, default `1`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub nds_3d_scale: Option<u8>,

    /// Enable NDS LCD color/gamma correction LUT.
    #[arg(long, default_value_t = false)]
    pub nds_lcd_correction: bool,

    /// Internal PSP GU hardware 3D resolution scale factor (`1..=4`, default `1`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub psp_3d_scale: Option<u8>,

    /// Enable Stage 2 dynamic WASM-JIT CPU backend on PSP (defaults to Stage 1 IR+SIMD).
    #[arg(long, default_value_t = false)]
    pub psp_wasm_jit: bool,

    /// Enable Stage 2B native Cranelift JIT CPU backend on supported systems (e.g. PSP on x86_64/aarch64).
    #[arg(
        long,
        visible_alias = "psp-native-jit",
        default_value_t = false,
        conflicts_with = "psp_wasm_jit"
    )]
    pub native_jit: bool,

    /// Enable PSP LCD color/gamma correction LUT.
    #[arg(long, default_value_t = false)]
    pub psp_lcd_correction: bool,

    /// Enable GBA reflective LCD color/gamma correction LUT.
    #[arg(long, visible_alias = "gba-lcd-correction", default_value_t = false)]
    pub gba_lcd_color_correction: bool,

    /// DMG 4-shade palette preset (`classic-olive`, `pocket-gray`, `grayscale`, or 4 comma-separated `#RRGGBB` triples).
    #[arg(long, visible_alias = "dmg-palette")]
    pub gb_palette: Option<String>,

    /// Enable or disable CGB reflective TFT LCD color correction (`true`/`false`; defaults to `true`).
    #[arg(
        long,
        visible_alias = "gb-lcd-correction",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub gb_color_correction: Option<bool>,

    /// Disable CGB reflective TFT LCD color correction (emit raw RGB555 colors).
    #[arg(
        long,
        visible_alias = "no-gb-lcd-correction",
        default_value_t = false,
        conflicts_with = "gb_color_correction"
    )]
    pub no_gb_color_correction: bool,

    /// Internal PSX hardware 3D (`SHADER_PSX_3D`) resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "psx-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub psx_scale: Option<u8>,

    /// Enable or disable PSX PGXP sub-pixel perspective-correct vertices (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub psx_pgxp: Option<bool>,

    /// Disable PSX PGXP sub-pixel perspective correction (authentic PS1 affine coordinates).
    #[arg(long, default_value_t = false, conflicts_with = "psx_pgxp")]
    pub no_psx_pgxp: bool,

    /// Enable or disable PSX 4×4 Bayer dithering (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub psx_dither: Option<bool>,

    /// Disable PSX 4×4 Bayer dithering.
    #[arg(long, default_value_t = false, conflicts_with = "psx_dither")]
    pub no_psx_dither: bool,

    /// PSX SIO0 controller mode (`digital` or `dualshock`; defaults to `dualshock`).
    #[arg(long)]
    pub psx_controller: Option<String>,

    /// PC Engine HuC6260 VCE color space (`rgb` or `composite`; defaults to `rgb`).
    #[arg(long)]
    pub pce_color_space: Option<String>,

    /// Enable or disable authentic 16-sprite/scanline HuC6270 hardware limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub pce_sprite_limit: Option<bool>,

    /// Disable authentic 16-sprite/scanline HuC6270 limit (reduces sprite flicker).
    #[arg(long, default_value_t = false, conflicts_with = "pce_sprite_limit")]
    pub no_pce_sprite_limit: bool,

    /// PC Engine controller pad mode (`2-button` or `6-button`; defaults to `2-button`).
    #[arg(long)]
    pub pce_pad_mode: Option<String>,

    /// Enable Turbo rapid-fire switch for PC Engine Button I.
    #[arg(long, default_value_t = false)]
    pub pce_turbo_i: bool,

    /// Enable Turbo rapid-fire switch for PC Engine Button II.
    #[arg(long, default_value_t = false)]
    pub pce_turbo_ii: bool,

    /// PC-8801 hardware boot mode (`v2` [default], `v1h`, `v1s`, `n`).
    #[arg(long)]
    pub pc88_mode: Option<String>,

    /// Enable 200-line CRT scanlines in PC-8801 `640×400` output.
    #[arg(long, default_value_t = false)]
    pub pc88_scanlines: bool,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-8801 Drive 1.
    #[arg(long)]
    pub pc88_disk_index: Option<usize>,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-8801 Drive 2.
    #[arg(long)]
    pub pc88_disk2_index: Option<usize>,

    /// Mega Drive controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    #[arg(long)]
    pub md_pad_mode: Option<String>,

    /// Mega Drive Interlace Mode 2 deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub md_deinterlace: Option<String>,

    /// Enable Mega Drive horizontal composite/dither pseudo-transparency blending.
    #[arg(long, default_value_t = false)]
    pub md_composite_blend: bool,

    /// Enable or disable authentic YM7101 per-scanline sprite limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub md_sprite_limit: Option<bool>,

    /// Disable authentic YM7101 per-scanline sprite limit.
    #[arg(long, default_value_t = false, conflicts_with = "md_sprite_limit")]
    pub no_md_sprite_limit: bool,

    /// Enable or disable YM2612 9-bit DAC crossover ladder quantization (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub md_ym2612_ladder: Option<bool>,

    /// Disable YM2612 9-bit DAC crossover ladder quantization.
    #[arg(long, default_value_t = false, conflicts_with = "md_ym2612_ladder")]
    pub no_md_ym2612_ladder: bool,

    /// SMS YM2413 FM Sound Unit mode (`auto` [default], `on`, `off`).
    #[arg(long)]
    pub sms_fm_mode: Option<String>,

    /// Enable or disable SMS/GG VDP hardware sprite-per-line limit (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub sms_sprite_limit: Option<bool>,

    /// Disable SMS/GG VDP hardware sprite-per-line limit.
    #[arg(long, default_value_t = false, conflicts_with = "sms_sprite_limit")]
    pub no_sms_sprite_limit: bool,

    /// Enable or disable Game Gear backlit TFT LCD color correction (`true`/`false`; defaults to `true`).
    #[arg(
        long,
        visible_alias = "gg-lcd-correction",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub sms_gg_lcd_cc: Option<bool>,

    /// Disable Game Gear backlit TFT LCD color correction (emit raw 12-bit CRAM colors).
    #[arg(
        long,
        visible_alias = "no-gg-lcd-correction",
        default_value_t = false,
        conflicts_with = "sms_gg_lcd_cc"
    )]
    pub no_sms_gg_lcd_cc: bool,

    /// Sharp X68000 / X68030 Main RAM capacity in MiB (`2..=12`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=12))]
    pub x68k_ram_mb: Option<u8>,

    /// Enable or disable Sharp X68k Text Plane (TVRAM) visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_text: Option<bool>,

    /// Disable Sharp X68k Text Plane (TVRAM) visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_text")]
    pub no_x68k_text: bool,

    /// Enable or disable Sharp X68k Graphics Plane (GVRAM) visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_gvram: Option<bool>,

    /// Disable Sharp X68k Graphics Plane (GVRAM) visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_gvram")]
    pub no_x68k_gvram: bool,

    /// Enable or disable Sharp X68k Cynthia Sprites visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_sprites: Option<bool>,

    /// Disable Sharp X68k Cynthia Sprites visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_sprites")]
    pub no_x68k_sprites: bool,

    /// Enable or disable Sharp X68k Cynthia BG0/BG1 visibility (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub x68k_bg: Option<bool>,

    /// Disable Sharp X68k Cynthia BG0/BG1 visibility.
    #[arg(long, default_value_t = false, conflicts_with = "x68k_bg")]
    pub no_x68k_bg: bool,

    /// Raise Sharp X68k Cynthia per-scanline sprite limit from authentic 32 to 128.
    #[arg(long, default_value_t = false)]
    pub x68k_extended_sprites: bool,

    /// PC-98 hardware machine profile (`pc9801vm`, `pc9801vx`, `pc9821` [default]).
    #[arg(long)]
    pub pc98_profile: Option<String>,

    /// PC-98 sound board override (`auto` [default], `26k`, `86`, `86-cs4231`).
    #[arg(long)]
    pub pc98_sound: Option<String>,

    /// Enable 24 kHz CRT scanlines in PC-98 `640×400` output.
    #[arg(long, default_value_t = false)]
    pub pc98_scanlines: bool,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-98 FDD0.
    #[arg(long)]
    pub pc98_disk_index: Option<usize>,

    /// Sub-disk index (0-based) for a concatenated multi-disk `.d88` mounted on PC-98 FDD1.
    #[arg(long)]
    pub pc98_disk2_index: Option<usize>,

    /// Internal N64 RDP resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "n64-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub n64_scale: Option<u8>,

    /// N64 RSP execution mode (`lle` [default] or `hle`).
    #[arg(long)]
    pub n64_rsp: Option<String>,

    /// N64 RDP presentation mode (`webgpu-lle` [default] or `hle`).
    #[arg(long)]
    pub n64_rdp: Option<String>,

    /// Enable or disable N64 8 MiB Expansion Pak RDRAM (`true`/`false`; defaults to `true` [8 MiB]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_expansion_pak: Option<bool>,

    /// Disable N64 Expansion Pak (use standard 4 MiB RDRAM).
    #[arg(long, default_value_t = false, conflicts_with = "n64_expansion_pak")]
    pub no_n64_expansion_pak: bool,

    /// Enable or disable N64 VI anti-aliasing & divot filter (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_vi_aa_divot: Option<bool>,

    /// Disable N64 VI anti-aliasing & divot filter.
    #[arg(long, default_value_t = false, conflicts_with = "n64_vi_aa_divot")]
    pub no_n64_vi_aa_divot: bool,

    /// Enable or disable N64 VI hardware gamma curve (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub n64_vi_gamma: Option<bool>,

    /// Disable N64 VI hardware gamma curve.
    #[arg(long, default_value_t = false, conflicts_with = "n64_vi_gamma")]
    pub no_n64_vi_gamma: bool,

    /// Enable optional N64 16:9 widescreen aspect hack.
    #[arg(long, default_value_t = false)]
    pub n64_widescreen: bool,

    /// N64 controller accessory pak (repeatable; accepts `<kind>` for Port 1 or `<port>=<kind>` for ports `1..=4`, where `<kind>` is `mempak` [default], `rumble`, or `none`; e.g. `--n64-pak 1=rumble --n64-pak 2=mempak`).
    #[arg(long)]
    pub n64_pak: Vec<String>,

    /// Enable Stage 2A WASM-JIT CPU backend on N64 (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub n64_wasm_jit: bool,

    /// Internal Sega Dreamcast PowerVR2 resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "dc-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub dc_scale: Option<u8>,

    /// Dreamcast AV cable mode (`vga` [default, 60 Hz 480p], `ntsc`, `pal`, `rgb`, or `composite`).
    #[arg(long)]
    pub dc_cable: Option<String>,

    /// Enable or disable Dreamcast PowerVR2 Order-Independent Transparency (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_oit: Option<bool>,

    /// Disable Dreamcast PowerVR2 Order-Independent Transparency.
    #[arg(long, default_value_t = false, conflicts_with = "dc_oit")]
    pub no_dc_oit: bool,

    /// Enable or disable Dreamcast PowerVR2 2-volume Modifier Volumes (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_modifier_volumes: Option<bool>,

    /// Disable Dreamcast PowerVR2 2-volume Modifier Volumes.
    #[arg(long, default_value_t = false, conflicts_with = "dc_modifier_volumes")]
    pub no_dc_modifier_volumes: bool,

    /// Enable or disable Dreamcast Maple VMU `48×32` monochrome LCD on `display_id = 1` (`true`/`false`; defaults to `true`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dc_vmu_lcd: Option<bool>,

    /// Disable Dreamcast Maple VMU `48×32` monochrome LCD on `display_id = 1`.
    #[arg(long, default_value_t = false, conflicts_with = "dc_vmu_lcd")]
    pub no_dc_vmu_lcd: bool,

    /// Enable optional Dreamcast 16:9 widescreen aspect hack.
    #[arg(long, default_value_t = false)]
    pub dc_widescreen: bool,

    /// Dreamcast Maple Bus sub-slot accessory (repeatable; accepts `<kind>` for Port 1 or `<1..=4>=<kind>`, where `<kind>` is `vmu+rumble` [default], `vmu`, `rumble`, or `none`; e.g. `--dc-maple 1=vmu+rumble --dc-maple 2=vmu --dc-maple 3=rumble --dc-maple 4=none`).
    #[arg(long)]
    pub dc_maple: Vec<String>,

    /// Enable Stage 2A WASM-JIT SH-4 CPU backend on Dreamcast (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub dc_wasm_jit: bool,

    /// Internal Sega Saturn VDP1 resolution scale factor (`1..=4`, default `1`).
    #[arg(long, visible_alias = "saturn-3d-scale", value_parser = clap::value_parser!(u8).range(1..=4))]
    pub saturn_scale: Option<u8>,

    /// Enable or disable Sega Saturn VDP1 smooth 50% mesh alpha (`true`/`false`; defaults to `false` [hardware checkerboard dither]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_mesh_smooth: Option<bool>,

    /// Disable Sega Saturn VDP1 smooth mesh alpha (use authentic checkerboard dither).
    #[arg(long, default_value_t = false, conflicts_with = "saturn_mesh_smooth")]
    pub no_saturn_mesh_smooth: bool,

    /// Enable or disable Sega Saturn VDP2 Bob deinterlacing (`true` = Bob, `false` = Weave [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_deinterlace_bob: Option<bool>,

    /// Disable Sega Saturn VDP2 Bob deinterlacing (use Weave deinterlacing).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "saturn_deinterlace_bob"
    )]
    pub no_saturn_deinterlace_bob: bool,

    /// Sega Saturn Expansion Cartridge Slot (`auto` [default], `none`, `ram-1m`, `ram-4m`, `bup-512k`, `bup-4m`, `rom`).
    #[arg(long)]
    pub saturn_cart: Option<String>,

    /// Enable or disable Sega Saturn 3D Control Pad analog mode (`true` = 3D Pad, `false` = Standard 6-Button [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub saturn_3d_pad: Option<bool>,

    /// Disable Sega Saturn 3D Control Pad mode (use Standard 6-Button Control Pad).
    #[arg(long, default_value_t = false, conflicts_with = "saturn_3d_pad")]
    pub no_saturn_3d_pad: bool,

    /// Enable Stage 2A WASM-JIT Dual SH-2 CPU backend on Sega Saturn (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub saturn_wasm_jit: bool,

    /// Enable or disable Sega 32X 6-Button controller mode (`true` = 6-Button [default], `false` = 3-Button).
    #[arg(long = "32x-six-button", num_args = 0..=1, default_missing_value = "true")]
    pub sega32x_six_button: Option<bool>,

    /// Disable Sega 32X 6-Button controller mode (use 3-Button Mega Drive pad).
    #[arg(
        long = "no-32x-six-button",
        default_value_t = false,
        conflicts_with = "sega32x_six_button"
    )]
    pub no_sega32x_six_button: bool,

    /// Enable or disable Sega 32X horizontal composite/dither pseudo-transparency blend (`true`/`false`; defaults to `false`).
    #[arg(long = "32x-composite", num_args = 0..=1, default_missing_value = "true")]
    pub sega32x_composite: Option<bool>,

    /// Disable Sega 32X horizontal composite/dither pseudo-transparency blend.
    #[arg(
        long = "no-32x-composite",
        default_value_t = false,
        conflicts_with = "sega32x_composite"
    )]
    pub no_sega32x_composite: bool,

    /// Enable Stage 2A WASM-JIT Dual SH-2 CPU backend on Sega 32X (defaults to Stage 1 IR).
    #[arg(
        long = "32x-wasm-jit",
        default_value_t = false,
        conflicts_with = "native_jit"
    )]
    pub sega32x_wasm_jit: bool,

    /// Neo Geo hardware mode (`aes` [default, 59.60 Hz] or `mvs` [59.19 Hz arcade]).
    #[arg(long)]
    pub neogeo_mode: Option<String>,

    /// Enable or disable Neo Geo `304×224` horizontal overscan crop (`true` = `304×224`, `false` = full `320×224` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub neogeo_crop_overscan: Option<bool>,

    /// Disable Neo Geo horizontal overscan crop (emit full `320×224` LSPC2 frame).
    #[arg(long, default_value_t = false, conflicts_with = "neogeo_crop_overscan")]
    pub no_neogeo_crop_overscan: bool,

    /// Enable or disable authentic LSPC2 96-sprite/scanline hardware limit (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub neogeo_sprite_limit: Option<bool>,

    /// Disable authentic LSPC2 96-sprite/scanline limit (render all active sprites).
    #[arg(long, default_value_t = false, conflicts_with = "neogeo_sprite_limit")]
    pub no_neogeo_sprite_limit: bool,

    /// Neo Geo BIOS execution mode (`auto` [default: BYO if mounted else HLE], `hle`, or `bios`).
    #[arg(long)]
    pub neogeo_bios_mode: Option<String>,

    /// Neo Geo MVS 8-bit hardware DIP switch bitmask (`0..=255` or `0x00..=0xFF`, default `0x00`).
    #[arg(long, value_parser = parse_u8_radix)]
    pub neogeo_dip: Option<u8>,

    /// Capcom CPS board profile override (`auto` [default], `cps1`, `cps1-qsound`, `cps2`).
    #[arg(long)]
    pub cps_board: Option<String>,

    /// Capcom CPS screen rotation (`normal` [default, `384×224`], `tate-cw` [90 deg CW `224×384`], `tate-ccw` [270 deg CCW `224×384`]).
    #[arg(long)]
    pub cps_rotation: Option<String>,

    /// Enable or disable CPS automatic D-pad rotation in TATE mode (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub cps_tate_rotate_controls: Option<bool>,

    /// Disable CPS automatic D-pad rotation in TATE mode (keep raw hardware directional bits).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "cps_tate_rotate_controls"
    )]
    pub no_cps_tate_rotate_controls: bool,

    /// Capcom CPS cabinet player layout (`2` [2P 6-button, default] or `4` [4P arcade]).
    #[arg(long)]
    pub cps_players: Option<u8>,

    /// Enable or disable clean-room HLE QSound spatial echo/reverb (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub cps_qsound_echo: Option<bool>,

    /// Disable clean-room HLE QSound spatial echo/reverb.
    #[arg(long, default_value_t = false, conflicts_with = "cps_qsound_echo")]
    pub no_cps_qsound_echo: bool,

    /// Capcom CPS-1 DIP switches A,B,C as 3 comma-separated bytes (decimal or `0x` hex, e.g. `0xFF,0xFF,0xFF`).
    #[arg(long)]
    pub cps_dips: Option<String>,

    /// WonderSwan screen orientation (`auto` [default], `horizontal` [`224×144`], `vertical` [TATE `144×224`]).
    #[arg(long)]
    pub ws_orientation: Option<String>,

    /// Enable or disable WonderSwan automatic X/Y directional rotation in vertical TATE mode (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_auto_rotate_controls: Option<bool>,

    /// Disable WonderSwan automatic X/Y directional rotation in vertical TATE mode.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ws_auto_rotate_controls"
    )]
    pub no_ws_auto_rotate_controls: bool,

    /// Enable or disable WonderSwan Color / SwanCrystal reflective TFT LCD color correction (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_lcd_color_correction: Option<bool>,

    /// Disable WonderSwan Color / SwanCrystal reflective TFT LCD color correction.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ws_lcd_color_correction"
    )]
    pub no_ws_lcd_color_correction: bool,

    /// Enable or disable WonderSwan passive STN/FSTN LCD frame-persistence ghosting (`true` or `false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ws_lcd_persistence: Option<bool>,

    /// Disable WonderSwan passive STN/FSTN LCD frame-persistence ghosting.
    #[arg(long, default_value_t = false, conflicts_with = "ws_lcd_persistence")]
    pub no_ws_lcd_persistence: bool,

    /// WonderSwan Mono 8-shade LCD palette preset (`classic` [default], `grayscale`, `amber`).
    #[arg(long)]
    pub ws_mono_palette: Option<String>,

    /// Neo Geo Pocket BIOS / HLE system language (`en` [default] or `jp`).
    #[arg(long)]
    pub ngp_language: Option<String>,

    /// Enable or disable Neo Geo Pocket Color reflective TFT LCD color correction (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ngp_lcd_color_correction: Option<bool>,

    /// Disable Neo Geo Pocket Color reflective TFT LCD color correction.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "ngp_lcd_color_correction"
    )]
    pub no_ngp_lcd_color_correction: bool,

    /// Neo Geo Pocket Monochrome K1GE 8-shade palette (`grayscale` [default], `k1ge-green`, `k1ge-amber`, `k1ge-red`).
    #[arg(long)]
    pub ngp_mono_palette: Option<String>,

    /// Neo Geo Pocket BIOS execution mode (`auto` [default: BYO if mounted else HLE], `hle`, `bios`).
    #[arg(long)]
    pub ngp_bios_mode: Option<String>,

    /// Virtual Boy stereoscopic presentation mode (`anaglyph-red-cyan` [default, `384×224`], `2d-red`, `2d-grayscale`, `sbs-3d` [`768×224`], `anaglyph-red-blue`).
    #[arg(long)]
    pub vb_stereo_mode: Option<String>,

    /// Virtual Boy 2D single-eye selection (`left` [default] or `right`).
    #[arg(long)]
    pub vb_eye_select: Option<String>,

    /// Virtual Boy anaglyph red/cyan crosstalk suppression percentage (`0..=100`, default `0`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub vb_anaglyph_ghosting: Option<u8>,

    /// Virtual Boy stereoscopic parallax depth scale percentage (`0..=200`, default `100`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(0..=200))]
    pub vb_parallax_scale: Option<u16>,

    /// IBM PC / MS-DOS Main RAM capacity in MiB (`1..=64`; clamped to profile limits).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=64))]
    pub dos_ram_mb: Option<u8>,

    /// Enable or disable IBM PC / MS-DOS CGA NTSC composite artifact-color decoder (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub dos_cga_composite: Option<bool>,

    /// Disable IBM PC / MS-DOS CGA NTSC composite artifact-color decoder.
    #[arg(long, default_value_t = false, conflicts_with = "dos_cga_composite")]
    pub no_dos_cga_composite: bool,

    /// Enable Stage 2A WASM-JIT x86 CPU backend on IBM PC / MS-DOS (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub dos_wasm_jit: bool,

    /// Fujitsu FM Towns Main RAM capacity in MiB (`2..=32`; clamped to profile limits).
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=32))]
    pub fmtowns_ram_mb: Option<u8>,

    /// Fujitsu FM Towns CRT scanline mode (`off` [default], `15khz`, `31khz`).
    #[arg(long)]
    pub fmtowns_scanlines: Option<String>,

    /// Enable Stage 2A WASM-JIT 80386DX CPU backend on Fujitsu FM Towns (defaults to Stage 1 IR).
    #[arg(long, default_value_t = false, conflicts_with = "native_jit")]
    pub fmtowns_wasm_jit: bool,

    /// Sega Mega-CD controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    #[arg(long)]
    pub mcd_pad_mode: Option<String>,

    /// Sega Mega-CD Interlace Mode 2 deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub mcd_deinterlace: Option<String>,

    /// Enable or disable Sega Mega-CD horizontal composite/dither pseudo-transparency blending (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub mcd_composite_blend: Option<bool>,

    /// Disable Sega Mega-CD horizontal composite/dither pseudo-transparency blending.
    #[arg(long, default_value_t = false, conflicts_with = "mcd_composite_blend")]
    pub no_mcd_composite_blend: bool,

    /// Enable or disable Sega Mega-CD 128 KiB Backup RAM Cartridge (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub mcd_bram_cart: Option<bool>,

    /// Disable Sega Mega-CD 128 KiB Backup RAM Cartridge (use Internal 8 KiB BRAM standalone).
    #[arg(long, default_value_t = false, conflicts_with = "mcd_bram_cart")]
    pub no_mcd_bram_cart: bool,

    /// Commodore 64 SID chip model (`6581` [default] or `8580`).
    #[arg(long)]
    pub c64_sid_model: Option<String>,

    /// Enable or disable Commodore 64 MOS 8580 SID digi-boost (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_digi_boost: Option<bool>,

    /// Disable Commodore 64 MOS 8580 SID digi-boost.
    #[arg(long, default_value_t = false, conflicts_with = "c64_digi_boost")]
    pub no_c64_digi_boost: bool,

    /// Enable or disable Commodore 64 VIC-II overscan borders (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_show_borders: Option<bool>,

    /// Crop Commodore 64 VIC-II borders to active `320x200` viewport.
    #[arg(long, default_value_t = false, conflicts_with = "c64_show_borders")]
    pub no_c64_show_borders: bool,

    /// Swap Commodore 64 Joystick Ports 1 and 2 (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_joy_swap: Option<bool>,

    /// Disable Commodore 64 Joystick Port 1/2 swap.
    #[arg(long, default_value_t = false, conflicts_with = "c64_joy_swap")]
    pub no_c64_joy_swap: bool,

    /// Enable or disable Commodore 1351 proportional mouse mode (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_mouse_1351: Option<bool>,

    /// Disable Commodore 1351 proportional mouse mode.
    #[arg(long, default_value_t = false, conflicts_with = "c64_mouse_1351")]
    pub no_c64_mouse_1351: bool,

    /// Enable or disable cycle-synced Commodore 1541 floppy drive emulation (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub c64_true_drive_1541: Option<bool>,

    /// Disable cycle-synced Commodore 1541 floppy drive emulation (use fast HLE IEC).
    #[arg(long, default_value_t = false, conflicts_with = "c64_true_drive_1541")]
    pub no_c64_true_drive_1541: bool,

    /// Commodore Amiga Chip RAM capacity in KiB (`512`, `1024`, or `2048`; fixed `2048` on `a1200`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(512..=2048))]
    pub amiga_chip_ram_kb: Option<u16>,

    /// Commodore Amiga Slow (Ranger) RAM capacity in KiB (`0` or `512`; fixed `0` on `a1200`).
    #[arg(long, value_parser = clap::value_parser!(u16).range(0..=512))]
    pub amiga_slow_ram_kb: Option<u16>,

    /// Commodore Amiga Zorro II Fast RAM capacity in MiB (`0`, `2`, `4`, or `8`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=8))]
    pub amiga_fast_ram_mb: Option<u8>,

    /// Commodore Amiga interlaced display deinterlacing strategy (`weave` [default] or `bob`).
    #[arg(long)]
    pub amiga_deinterlace: Option<String>,

    /// Commodore Amiga A500 RC/LED audio low-pass filter mode (`auto` [default], `on`, `off`).
    #[arg(long)]
    pub amiga_audio_filter: Option<String>,

    /// Commodore Amiga Paula stereo separation percentage (`0..=100`, default `70`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=100))]
    pub amiga_stereo_sep: Option<u8>,

    /// Enable or disable Commodore Amiga Paula floppy turbo-seek (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub amiga_floppy_turbo: Option<bool>,

    /// Disable Commodore Amiga Paula floppy turbo-seek.
    #[arg(long, default_value_t = false, conflicts_with = "amiga_floppy_turbo")]
    pub no_amiga_floppy_turbo: bool,

    /// Enable or disable Commodore Amiga CD32 7-button pad mode on Port 1 (`true`/`false`; defaults to `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub amiga_cd32_pad: Option<bool>,

    /// Disable Commodore Amiga CD32 7-button pad mode on Port 1.
    #[arg(long, default_value_t = false, conflicts_with = "amiga_cd32_pad")]
    pub no_amiga_cd32_pad: bool,

    /// Enable or disable ColecoVision Super Game Module (32 KiB RAM + AY-3-8910 PSG; default `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_sgm: Option<bool>,

    /// Disable ColecoVision Super Game Module.
    #[arg(long, default_value_t = false, conflicts_with = "coleco_sgm")]
    pub no_coleco_sgm: bool,

    /// Enable or disable ColecoVision TMS9918A 4-sprites-per-scanline hardware limit (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_sprite_limit: Option<bool>,

    /// Disable ColecoVision TMS9918A 4-sprites-per-scanline hardware limit.
    #[arg(long, default_value_t = false, conflicts_with = "coleco_sprite_limit")]
    pub no_coleco_sprite_limit: bool,

    /// Enable or disable ColecoVision `288x216` overscan border rendering (`false` [default] = `256x192`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub coleco_overscan_border: Option<bool>,

    /// Disable ColecoVision overscan border rendering (crop to active `256x192`).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "coleco_overscan_border"
    )]
    pub no_coleco_overscan_border: bool,

    /// ColecoVision OS7 BIOS execution policy (`auto` [default], `hle`, `bios`).
    #[arg(long)]
    pub coleco_bios_mode: Option<String>,

    /// ColecoVision attached controller mode (`standard` [default], `super-action`, `roller`).
    #[arg(long)]
    pub coleco_controller: Option<String>,

    /// Atari console hardware model (`auto` [default], `atari2600`, `atari7800`).
    #[arg(long)]
    pub atari_model: Option<String>,

    /// Enable or disable Atari 2600 CRT phosphor-persistence frame blending (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_phosphor_blend: Option<bool>,

    /// Disable Atari 2600 CRT phosphor-persistence frame blending.
    #[arg(long, default_value_t = false, conflicts_with = "atari_phosphor_blend")]
    pub no_atari_phosphor_blend: bool,

    /// Enable or disable Atari 7800 NTSC 320-mode artifact color blending (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_artifact_colors: Option<bool>,

    /// Disable Atari 7800 NTSC artifact color blending.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "atari_artifact_colors"
    )]
    pub no_atari_artifact_colors: bool,

    /// Atari attached controller mode (`joystick` [default], `paddle`, `proline`).
    #[arg(long)]
    pub atari_controller: Option<String>,

    /// Atari 7800 cartridge POKEY audio expansion mode (`auto` [default], `off`, `4000`, `0450`).
    #[arg(long)]
    pub atari_pokey: Option<String>,

    /// Enable or disable Atari 7800 High Score Cart 4 KiB NVRAM (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub atari_hsc: Option<bool>,

    /// Disable Atari 7800 High Score Cart 4 KiB NVRAM.
    #[arg(long, default_value_t = false, conflicts_with = "atari_hsc")]
    pub no_atari_hsc: bool,

    /// Atari Lynx hardware model (`lynx1` Mono or `lynx2` [default] Stereo).
    #[arg(long)]
    pub lynx_model: Option<String>,

    /// Atari Lynx LCD orientation (`auto` [default], `normal`, `left-90`, `right-90`).
    #[arg(long)]
    pub lynx_orientation: Option<String>,

    /// Enable or disable Atari Lynx automatic TATE D-Pad axis remapping (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_auto_rotate_controls: Option<bool>,

    /// Disable Atari Lynx automatic TATE D-Pad axis remapping.
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "lynx_auto_rotate_controls"
    )]
    pub no_lynx_auto_rotate_controls: bool,

    /// Enable or disable Atari Lynx backlit STN LCD color calibration (`true` [default] or `false`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_lcd_color_correction: Option<bool>,

    /// Disable Atari Lynx backlit STN LCD color calibration (raw linear RGB444).
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "lynx_lcd_color_correction"
    )]
    pub no_lynx_lcd_color_correction: bool,

    /// Enable or disable Atari Lynx subtle LCD pixel dot-grid (`false` [default]).
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub lynx_lcd_grid: Option<bool>,

    /// Disable Atari Lynx subtle LCD pixel dot-grid.
    #[arg(long, default_value_t = false, conflicts_with = "lynx_lcd_grid")]
    pub no_lynx_lcd_grid: bool,

    /// Atari Lynx Boot ROM execution policy (`auto` [default], `hle`, `bios`).
    #[arg(long)]
    pub lynx_bios_mode: Option<String>,

    /// Optional region hint (`ntsc` or `pal`).
    #[arg(long)]
    pub region: Option<String>,

    /// Terminal graphics protocol (`auto`, `kitty`, `sixel`, `halfblock`).
    #[arg(long, value_enum, default_value_t = GraphicsModeArg::Auto)]
    pub graphics: GraphicsModeArg,

    /// Enable live native audio output (requires building with `--features tui-audio`).
    #[arg(long, conflicts_with = "mute")]
    pub audio: bool,

    /// Start muted (silent headless audio sink).
    #[arg(long, conflicts_with = "audio")]
    pub mute: bool,

    /// Optional cheat specification(s).
    #[arg(long)]
    pub cheats: Vec<String>,
}

/// Default loopback TCP port for `wasmulator serve`.
pub const DEFAULT_SERVER_PORT: u16 = 17890;

/// Default high-RAM Rewind ring buffer cap in MiB for `wasmulator serve`.
pub const DEFAULT_SERVER_REWIND_MB: u32 = 256;

/// Minimum allowed Rewind ring buffer cap in MiB for `wasmulator serve`.
pub const MIN_SERVER_REWIND_MB: u32 = 64;

/// Maximum allowed Rewind ring buffer cap in MiB for `wasmulator serve`.
pub const MAX_SERVER_REWIND_MB: u32 = 512;

/// Default static SPA bundle directory served when bare `--serve-web` is passed.
pub const DEFAULT_SERVE_WEB_DIR: &str = "apps/web/dist";

/// Arguments for `wasmulator serve` (Host #1: pure-Rust single-binary Local Native Server).
#[derive(Args, Debug, Clone)]
pub struct ServeArgs {
    /// TCP port to listen on (`0` selects an OS-assigned ephemeral loopback port).
    #[arg(long, default_value_t = DEFAULT_SERVER_PORT)]
    pub port: u16,

    /// Optional jailed local directory for ROM/disc library browsing and 0-copy playback.
    #[arg(long)]
    pub roms_dir: Option<PathBuf>,

    /// Optional jailed local directory for persistent saves and `.wstate` SaveStates.
    #[arg(long)]
    pub saves_dir: Option<PathBuf>,

    /// Optional jailed local directory for user-supplied BYO BIOS/firmware files.
    #[arg(long)]
    pub firmware_dir: Option<PathBuf>,

    /// Serve the static `apps/web` SPA locally on `http://localhost:<port>` with COOP/COEP
    /// headers (for Safari / strict mixed-content browsers). Bare `--serve-web` defaults to
    /// `apps/web/dist`, or pass `--serve-web <DIR>`.
    #[arg(
        long,
        value_name = "DIR",
        num_args = 0..=1,
        default_missing_value = DEFAULT_SERVE_WEB_DIR
    )]
    pub serve_web: Option<PathBuf>,

    /// Additional browser `Origin` allowed to open WebSocket connections (repeatable).
    #[arg(long)]
    pub allow_origin: Vec<String>,

    /// Bind to `0.0.0.0` (all LAN interfaces) instead of strict `127.0.0.1` loopback.
    /// Forbidden by default; prints a prominent security warning when enabled.
    #[arg(long, default_value_t = false)]
    pub allow_lan: bool,

    /// High-RAM native Rewind ring buffer cap in MiB (`64..=512`, default `256`).
    #[arg(
        long,
        default_value_t = DEFAULT_SERVER_REWIND_MB,
        value_parser = clap::value_parser!(u32).range(64..=512)
    )]
    pub rewind_mb: u32,

    /// Disable Stage 2B Cranelift native JIT and force Stage 1 IR interpreter execution.
    #[arg(long, default_value_t = false)]
    pub no_native_jit: bool,

    /// Emit a single-line machine-readable JSON readiness event to stdout once bound.
    #[arg(long, default_value_t = false)]
    pub print_ready_json: bool,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            port: DEFAULT_SERVER_PORT,
            roms_dir: None,
            saves_dir: None,
            firmware_dir: None,
            serve_web: None,
            allow_origin: Vec::new(),
            allow_lan: false,
            rewind_mb: DEFAULT_SERVER_REWIND_MB,
            no_native_jit: false,
            print_ready_json: false,
        }
    }
}

/// Resolves an optional boolean flag paired with a `--no-*` negation switch.
pub const fn resolve_bool_override(explicit: Option<bool>, disable: bool) -> Option<bool> {
    if disable {
        Some(false)
    } else {
        explicit
    }
}

/// Resolves effective CGB LCD color-correction override from `--gb-color-correction` and
/// `--no-gb-color-correction` flags (`None` preserves `GbConfig::default().color_correction == true`).
pub const fn resolve_gb_color_correction(explicit: Option<bool>, disable: bool) -> Option<bool> {
    resolve_bool_override(explicit, disable)
}

/// Resolves `--saturn-3d-pad` / `--no-saturn-3d-pad` into canonical Saturn pad mode slugs.
pub fn resolve_saturn_pad_mode(explicit: Option<bool>, disable: bool) -> Option<String> {
    resolve_bool_override(explicit, disable).map(|is_3d| {
        if is_3d {
            String::from("3d-pad")
        } else {
            String::from("standard-6btn")
        }
    })
}

/// Resolves `--32x-six-button` / `--no-32x-six-button` into canonical Sega 32X pad mode slugs.
pub fn resolve_sega32x_pad_mode(explicit: Option<bool>, disable: bool) -> Option<String> {
    resolve_bool_override(explicit, disable).map(|six_btn| {
        if six_btn {
            String::from("6button")
        } else {
            String::from("3button")
        }
    })
}

/// Parses an 8-bit DIP switch byte in decimal (`0..=255`) or `0x`/`0X` hexadecimal.
pub fn parse_u8_radix(raw: &str) -> Result<u8, String> {
    let trimmed = raw.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u8::from_str_radix(hex, 16).map_err(|e| format!("invalid hex byte '{raw}': {e}"))
    } else {
        trimmed
            .parse::<u8>()
            .map_err(|e| format!("invalid byte '{raw}' (expected 0..=255 or 0x00..=0xFF): {e}"))
    }
}

/// Parses a `--system` CLI flag into [`SystemId`].
pub fn parse_system_id(raw: &str) -> Result<SystemId, CliError> {
    SystemId::from_slug(raw).ok_or_else(|| {
        CliError::UnsupportedSystem(format!(
            "unknown system '{raw}' (expected one of: nes, msx, snes, nds, psp, gba, gb, psx, pce, pc88, md, 32x, sms, x68k, pc98, n64, dc, saturn, neogeo, cps, ws, ngp, vb, dos, fmtowns, mcd, c64, amiga, coleco, atari, lynx)"
        ))
    })
}

/// Probes an existing `.elf` file's ELF32 header (`ELFDATA2MSB`, `e_machine == EM_SH = 42`) to
/// distinguish Sega Saturn Big-Endian SH-2 homebrew ELFs (`libyaul`/Jo Engine) from Dreamcast
/// Little-Endian SH-4 ELFs and PSP Allegrex MIPS32 ELFs.
fn probe_elf_is_sh2_be(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 20];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    hdr[0..4] == *b"\x7FELF"
        && hdr[4] == 1
        && hdr[5] == 2
        && u16::from_be_bytes([hdr[18], hdr[19]]) == 42
}

/// Probes an existing `.iso` or `.bin` file's header for a Sega Saturn `IP.BIN` signature
/// (`SEGA SEGASATURN` at sector offset 0 or raw 2352-byte sector offset 16).
fn probe_sector0_is_saturn(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 32];
    let Ok(n) = f.read(&mut buf) else {
        return false;
    };
    if n < 15 {
        return false;
    }
    buf.starts_with(b"SEGA SEGASATURN") || (n >= 31 && &buf[16..31] == b"SEGA SEGASATURN")
}

/// Probes an existing `.cue` sheet's first referenced track file for a Sega Saturn `IP.BIN`
/// (`SEGA SEGASATURN`) signature.
fn probe_cue_is_saturn(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("FILE ") {
            let rest = trimmed[5..].trim();
            let filename = if let Some(after_q) = rest.strip_prefix('"') {
                after_q.split('"').next()
            } else {
                rest.split_whitespace().next()
            };
            if let Some(fname) = filename {
                let direct = base_dir.join(fname);
                if direct.is_file() && probe_sector0_is_saturn(&direct) {
                    return true;
                }
                if let Some(leaf) = Path::new(fname).file_name() {
                    let fallback = base_dir.join(leaf);
                    if fallback.is_file() && probe_sector0_is_saturn(&fallback) {
                        return true;
                    }
                }
            }
            break;
        }
    }
    false
}

/// Probes an existing `.elf` file's ELF32 header (`e_machine == EM_SH = 42`) to distinguish
/// Sega Dreamcast SH-4 homebrew ELFs from PSP Allegrex MIPS32 ELFs.
fn probe_elf_is_sh4(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 20];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    hdr[0..4] == *b"\x7FELF"
        && hdr[4] == 1
        && hdr[5] == 1
        && u16::from_le_bytes([hdr[18], hdr[19]]) == 42
}

/// Probes an existing `.bin` file's header for a Dreamcast `IP.BIN` signature (`SEGA SEGAKATANA`
/// or `SEGA DREAMCAST` at sector offset 0 or raw 2352-byte sector offset 16).
fn probe_bin_is_dc(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 32];
    let Ok(n) = f.read(&mut buf) else {
        return false;
    };
    if n < 15 {
        return false;
    }
    buf.starts_with(b"SEGA SEGAKATANA")
        || buf.starts_with(b"SEGA DREAMCAST")
        || (n >= 31 && (&buf[16..31] == b"SEGA SEGAKATANA" || &buf[16..30] == b"SEGA DREAMCAST"))
}

/// Probes an existing `.chd` file's metadata headers for Dreamcast GD-ROM (`CHGD` / `GDROM`).
fn probe_chd_is_dc(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 1024];
    let Ok(n) = f.read(&mut buf) else {
        return false;
    };
    if n < 8 || &buf[0..8] != b"MComprHD" {
        return false;
    }
    buf[..n].windows(4).any(|w| w == b"CHGD")
}

/// Probes an existing `.exe` file's header for PlayStation 1 `PS-X EXE` magic (`"PS-X EXE"` at
/// offset 0) so PS1 homebrew executables are not misrouted to MS-DOS.
fn probe_exe_is_psx(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == b"PS-X EXE"
}

/// Returns `true` if a 2048-byte ISO9660 Primary Volume Descriptor identifies a PSP UMD disc.
fn pvd_is_psp(pvd: &[u8; 2048]) -> bool {
    if &pvd[1..6] != b"CD001" {
        return false;
    }
    pvd[8..40]
        .windows(8)
        .any(|w| w.eq_ignore_ascii_case(b"PSP GAME"))
        || pvd[40..72]
            .windows(8)
            .any(|w| w.eq_ignore_ascii_case(b"PSP_GAME"))
}

/// Returns `true` if a 2048-byte ISO9660 Primary Volume Descriptor identifies a PS1 optical disc.
fn pvd_is_psx(pvd: &[u8; 2048]) -> bool {
    if &pvd[1..6] != b"CD001" || pvd_is_psp(pvd) {
        return false;
    }
    pvd[8..40]
        .windows(11)
        .any(|w| w.eq_ignore_ascii_case(b"PLAYSTATION"))
        || pvd[1024..1032].eq_ignore_ascii_case(b"CD-XA001")
}

/// Probes an existing `.iso` file's ISO9660 Primary Volume Descriptor (sector 16) to distinguish
/// PS1 optical discs (`PLAYSTATION` / `CD-XA001`) from PSP UMD ISOs without scanning the file.
fn probe_iso_is_psx(path: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(len) = f.metadata().map(|m| m.len()) else {
        return false;
    };
    if len < 17 * 2048 {
        return false;
    }
    if f.seek(SeekFrom::Start(16 * 2048)).is_err() {
        return false;
    }
    let mut pvd = [0u8; 2048];
    if f.read_exact(&mut pvd).is_err() {
        return false;
    }
    pvd_is_psx(&pvd)
}

/// Probes an existing `.iso` file's ISO9660 Primary Volume Descriptor (sector 16) for PSP UMD IDs.
fn probe_iso_is_psp(path: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(len) = f.metadata().map(|m| m.len()) else {
        return false;
    };
    if len < 17 * 2048 {
        return false;
    }
    if f.seek(SeekFrom::Start(16 * 2048)).is_err() {
        return false;
    }
    let mut pvd = [0u8; 2048];
    if f.read_exact(&mut pvd).is_err() {
        return false;
    }
    pvd_is_psp(&pvd)
}

/// Probes an existing `.iso` or `.bin` file's header for a Sega Mega-CD / Sega CD disc signature
/// (`SEGADISCSYSTEM`, `SEGABOOTDISC`, or `SEGADISC` at sector offset 0 or raw 2352-byte Mode 1
/// sector offset 16).
fn probe_sector0_is_mcd(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 48];
    let Ok(n) = f.read(&mut buf) else {
        return false;
    };
    let has_sig = |slice: &[u8]| {
        slice.starts_with(b"SEGADISCSYSTEM")
            || slice.starts_with(b"SEGABOOTDISC")
            || slice.starts_with(b"SEGADISC")
    };
    (n >= 8 && has_sig(&buf[..n])) || (n >= 24 && has_sig(&buf[16..n]))
}

/// Probes an existing `.cue` sheet's first referenced track file for a Sega Mega-CD / Sega CD
/// header signature.
fn probe_cue_is_mcd(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("FILE ") {
            let rest = trimmed[5..].trim();
            let filename = if let Some(after_q) = rest.strip_prefix('"') {
                after_q.split('"').next()
            } else {
                rest.split_whitespace().next()
            };
            if let Some(fname) = filename {
                let direct = base_dir.join(fname);
                if direct.is_file() && probe_sector0_is_mcd(&direct) {
                    return true;
                }
                if let Some(leaf) = Path::new(fname).file_name() {
                    let fallback = base_dir.join(leaf);
                    if fallback.is_file() && probe_sector0_is_mcd(&fallback) {
                        return true;
                    }
                }
            }
            break;
        }
    }
    false
}

/// Probes an existing `.iso` or `.bin` file for a Fujitsu FM Towns bootable disc signature
/// (`IPL4` in sector 0 or `FM TOWNS` / `FM-TOWNS` / System ID `TOWNS` in ISO9660 PVD at sector 16),
/// yielding immediately if the PVD identifies a PSX or PSP disc.
fn probe_sector0_is_fmtowns(path: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 32];
    let Ok(n) = f.read(&mut hdr) else {
        return false;
    };
    if (n >= 4 && &hdr[0..4] == b"IPL4") || (n >= 20 && &hdr[16..20] == b"IPL4") {
        return true;
    }
    let Ok(len) = f.metadata().map(|m| m.len()) else {
        return false;
    };
    for pvd_offset in [16 * 2048u64, 16 * 2352 + 16, 16 * 2352 + 24] {
        if len < pvd_offset + 2048 {
            continue;
        }
        if f.seek(SeekFrom::Start(pvd_offset)).is_err() {
            continue;
        }
        let mut pvd = [0u8; 2048];
        if f.read_exact(&mut pvd).is_err() {
            continue;
        }
        if &pvd[1..6] == b"CD001" {
            // Never steal PSX/PSP discs even if their volume label mentions "TOWNS" (e.g. "DOWNTOWN").
            if pvd_is_psx(&pvd) || pvd_is_psp(&pvd) {
                return false;
            }
            let sys_id = &pvd[8..40];
            let vol_id = &pvd[40..72];
            let has_explicit_fm_towns = |slice: &[u8]| {
                slice.windows(8).any(|w| {
                    w.eq_ignore_ascii_case(b"FM TOWNS") || w.eq_ignore_ascii_case(b"FM-TOWNS")
                })
            };
            if has_explicit_fm_towns(sys_id)
                || has_explicit_fm_towns(vol_id)
                || sys_id.windows(5).any(|w| w.eq_ignore_ascii_case(b"TOWNS"))
            {
                return true;
            }
        }
    }
    false
}

/// Probes an existing `.cue` sheet's first referenced track file for a Fujitsu FM Towns disc
/// signature.
fn probe_cue_is_fmtowns(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("FILE ") {
            let rest = trimmed[5..].trim();
            let filename = if let Some(after_q) = rest.strip_prefix('"') {
                after_q.split('"').next()
            } else {
                rest.split_whitespace().next()
            };
            if let Some(fname) = filename {
                let direct = base_dir.join(fname);
                if direct.is_file() && probe_sector0_is_fmtowns(&direct) {
                    return true;
                }
                if let Some(leaf) = Path::new(fname).file_name() {
                    let fallback = base_dir.join(leaf);
                    if fallback.is_file() && probe_sector0_is_fmtowns(&fallback) {
                        return true;
                    }
                }
            }
            break;
        }
    }
    false
}

/// Returns `true` when the filename contains an explicit FM Towns hint
/// (`fmtowns` / `fm_towns` / `fm-towns`) used to disambiguate shared floppy/HDD extensions
/// (`.fdi`, `.hdi`, `.d88`) from PC-98/PC-88 without stealing unrelated titles like `downtown.fdi`.
fn filename_hints_fmtowns(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|name| {
            let lc = name.to_ascii_lowercase();
            lc.contains("fmtowns") || lc.contains("fm_towns") || lc.contains("fm-towns")
        })
}

/// Probes an existing `.bin` or `.rom` image for Phase 21 header signatures via the shared
/// host-engine prober (`ATARI7800`, `LYNX`/BLL `BS93`, and size/header-guarded ColecoVision
/// `$AA55`/`$55AA` excluding 2K/4K Atari 2600, Mega Drive, SMS, and NES images).
fn probe_bin_phase21_system(path: &Path) -> Option<SystemId> {
    wasmulator_native_engine::probe_phase21_system(path)
}

/// Infers a [`SystemId`] from a media file's extension and optional disc/ELF header probe.
pub fn infer_system_from_path(path: &Path) -> Option<SystemId> {
    let ext = path.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case("sfc")
        || ext.eq_ignore_ascii_case("smc")
        || ext.eq_ignore_ascii_case("fig")
        || ext.eq_ignore_ascii_case("swc")
    {
        Some(SystemId::Snes)
    } else if ext.eq_ignore_ascii_case("nes")
        || ext.eq_ignore_ascii_case("unf")
        || ext.eq_ignore_ascii_case("fds")
    {
        Some(SystemId::Nes)
    } else if ext.eq_ignore_ascii_case("d88") {
        if filename_hints_fmtowns(path) {
            Some(SystemId::FmTowns)
        } else {
            Some(SystemId::Pc88)
        }
    } else if ext.eq_ignore_ascii_case("d77")
        || ext.eq_ignore_ascii_case("t88")
        || ext.eq_ignore_ascii_case("cmt")
    {
        Some(SystemId::Pc88)
    } else if ext.eq_ignore_ascii_case("mx1")
        || ext.eq_ignore_ascii_case("mx2")
        || ext.eq_ignore_ascii_case("dsk")
        || ext.eq_ignore_ascii_case("cas")
    {
        Some(SystemId::Msx)
    } else if ext.eq_ignore_ascii_case("nds")
        || ext.eq_ignore_ascii_case("srl")
        || ext.eq_ignore_ascii_case("ids")
    {
        Some(SystemId::Nds)
    } else if ext.eq_ignore_ascii_case("cue") {
        if probe_cue_is_saturn(path) {
            Some(SystemId::Saturn)
        } else if probe_cue_is_mcd(path) {
            Some(SystemId::Mcd)
        } else if probe_cue_is_fmtowns(path) {
            Some(SystemId::FmTowns)
        } else {
            Some(SystemId::Psx)
        }
    } else if ext.eq_ignore_ascii_case("psexe")
        || ext.eq_ignore_ascii_case("psx")
        || ext.eq_ignore_ascii_case("m3u")
    {
        Some(SystemId::Psx)
    } else if ext.eq_ignore_ascii_case("chd") {
        if probe_chd_is_dc(path) {
            Some(SystemId::Dc)
        } else {
            Some(SystemId::Psx)
        }
    } else if ext.eq_ignore_ascii_case("iso") {
        if probe_sector0_is_saturn(path) {
            Some(SystemId::Saturn)
        } else if probe_sector0_is_mcd(path) {
            Some(SystemId::Mcd)
        } else if probe_iso_is_psx(path) {
            Some(SystemId::Psx)
        } else if probe_iso_is_psp(path) {
            Some(SystemId::Psp)
        } else if probe_sector0_is_fmtowns(path) {
            Some(SystemId::FmTowns)
        } else {
            Some(SystemId::Psp)
        }
    } else if ext.eq_ignore_ascii_case("elf") {
        if probe_elf_is_sh2_be(path) {
            Some(SystemId::Saturn)
        } else if probe_elf_is_sh4(path) {
            Some(SystemId::Dc)
        } else {
            Some(SystemId::Psp)
        }
    } else if ext.eq_ignore_ascii_case("cso")
        || ext.eq_ignore_ascii_case("pbp")
        || ext.eq_ignore_ascii_case("prx")
    {
        Some(SystemId::Psp)
    } else if ext.eq_ignore_ascii_case("gba") {
        Some(SystemId::Gba)
    } else if ext.eq_ignore_ascii_case("gb") || ext.eq_ignore_ascii_case("gbc") {
        Some(SystemId::Gb)
    } else if ext.eq_ignore_ascii_case("pce") || ext.eq_ignore_ascii_case("sgx") {
        Some(SystemId::Pce)
    } else if ext.eq_ignore_ascii_case("md")
        || ext.eq_ignore_ascii_case("gen")
        || ext.eq_ignore_ascii_case("smd")
    {
        Some(SystemId::Md)
    } else if ext.eq_ignore_ascii_case("32x") {
        Some(SystemId::Sega32x)
    } else if ext.eq_ignore_ascii_case("bup")
        || (ext.eq_ignore_ascii_case("bin") && probe_sector0_is_saturn(path))
    {
        Some(SystemId::Saturn)
    } else if ext.eq_ignore_ascii_case("sms")
        || ext.eq_ignore_ascii_case("gg")
        || ext.eq_ignore_ascii_case("sg")
    {
        Some(SystemId::Sms)
    } else if ext.eq_ignore_ascii_case("hdf") {
        if wasmulator_native_engine::probe_hdf_is_amiga(path) {
            Some(SystemId::Amiga)
        } else {
            Some(SystemId::X68k)
        }
    } else if ext.eq_ignore_ascii_case("xdf")
        || ext.eq_ignore_ascii_case("dim")
        || ext.eq_ignore_ascii_case("hds")
    {
        Some(SystemId::X68k)
    } else if ext.eq_ignore_ascii_case("fdi") || ext.eq_ignore_ascii_case("hdi") {
        if filename_hints_fmtowns(path) {
            Some(SystemId::FmTowns)
        } else {
            Some(SystemId::Pc98)
        }
    } else if ext.eq_ignore_ascii_case("d98")
        || ext.eq_ignore_ascii_case("hdm")
        || ext.eq_ignore_ascii_case("nfd")
        || ext.eq_ignore_ascii_case("nhd")
        || ext.eq_ignore_ascii_case("thd")
    {
        Some(SystemId::Pc98)
    } else if ext.eq_ignore_ascii_case("z64")
        || ext.eq_ignore_ascii_case("v64")
        || ext.eq_ignore_ascii_case("n64")
    {
        Some(SystemId::N64)
    } else if ext.eq_ignore_ascii_case("gdi")
        || ext.eq_ignore_ascii_case("cdi")
        || ext.eq_ignore_ascii_case("vmu")
        || ext.eq_ignore_ascii_case("vms")
        || ext.eq_ignore_ascii_case("dci")
        || (ext.eq_ignore_ascii_case("bin") && probe_bin_is_dc(path))
    {
        Some(SystemId::Dc)
    } else if ext.eq_ignore_ascii_case("neo") {
        Some(SystemId::NeoGeo)
    } else if ext.eq_ignore_ascii_case("cps")
        || ext.eq_ignore_ascii_case("cps1")
        || ext.eq_ignore_ascii_case("cps2")
    {
        Some(SystemId::Cps)
    } else if ext.eq_ignore_ascii_case("ws") || ext.eq_ignore_ascii_case("wsc") {
        Some(SystemId::Ws)
    } else if ext.eq_ignore_ascii_case("ngp")
        || ext.eq_ignore_ascii_case("ngc")
        || ext.eq_ignore_ascii_case("npc")
        || ext.eq_ignore_ascii_case("ngf")
    {
        Some(SystemId::Ngp)
    } else if ext.eq_ignore_ascii_case("vb") || ext.eq_ignore_ascii_case("vboy") {
        Some(SystemId::Vb)
    } else if ext.eq_ignore_ascii_case("exe") {
        if probe_exe_is_psx(path) {
            Some(SystemId::Psx)
        } else {
            Some(SystemId::Dos)
        }
    } else if ext.eq_ignore_ascii_case("com")
        || ext.eq_ignore_ascii_case("ima")
        || ext.eq_ignore_ascii_case("vhd")
        || ext.eq_ignore_ascii_case("img")
    {
        Some(SystemId::Dos)
    } else if ext.eq_ignore_ascii_case("hd0")
        || ext.eq_ignore_ascii_case("cmos")
        || (ext.eq_ignore_ascii_case("bin") && probe_sector0_is_fmtowns(path))
    {
        Some(SystemId::FmTowns)
    } else if ext.eq_ignore_ascii_case("bin") && probe_sector0_is_mcd(path) {
        Some(SystemId::Mcd)
    } else if ext.eq_ignore_ascii_case("prg")
        || ext.eq_ignore_ascii_case("crt")
        || ext.eq_ignore_ascii_case("d64")
        || ext.eq_ignore_ascii_case("g64")
        || ext.eq_ignore_ascii_case("t64")
        || ext.eq_ignore_ascii_case("tap")
        || ext.eq_ignore_ascii_case("ef")
    {
        Some(SystemId::C64)
    } else if ext.eq_ignore_ascii_case("adf") {
        Some(SystemId::Amiga)
    } else if ext.eq_ignore_ascii_case("col") {
        Some(SystemId::Coleco)
    } else if ext.eq_ignore_ascii_case("a26")
        || ext.eq_ignore_ascii_case("a78")
        || ext.eq_ignore_ascii_case("hsc")
    {
        Some(SystemId::Atari)
    } else if ext.eq_ignore_ascii_case("lnx")
        || ext.eq_ignore_ascii_case("lyx")
        || ext.eq_ignore_ascii_case("o")
    {
        Some(SystemId::Lynx)
    } else if ext.eq_ignore_ascii_case("bin") || ext.eq_ignore_ascii_case("rom") {
        probe_bin_phase21_system(path)
    } else {
        None
    }
}

/// Splits a `--media` specification into an optional explicit slot ID (`<u8>=<path>`) and path.
fn split_media_slot_spec(raw: &str) -> (Option<u8>, PathBuf) {
    let trimmed = raw.trim();
    if let Some((lhs, rhs)) = trimmed.split_once('=') {
        if let Ok(slot_id) = lhs.trim().parse::<u8>() {
            return (Some(slot_id), PathBuf::from(rhs.trim()));
        }
    }
    (None, PathBuf::from(trimmed))
}

/// Resolves `--system` when explicitly provided, or infers it from media file extensions
/// (notably `.sfc`/`.smc`/`.fig`/`.swc` -> `SystemId::Snes`).
pub fn resolve_system_id(
    raw_system: Option<&str>,
    media_specs: &[String],
    extra_paths: &[Option<&PathBuf>],
) -> Result<SystemId, CliError> {
    if let Some(raw) = raw_system {
        return parse_system_id(raw);
    }
    for spec in media_specs {
        let (_, path) = split_media_slot_spec(spec);
        if let Some(sys) = infer_system_from_path(&path) {
            return Ok(sys);
        }
    }
    for path in extra_paths.iter().flatten() {
        if let Some(sys) = infer_system_from_path(path) {
            return Ok(sys);
        }
    }
    Err(CliError::InvalidArgument(String::from(
        "missing --system (pass --system <nes|msx|snes|nds|psp|gba|gb|psx|pce|pc88|md|32x|sms|x68k|pc98|n64|dc|saturn|neogeo|cps|ws|ngp|vb|dos|fmtowns|mcd|c64|amiga|coleco|atari|lynx> or a media file with a recognized extension like .sfc/.smc/.fig/.swc/.nes/.nds/.srl/.ids/.iso/.cso/.pbp/.elf/.prx/.gba/.gb/.gbc/.cue/.chd/.psexe/.psx/.m3u/.pce/.sgx/.d88/.d77/.t88/.cmt/.md/.gen/.smd/.32x/.sms/.gg/.sg/.xdf/.dim/.hdf/.hds/.fdi/.d98/.hdm/.nfd/.hdi/.nhd/.thd/.z64/.v64/.n64/.gdi/.cdi/.vmu/.bup/.neo/.cps/.cps1/.cps2/.ws/.wsc/.ngp/.ngc/.npc/.vb/.vboy/.com/.exe/.img/.ima/.vhd/.hd0/.cmos/.prg/.crt/.d64/.g64/.t64/.tap/.adf/.col/.a26/.a78/.lnx/.lyx/.o)",
    )))
}

/// Parses `--bios` entries (`path` or `slot=path`) into `(slot_id, PathBuf)`.
pub fn parse_bios_specs(specs: &[String]) -> Vec<(String, PathBuf)> {
    specs
        .iter()
        .enumerate()
        .map(|(idx, raw)| {
            if let Some((slot, path)) = raw.split_once('=') {
                (slot.trim().to_string(), PathBuf::from(path.trim()))
            } else {
                let slot = if idx == 0 {
                    String::from("bios")
                } else {
                    format!("bios{idx}")
                };
                (slot, PathBuf::from(raw.trim()))
            }
        })
        .collect()
}

/// Merges `--bios` and `--firmware` entries (`path` or `slot=path`) into `(slot_id, PathBuf)`.
pub fn parse_firmware_specs(bios: &[String], firmware: &[String]) -> Vec<(String, PathBuf)> {
    let mut out = parse_bios_specs(bios);
    let base_idx = out.len();
    for (i, raw) in firmware.iter().enumerate() {
        if let Some((slot, path)) = raw.split_once('=') {
            out.push((slot.trim().to_string(), PathBuf::from(path.trim())));
        } else {
            let slot = if base_idx + i == 0 {
                String::from("bios")
            } else {
                format!("firmware{}", base_idx + i)
            };
            out.push((slot, PathBuf::from(raw.trim())));
        }
    }
    out
}

/// Collects optional MSX / multi-slot CLI media flags into `(slot_id, PathBuf)` pairs.
///
/// Note: uses MSX slot numbering (`1=CartB, 2=FloppyA, 3=FloppyB, 4=Cassette`).
/// For system-aware routing (e.g. PC-8801 `0=Drive1, 1=Drive2, 2=Cassette`), use
/// [`collect_extra_media_slots_for_system`] or [`collect_all_media_slots`].
pub fn collect_extra_media_slots(
    cart_b: Option<&PathBuf>,
    floppy_a: Option<&PathBuf>,
    floppy_b: Option<&PathBuf>,
    cassette: Option<&PathBuf>,
) -> Vec<(u8, PathBuf)> {
    let mut slots = Vec::new();
    if let Some(p) = cart_b {
        slots.push((1, p.clone()));
    }
    if let Some(p) = floppy_a {
        slots.push((2, p.clone()));
    }
    if let Some(p) = floppy_b {
        slots.push((3, p.clone()));
    }
    if let Some(p) = cassette {
        slots.push((4, p.clone()));
    }
    slots
}

/// System-aware variant of [`collect_extra_media_slots`]:
/// - On `SystemId::Pc88`: `--floppy-a` -> Drive 1 (slot 0), `--floppy-b` -> Drive 2 (slot 1),
///   `--cassette` -> Cassette (slot 2).
/// - On MSX and other systems: `--cart-b` -> slot 1, `--floppy-a` -> slot 2, `--floppy-b` -> slot 3,
///   `--cassette` -> slot 4.
pub fn collect_extra_media_slots_for_system(
    system: SystemId,
    cart_b: Option<&PathBuf>,
    floppy_a: Option<&PathBuf>,
    floppy_b: Option<&PathBuf>,
    cassette: Option<&PathBuf>,
) -> Result<Vec<(u8, PathBuf)>, CliError> {
    if system == SystemId::Pc88 {
        if let Some(p) = cart_b {
            return Err(CliError::InvalidArgument(format!(
                "--cart-b '{}' is not supported on PC-8801 (use --floppy-a / --floppy-b / --cassette)",
                p.display()
            )));
        }
        let mut slots = Vec::new();
        if let Some(p) = floppy_a {
            slots.push((0, p.clone()));
        }
        if let Some(p) = floppy_b {
            slots.push((1, p.clone()));
        }
        if let Some(p) = cassette {
            slots.push((2, p.clone()));
        }
        return Ok(slots);
    }
    if system == SystemId::X68k {
        if let Some(p) = cart_b {
            return Err(CliError::InvalidArgument(format!(
                "--cart-b '{}' is not supported on Sharp X68000 / X68030 (use --floppy-a / --floppy-b / --disk2 / --hdd)",
                p.display()
            )));
        }
        if let Some(p) = cassette {
            return Err(CliError::InvalidArgument(format!(
                "--cassette '{}' is not supported on Sharp X68000 / X68030 (use --floppy-a / --floppy-b / --disk2 / --hdd)",
                p.display()
            )));
        }
        let mut slots = Vec::new();
        if let Some(p) = floppy_a {
            slots.push((0, p.clone()));
        }
        if let Some(p) = floppy_b {
            slots.push((1, p.clone()));
        }
        return Ok(slots);
    }
    if system == SystemId::Pc98 {
        if let Some(p) = cart_b {
            return Err(CliError::InvalidArgument(format!(
                "--cart-b '{}' is not supported on PC-98 (use --floppy-a / --floppy-b / --hdd)",
                p.display()
            )));
        }
        if let Some(p) = cassette {
            return Err(CliError::InvalidArgument(format!(
                "--cassette '{}' is not supported on PC-98 (use --floppy-a / --floppy-b / --hdd)",
                p.display()
            )));
        }
        let mut slots = Vec::new();
        if let Some(p) = floppy_a {
            slots.push((0, p.clone()));
        }
        if let Some(p) = floppy_b {
            slots.push((1, p.clone()));
        }
        return Ok(slots);
    }
    if system == SystemId::Dos {
        if let Some(p) = cart_b {
            return Err(CliError::InvalidArgument(format!(
                "--cart-b '{}' is not supported on IBM PC / MS-DOS (use --floppy-a / --floppy-b / --hdd)",
                p.display()
            )));
        }
        if let Some(p) = cassette {
            return Err(CliError::InvalidArgument(format!(
                "--cassette '{}' is not supported on IBM PC / MS-DOS (use --floppy-a / --floppy-b / --hdd)",
                p.display()
            )));
        }
        let mut slots = Vec::new();
        if let Some(p) = floppy_a {
            slots.push((0, p.clone()));
        }
        if let Some(p) = floppy_b {
            slots.push((1, p.clone()));
        }
        return Ok(slots);
    }
    if system == SystemId::FmTowns {
        if let Some(p) = cart_b {
            return Err(CliError::InvalidArgument(format!(
                "--cart-b '{}' is not supported on Fujitsu FM Towns (use --floppy-a / --floppy-b / --hdd)",
                p.display()
            )));
        }
        if let Some(p) = cassette {
            return Err(CliError::InvalidArgument(format!(
                "--cassette '{}' is not supported on Fujitsu FM Towns (use --floppy-a / --floppy-b / --hdd)",
                p.display()
            )));
        }
        let mut slots = Vec::new();
        if let Some(p) = floppy_a {
            slots.push((1, p.clone()));
        }
        if let Some(p) = floppy_b {
            slots.push((2, p.clone()));
        }
        return Ok(slots);
    }
    if system == SystemId::C64 {
        if let Some(p) = floppy_b {
            return Err(CliError::InvalidArgument(format!(
                "--floppy-b '{}' is not supported on Commodore 64 (single 1541 Drive #8 on --floppy-a / slot 1)",
                p.display()
            )));
        }
        let mut slots = Vec::new();
        if let Some(p) = cart_b {
            slots.push((4, p.clone()));
        }
        if let Some(p) = floppy_a {
            slots.push((1, p.clone()));
        }
        if let Some(p) = cassette {
            slots.push((2, p.clone()));
        }
        return Ok(slots);
    }
    if system == SystemId::Amiga {
        if let Some(p) = cart_b {
            return Err(CliError::InvalidArgument(format!(
                "--cart-b '{}' is not supported on Commodore Amiga (use --floppy-a / --floppy-b / --hdd / --media <0..4>=<path>)",
                p.display()
            )));
        }
        if let Some(p) = cassette {
            return Err(CliError::InvalidArgument(format!(
                "--cassette '{}' is not supported on Commodore Amiga (use --floppy-a / --floppy-b / --hdd)",
                p.display()
            )));
        }
        let mut slots = Vec::new();
        if let Some(p) = floppy_a {
            slots.push((0, p.clone()));
        }
        if let Some(p) = floppy_b {
            slots.push((1, p.clone()));
        }
        return Ok(slots);
    }
    Ok(collect_extra_media_slots(
        cart_b, floppy_a, floppy_b, cassette,
    ))
}

/// Resolved primary media path plus explicit `(slot_id, path)` bindings.
pub type ResolvedMediaSlots = (Option<PathBuf>, Vec<(u8, PathBuf)>);

/// Resolves `--media` (bare path and `<slot>=<path>`), `--save`, and slot flags into
/// `(primary_media_path, extra_media_slots)`, resolving primary media's slot first and rejecting
/// any duplicate-slot collision across primary and extra slots.
pub fn collect_all_media_slots(
    system: SystemId,
    media_specs: &[String],
    save: Option<&PathBuf>,
    cart_b: Option<&PathBuf>,
    floppy_a: Option<&PathBuf>,
    floppy_b: Option<&PathBuf>,
    cassette: Option<&PathBuf>,
) -> Result<ResolvedMediaSlots, CliError> {
    let mut primary: Option<PathBuf> = None;
    let mut extra: Vec<(u8, PathBuf)> = Vec::new();
    let slot_in_use = |primary: &Option<PathBuf>, extra: &[(u8, PathBuf)], slot_id: u8| -> bool {
        let primary_slot = primary
            .as_ref()
            .map(|p| wasmulator_native_engine::resolve_media_slot_for_path(system, p));
        primary_slot == Some(slot_id) || extra.iter().any(|&(s, _)| s == slot_id)
    };

    for spec in media_specs {
        let (explicit_slot, path) = split_media_slot_spec(spec);
        if let Some(slot_id) = explicit_slot {
            if slot_in_use(&primary, &extra, slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if matches!(system, SystemId::Coleco | SystemId::Atari | SystemId::Lynx) {
            let slot_id = wasmulator_native_engine::resolve_media_slot_for_path(system, &path);
            if slot_id == 0 {
                if slot_in_use(&primary, &extra, 0) {
                    return Err(CliError::InvalidArgument(format!(
                        "multiple primary --media paths provided ('{}'); use '<slot>=<path>' or '--save <path>'",
                        path.display()
                    )));
                }
                primary = Some(path);
            } else {
                if slot_in_use(&primary, &extra, slot_id) {
                    return Err(CliError::InvalidArgument(format!(
                        "media slot {slot_id} specified multiple times (conflict with '{}')",
                        path.display()
                    )));
                }
                extra.push((slot_id, path));
            }
        } else if primary.is_none() {
            let p_slot = wasmulator_native_engine::resolve_media_slot_for_path(system, &path);
            if extra.iter().any(|&(s, _)| s == p_slot) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {p_slot} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            primary = Some(path);
        } else if system == SystemId::Snes
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("srm") || e.eq_ignore_ascii_case("sav"))
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Nds
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("sav") || e.eq_ignore_ascii_case("dsv"))
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Psp
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("sav")
                    || e.eq_ignore_ascii_case("img")
                    || e.eq_ignore_ascii_case("ms0")
            })
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Gba
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("sav")
                    || e.eq_ignore_ascii_case("srm")
                    || e.eq_ignore_ascii_case("eep")
                    || e.eq_ignore_ascii_case("fla")
            })
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Gb
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("sav") || e.eq_ignore_ascii_case("rtc"))
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Psx
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("mcr")
                    || e.eq_ignore_ascii_case("mcd")
                    || e.eq_ignore_ascii_case("mc0")
                    || e.eq_ignore_ascii_case("mc1")
            })
        {
            let is_mc1 = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("mc1"));
            let slot_id = if is_mc1 {
                2
            } else if !extra.iter().any(|&(s, _)| s == 1) {
                1
            } else {
                2
            };
            if extra.iter().any(|&(s, _)| s == slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::Pce
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("cue")
                    || e.eq_ignore_ascii_case("bin")
                    || e.eq_ignore_ascii_case("iso")
                    || e.eq_ignore_ascii_case("chd")
            })
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Pce
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("brm") || e.eq_ignore_ascii_case("sav"))
        {
            if extra.iter().any(|&(s, _)| s == 2) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 2 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((2, path));
        } else if system == SystemId::Pce
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("pce") || e.eq_ignore_ascii_case("sgx"))
        {
            if extra.iter().any(|&(s, _)| s == 0) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 0 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((0, path));
        } else if system == SystemId::Pc88
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("d88")
                    || e.eq_ignore_ascii_case("d77")
                    || e.eq_ignore_ascii_case("dsk")
                    || e.eq_ignore_ascii_case("t88")
                    || e.eq_ignore_ascii_case("cmt")
            })
        {
            let is_tape = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("t88") || e.eq_ignore_ascii_case("cmt"));
            let primary_is_tape = primary.as_ref().is_some_and(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("t88") || e.eq_ignore_ascii_case("cmt"))
            });
            let slot_id = if is_tape {
                2
            } else if primary_is_tape && !extra.iter().any(|&(s, _)| s == 0) {
                0
            } else {
                1
            };
            if (is_tape && primary_is_tape) || extra.iter().any(|&(s, _)| s == slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::X68k
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("xdf")
                    || e.eq_ignore_ascii_case("dim")
                    || e.eq_ignore_ascii_case("d88")
                    || e.eq_ignore_ascii_case("hdf")
                    || e.eq_ignore_ascii_case("hds")
            })
        {
            let is_hdd = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("hdf") || e.eq_ignore_ascii_case("hds"));
            let primary_is_hdd = primary.as_ref().is_some_and(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("hdf") || e.eq_ignore_ascii_case("hds"))
            });
            let slot_id = if is_hdd {
                2
            } else if primary_is_hdd && !extra.iter().any(|&(s, _)| s == 0) {
                0
            } else {
                1
            };
            if (is_hdd && primary_is_hdd) || extra.iter().any(|&(s, _)| s == slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::Pc98
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("hdi")
                    || e.eq_ignore_ascii_case("nhd")
                    || e.eq_ignore_ascii_case("thd")
            })
        {
            if extra.iter().any(|&(s, _)| s == 2) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 2 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((2, path));
        } else if system == SystemId::Pc98
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("cue")
                    || e.eq_ignore_ascii_case("iso")
                    || e.eq_ignore_ascii_case("chd")
            })
        {
            if extra.iter().any(|&(s, _)| s == 3) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 3 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((3, path));
        } else if system == SystemId::Pc98
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("fdi")
                    || e.eq_ignore_ascii_case("d88")
                    || e.eq_ignore_ascii_case("d98")
                    || e.eq_ignore_ascii_case("hdm")
                    || e.eq_ignore_ascii_case("nfd")
                    || e.eq_ignore_ascii_case("xdf")
                    || e.eq_ignore_ascii_case("flp")
            })
        {
            let primary_is_fdd = primary.as_ref().is_some_and(|p| {
                p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    e.eq_ignore_ascii_case("fdi")
                        || e.eq_ignore_ascii_case("d88")
                        || e.eq_ignore_ascii_case("d98")
                        || e.eq_ignore_ascii_case("hdm")
                        || e.eq_ignore_ascii_case("nfd")
                        || e.eq_ignore_ascii_case("xdf")
                        || e.eq_ignore_ascii_case("flp")
                })
            });
            let slot_id = if !primary_is_fdd && !extra.iter().any(|&(s, _)| s == 0) {
                0
            } else {
                1
            };
            if extra.iter().any(|&(s, _)| s == slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if matches!(system, SystemId::Md | SystemId::Sms | SystemId::Sega32x)
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("srm")
                    || e.eq_ignore_ascii_case("sav")
                    || e.eq_ignore_ascii_case("eep")
                    || e.eq_ignore_ascii_case("ram")
            })
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Saturn
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("bup")
                    || e.eq_ignore_ascii_case("bup1")
                    || e.eq_ignore_ascii_case("bup2")
                    || e.eq_ignore_ascii_case("sav")
            })
        {
            let is_bup2 = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("bup2"));
            let slot_id = if is_bup2 {
                2
            } else if !extra.iter().any(|&(s, _)| s == 1) {
                1
            } else {
                2
            };
            if extra.iter().any(|&(s, _)| s == slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::N64
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("eep")
                    || e.eq_ignore_ascii_case("sra")
                    || e.eq_ignore_ascii_case("fla")
                    || e.eq_ignore_ascii_case("sav")
                    || e.eq_ignore_ascii_case("srm")
            })
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::N64
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("mpk")
                    || e.eq_ignore_ascii_case("mpk1")
                    || e.eq_ignore_ascii_case("mpk2")
                    || e.eq_ignore_ascii_case("mpk3")
                    || e.eq_ignore_ascii_case("mpk4")
            })
        {
            let ext_lc = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let slot_id = match ext_lc.as_str() {
                "mpk1" => 2,
                "mpk2" => 3,
                "mpk3" => 4,
                "mpk4" => 5,
                _ => (2u8..=5u8)
                    .find(|&s| !extra.iter().any(|&(used, _)| used == s))
                    .unwrap_or(2),
            };
            if extra.iter().any(|&(s, _)| s == slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::Dc
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("vmu")
                    || e.eq_ignore_ascii_case("vms")
                    || e.eq_ignore_ascii_case("dci")
                    || e.eq_ignore_ascii_case("vmu1")
                    || e.eq_ignore_ascii_case("vmu2")
                    || e.eq_ignore_ascii_case("vmu3")
                    || e.eq_ignore_ascii_case("vmu4")
                    || e.eq_ignore_ascii_case("vmua")
                    || e.eq_ignore_ascii_case("vmub")
                    || e.eq_ignore_ascii_case("vmuc")
                    || e.eq_ignore_ascii_case("vmud")
                    || e.eq_ignore_ascii_case("vmua1")
                    || e.eq_ignore_ascii_case("vmub1")
                    || e.eq_ignore_ascii_case("vmuc1")
                    || e.eq_ignore_ascii_case("vmud1")
                    || e.eq_ignore_ascii_case("sav")
            })
        {
            let ext_lc = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let slot_id = match ext_lc.as_str() {
                "vmu1" | "vmua" | "vmua1" => 1,
                "vmu2" | "vmub" | "vmub1" => 2,
                "vmu3" | "vmuc" | "vmuc1" => 3,
                "vmu4" | "vmud" | "vmud1" => 4,
                _ => (1u8..=4u8)
                    .find(|&s| !extra.iter().any(|&(used, _)| used == s))
                    .unwrap_or(1),
            };
            if extra.iter().any(|&(s, _)| s == slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::NeoGeo
            && wasmulator_native_engine::resolve_media_slot_for_path(SystemId::NeoGeo, &path) != 0
        {
            let slot_id =
                wasmulator_native_engine::resolve_media_slot_for_path(SystemId::NeoGeo, &path);
            if extra.iter().any(|&(s, _)| s == slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::Cps
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("eep")
                    || e.eq_ignore_ascii_case("nv")
                    || e.eq_ignore_ascii_case("nvram")
                    || e.eq_ignore_ascii_case("sav")
                    || e.eq_ignore_ascii_case("srm")
            })
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Ws
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("sav")
                    || e.eq_ignore_ascii_case("srm")
                    || e.eq_ignore_ascii_case("eep")
                    || e.eq_ignore_ascii_case("rtc")
            })
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Ngp
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("ngf")
                    || e.eq_ignore_ascii_case("sav")
                    || e.eq_ignore_ascii_case("fla")
                    || e.eq_ignore_ascii_case("srm")
            })
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Vb
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("sav") || e.eq_ignore_ascii_case("srm"))
        {
            if extra.iter().any(|&(s, _)| s == 1) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot 1 specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((1, path));
        } else if system == SystemId::Dos {
            let resolved =
                wasmulator_native_engine::resolve_media_slot_for_path(SystemId::Dos, &path);
            let slot_id = if resolved == 0 {
                let primary_is_fdd = primary.as_ref().is_some_and(|p| {
                    wasmulator_native_engine::resolve_media_slot_for_path(SystemId::Dos, p) == 0
                });
                if !primary_is_fdd && !extra.iter().any(|&(s, _)| s == 0) {
                    0
                } else {
                    1
                }
            } else {
                resolved
            };
            if slot_in_use(&primary, &extra, slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::FmTowns {
            let resolved =
                wasmulator_native_engine::resolve_media_slot_for_path(SystemId::FmTowns, &path);
            let slot_id = if resolved == 1 {
                let primary_is_fdd = primary.as_ref().is_some_and(|p| {
                    wasmulator_native_engine::resolve_media_slot_for_path(SystemId::FmTowns, p) == 1
                });
                if !primary_is_fdd && !extra.iter().any(|&(s, _)| s == 1) {
                    1
                } else {
                    2
                }
            } else {
                resolved
            };
            if slot_in_use(&primary, &extra, slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::Mcd
            && wasmulator_native_engine::resolve_media_slot_for_path(SystemId::Mcd, &path) != 0
        {
            let slot_id =
                wasmulator_native_engine::resolve_media_slot_for_path(SystemId::Mcd, &path);
            if slot_in_use(&primary, &extra, slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::C64 {
            let slot_id =
                wasmulator_native_engine::resolve_media_slot_for_path(SystemId::C64, &path);
            if slot_in_use(&primary, &extra, slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else if system == SystemId::Amiga {
            let resolved =
                wasmulator_native_engine::resolve_media_slot_for_path(SystemId::Amiga, &path);
            let slot_id = if resolved == 0 {
                let primary_is_df0 = primary.as_ref().is_some_and(|p| {
                    wasmulator_native_engine::resolve_media_slot_for_path(SystemId::Amiga, p) == 0
                });
                let mut candidate = None;
                for s in 0..4u8 {
                    if (s == 0 && primary_is_df0) || extra.iter().any(|&(used, _)| used == s) {
                        continue;
                    }
                    candidate = Some(s);
                    break;
                }
                candidate.ok_or_else(|| {
                    CliError::InvalidArgument(format!(
                        "all 4 Amiga floppy drives (DF0..DF3) already assigned (conflict with '{}')",
                        path.display()
                    ))
                })?
            } else {
                resolved
            };
            if slot_in_use(&primary, &extra, slot_id) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {slot_id} specified multiple times (conflict with '{}')",
                    path.display()
                )));
            }
            extra.push((slot_id, path));
        } else {
            return Err(CliError::InvalidArgument(format!(
                "multiple primary --media paths provided ('{}'); use '<slot>=<path>' or '--save <path>'",
                path.display()
            )));
        }
    }

    if let Some(save_path) = save {
        // On Sharp X68000 / X68030, IBM PC / MS-DOS, Fujitsu FM Towns, Commodore 64, and
        // Commodore Amiga, `--save` carries the growable/CoW overlay, EasyFlash, SRAM, or CMOS
        // path via `MachineLaunchConfig.*_save_path` so it never collides with primary media slots
        // or fails with ENOENT on newly created save files.
        if !matches!(
            system,
            SystemId::X68k | SystemId::Dos | SystemId::FmTowns | SystemId::C64 | SystemId::Amiga
        ) {
            let save_slot = if system == SystemId::Pce
                || (system == SystemId::NeoGeo
                    && wasmulator_native_engine::resolve_media_slot_for_path(
                        SystemId::NeoGeo,
                        save_path,
                    ) == 2)
                || (system == SystemId::Mcd
                    && wasmulator_native_engine::resolve_media_slot_for_path(
                        SystemId::Mcd,
                        save_path,
                    ) == 2)
                || (system == SystemId::Atari
                    && wasmulator_native_engine::resolve_media_slot_for_path(
                        SystemId::Atari,
                        save_path,
                    ) == 2)
            {
                2
            } else {
                1
            };
            if slot_in_use(&primary, &extra, save_slot) {
                return Err(CliError::InvalidArgument(format!(
                    "media slot {save_slot} specified multiple times (conflict with --save '{}')",
                    save_path.display()
                )));
            }
            extra.push((save_slot, save_path.clone()));
        }
    }

    for (slot_id, path) in
        collect_extra_media_slots_for_system(system, cart_b, floppy_a, floppy_b, cassette)?
    {
        if slot_in_use(&primary, &extra, slot_id) {
            return Err(CliError::InvalidArgument(format!(
                "media slot {slot_id} specified multiple times (conflict with '{}')",
                path.display()
            )));
        }
        extra.push((slot_id, path));
    }

    Ok((primary, extra))
}

/// Appends optional `--mc0`, `--mc1`, and `--hdd` device slots after resolving primary media's
/// slot so collisions with either `primary` or existing `extra` slots are rejected uniformly
/// across `run`, `bench`, `tui`, and `debug`.
pub fn append_optional_device_media_slots(
    system: SystemId,
    primary: Option<&Path>,
    extra: &mut Vec<(u8, PathBuf)>,
    mc0: Option<&PathBuf>,
    mc1: Option<&PathBuf>,
    hdd: Option<&PathBuf>,
) -> Result<(), CliError> {
    let primary_slot =
        primary.map(|p| wasmulator_native_engine::resolve_media_slot_for_path(system, p));
    let slot_in_use = |extra: &[(u8, PathBuf)], slot_id: u8| -> bool {
        primary_slot == Some(slot_id) || extra.iter().any(|&(s, _)| s == slot_id)
    };

    if let Some(mc0) = mc0 {
        if slot_in_use(extra, 1) {
            return Err(CliError::InvalidArgument(format!(
                "media slot 1 specified multiple times (conflict with --mc0 '{}')",
                mc0.display()
            )));
        }
        extra.push((1, mc0.clone()));
    }
    if let Some(mc1) = mc1 {
        if slot_in_use(extra, 2) {
            return Err(CliError::InvalidArgument(format!(
                "media slot 2 specified multiple times (conflict with --mc1 '{}')",
                mc1.display()
            )));
        }
        extra.push((2, mc1.clone()));
    }
    if let Some(hdd) = hdd {
        let hdd_slot = match system {
            SystemId::X68k | SystemId::Pc98 | SystemId::Dos => 2,
            SystemId::FmTowns => 3,
            SystemId::Amiga => 4,
            _ => {
                return Err(CliError::InvalidArgument(format!(
                    "--hdd '{}' is only supported for '--system x68k', '--system pc98', '--system dos', '--system fmtowns', or '--system amiga'",
                    hdd.display()
                )));
            }
        };
        if slot_in_use(extra, hdd_slot) {
            return Err(CliError::InvalidArgument(format!(
                "media slot {hdd_slot} specified multiple times (conflict with --hdd '{}')",
                hdd.display()
            )));
        }
        extra.push((hdd_slot, hdd.clone()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_subcommands_cleanly() {
        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "nes",
            "--media",
            "game.nes",
            "--frames",
            "120",
            "--dump-frame",
            "out.png",
            "--dump-audio",
            "out.wav",
            "--dump-trace",
            "out.jsonl",
            "--cheats",
            "075A:8:09",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Run(_)));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "msx",
            "--profile",
            "korean-msx2plus",
            "--region",
            "pal",
            "--bios",
            "cbios_main=main.rom",
            "--bios",
            "cbios_logo=logo.rom",
            "--cart-b",
            "scc.rom",
            "--floppy-a",
            "disk_a.dsk",
            "--floppy-b",
            "disk_b.dsk",
            "--cassette",
            "tape.cas",
            "--mapper",
            "ascii8",
            "--msx-audio",
            "--moonsound",
            "--frames",
            "60",
        ])
        .unwrap();
        let Command::Run(msx_run) = cli.command else {
            panic!("expected Run");
        };
        assert_eq!(msx_run.profile.as_deref(), Some("korean-msx2plus"));
        assert_eq!(msx_run.region.as_deref(), Some("pal"));
        assert_eq!(msx_run.mapper.as_deref(), Some("ascii8"));
        assert!(msx_run.msx_audio);
        assert!(msx_run.moonsound);
        assert!(msx_run.media.is_empty());
        assert_eq!(msx_run.cart_b, Some(PathBuf::from("scc.rom")));
        assert_eq!(msx_run.floppy_a, Some(PathBuf::from("disk_a.dsk")));
        assert_eq!(msx_run.floppy_b, Some(PathBuf::from("disk_b.dsk")));
        assert_eq!(msx_run.cassette, Some(PathBuf::from("tape.cas")));

        // SNES auto-detect (no --system), --media 1=save.srm, --firmware, and SNES video/mouse flags
        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "game.sfc",
            "--media",
            "1=save.srm",
            "--firmware",
            "snes-dsp1=dsp1.bin",
            "--region",
            "pal",
            "--snes-pseudo-hires",
            "--snes-deinterlace",
            "bob",
            "--snes-mouse-port",
            "-1",
            "--frames",
            "30",
        ])
        .unwrap();
        let Command::Run(snes_run) = cli.command else {
            panic!("expected Run");
        };
        assert!(snes_run.system.is_none());
        assert_eq!(
            resolve_system_id(snes_run.system.as_deref(), &snes_run.media, &[]).unwrap(),
            SystemId::Snes
        );
        assert!(snes_run.snes_pseudo_hires);
        assert_eq!(snes_run.snes_deinterlace.as_deref(), Some("bob"));
        assert_eq!(snes_run.snes_mouse_port, Some(-1));
        assert_eq!(snes_run.firmware, vec![String::from("snes-dsp1=dsp1.bin")]);
        let (primary, extra) = collect_all_media_slots(
            SystemId::Snes,
            &snes_run.media,
            snes_run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(primary, Some(PathBuf::from("game.sfc")));
        assert_eq!(extra, vec![(1, PathBuf::from("save.srm"))]);

        // SNES --pseudo-hires alias, --save, and .smc extension auto-detection
        let cli = Cli::try_parse_from([
            "wasmulator",
            "tui",
            "--media",
            "demo.smc",
            "--save",
            "demo.sav",
            "--pseudo-hires",
            "--snes-deinterlace",
            "weave",
            "--snes-mouse-port",
            "1",
            "--graphics",
            "halfblock",
            "--mute",
        ])
        .unwrap();
        let Command::Tui(snes_tui) = cli.command else {
            panic!("expected Tui");
        };
        assert_eq!(
            resolve_system_id(snes_tui.system.as_deref(), &snes_tui.media, &[]).unwrap(),
            SystemId::Snes
        );
        assert!(snes_tui.snes_pseudo_hires);
        assert_eq!(snes_tui.snes_deinterlace.as_deref(), Some("weave"));
        assert_eq!(snes_tui.snes_mouse_port, Some(1));
        assert_eq!(snes_tui.save, Some(PathBuf::from("demo.sav")));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "msx",
            "--profile",
            "msx2plus",
            "--region",
            "ntsc",
            "--bios",
            "cbios_main=cbios.rom",
            "--media",
            "msxdiag.rom",
            "--mapper",
            "konamiscc",
            "--msx-audio",
            "--moonsound",
            "--frames",
            "600",
            "--warmup",
            "60",
            "--json-out",
            "bench.json",
        ])
        .unwrap();
        let Command::Bench(msx_bench) = cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(msx_bench.mapper.as_deref(), Some("konamiscc"));
        assert!(msx_bench.msx_audio);
        assert!(msx_bench.moonsound);

        // SNES bench with zero --media (synthetic smoke ROM fallback)
        let cli = Cli::try_parse_from(["wasmulator", "bench", "--system", "snes"]).unwrap();
        let Command::Bench(snes_bench) = cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(snes_bench.system.as_deref(), Some("snes"));
        assert!(snes_bench.media.is_empty());

        let cli = Cli::try_parse_from([
            "wasmulator",
            "test-suite",
            "--manifest",
            "tests/suites/nes.toml",
            "--filter",
            "nestest",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::TestSuite(_)));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "compare",
            "--mode",
            "frame",
            "--actual",
            "a.png",
            "--oracle",
            "b.png",
            "--tolerance",
            "min_psnr_db=40",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Compare(_)));

        let cli =
            Cli::try_parse_from(["wasmulator", "movie", "export", "in.wmov", "out.jsonl"]).unwrap();
        assert!(matches!(cli.command, Command::Movie(_)));

        let cli = Cli::try_parse_from([
            "wasmulator",
            "debug",
            "--system",
            "msx",
            "--profile",
            "msx2",
            "--region",
            "ntsc",
            "--media",
            "game.rom",
            "--mapper",
            "linear",
            "--msx-audio",
            "--moonsound",
            "--gdb",
            "127.0.0.1:2345",
        ])
        .unwrap();
        let Command::Debug(msx_dbg) = cli.command else {
            panic!("expected Debug");
        };
        assert_eq!(msx_dbg.mapper.as_deref(), Some("linear"));
        assert!(msx_dbg.msx_audio);
        assert!(msx_dbg.moonsound);

        let cli = Cli::try_parse_from([
            "wasmulator",
            "tui",
            "--system",
            "msx",
            "--profile",
            "msx2plus",
            "--region",
            "ntsc",
            "--media",
            "game.rom",
            "--mapper",
            "gamemaster2",
            "--msx-audio",
            "--moonsound",
            "--graphics",
            "halfblock",
            "--mute",
        ])
        .unwrap();
        let Command::Tui(msx_tui) = cli.command else {
            panic!("expected Tui");
        };
        assert_eq!(msx_tui.mapper.as_deref(), Some("gamemaster2"));
        assert!(msx_tui.msx_audio);
        assert!(msx_tui.moonsound);
    }

    #[test]
    fn infers_snes_system_from_sfc_smc_fig_swc_case_insensitively() {
        for sample in [
            "game.sfc",
            "GAME.SFC",
            "game.smc",
            "GAME.SMC",
            "game.fig",
            "GAME.FIG",
            "homebrew_copier.Fig",
            "game.swc",
            "GAME.SWC",
            "homebrew_demo.Swc",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Snes),
                "expected SystemId::Snes for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Snes
            );
            assert_eq!(
                resolve_system_id(None, &[format!("0={sample}")], &[]).unwrap(),
                SystemId::Snes
            );
        }

        // Subcommands parse without `--system` and auto-resolve `.fig` and `.swc`
        let cli_fig = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "profighter.fig",
            "--save",
            "profighter.srm",
        ])
        .unwrap();
        let Command::Run(fig_run) = cli_fig.command else {
            panic!("expected Run");
        };
        assert!(fig_run.system.is_none());
        assert_eq!(
            resolve_system_id(fig_run.system.as_deref(), &fig_run.media, &[]).unwrap(),
            SystemId::Snes
        );

        let cli_swc =
            Cli::try_parse_from(["wasmulator", "debug", "--media", "WILDCARD.SWC"]).unwrap();
        let Command::Debug(swc_dbg) = cli_swc.command else {
            panic!("expected Debug");
        };
        assert!(swc_dbg.system.is_none());
        assert_eq!(
            resolve_system_id(swc_dbg.system.as_deref(), &swc_dbg.media, &[]).unwrap(),
            SystemId::Snes
        );

        // Unrecognized extension errors cleanly and mentions `.fig`/`.swc`
        assert_eq!(infer_system_from_path(Path::new("unknown.bin")), None);
        let err = resolve_system_id(None, &[String::from("unknown.bin")], &[]).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(".fig"), "error should mention .fig: {msg}");
        assert!(msg.contains(".swc"), "error should mention .swc: {msg}");
    }

    #[test]
    fn infers_nds_system_and_parses_nds_flags() {
        for sample in [
            "game.nds",
            "GAME.NDS",
            "homebrew.srl",
            "HOMEBREW.SRL",
            "demo.ids",
            "DEMO.IDS",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Nds),
                "expected SystemId::Nds for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Nds
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.nds",
            "--save",
            "demo.sav",
            "--firmware",
            "nds-bios7=bios7.bin",
            "--firmware",
            "nds-bios9=bios9.bin",
            "--firmware",
            "nds-firmware=firmware.bin",
            "--nds-3d-scale",
            "4",
            "--nds-lcd-correction",
            "--dump-gpu",
            "frame.wgp1",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(nds_run) = cli.command else {
            panic!("expected Run");
        };
        assert!(nds_run.system.is_none());
        assert_eq!(nds_run.nds_3d_scale, Some(4));
        assert!(nds_run.nds_lcd_correction);
        assert_eq!(nds_run.dump_gpu, Some(PathBuf::from("frame.wgp1")));
        let (primary, extra) = collect_all_media_slots(
            SystemId::Nds,
            &nds_run.media,
            nds_run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(primary, Some(PathBuf::from("demo.nds")));
        assert_eq!(extra, vec![(1, PathBuf::from("demo.sav"))]);

        // Out-of-range --nds-3d-scale rejected cleanly by clap
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.nds",
            "--nds-3d-scale",
            "0",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.nds",
            "--nds-3d-scale",
            "5",
        ])
        .is_err());

        // NDS bench without --media parses cleanly
        let bench_cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "nds",
            "--nds-3d-scale",
            "2",
            "--nds-lcd-correction",
        ])
        .unwrap();
        let Command::Bench(nds_bench) = bench_cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(nds_bench.system.as_deref(), Some("nds"));
        assert_eq!(nds_bench.nds_3d_scale, Some(2));
        assert!(nds_bench.nds_lcd_correction);
    }

    #[test]
    fn infers_gba_system_and_parses_gba_flags() {
        for sample in ["game.gba", "GAME.GBA", "arm.Gba"] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Gba),
                "expected SystemId::Gba for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Gba
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "arm.gba",
            "--save",
            "arm.sav",
            "--firmware",
            "gba-bios=gba_bios.bin",
            "--gba-lcd-color-correction",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(gba_run) = cli.command else {
            panic!("expected Run");
        };
        assert!(gba_run.system.is_none());
        assert!(gba_run.gba_lcd_color_correction);
        assert_eq!(
            gba_run.firmware,
            vec![String::from("gba-bios=gba_bios.bin")]
        );
        let (primary, extra) = collect_all_media_slots(
            SystemId::Gba,
            &gba_run.media,
            gba_run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(primary, Some(PathBuf::from("arm.gba")));
        assert_eq!(extra, vec![(1, PathBuf::from("arm.sav"))]);

        // Visible alias `--gba-lcd-correction` also parses cleanly on bench/debug/tui.
        let bench_cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "gba",
            "--gba-lcd-correction",
        ])
        .unwrap();
        let Command::Bench(gba_bench) = bench_cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(gba_bench.system.as_deref(), Some("gba"));
        assert!(gba_bench.gba_lcd_color_correction);
    }

    #[test]
    fn infers_gb_system_and_parses_gb_flags() {
        for sample in [
            "dmg-acid2.gb",
            "DMG-ACID2.GB",
            "cgb-acid2.gbc",
            "CGB-ACID2.GBC",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Gb),
                "expected SystemId::Gb for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Gb
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "game.gbc",
            "--save",
            "game.sav",
            "--profile",
            "cgb",
            "--firmware",
            "gbc-boot=cgb_boot.bin",
            "--gb-palette",
            "pocket-gray",
            "--no-gb-color-correction",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(gb_run) = cli.command else {
            panic!("expected Run");
        };
        assert!(gb_run.system.is_none());
        assert_eq!(gb_run.profile.as_deref(), Some("cgb"));
        assert_eq!(gb_run.gb_palette.as_deref(), Some("pocket-gray"));
        assert_eq!(
            resolve_gb_color_correction(gb_run.gb_color_correction, gb_run.no_gb_color_correction),
            Some(false)
        );
        assert_eq!(gb_run.firmware, vec![String::from("gbc-boot=cgb_boot.bin")]);
        let (primary, extra) = collect_all_media_slots(
            SystemId::Gb,
            &gb_run.media,
            gb_run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(primary, Some(PathBuf::from("game.gbc")));
        assert_eq!(extra, vec![(1, PathBuf::from("game.sav"))]);

        // `--gb-color-correction=false` and `--dmg-palette` alias parse cleanly on bench
        let bench_cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "gb",
            "--dmg-palette",
            "grayscale",
            "--gb-color-correction=false",
        ])
        .unwrap();
        let Command::Bench(gb_bench) = bench_cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(gb_bench.system.as_deref(), Some("gb"));
        assert_eq!(gb_bench.gb_palette.as_deref(), Some("grayscale"));
        assert_eq!(
            resolve_gb_color_correction(
                gb_bench.gb_color_correction,
                gb_bench.no_gb_color_correction
            ),
            Some(false)
        );
    }

    #[test]
    fn parses_gba_gb_psx_and_pce_system_ids_and_rejects_reserved_slugs() {
        assert_eq!(parse_system_id("gba").unwrap(), SystemId::Gba);
        assert_eq!(parse_system_id("GBA").unwrap(), SystemId::Gba);
        assert_eq!(parse_system_id("gb").unwrap(), SystemId::Gb);
        assert_eq!(parse_system_id("GB").unwrap(), SystemId::Gb);
        assert_eq!(parse_system_id("psx").unwrap(), SystemId::Psx);
        assert_eq!(parse_system_id("PSX").unwrap(), SystemId::Psx);
        assert_eq!(parse_system_id("pce").unwrap(), SystemId::Pce);
        assert_eq!(parse_system_id("PCE").unwrap(), SystemId::Pce);
        assert_eq!(parse_system_id("md").unwrap(), SystemId::Md);
        assert_eq!(parse_system_id("MD").unwrap(), SystemId::Md);
        assert_eq!(parse_system_id("sms").unwrap(), SystemId::Sms);
        assert_eq!(parse_system_id("SMS").unwrap(), SystemId::Sms);
        assert_eq!(parse_system_id("x68k").unwrap(), SystemId::X68k);
        assert_eq!(parse_system_id("X68K").unwrap(), SystemId::X68k);
        assert_eq!(parse_system_id("pc98").unwrap(), SystemId::Pc98);
        assert_eq!(parse_system_id("PC98").unwrap(), SystemId::Pc98);
        assert_eq!(parse_system_id("n64").unwrap(), SystemId::N64);
        assert_eq!(parse_system_id("N64").unwrap(), SystemId::N64);
        assert_eq!(parse_system_id("dc").unwrap(), SystemId::Dc);
        assert_eq!(parse_system_id("DC").unwrap(), SystemId::Dc);
        assert_eq!(parse_system_id("saturn").unwrap(), SystemId::Saturn);
        assert_eq!(parse_system_id("SATURN").unwrap(), SystemId::Saturn);
        assert_eq!(parse_system_id("32x").unwrap(), SystemId::Sega32x);
        assert_eq!(parse_system_id("32X").unwrap(), SystemId::Sega32x);
        assert_eq!(parse_system_id("neogeo").unwrap(), SystemId::NeoGeo);
        assert_eq!(parse_system_id("NEOGEO").unwrap(), SystemId::NeoGeo);
        assert_eq!(parse_system_id("cps").unwrap(), SystemId::Cps);
        assert_eq!(parse_system_id("CPS").unwrap(), SystemId::Cps);
        assert_eq!(parse_system_id("ws").unwrap(), SystemId::Ws);
        assert_eq!(parse_system_id("WS").unwrap(), SystemId::Ws);
        assert_eq!(parse_system_id("ngp").unwrap(), SystemId::Ngp);
        assert_eq!(parse_system_id("NGP").unwrap(), SystemId::Ngp);
        assert_eq!(parse_system_id("vb").unwrap(), SystemId::Vb);
        assert_eq!(parse_system_id("VB").unwrap(), SystemId::Vb);
        assert_eq!(parse_system_id("dos").unwrap(), SystemId::Dos);
        assert_eq!(parse_system_id("DOS").unwrap(), SystemId::Dos);
        assert_eq!(parse_system_id("fmtowns").unwrap(), SystemId::FmTowns);
        assert_eq!(parse_system_id("FMTOWNS").unwrap(), SystemId::FmTowns);
        assert_eq!(parse_system_id("mcd").unwrap(), SystemId::Mcd);
        assert_eq!(parse_system_id("MCD").unwrap(), SystemId::Mcd);
        assert_eq!(parse_system_id("c64").unwrap(), SystemId::C64);
        assert_eq!(parse_system_id("C64").unwrap(), SystemId::C64);
        assert_eq!(parse_system_id("amiga").unwrap(), SystemId::Amiga);
        assert_eq!(parse_system_id("AMIGA").unwrap(), SystemId::Amiga);
        assert_eq!(parse_system_id("coleco").unwrap(), SystemId::Coleco);
        assert_eq!(parse_system_id("COLECO").unwrap(), SystemId::Coleco);
        assert_eq!(parse_system_id("atari").unwrap(), SystemId::Atari);
        assert_eq!(parse_system_id("ATARI").unwrap(), SystemId::Atari);
        assert_eq!(parse_system_id("lynx").unwrap(), SystemId::Lynx);
        assert_eq!(parse_system_id("LYNX").unwrap(), SystemId::Lynx);
        let err = parse_system_id("unknown-sys").unwrap_err().to_string();
        assert!(err.contains("gba"), "error should list gba: {err}");
        assert!(err.contains("gb"), "error should list gb: {err}");
        assert!(err.contains("psx"), "error should list psx: {err}");
        assert!(err.contains("pce"), "error should list pce: {err}");
        assert!(err.contains("md"), "error should list md: {err}");
        assert!(err.contains("32x"), "error should list 32x: {err}");
        assert!(err.contains("sms"), "error should list sms: {err}");
        assert!(err.contains("x68k"), "error should list x68k: {err}");
        assert!(err.contains("pc98"), "error should list pc98: {err}");
        assert!(err.contains("n64"), "error should list n64: {err}");
        assert!(err.contains("dc"), "error should list dc: {err}");
        assert!(err.contains("saturn"), "error should list saturn: {err}");
        assert!(err.contains("neogeo"), "error should list neogeo: {err}");
        assert!(err.contains("cps"), "error should list cps: {err}");
        assert!(err.contains("ws"), "error should list ws: {err}");
        assert!(err.contains("ngp"), "error should list ngp: {err}");
        assert!(err.contains("vb"), "error should list vb: {err}");
        assert!(err.contains("dos"), "error should list dos: {err}");
        assert!(err.contains("fmtowns"), "error should list fmtowns: {err}");
        assert!(err.contains("mcd"), "error should list mcd: {err}");
        assert!(err.contains("c64"), "error should list c64: {err}");
        assert!(err.contains("amiga"), "error should list amiga: {err}");
        assert!(err.contains("coleco"), "error should list coleco: {err}");
        assert!(err.contains("atari"), "error should list atari: {err}");
        assert!(err.contains("lynx"), "error should list lynx: {err}");
    }

    #[test]
    fn infers_pce_system_and_parses_pce_flags() {
        for sample in ["game.pce", "GAME.PCE", "sg_demo.sgx", "SG_DEMO.SGX"] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Pce),
                "expected SystemId::Pce for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Pce
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "game.pce",
            "--save",
            "bram.brm",
            "--profile",
            "supergrafx",
            "--firmware",
            "pce-syscard=syscard3.pce",
            "--pce-color-space",
            "composite",
            "--no-pce-sprite-limit",
            "--pce-pad-mode",
            "6-button",
            "--pce-turbo-i",
            "--pce-turbo-ii",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(pce_run) = cli.command else {
            panic!("expected Run");
        };
        assert!(pce_run.system.is_none());
        assert_eq!(pce_run.profile.as_deref(), Some("supergrafx"));
        assert_eq!(pce_run.pce_color_space.as_deref(), Some("composite"));
        assert_eq!(
            resolve_bool_override(pce_run.pce_sprite_limit, pce_run.no_pce_sprite_limit),
            Some(false)
        );
        assert_eq!(pce_run.pce_pad_mode.as_deref(), Some("6-button"));
        assert!(pce_run.pce_turbo_i);
        assert!(pce_run.pce_turbo_ii);
        assert_eq!(
            pce_run.firmware,
            vec![String::from("pce-syscard=syscard3.pce")]
        );
        let (primary, extra) = collect_all_media_slots(
            SystemId::Pce,
            &pce_run.media,
            pce_run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(primary, Some(PathBuf::from("game.pce")));
        // PCE BRAM `--save` routes to Slot 2!
        assert_eq!(extra, vec![(2, PathBuf::from("bram.brm"))]);

        // HuCard + CD-ROM² disc + BRAM multi-slot routing
        let (p2, e2) = collect_all_media_slots(
            SystemId::Pce,
            &[
                String::from("hucard.pce"),
                String::from("disc.cue"),
                String::from("save.brm"),
            ],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(p2, Some(PathBuf::from("hucard.pce")));
        assert_eq!(
            e2,
            vec![
                (1, PathBuf::from("disc.cue")),
                (2, PathBuf::from("save.brm"))
            ]
        );

        // PCE bench, debug, and tui parse flags cleanly
        let bench_cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "pce",
            "--profile",
            "arcade-card",
            "--pce-color-space",
            "rgb",
            "--pce-sprite-limit=false",
            "--pce-pad-mode",
            "6-button",
        ])
        .unwrap();
        let Command::Bench(pce_bench) = bench_cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(pce_bench.system.as_deref(), Some("pce"));
        assert_eq!(pce_bench.profile.as_deref(), Some("arcade-card"));
        assert_eq!(pce_bench.pce_color_space.as_deref(), Some("rgb"));
        assert_eq!(pce_bench.pce_sprite_limit, Some(false));
        assert_eq!(pce_bench.pce_pad_mode.as_deref(), Some("6-button"));
    }

    #[test]
    fn infers_psp_system_and_parses_psp_flags() {
        for sample in [
            "game.iso",
            "GAME.ISO",
            "compressed.cso",
            "COMPRESSED.CSO",
            "EBOOT.PBP",
            "homebrew.pbp",
            "smoke.elf",
            "SMOKE.ELF",
            "module.prx",
            "MODULE.PRX",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Psp),
                "expected SystemId::Psp for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Psp
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.iso",
            "--save",
            "ms0.img",
            "--firmware",
            "psp-font=open.pgf",
            "--psp-3d-scale",
            "4",
            "--psp-wasm-jit",
            "--psp-lcd-correction",
            "--dump-gpu",
            "frame.wgp1",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(psp_run) = cli.command else {
            panic!("expected Run");
        };
        assert!(psp_run.system.is_none());
        assert_eq!(psp_run.psp_3d_scale, Some(4));
        assert!(psp_run.psp_wasm_jit);
        assert!(psp_run.psp_lcd_correction);
        assert_eq!(psp_run.dump_gpu, Some(PathBuf::from("frame.wgp1")));
        let (primary, extra) = collect_all_media_slots(
            SystemId::Psp,
            &psp_run.media,
            psp_run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(primary, Some(PathBuf::from("demo.iso")));
        assert_eq!(extra, vec![(1, PathBuf::from("ms0.img"))]);

        // Secondary bare .ms0 / .sav / 1=<path> routes to PSP slot 1
        let (p2, e2) = collect_all_media_slots(
            SystemId::Psp,
            &[String::from("demo.pbp"), String::from("stick.ms0")],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(p2, Some(PathBuf::from("demo.pbp")));
        assert_eq!(e2, vec![(1, PathBuf::from("stick.ms0"))]);

        // Out-of-range --psp-3d-scale rejected cleanly by clap
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.elf",
            "--psp-3d-scale",
            "0",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.elf",
            "--psp-3d-scale",
            "5",
        ])
        .is_err());

        // PSP bench, debug, and tui parse PSP flags cleanly without --media
        let bench_cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "psp",
            "--psp-3d-scale",
            "2",
            "--psp-wasm-jit",
        ])
        .unwrap();
        let Command::Bench(psp_bench) = bench_cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(psp_bench.system.as_deref(), Some("psp"));
        assert_eq!(psp_bench.psp_3d_scale, Some(2));
        assert!(psp_bench.psp_wasm_jit);

        let dbg_cli = Cli::try_parse_from([
            "wasmulator",
            "debug",
            "--system",
            "psp",
            "--psp-3d-scale",
            "3",
            "--psp-wasm-jit",
            "--gdb",
            "127.0.0.1:2345",
        ])
        .unwrap();
        let Command::Debug(psp_dbg) = dbg_cli.command else {
            panic!("expected Debug");
        };
        assert_eq!(psp_dbg.psp_3d_scale, Some(3));
        assert!(psp_dbg.psp_wasm_jit);

        let tui_cli = Cli::try_parse_from([
            "wasmulator",
            "tui",
            "--system",
            "psp",
            "--psp-3d-scale",
            "2",
            "--psp-wasm-jit",
            "--mute",
        ])
        .unwrap();
        let Command::Tui(psp_tui) = tui_cli.command else {
            panic!("expected Tui");
        };
        assert_eq!(psp_tui.psp_3d_scale, Some(2));
        assert!(psp_tui.psp_wasm_jit);
    }

    #[test]
    fn infers_psx_system_and_parses_psx_flags() {
        for sample in [
            "game.cue",
            "GAME.CUE",
            "disc.chd",
            "DISC.CHD",
            "demo.psexe",
            "DEMO.PSEXE",
            "homebrew.psx",
            "HOMEBREW.PSX",
            "multidisc.m3u",
            "MULTIDISC.M3U",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Psx),
                "expected SystemId::Psx for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Psx
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "disc.chd",
            "--mc0",
            "card0.mcr",
            "--mc1",
            "card1.mcr",
            "--firmware",
            "psx-bios=scph.bin",
            "--psx-scale",
            "4",
            "--no-psx-pgxp",
            "--no-psx-dither",
            "--psx-controller",
            "digital",
            "--dump-gpu",
            "frame.wgp1",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(psx_run) = cli.command else {
            panic!("expected Run");
        };
        assert!(psx_run.system.is_none());
        assert_eq!(psx_run.psx_scale, Some(4));
        assert_eq!(
            resolve_bool_override(psx_run.psx_pgxp, psx_run.no_psx_pgxp),
            Some(false)
        );
        assert_eq!(
            resolve_bool_override(psx_run.psx_dither, psx_run.no_psx_dither),
            Some(false)
        );
        assert_eq!(psx_run.psx_controller.as_deref(), Some("digital"));
        assert_eq!(psx_run.mc0, Some(PathBuf::from("card0.mcr")));
        assert_eq!(psx_run.mc1, Some(PathBuf::from("card1.mcr")));

        // Out-of-range --psx-scale rejected cleanly by clap
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "disc.chd",
            "--psx-scale",
            "0",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "disc.chd",
            "--psx-scale",
            "5",
        ])
        .is_err());

        // Secondary .mcr / .mc1 auto-routing in collect_all_media_slots
        let (p, e) = collect_all_media_slots(
            SystemId::Psx,
            &[
                String::from("disc.cue"),
                String::from("slot1.mcr"),
                String::from("slot2.mc1"),
            ],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(p, Some(PathBuf::from("disc.cue")));
        assert_eq!(
            e,
            vec![
                (1, PathBuf::from("slot1.mcr")),
                (2, PathBuf::from("slot2.mc1"))
            ]
        );

        // PSX bench, debug, and tui parse flags cleanly without --media
        let bench_cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "psx",
            "--psx-scale",
            "2",
            "--psx-pgxp",
            "--psx-dither=false",
            "--psx-controller",
            "dualshock",
        ])
        .unwrap();
        let Command::Bench(psx_bench) = bench_cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(psx_bench.system.as_deref(), Some("psx"));
        assert_eq!(psx_bench.psx_scale, Some(2));
        assert_eq!(psx_bench.psx_pgxp, Some(true));
        assert_eq!(psx_bench.psx_dither, Some(false));
        assert_eq!(psx_bench.psx_controller.as_deref(), Some("dualshock"));
    }

    #[test]
    fn infers_pc88_system_and_parses_pc88_flags_and_media_slots() {
        assert_eq!(parse_system_id("pc88").unwrap(), SystemId::Pc88);
        assert_eq!(parse_system_id("PC88").unwrap(), SystemId::Pc88);

        for sample in [
            "game.d88",
            "GAME.D88",
            "disk.d77",
            "DISK.D77",
            "tape.t88",
            "TAPE.T88",
            "basic.cmt",
            "BASIC.CMT",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Pc88),
                "expected SystemId::Pc88 for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Pc88
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "disk1.d88",
            "--media",
            "1=disk2.d88",
            "--cassette",
            "tape.t88",
            "--profile",
            "pc8801ma",
            "--pc88-mode",
            "v1h",
            "--pc88-scanlines",
            "--firmware",
            "pc88-n88=n88.rom",
            "--firmware",
            "pc88-disk=disk.rom",
            "--firmware",
            "pc88-kanji=kanji.rom",
            "--frames",
            "30",
        ])
        .unwrap();
        let Command::Run(pc88_run) = cli.command else {
            panic!("expected Run");
        };
        assert!(pc88_run.system.is_none());
        assert_eq!(pc88_run.profile.as_deref(), Some("pc8801ma"));
        assert_eq!(pc88_run.pc88_mode.as_deref(), Some("v1h"));
        assert!(pc88_run.pc88_scanlines);
        let (primary, extra) = collect_all_media_slots(
            SystemId::Pc88,
            &pc88_run.media,
            pc88_run.save.as_ref(),
            pc88_run.cart_b.as_ref(),
            pc88_run.floppy_a.as_ref(),
            pc88_run.floppy_b.as_ref(),
            pc88_run.cassette.as_ref(),
        )
        .unwrap();
        assert_eq!(primary, Some(PathBuf::from("disk1.d88")));
        assert_eq!(
            extra,
            vec![
                (1, PathBuf::from("disk2.d88")),
                (2, PathBuf::from("tape.t88")),
            ]
        );

        // PC-88 named flags `--floppy-a` -> slot 0, `--floppy-b` -> slot 1, `--cassette` -> slot 2
        // while MSX preserves `2/3/4`!
        let (p_named, e_named) = collect_all_media_slots(
            SystemId::Pc88,
            &[],
            None,
            None,
            Some(&PathBuf::from("drv1.d88")),
            Some(&PathBuf::from("drv2.d77")),
            Some(&PathBuf::from("tape.cmt")),
        )
        .unwrap();
        assert_eq!(p_named, None);
        assert_eq!(
            e_named,
            vec![
                (0, PathBuf::from("drv1.d88")),
                (1, PathBuf::from("drv2.d77")),
                (2, PathBuf::from("tape.cmt")),
            ]
        );

        let (_, e_msx) = collect_all_media_slots(
            SystemId::Msx,
            &[],
            None,
            Some(&PathBuf::from("cart_b.rom")),
            Some(&PathBuf::from("a.dsk")),
            Some(&PathBuf::from("b.dsk")),
            Some(&PathBuf::from("c.cas")),
        )
        .unwrap();
        assert_eq!(
            e_msx,
            vec![
                (1, PathBuf::from("cart_b.rom")),
                (2, PathBuf::from("a.dsk")),
                (3, PathBuf::from("b.dsk")),
                (4, PathBuf::from("c.cas")),
            ]
        );

        // PC-88 bench, debug, and tui parse flags cleanly without --media
        let bench_cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "pc88",
            "--profile",
            "mk2sr",
            "--pc88-mode",
            "v2",
            "--pc88-scanlines",
        ])
        .unwrap();
        let Command::Bench(pc88_bench) = bench_cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(pc88_bench.system.as_deref(), Some("pc88"));
        assert_eq!(pc88_bench.profile.as_deref(), Some("mk2sr"));
        assert_eq!(pc88_bench.pc88_mode.as_deref(), Some("v2"));
        assert!(pc88_bench.pc88_scanlines);

        let dbg_cli = Cli::try_parse_from([
            "wasmulator",
            "debug",
            "--system",
            "pc88",
            "--profile",
            "ma",
            "--pc88-mode",
            "n",
            "--gdb",
            "127.0.0.1:2345",
        ])
        .unwrap();
        let Command::Debug(pc88_dbg) = dbg_cli.command else {
            panic!("expected Debug");
        };
        assert_eq!(pc88_dbg.profile.as_deref(), Some("ma"));
        assert_eq!(pc88_dbg.pc88_mode.as_deref(), Some("n"));

        let tui_cli = Cli::try_parse_from([
            "wasmulator",
            "tui",
            "--system",
            "pc88",
            "--profile",
            "pc8801mk2sr",
            "--pc88-mode",
            "v1s",
            "--pc88-scanlines",
            "--mute",
        ])
        .unwrap();
        let Command::Tui(pc88_tui) = tui_cli.command else {
            panic!("expected Tui");
        };
        assert_eq!(pc88_tui.profile.as_deref(), Some("pc8801mk2sr"));
        assert_eq!(pc88_tui.pc88_mode.as_deref(), Some("v1s"));
        assert!(pc88_tui.pc88_scanlines);
    }

    #[test]
    fn infers_md_and_sms_systems_and_parses_flags() {
        for sample in [
            "sonic.md",
            "SONIC.MD",
            "genesis.gen",
            "GENESIS.GEN",
            "copier.smd",
            "COPIER.SMD",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Md),
                "expected SystemId::Md for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Md
            );
        }

        for sample in [
            "alex.sms",
            "ALEX.SMS",
            "portable.gg",
            "PORTABLE.GG",
            "classic.sg",
            "CLASSIC.SG",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Sms),
                "expected SystemId::Sms for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Sms
            );
        }

        let md_cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "game.md",
            "--save",
            "game.srm",
            "--region",
            "pal",
            "--md-pad-mode",
            "3-button",
            "--md-deinterlace",
            "bob",
            "--md-composite-blend",
            "--no-md-sprite-limit",
            "--no-md-ym2612-ladder",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(md_run) = md_cli.command else {
            panic!("expected Run");
        };
        assert!(md_run.system.is_none());
        assert_eq!(md_run.md_pad_mode.as_deref(), Some("3-button"));
        assert_eq!(md_run.md_deinterlace.as_deref(), Some("bob"));
        assert!(md_run.md_composite_blend);
        assert_eq!(
            resolve_bool_override(md_run.md_sprite_limit, md_run.no_md_sprite_limit),
            Some(false)
        );
        assert_eq!(
            resolve_bool_override(md_run.md_ym2612_ladder, md_run.no_md_ym2612_ladder),
            Some(false)
        );
        let (p_md, e_md) = collect_all_media_slots(
            SystemId::Md,
            &md_run.media,
            md_run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(p_md, Some(PathBuf::from("game.md")));
        assert_eq!(e_md, vec![(1, PathBuf::from("game.srm"))]);

        let sms_cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.gg",
            "--media",
            "save.eep",
            "--profile",
            "game-gear",
            "--firmware",
            "gg-bios=gg.bin",
            "--sms-fm-mode",
            "on",
            "--no-sms-sprite-limit",
            "--no-gg-lcd-correction",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(sms_run) = sms_cli.command else {
            panic!("expected Run");
        };
        assert!(sms_run.system.is_none());
        assert_eq!(sms_run.profile.as_deref(), Some("game-gear"));
        assert_eq!(sms_run.sms_fm_mode.as_deref(), Some("on"));
        assert_eq!(
            resolve_bool_override(sms_run.sms_sprite_limit, sms_run.no_sms_sprite_limit),
            Some(false)
        );
        assert_eq!(
            resolve_bool_override(sms_run.sms_gg_lcd_cc, sms_run.no_sms_gg_lcd_cc),
            Some(false)
        );
        let (p_sms, e_sms) = collect_all_media_slots(
            SystemId::Sms,
            &sms_run.media,
            sms_run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(p_sms, Some(PathBuf::from("demo.gg")));
        assert_eq!(e_sms, vec![(1, PathBuf::from("save.eep"))]);
    }

    #[test]
    fn infers_x68k_system_and_parses_x68k_flags_and_slots() {
        for sample in [
            "disk0.xdf",
            "DISK0.XDF",
            "game.dim",
            "GAME.DIM",
            "drive.hdf",
            "DRIVE.HDF",
            "scsi0.hds",
            "SCSI0.HDS",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::X68k),
                "expected SystemId::X68k for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::X68k
            );
        }

        let x68k_cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "disk0.xdf",
            "--disk2",
            "disk1.dim",
            "--hdd",
            "drive0.hdf",
            "--save",
            "drive0.wcov",
            "--profile",
            "x68030",
            "--x68k-ram-mb",
            "12",
            "--no-x68k-gvram",
            "--x68k-extended-sprites",
            "--firmware",
            "x68k-ipl=iplrom.dat",
            "--firmware",
            "x68k-cgrom=cgrom.dat",
            "--firmware",
            "x68k-scsi=scsiinrom.dat",
        ])
        .unwrap();
        let Command::Run(x68k_run) = x68k_cli.command else {
            panic!("expected Run");
        };
        assert!(x68k_run.system.is_none());
        assert_eq!(x68k_run.profile.as_deref(), Some("x68030"));
        assert_eq!(x68k_run.x68k_ram_mb, Some(12));
        assert_eq!(
            resolve_bool_override(x68k_run.x68k_gvram, x68k_run.no_x68k_gvram),
            Some(false)
        );
        assert!(x68k_run.x68k_extended_sprites);
        assert_eq!(x68k_run.floppy_b, Some(PathBuf::from("disk1.dim")));
        assert_eq!(x68k_run.hdd, Some(PathBuf::from("drive0.hdf")));
        assert_eq!(x68k_run.save, Some(PathBuf::from("drive0.wcov")));

        // `--save` does NOT collide with FDD1 (slot 1) on SystemId::X68k
        let (p_x68k, e_x68k) = collect_all_media_slots(
            SystemId::X68k,
            &x68k_run.media,
            x68k_run.save.as_ref(),
            None,
            None,
            x68k_run.floppy_b.as_ref(),
            None,
        )
        .unwrap();
        assert_eq!(p_x68k, Some(PathBuf::from("disk0.xdf")));
        assert_eq!(e_x68k, vec![(1, PathBuf::from("disk1.dim"))]);

        // Out-of-range --x68k-ram-mb rejected cleanly by clap
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "x68k",
            "--x68k-ram-mb",
            "1",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "x68k",
            "--x68k-ram-mb",
            "16",
        ])
        .is_err());
    }

    #[test]
    fn infers_pc98_system_keeps_d88_on_pc88_and_parses_pc98_flags() {
        assert_eq!(parse_system_id("pc98").unwrap(), SystemId::Pc98);
        assert_eq!(parse_system_id("PC98").unwrap(), SystemId::Pc98);

        for sample in [
            "boot.fdi",
            "BOOT.FDI",
            "game.d98",
            "GAME.D98",
            "disk.hdm",
            "DISK.HDM",
            "game.nfd",
            "GAME.NFD",
            "drive.hdi",
            "DRIVE.HDI",
            "drive.nhd",
            "DRIVE.NHD",
            "drive.thd",
            "DRIVE.THD",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Pc98),
                "expected SystemId::Pc98 for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Pc98
            );
        }

        // `.d88` stays on PC-88 unless `--system pc98` is passed explicitly!
        assert_eq!(
            infer_system_from_path(Path::new("disk.d88")),
            Some(SystemId::Pc88)
        );
        assert_eq!(
            resolve_system_id(None, &[String::from("disk.d88")], &[]).unwrap(),
            SystemId::Pc88
        );
        assert_eq!(
            resolve_system_id(Some("pc98"), &[String::from("disk.d88")], &[]).unwrap(),
            SystemId::Pc98
        );

        let pc98_cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "fdd0.fdi",
            "--floppy-b",
            "fdd1.d88",
            "--hdd",
            "drive.hdi",
            "--pc98-profile",
            "pc9801vx",
            "--pc98-sound",
            "86",
            "--pc98-scanlines",
            "--pc98-disk-index",
            "1",
            "--pc98-disk2-index",
            "2",
            "--firmware",
            "pc98-bios=bios.rom",
            "--firmware",
            "pc98-font=font.rom",
            "--firmware",
            "pc98-sound=sound.rom",
            "--firmware",
            "pc98-itf=itf.rom",
            "--frames",
            "30",
        ])
        .unwrap();
        let Command::Run(pc98_run) = pc98_cli.command else {
            panic!("expected Run");
        };
        assert!(pc98_run.system.is_none());
        assert_eq!(pc98_run.pc98_profile.as_deref(), Some("pc9801vx"));
        assert_eq!(pc98_run.pc98_sound.as_deref(), Some("86"));
        assert!(pc98_run.pc98_scanlines);
        assert_eq!(pc98_run.pc98_disk_index, Some(1));
        assert_eq!(pc98_run.pc98_disk2_index, Some(2));
        assert_eq!(pc98_run.hdd, Some(PathBuf::from("drive.hdi")));
        let (p_98, e_98) = collect_all_media_slots(
            SystemId::Pc98,
            &pc98_run.media,
            pc98_run.save.as_ref(),
            pc98_run.cart_b.as_ref(),
            pc98_run.floppy_a.as_ref(),
            pc98_run.floppy_b.as_ref(),
            pc98_run.cassette.as_ref(),
        )
        .unwrap();
        assert_eq!(p_98, Some(PathBuf::from("fdd0.fdi")));
        assert_eq!(e_98, vec![(1, PathBuf::from("fdd1.d88"))]);

        // Standalone `--hdd` infers PC-98 without `--system`
        assert_eq!(
            resolve_system_id(None, &[], &[Some(&PathBuf::from("pc98-hdd-boot.hdi"))]).unwrap(),
            SystemId::Pc98
        );

        // `--rom` alias works on `bench`
        let bench_cli = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "pc98",
            "--rom",
            "test.fdi",
            "--pc98-profile",
            "pc9821",
            "--pc98-sound",
            "86-cs4231",
            "--frames",
            "300",
        ])
        .unwrap();
        let Command::Bench(pc98_bench) = bench_cli.command else {
            panic!("expected Bench");
        };
        assert_eq!(pc98_bench.media, vec![String::from("test.fdi")]);
        assert_eq!(pc98_bench.pc98_profile.as_deref(), Some("pc9821"));
        assert_eq!(pc98_bench.pc98_sound.as_deref(), Some("86-cs4231"));
        assert_eq!(pc98_bench.frames, 300);
    }

    #[test]
    fn parses_serve_subcommand_and_native_jit_flags() {
        // Default `wasmulator serve`
        let cli = Cli::try_parse_from(["wasmulator", "serve"]).unwrap();
        let Command::Serve(b) = cli.command else {
            panic!("expected Serve");
        };
        assert_eq!(b.port, DEFAULT_SERVER_PORT);
        assert!(b.roms_dir.is_none());
        assert!(b.saves_dir.is_none());
        assert!(b.firmware_dir.is_none());
        assert!(b.serve_web.is_none());
        assert!(b.allow_origin.is_empty());
        assert!(!b.allow_lan);
        assert_eq!(b.rewind_mb, DEFAULT_SERVER_REWIND_MB);
        assert!(!b.no_native_jit);
        assert!(!b.print_ready_json);

        // Bare `--serve-web` followed by other flags defaults to `apps/web/dist`
        let cli_bare = Cli::try_parse_from([
            "wasmulator",
            "serve",
            "--serve-web",
            "--roms-dir",
            "/tmp/roms",
            "--saves-dir",
            "/tmp/saves",
            "--firmware-dir",
            "/tmp/fw",
            "--port",
            "0",
            "--allow-origin",
            "https://a.example",
            "--allow-origin",
            "https://b.example",
            "--allow-lan",
            "--rewind-mb",
            "512",
            "--no-native-jit",
            "--print-ready-json",
        ])
        .unwrap();
        let Command::Serve(b2) = cli_bare.command else {
            panic!("expected Serve");
        };
        assert_eq!(b2.port, 0);
        assert_eq!(b2.serve_web, Some(PathBuf::from(DEFAULT_SERVE_WEB_DIR)));
        assert_eq!(b2.roms_dir, Some(PathBuf::from("/tmp/roms")));
        assert_eq!(b2.saves_dir, Some(PathBuf::from("/tmp/saves")));
        assert_eq!(b2.firmware_dir, Some(PathBuf::from("/tmp/fw")));
        assert_eq!(
            b2.allow_origin,
            vec![
                String::from("https://a.example"),
                String::from("https://b.example")
            ]
        );
        assert!(b2.allow_lan);
        assert_eq!(b2.rewind_mb, 512);
        assert!(b2.no_native_jit);
        assert!(b2.print_ready_json);

        // Explicit `--serve-web <dir>` and `--serve-web=<dir>`
        let cli_dir =
            Cli::try_parse_from(["wasmulator", "serve", "--serve-web", "/tmp/custom_web"]).unwrap();
        let Command::Serve(b3) = cli_dir.command else {
            panic!("expected Serve");
        };
        assert_eq!(b3.serve_web, Some(PathBuf::from("/tmp/custom_web")));

        // Out-of-range `--rewind-mb` rejected cleanly by clap
        assert!(Cli::try_parse_from(["wasmulator", "serve", "--rewind-mb", "32"]).is_err());
        assert!(Cli::try_parse_from(["wasmulator", "serve", "--rewind-mb", "1024"]).is_err());

        // `--native-jit` on `run`, `bench`, `debug`, and `tui` (and conflict with `--psp-wasm-jit`)
        let run_jit = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "psp",
            "--native-jit",
            "--frames",
            "10",
        ])
        .unwrap();
        let Command::Run(r) = run_jit.command else {
            panic!("expected Run");
        };
        assert!(r.native_jit);
        assert!(!r.psp_wasm_jit);

        let bench_jit = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "psp",
            "--native-jit",
            "--frames",
            "30",
        ])
        .unwrap();
        let Command::Bench(bn) = bench_jit.command else {
            panic!("expected Bench");
        };
        assert!(bn.native_jit);
        assert!(!bn.no_native_jit);

        for sys in ["saturn", "32x", "dc", "n64", "psp"] {
            let bench_no_jit = Cli::try_parse_from([
                "wasmulator",
                "bench",
                "--system",
                sys,
                "--no-native-jit",
                "--frames",
                "30",
            ])
            .unwrap();
            let Command::Bench(bn_ir) = bench_no_jit.command else {
                panic!("expected Bench");
            };
            assert!(bn_ir.no_native_jit);
            assert!(!bn_ir.native_jit);
        }

        assert!(Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "saturn",
            "--native-jit",
            "--no-native-jit",
        ])
        .is_err());

        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "psp",
            "--native-jit",
            "--psp-wasm-jit",
        ])
        .is_err());
    }

    #[test]
    fn parses_n64_extensions_and_runtime_flags() {
        assert_eq!(parse_system_id("n64").unwrap(), SystemId::N64);
        assert_eq!(parse_system_id("N64").unwrap(), SystemId::N64);

        for sample in [
            "homebrew.z64",
            "homebrew.v64",
            "homebrew.n64",
            "DEMO.Z64",
            "DEMO.V64",
            "DEMO.N64",
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::N64),
                "expected SystemId::N64 for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::N64
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.z64",
            "--media",
            "game.eep",
            "--media",
            "p1.mpk",
            "--region",
            "pal",
            "--n64-scale",
            "2",
            "--n64-rsp",
            "hle",
            "--n64-rdp",
            "hle",
            "--no-n64-expansion-pak",
            "--no-n64-vi-aa-divot",
            "--no-n64-vi-gamma",
            "--n64-widescreen",
            "--n64-pak",
            "rumble",
            "--native-jit",
            "--frames",
            "30",
        ])
        .unwrap();
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        assert_eq!(
            resolve_system_id(run.system.as_deref(), &run.media, &[]).unwrap(),
            SystemId::N64
        );
        let (primary, extra) = collect_all_media_slots(
            SystemId::N64,
            &run.media,
            run.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(primary, Some(PathBuf::from("demo.z64")));
        assert_eq!(
            extra,
            vec![(1, PathBuf::from("game.eep")), (2, PathBuf::from("p1.mpk")),]
        );
        assert_eq!(run.n64_scale, Some(2));
        assert_eq!(run.n64_rsp.as_deref(), Some("hle"));
        assert_eq!(run.n64_rdp.as_deref(), Some("hle"));
        assert!(run.no_n64_expansion_pak);
        assert!(run.no_n64_vi_aa_divot);
        assert!(run.no_n64_vi_gamma);
        assert!(run.n64_widescreen);
        assert_eq!(run.n64_pak, vec![String::from("rumble")]);
        assert!(run.native_jit);
    }

    #[test]
    fn cli_n64_pak_supports_repeatable_4p_ports_and_all_subcommand_help_lists_15_systems() {
        // Repeatable 4P `--n64-pak` across run / bench / debug / tui
        let cli_run = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "n64",
            "--n64-pak",
            "1=rumble",
            "--n64-pak",
            "2=mempak",
            "--n64-pak",
            "3=none",
            "--n64-pak",
            "4=rumble",
        ])
        .unwrap();
        let Command::Run(run) = cli_run.command else {
            panic!("expected Run");
        };
        assert_eq!(
            run.n64_pak,
            vec!["1=rumble", "2=mempak", "3=none", "4=rumble"]
        );

        let cli_bench = Cli::try_parse_from([
            "wasmulator",
            "bench",
            "--system",
            "n64",
            "--n64-pak",
            "rumble",
            "--n64-pak",
            "2=none",
        ])
        .unwrap();
        let Command::Bench(bench) = cli_bench.command else {
            panic!("expected Bench");
        };
        assert_eq!(bench.n64_pak, vec!["rumble", "2=none"]);

        let cli_debug = Cli::try_parse_from([
            "wasmulator",
            "debug",
            "--system",
            "n64",
            "--n64-pak",
            "2=rumble",
            "--n64-pak",
            "4=none",
        ])
        .unwrap();
        let Command::Debug(debug) = cli_debug.command else {
            panic!("expected Debug");
        };
        assert_eq!(debug.n64_pak, vec!["2=rumble", "4=none"]);

        let cli_tui = Cli::try_parse_from([
            "wasmulator",
            "tui",
            "--system",
            "n64",
            "--n64-pak",
            "1=none",
            "--n64-pak",
            "3=rumble",
        ])
        .unwrap();
        let Command::Tui(tui) = cli_tui.command else {
            panic!("expected Tui");
        };
        assert_eq!(tui.n64_pak, vec!["1=none", "3=rumble"]);

        // `--system` help docs on run/bench/debug/tui must list all 23 systems cleanly.
        use clap::CommandFactory;
        let root_cmd = Cli::command();
        for sub_name in ["run", "bench", "debug", "tui"] {
            let mut sub = root_cmd
                .find_subcommand(sub_name)
                .unwrap_or_else(|| panic!("missing subcommand {sub_name}"))
                .clone();
            let help = sub.render_long_help().to_string();
            for slug in [
                "nes", "msx", "snes", "nds", "psp", "gba", "gb", "psx", "pce", "pc88", "md", "32x",
                "sms", "x68k", "pc98", "n64", "dc", "saturn", "neogeo", "cps", "ws", "ngp", "vb",
            ] {
                assert!(
                    help.contains(slug),
                    "subcommand '{sub_name}' --system help is missing system '{slug}'"
                );
            }
        }
    }

    #[test]
    fn parses_dc_extensions_and_runtime_flags() {
        assert_eq!(parse_system_id("dc").unwrap(), SystemId::Dc);
        for sample in ["disc.gdi", "DISC.GDI", "homebrew.cdi", "save.vmu"] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(SystemId::Dc),
                "expected SystemId::Dc for '{sample}'"
            );
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                SystemId::Dc
            );
        }

        let cli = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "disc.gdi",
            "--media",
            "a1.vmu",
            "--media",
            "b1.vmu2",
            "--dc-scale",
            "3",
            "--dc-cable",
            "pal",
            "--no-dc-oit",
            "--no-dc-modifier-volumes",
            "--no-dc-vmu-lcd",
            "--dc-widescreen",
            "--dc-maple",
            "1=vmu+rumble",
            "--dc-maple",
            "2=vmu",
            "--dc-maple",
            "3=rumble",
            "--dc-maple",
            "4=none",
            "--dc-wasm-jit",
        ])
        .unwrap();
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        assert_eq!(run.dc_scale, Some(3));
        assert_eq!(run.dc_cable.as_deref(), Some("pal"));
        assert!(run.no_dc_oit);
        assert!(run.no_dc_modifier_volumes);
        assert!(run.no_dc_vmu_lcd);
        assert_eq!(
            resolve_bool_override(run.dc_vmu_lcd, run.no_dc_vmu_lcd),
            Some(false)
        );
        assert!(run.dc_widescreen);
        assert_eq!(
            run.dc_maple,
            vec!["1=vmu+rumble", "2=vmu", "3=rumble", "4=none"]
        );
        assert!(run.dc_wasm_jit);

        // Verify `--no-dc-vmu-lcd` parses across bench/debug/tui and conflicts with `--dc-vmu-lcd`.
        let cli_bench =
            Cli::try_parse_from(["wasmulator", "bench", "--system", "dc", "--no-dc-vmu-lcd"])
                .unwrap();
        let Command::Bench(bench) = cli_bench.command else {
            panic!("expected Bench");
        };
        assert!(bench.no_dc_vmu_lcd);
        assert_eq!(
            resolve_bool_override(bench.dc_vmu_lcd, bench.no_dc_vmu_lcd),
            Some(false)
        );

        let cli_debug =
            Cli::try_parse_from(["wasmulator", "debug", "--system", "dc", "--no-dc-vmu-lcd"])
                .unwrap();
        let Command::Debug(debug) = cli_debug.command else {
            panic!("expected Debug");
        };
        assert!(debug.no_dc_vmu_lcd);

        let cli_tui =
            Cli::try_parse_from(["wasmulator", "tui", "--system", "dc", "--no-dc-vmu-lcd"])
                .unwrap();
        let Command::Tui(tui) = cli_tui.command else {
            panic!("expected Tui");
        };
        assert!(tui.no_dc_vmu_lcd);

        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "dc",
            "--dc-vmu-lcd",
            "--no-dc-vmu-lcd",
        ])
        .is_err());

        // Help docs on run/bench/debug/tui must document `dc-bios`, `dc-flash`, `.vmu`, and `--no-dc-vmu-lcd`.
        use clap::CommandFactory;
        let root_cmd = Cli::command();
        for sub_name in ["run", "bench", "debug", "tui"] {
            let mut sub = root_cmd
                .find_subcommand(sub_name)
                .unwrap_or_else(|| panic!("missing subcommand {sub_name}"))
                .clone();
            let help = sub.render_long_help().to_string();
            for needle in ["dc-bios", "dc-flash", ".vmu", "--no-dc-vmu-lcd"] {
                assert!(
                    help.contains(needle),
                    "subcommand '{sub_name}' help is missing '{needle}'"
                );
            }
        }

        let (primary, extra) =
            collect_all_media_slots(SystemId::Dc, &run.media, None, None, None, None, None)
                .unwrap();
        assert_eq!(primary, Some(PathBuf::from("disc.gdi")));
        assert_eq!(
            extra,
            vec![(1, PathBuf::from("a1.vmu")), (2, PathBuf::from("b1.vmu2"))]
        );
    }

    #[test]
    fn parses_saturn_and_32x_extensions_and_runtime_flags() {
        assert_eq!(parse_system_id("saturn").unwrap(), SystemId::Saturn);
        assert_eq!(parse_system_id("32x").unwrap(), SystemId::Sega32x);
        assert_eq!(parse_system_id("sega32x").unwrap(), SystemId::Sega32x);

        assert_eq!(
            infer_system_from_path(Path::new("internal.bup")),
            Some(SystemId::Saturn)
        );
        assert_eq!(
            infer_system_from_path(Path::new("demo.32x")),
            Some(SystemId::Sega32x)
        );
        assert_eq!(
            resolve_system_id(None, &[String::from("demo.32x")], &[]).unwrap(),
            SystemId::Sega32x
        );

        let cli_sat = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "saturn",
            "--media",
            "game.cue",
            "--media",
            "int.bup",
            "--media",
            "cart.bup2",
            "--firmware",
            "saturn-bios=bios.bin",
            "--saturn-scale",
            "4",
            "--saturn-mesh-smooth",
            "--saturn-deinterlace-bob",
            "--saturn-cart",
            "ram-4m",
            "--saturn-3d-pad",
            "--saturn-wasm-jit",
        ])
        .unwrap();
        let Command::Run(run_sat) = cli_sat.command else {
            panic!("expected Run");
        };
        assert_eq!(run_sat.saturn_scale, Some(4));
        assert_eq!(
            resolve_bool_override(run_sat.saturn_mesh_smooth, run_sat.no_saturn_mesh_smooth),
            Some(true)
        );
        assert_eq!(
            resolve_bool_override(
                run_sat.saturn_deinterlace_bob,
                run_sat.no_saturn_deinterlace_bob
            ),
            Some(true)
        );
        assert_eq!(run_sat.saturn_cart.as_deref(), Some("ram-4m"));
        assert_eq!(
            resolve_saturn_pad_mode(run_sat.saturn_3d_pad, run_sat.no_saturn_3d_pad).as_deref(),
            Some("3d-pad")
        );
        assert!(run_sat.saturn_wasm_jit);

        let (sat_primary, sat_extra) = collect_all_media_slots(
            SystemId::Saturn,
            &run_sat.media,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(sat_primary, Some(PathBuf::from("game.cue")));
        assert_eq!(
            sat_extra,
            vec![
                (1, PathBuf::from("int.bup")),
                (2, PathBuf::from("cart.bup2")),
            ]
        );

        let cli_32x = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.32x",
            "--media",
            "demo.srm",
            "--firmware",
            "32x-g=g.bin",
            "--firmware",
            "32x-m=m.bin",
            "--firmware",
            "32x-s=s.bin",
            "--no-32x-six-button",
            "--32x-composite",
            "--32x-wasm-jit",
        ])
        .unwrap();
        let Command::Run(run_32x) = cli_32x.command else {
            panic!("expected Run");
        };
        assert_eq!(
            resolve_sega32x_pad_mode(run_32x.sega32x_six_button, run_32x.no_sega32x_six_button)
                .as_deref(),
            Some("3button")
        );
        assert_eq!(
            resolve_bool_override(run_32x.sega32x_composite, run_32x.no_sega32x_composite),
            Some(true)
        );
        assert!(run_32x.sega32x_wasm_jit);

        // Negation conflicts must error cleanly.
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "saturn",
            "--saturn-3d-pad",
            "--no-saturn-3d-pad",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "32x",
            "--32x-six-button",
            "--no-32x-six-button",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "32x",
            "--32x-composite",
            "--no-32x-composite",
        ])
        .is_err());

        // Help docs on run/bench/debug/tui must document Saturn & 32X firmware & flags.
        use clap::CommandFactory;
        let root_cmd = Cli::command();
        for sub_name in ["run", "bench", "debug", "tui"] {
            let mut sub = root_cmd
                .find_subcommand(sub_name)
                .unwrap_or_else(|| panic!("missing subcommand {sub_name}"))
                .clone();
            let help = sub.render_long_help().to_string();
            for needle in [
                "saturn-bios",
                "32x-g",
                "32x-m",
                "32x-s",
                "neogeo-bios",
                "--saturn-scale",
                "--saturn-cart",
                "--32x-six-button",
                "--32x-composite",
                "--neogeo-mode",
                "--neogeo-crop-overscan",
                "--neogeo-sprite-limit",
                "--neogeo-bios-mode",
                "--neogeo-dip",
                "--cps-board",
                "--cps-rotation",
                "--cps-tate-rotate-controls",
                "--cps-players",
                "--cps-qsound-echo",
                "--cps-dips",
            ] {
                assert!(
                    help.contains(needle),
                    "subcommand '{sub_name}' help is missing '{needle}'"
                );
            }
        }
    }

    #[test]
    fn parses_neogeo_and_cps_extensions_and_runtime_flags() {
        assert_eq!(parse_system_id("neogeo").unwrap(), SystemId::NeoGeo);
        assert_eq!(parse_system_id("neo-geo").unwrap(), SystemId::NeoGeo);
        assert_eq!(parse_system_id("cps").unwrap(), SystemId::Cps);
        assert_eq!(parse_system_id("cps1").unwrap(), SystemId::Cps);
        assert_eq!(parse_system_id("cps-1").unwrap(), SystemId::Cps);
        assert_eq!(parse_system_id("cps2").unwrap(), SystemId::Cps);
        assert_eq!(parse_system_id("cps-2").unwrap(), SystemId::Cps);

        assert_eq!(
            infer_system_from_path(Path::new("smoke.neo")),
            Some(SystemId::NeoGeo)
        );
        assert_eq!(
            infer_system_from_path(Path::new("arcade.cps")),
            Some(SystemId::Cps)
        );
        assert_eq!(
            infer_system_from_path(Path::new("arcade.cps1")),
            Some(SystemId::Cps)
        );
        assert_eq!(
            infer_system_from_path(Path::new("arcade.cps2")),
            Some(SystemId::Cps)
        );

        let cli_ng = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "smoke.neo",
            "--media",
            "card.mem",
            "--media",
            "backup.nv",
            "--firmware",
            "neogeo-bios=bios.bin",
            "--neogeo-mode",
            "mvs",
            "--region",
            "jp",
            "--neogeo-crop-overscan",
            "--no-neogeo-sprite-limit",
            "--neogeo-bios-mode",
            "hle",
            "--neogeo-dip",
            "0x5A",
        ])
        .unwrap();
        let Command::Run(run_ng) = cli_ng.command else {
            panic!("expected Run");
        };
        assert_eq!(
            resolve_system_id(run_ng.system.as_deref(), &run_ng.media, &[]).unwrap(),
            SystemId::NeoGeo
        );
        assert_eq!(run_ng.neogeo_mode.as_deref(), Some("mvs"));
        assert_eq!(
            resolve_bool_override(run_ng.neogeo_crop_overscan, run_ng.no_neogeo_crop_overscan),
            Some(true)
        );
        assert_eq!(
            resolve_bool_override(run_ng.neogeo_sprite_limit, run_ng.no_neogeo_sprite_limit),
            Some(false)
        );
        assert_eq!(run_ng.neogeo_bios_mode.as_deref(), Some("hle"));
        assert_eq!(run_ng.neogeo_dip, Some(0x5A));
        let (ng_primary, ng_extra) = collect_all_media_slots(
            SystemId::NeoGeo,
            &run_ng.media,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(ng_primary, Some(PathBuf::from("smoke.neo")));
        assert_eq!(
            ng_extra,
            vec![
                (1, PathBuf::from("card.mem")),
                (2, PathBuf::from("backup.nv")),
            ]
        );

        let cli_cps = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "smoke.cps2",
            "--save",
            "board.eep",
            "--cps-board",
            "cps2",
            "--cps-rotation",
            "tate-cw",
            "--no-cps-tate-rotate-controls",
            "--cps-players",
            "4",
            "--no-cps-qsound-echo",
            "--cps-dips",
            "0xAA,0xBB,0xCC",
        ])
        .unwrap();
        let Command::Run(run_cps) = cli_cps.command else {
            panic!("expected Run");
        };
        assert_eq!(
            resolve_system_id(run_cps.system.as_deref(), &run_cps.media, &[]).unwrap(),
            SystemId::Cps
        );
        assert_eq!(run_cps.cps_board.as_deref(), Some("cps2"));
        assert_eq!(run_cps.cps_rotation.as_deref(), Some("tate-cw"));
        assert_eq!(
            resolve_bool_override(
                run_cps.cps_tate_rotate_controls,
                run_cps.no_cps_tate_rotate_controls
            ),
            Some(false)
        );
        assert_eq!(run_cps.cps_players, Some(4));
        assert_eq!(
            resolve_bool_override(run_cps.cps_qsound_echo, run_cps.no_cps_qsound_echo),
            Some(false)
        );
        assert_eq!(run_cps.cps_dips.as_deref(), Some("0xAA,0xBB,0xCC"));
        let (cps_primary, cps_extra) = collect_all_media_slots(
            SystemId::Cps,
            &run_cps.media,
            run_cps.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(cps_primary, Some(PathBuf::from("smoke.cps2")));
        assert_eq!(cps_extra, vec![(1, PathBuf::from("board.eep"))]);

        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "neogeo",
            "--neogeo-crop-overscan",
            "--no-neogeo-crop-overscan",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "cps",
            "--cps-qsound-echo",
            "--no-cps-qsound-echo",
        ])
        .is_err());
    }

    #[test]
    fn parses_ws_ngp_vb_extensions_and_runtime_flags() {
        assert_eq!(parse_system_id("ws").unwrap(), SystemId::Ws);
        assert_eq!(parse_system_id("wsc").unwrap(), SystemId::Ws);
        assert_eq!(parse_system_id("wonderswan").unwrap(), SystemId::Ws);
        assert_eq!(parse_system_id("ngp").unwrap(), SystemId::Ngp);
        assert_eq!(parse_system_id("ngpc").unwrap(), SystemId::Ngp);
        assert_eq!(parse_system_id("vb").unwrap(), SystemId::Vb);
        assert_eq!(parse_system_id("virtualboy").unwrap(), SystemId::Vb);

        for (sample, expected) in [
            ("demo.ws", SystemId::Ws),
            ("demo.wsc", SystemId::Ws),
            ("demo.ngp", SystemId::Ngp),
            ("demo.ngc", SystemId::Ngp),
            ("demo.npc", SystemId::Ngp),
            ("demo.vb", SystemId::Vb),
            ("demo.vboy", SystemId::Vb),
        ] {
            assert_eq!(infer_system_from_path(Path::new(sample)), Some(expected));
            assert_eq!(
                resolve_system_id(None, &[sample.to_string()], &[]).unwrap(),
                expected
            );
        }

        let cli_ws = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "smoke.wsc",
            "--media",
            "smoke.eep",
            "--firmware",
            "ws-boot=ws_boot.rom",
            "--profile",
            "swancrystal",
            "--ws-orientation",
            "vertical",
            "--no-ws-auto-rotate-controls",
            "--no-ws-lcd-color-correction",
            "--ws-lcd-persistence",
            "--ws-mono-palette",
            "amber",
        ])
        .unwrap();
        let Command::Run(run_ws) = cli_ws.command else {
            panic!("expected Run");
        };
        assert_eq!(run_ws.profile.as_deref(), Some("swancrystal"));
        assert_eq!(run_ws.ws_orientation.as_deref(), Some("vertical"));
        assert_eq!(
            resolve_bool_override(
                run_ws.ws_auto_rotate_controls,
                run_ws.no_ws_auto_rotate_controls
            ),
            Some(false)
        );
        assert_eq!(
            resolve_bool_override(
                run_ws.ws_lcd_color_correction,
                run_ws.no_ws_lcd_color_correction
            ),
            Some(false)
        );
        assert_eq!(
            resolve_bool_override(run_ws.ws_lcd_persistence, run_ws.no_ws_lcd_persistence),
            Some(true)
        );
        assert_eq!(run_ws.ws_mono_palette.as_deref(), Some("amber"));
        let (ws_primary, ws_extra) =
            collect_all_media_slots(SystemId::Ws, &run_ws.media, None, None, None, None, None)
                .unwrap();
        assert_eq!(ws_primary, Some(PathBuf::from("smoke.wsc")));
        assert_eq!(ws_extra, vec![(1, PathBuf::from("smoke.eep"))]);

        let cli_ngp = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "smoke.ngc",
            "--media",
            "smoke.ngf",
            "--firmware",
            "ngp-bios=ngp_bios.rom",
            "--profile",
            "mono",
            "--ngp-language",
            "jp",
            "--no-ngp-lcd-color-correction",
            "--ngp-mono-palette",
            "k1ge-green",
            "--ngp-bios-mode",
            "hle",
        ])
        .unwrap();
        let Command::Run(run_ngp) = cli_ngp.command else {
            panic!("expected Run");
        };
        assert_eq!(run_ngp.profile.as_deref(), Some("mono"));
        assert_eq!(run_ngp.ngp_language.as_deref(), Some("jp"));
        assert_eq!(
            resolve_bool_override(
                run_ngp.ngp_lcd_color_correction,
                run_ngp.no_ngp_lcd_color_correction
            ),
            Some(false)
        );
        assert_eq!(run_ngp.ngp_mono_palette.as_deref(), Some("k1ge-green"));
        assert_eq!(run_ngp.ngp_bios_mode.as_deref(), Some("hle"));
        let (ngp_primary, ngp_extra) =
            collect_all_media_slots(SystemId::Ngp, &run_ngp.media, None, None, None, None, None)
                .unwrap();
        assert_eq!(ngp_primary, Some(PathBuf::from("smoke.ngc")));
        assert_eq!(ngp_extra, vec![(1, PathBuf::from("smoke.ngf"))]);

        let cli_vb = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "smoke.vb",
            "--media",
            "smoke.sav",
            "--vb-stereo-mode",
            "sbs-3d",
            "--vb-eye-select",
            "right",
            "--vb-anaglyph-ghosting",
            "25",
            "--vb-parallax-scale",
            "150",
        ])
        .unwrap();
        let Command::Run(run_vb) = cli_vb.command else {
            panic!("expected Run");
        };
        assert_eq!(run_vb.vb_stereo_mode.as_deref(), Some("sbs-3d"));
        assert_eq!(run_vb.vb_eye_select.as_deref(), Some("right"));
        assert_eq!(run_vb.vb_anaglyph_ghosting, Some(25));
        assert_eq!(run_vb.vb_parallax_scale, Some(150));
        let (vb_primary, vb_extra) =
            collect_all_media_slots(SystemId::Vb, &run_vb.media, None, None, None, None, None)
                .unwrap();
        assert_eq!(vb_primary, Some(PathBuf::from("smoke.vb")));
        assert_eq!(vb_extra, vec![(1, PathBuf::from("smoke.sav"))]);

        // Negation and range validation checks.
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "ws",
            "--ws-lcd-persistence",
            "--no-ws-lcd-persistence",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "ngp",
            "--ngp-lcd-color-correction",
            "--no-ngp-lcd-color-correction",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "vb",
            "--vb-anaglyph-ghosting",
            "101",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "vb",
            "--vb-parallax-scale",
            "201",
        ])
        .is_err());

        use clap::CommandFactory;
        let root_cmd = Cli::command();
        for sub_name in ["run", "bench", "debug", "tui"] {
            let mut sub = root_cmd
                .find_subcommand(sub_name)
                .unwrap_or_else(|| panic!("missing subcommand {sub_name}"))
                .clone();
            let help = sub.render_long_help().to_string();
            for needle in [
                "ws-boot",
                "ngp-bios",
                "--ws-orientation",
                "--ws-auto-rotate-controls",
                "--ws-lcd-color-correction",
                "--ws-lcd-persistence",
                "--ws-mono-palette",
                "--ngp-language",
                "--ngp-lcd-color-correction",
                "--ngp-mono-palette",
                "--ngp-bios-mode",
                "--vb-stereo-mode",
                "--vb-eye-select",
                "--vb-anaglyph-ghosting",
                "--vb-parallax-scale",
            ] {
                assert!(
                    help.contains(needle),
                    "subcommand '{sub_name}' help is missing '{needle}'"
                );
            }
        }
    }

    #[test]
    fn parses_dos_fmtowns_mcd_extensions_and_runtime_flags() {
        assert_eq!(parse_system_id("dos").unwrap(), SystemId::Dos);
        assert_eq!(parse_system_id("msdos").unwrap(), SystemId::Dos);
        assert_eq!(parse_system_id("fmtowns").unwrap(), SystemId::FmTowns);
        assert_eq!(parse_system_id("towns").unwrap(), SystemId::FmTowns);
        assert_eq!(parse_system_id("mcd").unwrap(), SystemId::Mcd);
        assert_eq!(parse_system_id("segacd").unwrap(), SystemId::Mcd);

        for (sample, expected) in [
            ("demo.com", SystemId::Dos),
            ("demo.exe", SystemId::Dos),
            ("boot.ima", SystemId::Dos),
            ("drivec.vhd", SystemId::Dos),
            ("floppy.img", SystemId::Dos),
            ("towns.hd0", SystemId::FmTowns),
            ("towns.cmos", SystemId::FmTowns),
            ("fmtowns_boot.fdi", SystemId::FmTowns),
            ("fmtowns_hdd.hdi", SystemId::FmTowns),
            ("fm_towns_disk.d88", SystemId::FmTowns),
            ("fm-towns-disk.fdi", SystemId::FmTowns),
            ("downtown.fdi", SystemId::Pc98),
            ("downtown.hdi", SystemId::Pc98),
            ("downtown.d88", SystemId::Pc88),
            ("towns_disk.d88", SystemId::Pc88),
            ("pc98_boot.fdi", SystemId::Pc98),
            ("pc88_disk.d88", SystemId::Pc88),
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(sample)),
                Some(expected),
                "unexpected inference for '{sample}'"
            );
        }

        let cli_dos = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--media",
            "demo.com",
            "--media",
            "boot.ima",
            "--hdd",
            "drivec.vhd",
            "--save",
            "drivec.wcov",
            "--firmware",
            "dos-bios=pc_bios.bin",
            "--firmware",
            "dos-vgabios=vgabios.bin",
            "--profile",
            "pcxt8086",
            "--dos-ram-mb",
            "16",
            "--dos-cga-composite",
            "--dos-wasm-jit",
        ])
        .unwrap();
        let Command::Run(run_dos) = cli_dos.command else {
            panic!("expected Run");
        };
        assert_eq!(run_dos.profile.as_deref(), Some("pcxt8086"));
        assert_eq!(run_dos.dos_ram_mb, Some(16));
        assert_eq!(
            resolve_bool_override(run_dos.dos_cga_composite, run_dos.no_dos_cga_composite),
            Some(true)
        );
        assert!(run_dos.dos_wasm_jit);
        let (dos_primary, dos_extra) = collect_all_media_slots(
            SystemId::Dos,
            &run_dos.media,
            run_dos.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(dos_primary, Some(PathBuf::from("demo.com")));
        assert_eq!(dos_extra, vec![(0, PathBuf::from("boot.ima"))]);

        let cli_ft = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "fmtowns",
            "--media",
            "disc.cue",
            "--floppy-a",
            "boot.fdi",
            "--floppy-b",
            "data.fdi",
            "--hdd",
            "towns.hd0",
            "--save",
            "towns.cmos",
            "--firmware",
            "fmtowns-sys=fmt_sys.rom",
            "--profile",
            "fmtowns20",
            "--fmtowns-ram-mb",
            "8",
            "--fmtowns-scanlines",
            "15khz",
            "--fmtowns-wasm-jit",
        ])
        .unwrap();
        let Command::Run(run_ft) = cli_ft.command else {
            panic!("expected Run");
        };
        assert_eq!(run_ft.profile.as_deref(), Some("fmtowns20"));
        assert_eq!(run_ft.fmtowns_ram_mb, Some(8));
        assert_eq!(run_ft.fmtowns_scanlines.as_deref(), Some("15khz"));
        assert!(run_ft.fmtowns_wasm_jit);
        let (ft_primary, ft_extra) = collect_all_media_slots(
            SystemId::FmTowns,
            &run_ft.media,
            run_ft.save.as_ref(),
            None,
            run_ft.floppy_a.as_ref(),
            run_ft.floppy_b.as_ref(),
            None,
        )
        .unwrap();
        assert_eq!(ft_primary, Some(PathBuf::from("disc.cue")));
        assert_eq!(
            ft_extra,
            vec![
                (1, PathBuf::from("boot.fdi")),
                (2, PathBuf::from("data.fdi")),
            ]
        );

        let cli_mcd = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "mcd",
            "--media",
            "disc.cue",
            "--save",
            "bram_cart.crm",
            "--region",
            "eu",
            "--firmware",
            "mcd-bios-eu=mcd_eu.bin",
            "--mcd-pad-mode",
            "3-button",
            "--mcd-deinterlace",
            "bob",
            "--mcd-composite-blend",
            "--no-mcd-bram-cart",
        ])
        .unwrap();
        let Command::Run(run_mcd) = cli_mcd.command else {
            panic!("expected Run");
        };
        assert_eq!(run_mcd.region.as_deref(), Some("eu"));
        assert_eq!(run_mcd.mcd_pad_mode.as_deref(), Some("3-button"));
        assert_eq!(run_mcd.mcd_deinterlace.as_deref(), Some("bob"));
        assert_eq!(
            resolve_bool_override(run_mcd.mcd_composite_blend, run_mcd.no_mcd_composite_blend),
            Some(true)
        );
        assert_eq!(
            resolve_bool_override(run_mcd.mcd_bram_cart, run_mcd.no_mcd_bram_cart),
            Some(false)
        );
        let (mcd_primary, mcd_extra) = collect_all_media_slots(
            SystemId::Mcd,
            &run_mcd.media,
            run_mcd.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(mcd_primary, Some(PathBuf::from("disc.cue")));
        assert_eq!(mcd_extra, vec![(2, PathBuf::from("bram_cart.crm"))]);

        // Negation, conflict, and range validation checks.
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "dos",
            "--dos-ram-mb",
            "65",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "dos",
            "--dos-wasm-jit",
            "--native-jit",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "fmtowns",
            "--fmtowns-ram-mb",
            "1",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "fmtowns",
            "--fmtowns-wasm-jit",
            "--native-jit",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "mcd",
            "--mcd-bram-cart",
            "--no-mcd-bram-cart",
        ])
        .is_err());

        use clap::CommandFactory;
        let root_cmd = Cli::command();
        for sub_name in ["run", "bench", "debug", "tui"] {
            let mut sub = root_cmd
                .find_subcommand(sub_name)
                .unwrap_or_else(|| panic!("missing subcommand {sub_name}"))
                .clone();
            let help = sub.render_long_help().to_string();
            for needle in [
                "dos-bios",
                "dos-vgabios",
                "fmtowns-sys",
                "mcd-bios-us",
                "--dos-ram-mb",
                "--dos-cga-composite",
                "--dos-wasm-jit",
                "--fmtowns-ram-mb",
                "--fmtowns-scanlines",
                "--fmtowns-wasm-jit",
                "--mcd-pad-mode",
                "--mcd-deinterlace",
                "--mcd-composite-blend",
                "--mcd-bram-cart",
            ] {
                assert!(
                    help.contains(needle),
                    "subcommand '{sub_name}' help is missing '{needle}'"
                );
            }
        }
    }

    #[test]
    fn autodetect_preserves_psx_exe_psx_psp_downtown_discs_and_pc98_downtown_floppies() {
        let dir = std::env::temp_dir().join(format!(
            "wasmulator-cli-autodetect-wh09-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. PS-X EXE magic in `.exe` routes to PSX, while MZ `.exe` routes to DOS.
        let psx_exe = dir.join("psx_demo.exe");
        let mut psx_bytes = vec![0u8; 2048];
        psx_bytes[..8].copy_from_slice(b"PS-X EXE");
        std::fs::write(&psx_exe, &psx_bytes).unwrap();
        assert_eq!(infer_system_from_path(&psx_exe), Some(SystemId::Psx));

        let dos_exe = dir.join("dos_demo.exe");
        let mut dos_bytes = vec![0u8; 512];
        dos_bytes[..2].copy_from_slice(b"MZ");
        std::fs::write(&dos_exe, &dos_bytes).unwrap();
        assert_eq!(infer_system_from_path(&dos_exe), Some(SystemId::Dos));

        let write_iso_pvd = |path: &Path, sys_id: &[u8], vol_id: &[u8], cd_xa: bool| {
            let mut iso = vec![0u8; 17 * 2048];
            let pvd = &mut iso[16 * 2048..17 * 2048];
            pvd[0] = 0x01;
            pvd[1..6].copy_from_slice(b"CD001");
            pvd[6] = 0x01;
            pvd[8..8 + sys_id.len()].copy_from_slice(sys_id);
            pvd[40..40 + vol_id.len()].copy_from_slice(vol_id);
            if cd_xa {
                pvd[1024..1032].copy_from_slice(b"CD-XA001");
            }
            std::fs::write(path, &iso).unwrap();
        };

        // 2. PSX ISO with `"DOWNTOWN"` in Volume ID MUST stay PSX (never stolen by FM Towns).
        let psx_downtown_iso = dir.join("psx_downtown.iso");
        write_iso_pvd(&psx_downtown_iso, b"PLAYSTATION", b"DOWNTOWN_RACER", true);
        assert_eq!(
            infer_system_from_path(&psx_downtown_iso),
            Some(SystemId::Psx)
        );

        // 3. PSX `.cue` referencing a `.bin` with `"DOWNTOWN"` in Volume ID MUST stay PSX.
        let psx_downtown_bin = dir.join("psx_downtown.bin");
        write_iso_pvd(&psx_downtown_bin, b"PLAYSTATION", b"DOWNTOWN_RACER", true);
        let psx_downtown_cue = dir.join("psx_downtown.cue");
        std::fs::write(
            &psx_downtown_cue,
            "FILE \"psx_downtown.bin\" BINARY\n  TRACK 01 MODE1/2048\n    INDEX 01 00:00:00\n",
        )
        .unwrap();
        assert_eq!(
            infer_system_from_path(&psx_downtown_cue),
            Some(SystemId::Psx)
        );

        // 4. PSP ISO with `"DOWNTOWN"` in Volume ID MUST stay PSP.
        let psp_downtown_iso = dir.join("psp_downtown.iso");
        write_iso_pvd(&psp_downtown_iso, b"PSP GAME", b"DOWNTOWN_PSP", false);
        assert_eq!(
            infer_system_from_path(&psp_downtown_iso),
            Some(SystemId::Psp)
        );

        // 5. Generic ISO with bare `"DOWNTOWN"` only in Volume ID MUST NOT match FM Towns.
        let generic_downtown_iso = dir.join("generic_downtown.iso");
        write_iso_pvd(&generic_downtown_iso, b"ISO_GENERIC", b"DOWNTOWN", false);
        assert_eq!(
            infer_system_from_path(&generic_downtown_iso),
            Some(SystemId::Psp)
        );

        // 6. Real FM Towns ISO with `"FM TOWNS"` or `"TOWNS"` in System ID `[8..40]` still matches FM Towns.
        let fmtowns_iso = dir.join("genuine_fmtowns.iso");
        write_iso_pvd(&fmtowns_iso, b"FM TOWNS", b"DEMO_DISC", false);
        assert_eq!(
            infer_system_from_path(&fmtowns_iso),
            Some(SystemId::FmTowns)
        );
        let fmtowns_sys_iso = dir.join("sys_towns.iso");
        write_iso_pvd(&fmtowns_sys_iso, b"TOWNS_OS", b"BOOT_DISC", false);
        assert_eq!(
            infer_system_from_path(&fmtowns_sys_iso),
            Some(SystemId::FmTowns)
        );

        // 7. PC-98 / PC-88 `"downtown"` floppies/HDDs MUST NOT be stolen by FM Towns.
        assert_eq!(
            infer_system_from_path(Path::new("downtown.fdi")),
            Some(SystemId::Pc98)
        );
        assert_eq!(
            infer_system_from_path(Path::new("downtown.hdi")),
            Some(SystemId::Pc98)
        );
        assert_eq!(
            infer_system_from_path(Path::new("downtown.d88")),
            Some(SystemId::Pc88)
        );
        assert_eq!(
            infer_system_from_path(Path::new("fm_towns_boot.fdi")),
            Some(SystemId::FmTowns)
        );
        assert_eq!(
            infer_system_from_path(Path::new("fm-towns-boot.hdi")),
            Some(SystemId::FmTowns)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_c64_amiga_extensions_hdf_disambiguation_and_runtime_flags() {
        assert_eq!(parse_system_id("c64").unwrap(), SystemId::C64);
        assert_eq!(parse_system_id("C64").unwrap(), SystemId::C64);
        assert_eq!(parse_system_id("amiga").unwrap(), SystemId::Amiga);
        assert_eq!(parse_system_id("AMIGA").unwrap(), SystemId::Amiga);

        for (file, expected) in [
            ("demo.prg", SystemId::C64),
            ("cart.crt", SystemId::C64),
            ("disk.d64", SystemId::C64),
            ("disk.g64", SystemId::C64),
            ("tape.t64", SystemId::C64),
            ("tape.tap", SystemId::C64),
            ("boot.adf", SystemId::Amiga),
            // Non-existent / headerless .hdf must preserve 100% X68000 non-regression!
            ("unknown.hdf", SystemId::X68k),
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(file)),
                Some(expected),
                "unexpected inference for {file}"
            );
        }

        // Real-file .hdf disambiguation: Amiga (RDSK/DOS\0..7/SFS\0/PFS) vs X68000 (X68SCSI1 & headerless)
        let dir = std::env::temp_dir().join(format!(
            "wasmulator_cli_hdf_disambig_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let rdsk = dir.join("rdb.hdf");
        let mut rdsk_bytes = vec![0u8; 4096];
        rdsk_bytes[512..516].copy_from_slice(b"RDSK");
        std::fs::write(&rdsk, &rdsk_bytes).unwrap();
        assert_eq!(infer_system_from_path(&rdsk), Some(SystemId::Amiga));

        let dos3 = dir.join("ffs.hdf");
        let mut dos_bytes = vec![0u8; 1024];
        dos_bytes[0..4].copy_from_slice(b"DOS\x03");
        std::fs::write(&dos3, &dos_bytes).unwrap();
        assert_eq!(infer_system_from_path(&dos3), Some(SystemId::Amiga));

        let sfs0 = dir.join("sfs.hdf");
        let mut sfs_bytes = vec![0u8; 1024];
        sfs_bytes[0..4].copy_from_slice(b"SFS\0");
        std::fs::write(&sfs0, &sfs_bytes).unwrap();
        assert_eq!(infer_system_from_path(&sfs0), Some(SystemId::Amiga));

        let pfs3 = dir.join("pfs.hdf");
        let mut pfs_bytes = vec![0u8; 1024];
        pfs_bytes[0..4].copy_from_slice(b"PFS\x03");
        std::fs::write(&pfs3, &pfs_bytes).unwrap();
        assert_eq!(infer_system_from_path(&pfs3), Some(SystemId::Amiga));

        let x68_scsi = dir.join("x68.hdf");
        let mut x68_bytes = vec![0u8; 1024];
        x68_bytes[0..8].copy_from_slice(b"X68SCSI1");
        std::fs::write(&x68_scsi, &x68_bytes).unwrap();
        assert_eq!(infer_system_from_path(&x68_scsi), Some(SystemId::X68k));

        let headerless = dir.join("blank.hdf");
        std::fs::write(&headerless, vec![0u8; 4096]).unwrap();
        assert_eq!(infer_system_from_path(&headerless), Some(SystemId::X68k));

        // Parse C64 & Amiga flags on `run`
        let cli_c64 = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "c64",
            "--region",
            "ntsc",
            "--c64-sid-model",
            "8580",
            "--c64-digi-boost",
            "--no-c64-show-borders",
            "--c64-joy-swap",
            "--c64-mouse-1351",
            "--c64-true-drive-1541",
            "--media",
            "demo.prg",
            "--media",
            "disk.d64",
        ])
        .unwrap();
        let Command::Run(run_c64) = cli_c64.command else {
            panic!("expected Run");
        };
        assert_eq!(run_c64.c64_sid_model.as_deref(), Some("8580"));
        assert_eq!(
            resolve_bool_override(run_c64.c64_digi_boost, run_c64.no_c64_digi_boost),
            Some(true)
        );
        assert_eq!(
            resolve_bool_override(run_c64.c64_show_borders, run_c64.no_c64_show_borders),
            Some(false)
        );
        assert_eq!(
            resolve_bool_override(run_c64.c64_true_drive_1541, run_c64.no_c64_true_drive_1541),
            Some(true)
        );
        let (c64_primary, c64_extra) =
            collect_all_media_slots(SystemId::C64, &run_c64.media, None, None, None, None, None)
                .unwrap();
        assert_eq!(c64_primary, Some(PathBuf::from("demo.prg")));
        assert_eq!(c64_extra, vec![(1, PathBuf::from("disk.d64"))]);

        let cli_amiga = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "amiga",
            "--profile",
            "a1200",
            "--region",
            "ntsc",
            "--amiga-chip-ram-kb",
            "2048",
            "--amiga-slow-ram-kb",
            "0",
            "--amiga-fast-ram-mb",
            "4",
            "--amiga-deinterlace",
            "bob",
            "--amiga-audio-filter",
            "off",
            "--amiga-stereo-sep",
            "90",
            "--amiga-floppy-turbo",
            "--amiga-cd32-pad",
            "--media",
            "df0.adf",
            "--media",
            "df1.adf",
            "--media",
            "wb.hdf",
        ])
        .unwrap();
        let Command::Run(run_amiga) = cli_amiga.command else {
            panic!("expected Run");
        };
        assert_eq!(run_amiga.amiga_chip_ram_kb, Some(2048));
        assert_eq!(run_amiga.amiga_fast_ram_mb, Some(4));
        assert_eq!(run_amiga.amiga_deinterlace.as_deref(), Some("bob"));
        assert_eq!(run_amiga.amiga_audio_filter.as_deref(), Some("off"));
        assert_eq!(run_amiga.amiga_stereo_sep, Some(90));
        let (amiga_primary, amiga_extra) = collect_all_media_slots(
            SystemId::Amiga,
            &run_amiga.media,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(amiga_primary, Some(PathBuf::from("df0.adf")));
        assert_eq!(
            amiga_extra,
            vec![(1, PathBuf::from("df1.adf")), (4, PathBuf::from("wb.hdf")),]
        );

        // WH-06: Primary-slot duplicate collisions must be rejected across --media/--hdd/--floppy-a
        assert!(
            collect_all_media_slots(
                SystemId::Amiga,
                &[String::from("wb1.hdf"), String::from("wb2.hdf")],
                None,
                None,
                None,
                None,
                None,
            )
            .is_err(),
            "duplicate Amiga --media wb1.hdf --media wb2.hdf must error"
        );
        let (wb_primary, mut wb_extra) = collect_all_media_slots(
            SystemId::Amiga,
            &[String::from("wb1.hdf")],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            append_optional_device_media_slots(
                SystemId::Amiga,
                wb_primary.as_deref(),
                &mut wb_extra,
                None,
                None,
                Some(&PathBuf::from("wb2.hdf")),
            )
            .is_err(),
            "--media wb1.hdf --hdd wb2.hdf must error on Amiga slot 4"
        );
        assert!(
            collect_all_media_slots(
                SystemId::Amiga,
                &[String::from("a.adf")],
                None,
                None,
                Some(&PathBuf::from("b.adf")),
                None,
                None,
            )
            .is_err(),
            "--media a.adf --floppy-a b.adf must error on Amiga slot 0"
        );
        assert!(
            collect_all_media_slots(
                SystemId::C64,
                &[String::from("a.d64")],
                None,
                None,
                Some(&PathBuf::from("b.d64")),
                None,
                None,
            )
            .is_err(),
            "--media a.d64 --floppy-a b.d64 must error on C64 slot 1"
        );
        assert!(
            collect_all_media_slots(
                SystemId::Amiga,
                &[String::from("4=wb1.hdf"), String::from("wb2.hdf")],
                None,
                None,
                None,
                None,
                None,
            )
            .is_err(),
            "explicit slot 4 + primary wb2.hdf must error"
        );

        // WH-06: C64 --save does NOT collide with primary EasyFlash .crt (slot 4)
        let (ef_primary, ef_extra) = collect_all_media_slots(
            SystemId::C64,
            &[String::from("easyflash.crt")],
            Some(&PathBuf::from("new_progress.ef")),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(ef_primary, Some(PathBuf::from("easyflash.crt")));
        assert!(
            ef_extra.is_empty(),
            "C64 --save must be carried via c64_save_path instead of colliding with slot 4"
        );

        // Non-colliding combos still succeed
        let (ok_p, mut ok_e) = collect_all_media_slots(
            SystemId::Amiga,
            &[String::from("a.adf")],
            None,
            None,
            None,
            Some(&PathBuf::from("b.adf")),
            None,
        )
        .unwrap();
        append_optional_device_media_slots(
            SystemId::Amiga,
            ok_p.as_deref(),
            &mut ok_e,
            None,
            None,
            Some(&PathBuf::from("wb.hdf")),
        )
        .unwrap();
        assert_eq!(
            ok_e,
            vec![(1, PathBuf::from("b.adf")), (4, PathBuf::from("wb.hdf"))]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_coleco_atari_lynx_extensions_and_runtime_flags() {
        for (file, expected) in [
            ("demo.col", SystemId::Coleco),
            ("game.a26", SystemId::Atari),
            ("game.a78", SystemId::Atari),
            ("scores.hsc", SystemId::Atari),
            ("demo.lnx", SystemId::Lynx),
            ("demo.lyx", SystemId::Lynx),
            ("homebrew.o", SystemId::Lynx),
        ] {
            assert_eq!(
                infer_system_from_path(Path::new(file)),
                Some(expected),
                "unexpected inference for {file}"
            );
        }

        let cli_coleco = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "coleco",
            "--region",
            "pal",
            "--coleco-sgm",
            "--no-coleco-sprite-limit",
            "--coleco-overscan-border",
            "--coleco-bios-mode",
            "hle",
            "--coleco-controller",
            "roller",
            "--media",
            "demo.col",
            "--save",
            "demo.eep",
        ])
        .unwrap();
        let Command::Run(run_c) = cli_coleco.command else {
            panic!("expected Run");
        };
        assert_eq!(
            resolve_bool_override(run_c.coleco_sgm, run_c.no_coleco_sgm),
            Some(true)
        );
        assert_eq!(
            resolve_bool_override(run_c.coleco_sprite_limit, run_c.no_coleco_sprite_limit),
            Some(false)
        );
        assert_eq!(
            resolve_bool_override(
                run_c.coleco_overscan_border,
                run_c.no_coleco_overscan_border
            ),
            Some(true)
        );
        assert_eq!(run_c.coleco_bios_mode.as_deref(), Some("hle"));
        assert_eq!(run_c.coleco_controller.as_deref(), Some("roller"));
        let (c_prim, c_extra) = collect_all_media_slots(
            SystemId::Coleco,
            &run_c.media,
            run_c.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(c_prim, Some(PathBuf::from("demo.col")));
        assert_eq!(c_extra, vec![(1, PathBuf::from("demo.eep"))]);

        let cli_atari = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "atari",
            "--atari-model",
            "atari7800",
            "--region",
            "pal",
            "--atari-phosphor-blend",
            "--atari-artifact-colors",
            "--atari-controller",
            "proline",
            "--atari-pokey",
            "0450",
            "--no-atari-hsc",
            "--media",
            "demo.a78",
            "--save",
            "savekey.eep",
        ])
        .unwrap();
        let Command::Run(run_a) = cli_atari.command else {
            panic!("expected Run");
        };
        assert_eq!(run_a.atari_model.as_deref(), Some("atari7800"));
        assert_eq!(run_a.atari_pokey.as_deref(), Some("0450"));
        assert_eq!(
            resolve_bool_override(run_a.atari_hsc, run_a.no_atari_hsc),
            Some(false)
        );
        let (a_prim, a_extra) = collect_all_media_slots(
            SystemId::Atari,
            &run_a.media,
            run_a.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(a_prim, Some(PathBuf::from("demo.a78")));
        assert_eq!(a_extra, vec![(2, PathBuf::from("savekey.eep"))]);

        let cli_lynx = Cli::try_parse_from([
            "wasmulator",
            "run",
            "--system",
            "lynx",
            "--lynx-model",
            "lynx1",
            "--lynx-orientation",
            "left-90",
            "--no-lynx-auto-rotate-controls",
            "--no-lynx-lcd-color-correction",
            "--lynx-lcd-grid",
            "--lynx-bios-mode",
            "hle",
            "--media",
            "demo.lnx",
            "--save",
            "demo.eep",
        ])
        .unwrap();
        let Command::Run(run_l) = cli_lynx.command else {
            panic!("expected Run");
        };
        assert_eq!(run_l.lynx_model.as_deref(), Some("lynx1"));
        assert_eq!(run_l.lynx_orientation.as_deref(), Some("left-90"));
        assert_eq!(
            resolve_bool_override(
                run_l.lynx_auto_rotate_controls,
                run_l.no_lynx_auto_rotate_controls
            ),
            Some(false)
        );
        assert_eq!(
            resolve_bool_override(run_l.lynx_lcd_grid, run_l.no_lynx_lcd_grid),
            Some(true)
        );
        let (l_prim, l_extra) = collect_all_media_slots(
            SystemId::Lynx,
            &run_l.media,
            run_l.save.as_ref(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(l_prim, Some(PathBuf::from("demo.lnx")));
        assert_eq!(l_extra, vec![(1, PathBuf::from("demo.eep"))]);
    }

    #[test]
    fn p21hw_06_and_03_bin_rom_collision_guards_and_save_before_cart_order() {
        let dir = std::env::temp_dir().join(format!(
            "wasmulator_cli_p21hw06_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. 4 KiB Atari 2600 `.bin` starting with `$AA $55` (TAX; EOR zp,X) must NOT detect as Coleco.
        let vcs_4k = dir.join("vcs_4k.bin");
        let mut vcs = vec![0xEAu8; 4096];
        vcs[0..2].copy_from_slice(&[0xAA, 0x55]);
        std::fs::write(&vcs_4k, &vcs).unwrap();
        assert_eq!(infer_system_from_path(&vcs_4k), None);

        // 2. Mega Drive `.bin` with `$AA $55` + `"SEGA"` at 0x100 must NOT detect as Coleco.
        let md_bin = dir.join("genesis.bin");
        let mut md = vec![0u8; 16 * 1024];
        md[0..2].copy_from_slice(&[0xAA, 0x55]);
        md[0x100..0x104].copy_from_slice(b"SEGA");
        std::fs::write(&md_bin, &md).unwrap();
        assert_eq!(infer_system_from_path(&md_bin), None);

        // 3. SMS `.bin` with `$55 $AA` + `"TMR SEGA"` at 0x7FF0 must NOT detect as Coleco.
        let sms_bin = dir.join("sms.bin");
        let mut sms = vec![0u8; 32 * 1024];
        sms[0..2].copy_from_slice(&[0x55, 0xAA]);
        sms[0x7FF0..0x7FF8].copy_from_slice(b"TMR SEGA");
        std::fs::write(&sms_bin, &sms).unwrap();
        assert_eq!(infer_system_from_path(&sms_bin), None);

        // 4. NES `.bin` with `"NES\x1A"` must NOT detect as Phase 21.
        let nes_bin = dir.join("ines.bin");
        let mut nes = vec![0u8; 16 * 1024];
        nes[0..4].copy_from_slice(b"NES\x1A");
        std::fs::write(&nes_bin, &nes).unwrap();
        assert_eq!(infer_system_from_path(&nes_bin), None);

        // 5. Valid 8 KiB+ Coleco `.bin`/`.rom`, `.col`, `.a78`, `.lnx` detect accurately.
        let col_bin = dir.join("coleco_8k.bin");
        let mut col = vec![0u8; 8192];
        col[0..2].copy_from_slice(&[0xAA, 0x55]);
        std::fs::write(&col_bin, &col).unwrap();
        assert_eq!(infer_system_from_path(&col_bin), Some(SystemId::Coleco));

        let col_rom = dir.join("coleco_fast.rom");
        let mut col2 = vec![0u8; 16 * 1024];
        col2[0..2].copy_from_slice(&[0x55, 0xAA]);
        std::fs::write(&col_rom, &col2).unwrap();
        assert_eq!(infer_system_from_path(&col_rom), Some(SystemId::Coleco));

        assert_eq!(
            infer_system_from_path(Path::new("game.col")),
            Some(SystemId::Coleco)
        );
        assert_eq!(
            infer_system_from_path(Path::new("game.a78")),
            Some(SystemId::Atari)
        );
        assert_eq!(
            infer_system_from_path(Path::new("game.lnx")),
            Some(SystemId::Lynx)
        );

        // 6. Save-before-cart `--media` ordering works cleanly across Coleco, Atari 7800, and Lynx!
        let (c_prim, c_extra) = collect_all_media_slots(
            SystemId::Coleco,
            &[String::from("save.eep"), String::from("game.col")],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(c_prim, Some(PathBuf::from("game.col")));
        assert_eq!(c_extra, vec![(1, PathBuf::from("save.eep"))]);

        let (a_prim, a_extra) = collect_all_media_slots(
            SystemId::Atari,
            &[
                String::from("scores.hsc"),
                String::from("savekey.eep"),
                String::from("game.a78"),
            ],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(a_prim, Some(PathBuf::from("game.a78")));
        assert_eq!(
            a_extra,
            vec![
                (1, PathBuf::from("scores.hsc")),
                (2, PathBuf::from("savekey.eep")),
            ]
        );

        let (l_prim, l_extra) = collect_all_media_slots(
            SystemId::Lynx,
            &[String::from("save.eep"), String::from("game.lnx")],
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(l_prim, Some(PathBuf::from("game.lnx")));
        assert_eq!(l_extra, vec![(1, PathBuf::from("save.eep"))]);

        // Duplicate primary carts must still be rejected cleanly.
        assert!(collect_all_media_slots(
            SystemId::Lynx,
            &[String::from("a.lnx"), String::from("b.lnx")],
            None,
            None,
            None,
            None,
            None,
        )
        .is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
