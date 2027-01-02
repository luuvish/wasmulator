// SPDX-License-Identifier: MIT
// <wmul-display-panel> Web Component: 4 built-in MIT shaders, custom .wshader.json upload,
// PAR (8:7 / 1:1 / 4:3), SNES NTSC/PAL + Pseudo-HiRes blending + Bob/Weave deinterlacing,
// NES overscan crop, user .pal upload, and Auto-Frameskip controls.

import {
  AMIGA_CHIP_RAM_OPTIONS_KB,
  AMIGA_FAST_RAM_OPTIONS_MB,
  AMIGA_SLOW_RAM_OPTIONS_KB,
  DEFAULT_AMIGA_RUNTIME_CONFIG,
  DEFAULT_ATARI_RUNTIME_CONFIG,
  DEFAULT_C64_RUNTIME_CONFIG,
  DEFAULT_COLECO_RUNTIME_CONFIG,
  DEFAULT_CPS_RUNTIME_CONFIG,
  DEFAULT_DC_RUNTIME_CONFIG,
  DEFAULT_DC_VIDEO_OPTIONS,
  DEFAULT_DOS_RUNTIME_CONFIG,
  DEFAULT_FMTOWNS_RUNTIME_CONFIG,
  DEFAULT_GB_RUNTIME_CONFIG,
  DEFAULT_GBA_VIDEO_OPTIONS,
  DEFAULT_LYNX_RUNTIME_CONFIG,
  DEFAULT_MCD_RUNTIME_CONFIG,
  DEFAULT_MCD_VIDEO_OPTIONS,
  DEFAULT_MD_RUNTIME_CONFIG,
  DEFAULT_MD_VIDEO_OPTIONS,
  DEFAULT_N64_RUNTIME_CONFIG,
  DEFAULT_N64_VIDEO_OPTIONS,
  DEFAULT_NEOGEO_RUNTIME_CONFIG,
  DEFAULT_NGP_RUNTIME_CONFIG,
  DEFAULT_PC88_RUNTIME_CONFIG,
  DEFAULT_PC98_RUNTIME_CONFIG,
  DEFAULT_PCE_PAD_CONFIG,
  DEFAULT_PCE_RUNTIME_CONFIG,
  DEFAULT_PCE_VIDEO_OPTIONS,
  DEFAULT_PSX_VIDEO_OPTIONS,
  DEFAULT_SATURN_RUNTIME_CONFIG,
  DEFAULT_SATURN_VIDEO_OPTIONS,
  DEFAULT_SEGA32X_RUNTIME_CONFIG,
  DEFAULT_SEGA32X_VIDEO_OPTIONS,
  DEFAULT_SMS_RUNTIME_CONFIG,
  DEFAULT_SMS_VIDEO_OPTIONS,
  DEFAULT_SNES_VIDEO_OPTIONS,
  DEFAULT_VB_RUNTIME_CONFIG,
  DEFAULT_WS_RUNTIME_CONFIG,
  DEFAULT_X68K_RUNTIME_CONFIG,
  DEFAULT_X68K_VIDEO_OPTIONS,
  DOS_RAM_SIZES_MB,
  FMTOWNS_RAM_SIZES_MB,
  X68K_RAM_SIZES_MB,
  type AmigaAudioFilterMode,
  type AmigaChipRamKb,
  type AmigaDeinterlaceMode,
  type AmigaFastRamMb,
  type AmigaModel,
  type AmigaRegion,
  type AmigaRuntimeConfig,
  type AmigaSlowRamKb,
  type AtariControllerMode,
  type AtariModel,
  type AtariPokeyMode,
  type AtariRegion,
  type AtariRuntimeConfig,
  type C64Region,
  type C64RuntimeConfig,
  type C64SidModel,
  type ColecoBiosMode,
  type ColecoControllerMode,
  type ColecoRegion,
  type ColecoRuntimeConfig,
  type CpsBoardProfile,
  type CpsPlayers,
  type CpsRegion,
  type CpsRotation,
  type CpsRuntimeConfig,
  type Dc3dScale,
  type DcCableKind,
  type DcMaplePorts,
  type DcRegion,
  type DcRuntimeConfig,
  type DisplayDescriptor,
  type DosMachineProfile,
  type DosRuntimeConfig,
  type FmTownsMachineProfile,
  type FmTownsRuntimeConfig,
  type FmTownsScanlineMode,
  type GbDmgPalettePreset,
  type GbHardwareProfile,
  type GbRuntimeConfig,
  type GbaVideoOptions,
  type LynxBiosMode,
  type LynxModel,
  type LynxOrientation,
  type LynxRuntimeConfig,
  type McdDeinterlaceMode,
  type McdPadMode,
  type McdRegion,
  type McdRuntimeConfig,
  type MdDeinterlaceMode,
  type MdRegion,
  type MdRuntimeConfig,
  type N643dScale,
  type N64ControllerPaks,
  type N64RdpMode,
  type N64Region,
  type N64RspMode,
  type N64RuntimeConfig,
  type Nds3dScale,
  type NdsDualScreenLayout,
  type NeoGeoBiosMode,
  type NeoGeoMachineMode,
  type NeoGeoRegion,
  type NeoGeoRuntimeConfig,
  type NgpBiosMode,
  type NgpLanguage,
  type NgpModel,
  type NgpMonoPalette,
  type NgpRuntimeConfig,
  type Pc88BootMode,
  type Pc88MachineProfile,
  type Pc88RuntimeConfig,
  type Pc98MachineProfile,
  type Pc98RuntimeConfig,
  type Pc98SoundBoard,
  type PceColorSpace,
  type PceHardwareProfile,
  type PceRuntimeConfig,
  type Psp3dScale,
  type Psx3dScale,
  type PsxDeinterlaceMode,
  type PsxRegion,
  type PsxVideoOptions,
  type Saturn3dScale,
  type SaturnCartSlot,
  type SaturnDeinterlaceMode,
  type SaturnPadMode,
  type SaturnRegion,
  type SaturnRuntimeConfig,
  type Sega32xRegion,
  type Sega32xRuntimeConfig,
  type SmsFmMode,
  type SmsProfile,
  type SmsRuntimeConfig,
  type SnesDeinterlaceMode,
  type SnesRegion,
  type SnesVideoOptions,
  type SystemSlug,
  type VbEyeSelect,
  type VbRuntimeConfig,
  type VbStereoMode,
  type WsModel,
  type WsMonoPalette,
  type WsOrientation,
  type WsRuntimeConfig,
  type X68kMachineProfile,
  type X68kRuntimeConfig,
  type X68kVideoOptions,
} from "../../abi/types.js";
import {
  cloneGbDmgPalette,
  gbRgbTripleToHex,
  parseHexToGbRgbTriple,
  resolveGbDmgPalette,
  type CalibrationConfig,
  type ParMode,
} from "../../renderer/calibration.js";
import { BUILT_IN_SHADERS, getBuiltInShaderMeta } from "../../renderer/post-shaders.js";
import type { BuiltInShaderId } from "../../renderer/types.js";
import {
  formatDipSwitchHex,
  parseDipSwitchByte,
  resolveSecondaryDisplayUiPolicy,
} from "../shell-policy.js";

export interface DisplayPanelState {
  systemSlug: SystemSlug;
  displays?: readonly DisplayDescriptor[];
  shaderId: BuiltInShaderId;
  activeShaderName: string;
  params: [number, number, number, number];
  calibration: CalibrationConfig;
  snesRegion: SnesRegion;
  snesVideoOptions: SnesVideoOptions;
  gbaVideoOptions: GbaVideoOptions;
  gbConfig: GbRuntimeConfig;
  psxRegion: PsxRegion;
  psxVideoOptions: PsxVideoOptions;
  pceConfig: PceRuntimeConfig;
  pc88Config: Pc88RuntimeConfig;
  pc98Config: Pc98RuntimeConfig;
  mdConfig: MdRuntimeConfig;
  smsConfig: SmsRuntimeConfig;
  x68kConfig: X68kRuntimeConfig;
  n64Config: N64RuntimeConfig;
  dcConfig: DcRuntimeConfig;
  saturnConfig: SaturnRuntimeConfig;
  sega32xConfig: Sega32xRuntimeConfig;
  neogeoConfig: NeoGeoRuntimeConfig;
  cpsConfig: CpsRuntimeConfig;
  wsConfig: WsRuntimeConfig;
  ngpConfig: NgpRuntimeConfig;
  vbConfig: VbRuntimeConfig;
  dosConfig?: DosRuntimeConfig;
  fmtownsConfig?: FmTownsRuntimeConfig;
  mcdConfig?: McdRuntimeConfig;
  c64Config?: C64RuntimeConfig;
  amigaConfig?: AmigaRuntimeConfig;
  colecoConfig?: ColecoRuntimeConfig;
  atariConfig?: AtariRuntimeConfig;
  atariActiveModel?: "atari2600" | "atari7800";
  lynxConfig?: LynxRuntimeConfig;
  autoFrameskip: boolean;
  paletteName: string;
}

export class WmulDisplayPanelElement extends HTMLElement {
  private state: DisplayPanelState = {
    systemSlug: "nes",
    shaderId: "nearest-integer",
    activeShaderName: "Nearest Integer",
    params: [0, 0, 0, 0],
    calibration: {
      parMode: "8:7",
      overscanCrop: true,
      integerScale: false,
      lcdColorCorrection: false,
      dualScreenLayout: "stacked",
      hingeGapPx: 0,
      scale3d: 1,
    },
    snesRegion: "ntsc",
    snesVideoOptions: { ...DEFAULT_SNES_VIDEO_OPTIONS },
    gbaVideoOptions: { ...DEFAULT_GBA_VIDEO_OPTIONS },
    gbConfig: {
      ...DEFAULT_GB_RUNTIME_CONFIG,
      customDmgPalette: cloneGbDmgPalette(DEFAULT_GB_RUNTIME_CONFIG.customDmgPalette),
    },
    psxRegion: "auto",
    psxVideoOptions: { ...DEFAULT_PSX_VIDEO_OPTIONS },
    pceConfig: {
      hardwareProfile: DEFAULT_PCE_RUNTIME_CONFIG.hardwareProfile,
      videoOptions: { ...DEFAULT_PCE_VIDEO_OPTIONS },
      padConfig: { ...DEFAULT_PCE_PAD_CONFIG },
    },
    pc88Config: { ...DEFAULT_PC88_RUNTIME_CONFIG },
    pc98Config: { ...DEFAULT_PC98_RUNTIME_CONFIG },
    mdConfig: {
      region: DEFAULT_MD_RUNTIME_CONFIG.region,
      padMode: DEFAULT_MD_RUNTIME_CONFIG.padMode,
      videoOptions: { ...DEFAULT_MD_VIDEO_OPTIONS },
    },
    smsConfig: {
      profile: DEFAULT_SMS_RUNTIME_CONFIG.profile,
      videoOptions: { ...DEFAULT_SMS_VIDEO_OPTIONS },
    },
    x68kConfig: {
      ...DEFAULT_X68K_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_X68K_VIDEO_OPTIONS },
    },
    n64Config: {
      ...DEFAULT_N64_RUNTIME_CONFIG,
      controllerPaks: [...DEFAULT_N64_RUNTIME_CONFIG.controllerPaks] as N64ControllerPaks,
      videoOptions: { ...DEFAULT_N64_VIDEO_OPTIONS },
    },
    dcConfig: {
      ...DEFAULT_DC_RUNTIME_CONFIG,
      maplePorts: [...DEFAULT_DC_RUNTIME_CONFIG.maplePorts] as DcMaplePorts,
      videoOptions: { ...DEFAULT_DC_VIDEO_OPTIONS },
    },
    saturnConfig: {
      ...DEFAULT_SATURN_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_SATURN_VIDEO_OPTIONS },
    },
    sega32xConfig: {
      ...DEFAULT_SEGA32X_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_SEGA32X_VIDEO_OPTIONS },
    },
    neogeoConfig: { ...DEFAULT_NEOGEO_RUNTIME_CONFIG },
    cpsConfig: { ...DEFAULT_CPS_RUNTIME_CONFIG },
    wsConfig: { ...DEFAULT_WS_RUNTIME_CONFIG },
    ngpConfig: { ...DEFAULT_NGP_RUNTIME_CONFIG },
    vbConfig: { ...DEFAULT_VB_RUNTIME_CONFIG },
    dosConfig: { ...DEFAULT_DOS_RUNTIME_CONFIG },
    fmtownsConfig: { ...DEFAULT_FMTOWNS_RUNTIME_CONFIG },
    mcdConfig: {
      ...DEFAULT_MCD_RUNTIME_CONFIG,
      videoOptions: { ...DEFAULT_MCD_VIDEO_OPTIONS },
    },
    c64Config: { ...DEFAULT_C64_RUNTIME_CONFIG },
    amigaConfig: { ...DEFAULT_AMIGA_RUNTIME_CONFIG },
    colecoConfig: { ...DEFAULT_COLECO_RUNTIME_CONFIG },
    atariConfig: { ...DEFAULT_ATARI_RUNTIME_CONFIG },
    atariActiveModel: "atari2600",
    lynxConfig: { ...DEFAULT_LYNX_RUNTIME_CONFIG },
    autoFrameskip: false,
    paletteName: "Built-in NTSC YIQ",
  };

  private rendered = false;

  connectedCallback(): void {
    if (!this.rendered) {
      this.render();
      this.rendered = true;
    }
  }

  update(patch: Partial<DisplayPanelState>): void {
    this.state = {
      ...this.state,
      ...patch,
      calibration: patch.calibration ? { ...patch.calibration } : this.state.calibration,
      snesVideoOptions: patch.snesVideoOptions
        ? { ...patch.snesVideoOptions }
        : this.state.snesVideoOptions,
      gbaVideoOptions: patch.gbaVideoOptions
        ? { ...patch.gbaVideoOptions }
        : this.state.gbaVideoOptions,
      gbConfig: patch.gbConfig
        ? {
            ...patch.gbConfig,
            customDmgPalette: cloneGbDmgPalette(patch.gbConfig.customDmgPalette),
          }
        : this.state.gbConfig,
      psxVideoOptions: patch.psxVideoOptions
        ? { ...patch.psxVideoOptions }
        : this.state.psxVideoOptions,
      pceConfig: patch.pceConfig
        ? {
            hardwareProfile: patch.pceConfig.hardwareProfile,
            videoOptions: { ...patch.pceConfig.videoOptions },
            padConfig: { ...patch.pceConfig.padConfig },
          }
        : this.state.pceConfig,
      pc88Config: patch.pc88Config
        ? { ...patch.pc88Config }
        : this.state.pc88Config,
      pc98Config: patch.pc98Config
        ? { ...patch.pc98Config }
        : this.state.pc98Config,
      mdConfig: patch.mdConfig
        ? {
            region: patch.mdConfig.region,
            padMode: patch.mdConfig.padMode,
            videoOptions: { ...patch.mdConfig.videoOptions },
          }
        : this.state.mdConfig,
      smsConfig: patch.smsConfig
        ? {
            profile: patch.smsConfig.profile,
            videoOptions: { ...patch.smsConfig.videoOptions },
          }
        : this.state.smsConfig,
      x68kConfig: patch.x68kConfig
        ? {
            ...patch.x68kConfig,
            videoOptions: { ...patch.x68kConfig.videoOptions },
          }
        : this.state.x68kConfig,
      n64Config: patch.n64Config
        ? {
            ...patch.n64Config,
            controllerPaks: [...patch.n64Config.controllerPaks] as N64ControllerPaks,
            videoOptions: { ...patch.n64Config.videoOptions },
          }
        : this.state.n64Config,
      dcConfig: patch.dcConfig
        ? {
            ...patch.dcConfig,
            maplePorts: [...patch.dcConfig.maplePorts] as DcMaplePorts,
            videoOptions: { ...patch.dcConfig.videoOptions },
          }
        : this.state.dcConfig,
      saturnConfig: patch.saturnConfig
        ? {
            ...patch.saturnConfig,
            videoOptions: { ...patch.saturnConfig.videoOptions },
          }
        : this.state.saturnConfig,
      sega32xConfig: patch.sega32xConfig
        ? {
            ...patch.sega32xConfig,
            videoOptions: { ...patch.sega32xConfig.videoOptions },
          }
        : this.state.sega32xConfig,
      neogeoConfig: patch.neogeoConfig
        ? { ...patch.neogeoConfig }
        : this.state.neogeoConfig,
      cpsConfig: patch.cpsConfig
        ? { ...patch.cpsConfig }
        : this.state.cpsConfig,
      wsConfig: patch.wsConfig
        ? { ...patch.wsConfig }
        : this.state.wsConfig,
      ngpConfig: patch.ngpConfig
        ? { ...patch.ngpConfig }
        : this.state.ngpConfig,
      vbConfig: patch.vbConfig
        ? { ...patch.vbConfig }
        : this.state.vbConfig,
      dosConfig: patch.dosConfig
        ? { ...patch.dosConfig }
        : this.state.dosConfig,
      fmtownsConfig: patch.fmtownsConfig
        ? { ...patch.fmtownsConfig }
        : this.state.fmtownsConfig,
      mcdConfig: patch.mcdConfig
        ? {
            ...patch.mcdConfig,
            videoOptions: { ...patch.mcdConfig.videoOptions },
          }
        : this.state.mcdConfig,
      c64Config: patch.c64Config ? { ...patch.c64Config } : this.state.c64Config,
      amigaConfig: patch.amigaConfig ? { ...patch.amigaConfig } : this.state.amigaConfig,
      colecoConfig: patch.colecoConfig ? { ...patch.colecoConfig } : this.state.colecoConfig,
      atariConfig: patch.atariConfig ? { ...patch.atariConfig } : this.state.atariConfig,
      lynxConfig: patch.lynxConfig ? { ...patch.lynxConfig } : this.state.lynxConfig,
      params: patch.params ? [...patch.params] : this.state.params,
    };
    if (this.rendered) {
      this.sync();
    }
  }

  private emit<T>(name: string, detail?: T): void {
    this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
  }

  private render(): void {
    const shaderOptions = BUILT_IN_SHADERS.map(
      (s) => `<option value="${s.id}">${s.name}</option>`,
    ).join("");

    this.innerHTML = `
      <section class="wmul-panel">
        <h3 class="wmul-panel-title">Display &amp; Post Shaders</h3>

        <div class="wmul-field">
          <label for="wmul-shader-select">Built-in MIT Shader</label>
          <select id="wmul-shader-select" class="wmul-select" data-el="shader-select">${shaderOptions}</select>
          <p class="wmul-hint" data-el="shader-desc"></p>
        </div>

        <div class="wmul-field" data-el="params-wrap">
          <label>Shader Parameters</label>
          <div class="wmul-param-grid" data-el="param-grid"></div>
        </div>

        <div class="wmul-field">
          <label>Custom Single-Pass Shader (<code>.wshader.json</code>)</label>
          <div class="wmul-row">
            <input type="file" accept=".json,.wshader.json" data-el="custom-shader-file" class="wmul-file-input" />
          </div>
          <p class="wmul-hint">Active: <strong data-el="active-shader">Nearest Integer</strong> (auto-falls back to Nearest Integer on compile error)</p>
        </div>

        <hr class="wmul-sep" />

        <div class="wmul-field">
          <label for="wmul-par-select">Pixel Aspect Ratio (PAR)</label>
          <select id="wmul-par-select" class="wmul-select" data-el="par">
            <option value="8:7">8:7 (NTSC NES / SNES)</option>
            <option value="1:1">1:1 (Square Pixels)</option>
            <option value="4:3">4:3 (Classic CRT)</option>
            <option value="3:4">3:4 (TATE Vertical CRT)</option>
            <option value="16:9">16:9 (Widescreen)</option>
          </select>
        </div>

        <div class="wmul-port-card" data-el="snes-video-card" hidden>
          <h4>SNES Video &amp; Calibration</h4>
          <div class="wmul-field">
            <label for="wmul-snes-region">Video Region</label>
            <select id="wmul-snes-region" class="wmul-select" data-el="snes-region">
              <option value="ntsc">NTSC (60.10 Hz · 224p)</option>
              <option value="pal">PAL (50.01 Hz · 239p)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="snes-pseudo-hires" />
            <span>Pseudo-HiRes Horizontal Blending</span>
          </label>
          <div class="wmul-field wmul-mt">
            <label for="wmul-snes-deinterlace">Deinterlace (448i Hi-Res)</label>
            <select id="wmul-snes-deinterlace" class="wmul-select" data-el="snes-deinterlace">
              <option value="weave">Weave (Full Field Merge)</option>
              <option value="bob">Bob (Field Line-Double)</option>
            </select>
          </div>
          <p class="wmul-hint">Dynamically scales 256×224, 256×239, 512×224 &amp; 512×448 without aspect jump.</p>
        </div>

        <div class="wmul-port-card" data-el="nds-video-card" hidden>
          <h4 data-el="dual-display-title">NDS Dual-Screen &amp; Hardware 3D</h4>
          <div class="wmul-field">
            <label for="wmul-nds-layout">Dual-Screen Layout</label>
            <select id="wmul-nds-layout" class="wmul-select" data-el="nds-layout">
              <option value="stacked">Stacked (Primary / Secondary)</option>
              <option value="side-by-side">Side-by-Side (Left / Right)</option>
              <option value="hybrid">Hybrid (Large Primary + Secondary Side)</option>
            </select>
          </div>
          <label class="wmul-slider-row" data-el="nds-hinge-wrap">
            <span>Physical Hinge Gap: <strong data-el="nds-hinge-val">0 px</strong></span>
            <input type="range" min="0" max="96" step="2" value="0" data-el="nds-hinge-gap" />
          </label>
          <div class="wmul-field wmul-mt" data-el="nds-3d-scale-wrap">
            <label for="wmul-nds-3d-scale">3D Internal Resolution (SHADER_NDS_3D)</label>
            <select id="wmul-nds-3d-scale" class="wmul-select" data-el="nds-3d-scale">
              <option value="1">1× Native (256×192)</option>
              <option value="2">2× HD (512×384)</option>
              <option value="3">3× (768×576)</option>
              <option value="4">4× Ultra (1024×768)</option>
            </select>
          </div>
          <p class="wmul-hint" data-el="dual-display-hint">Touch clicks/drags map accurately onto Display 1 across all layouts &amp; hinge gaps.</p>
        </div>

        <div class="wmul-port-card" data-el="psp-video-card" hidden>
          <h4>PSP Widescreen (16:9) &amp; Hardware GU 3D</h4>
          <div class="wmul-field">
            <label for="wmul-psp-3d-scale">GU 3D Internal Resolution (SHADER_PSP_GU)</label>
            <select id="wmul-psp-3d-scale" class="wmul-select" data-el="psp-3d-scale">
              <option value="1">1× Native (480×272 · 16:9)</option>
              <option value="2">2× HD (960×544 · 16:9)</option>
              <option value="3">3× FHD (1440×816 · 16:9)</option>
              <option value="4">4× Ultra (1920×1088 · 16:9)</option>
            </select>
          </div>
          <p class="wmul-hint">Renders GE display lists on WebGPU/WebGL2 with 8 Virtual EDRAM RTT targets &amp; zero CPU readback stalls.</p>
        </div>

        <div class="wmul-port-card" data-el="gba-video-card" hidden>
          <h4>GBA Display &amp; Calibration (240×160 · 3:2)</h4>
          <label class="wmul-check">
            <input type="checkbox" data-el="gba-lcd-color-correction" />
            <span>GBA LCD Color Correction (Reflective Gamma LUT)</span>
          </label>
          <p class="wmul-hint">Applies authentic GBA reflective LCD color correction inside the 2D PPU; disable for raw RGB555 output.</p>
        </div>

        <div class="wmul-port-card" data-el="gb-video-card" hidden>
          <h4>GB / GBC Display (160×144 · 10:9)</h4>
          <div class="wmul-field">
            <label for="wmul-gb-profile">Hardware Profile</label>
            <select id="wmul-gb-profile" class="wmul-select" data-el="gb-profile">
              <option value="auto">Auto (Header $0143 Detection)</option>
              <option value="dmg">DMG (Monochrome 4-Shade)</option>
              <option value="cgb">CGB (Color + Double-Speed)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-gb-dmg-palette">DMG 4-Shade Palette</label>
            <select id="wmul-gb-dmg-palette" class="wmul-select" data-el="gb-dmg-palette">
              <option value="classic-olive">Classic Olive</option>
              <option value="pocket-gray">Pocket Gray</option>
              <option value="custom">Custom (4-Color RGB)</option>
            </select>
          </div>
          <div class="wmul-gb-palette-grid" data-el="gb-custom-palette-grid">
            <label class="wmul-gb-swatch">
              <span>Shade 0</span>
              <input type="color" data-gb-shade="0" value="#e0f8d0" aria-label="DMG Shade 0 (Lightest)" />
            </label>
            <label class="wmul-gb-swatch">
              <span>Shade 1</span>
              <input type="color" data-gb-shade="1" value="#88c070" aria-label="DMG Shade 1 (Light)" />
            </label>
            <label class="wmul-gb-swatch">
              <span>Shade 2</span>
              <input type="color" data-gb-shade="2" value="#346856" aria-label="DMG Shade 2 (Dark)" />
            </label>
            <label class="wmul-gb-swatch">
              <span>Shade 3</span>
              <input type="color" data-gb-shade="3" value="#081820" aria-label="DMG Shade 3 (Darkest)" />
            </label>
          </div>
          <label class="wmul-check wmul-mt">
            <input type="checkbox" data-el="gb-cgb-color-correction" />
            <span>CGB LCD Color-Correction Matrix</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="gb-lcd-dot-grid" />
            <span>LCD Dot-Grid Post Shader (MIT)</span>
          </label>
          <p class="wmul-hint">160×144 native 1:1 PAR (10:9) at 59.7275 Hz. Pick any swatch to customize the 4-color DMG palette.</p>
        </div>

        <div class="wmul-port-card" data-el="psx-video-card" hidden>
          <h4>PSX Hardware 3D (SHADER_PSX_3D · 4:3)</h4>
          <div class="wmul-field">
            <label for="wmul-psx-region">Video Region</label>
            <select id="wmul-psx-region" class="wmul-select" data-el="psx-region">
              <option value="auto">Auto (Disc Header)</option>
              <option value="ntsc">NTSC (59.94 Hz)</option>
              <option value="pal">PAL (50.00 Hz)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-psx-3d-scale">3D Internal Resolution (SHADER_PSX_3D)</label>
            <select id="wmul-psx-3d-scale" class="wmul-select" data-el="psx-3d-scale">
              <option value="1">1× Native (256×240 – 640×480)</option>
              <option value="2">2× HD (up to 1280×960)</option>
              <option value="3">3× (up to 1920×1440)</option>
              <option value="4">4× Ultra (up to 2560×1920)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="psx-pgxp" />
            <span>PGXP Perspective Correction (Anti-Warp / Sub-Pixel)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="psx-dithering" />
            <span>4×4 PSX Bayer Dithering (15-bit RGB555)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="psx-true-color-24" />
            <span>24-bit True Color Output (Bypass 15-bit Quantization)</span>
          </label>
          <div class="wmul-field wmul-mt">
            <label for="wmul-psx-deinterlace">Deinterlace (480i Interlaced)</label>
            <select id="wmul-psx-deinterlace" class="wmul-select" data-el="psx-deinterlace">
              <option value="weave">Weave (Full Field Merge)</option>
              <option value="bob">Bob (Field Line-Double)</option>
            </select>
          </div>
          <p class="wmul-hint">Unified WebGPU + WebGL2 SHADER_PSX_3D with 1 MiB VRAM Virtual RTT and 4 semi-transparency blend modes.</p>
        </div>

        <div class="wmul-port-card" data-el="pce-video-card" hidden>
          <h4>PCE / SuperGrafx Video &amp; Hardware</h4>
          <div class="wmul-field">
            <label for="wmul-pce-profile">Hardware Profile</label>
            <select id="wmul-pce-profile" class="wmul-select" data-el="pce-profile">
              <option value="auto">Auto (HuCard / SGX / CD-ROM²)</option>
              <option value="pce">PC Engine / TG-16 (8 KiB RAM)</option>
              <option value="supergrafx">SuperGrafx (Dual VDC + VPC · 32 KiB)</option>
              <option value="cdrom2">CD-ROM² (64 KiB CD RAM + ADPCM)</option>
              <option value="super-cdrom2">Super CD-ROM² (256 KiB CD RAM)</option>
              <option value="arcade-card">Arcade Card (2 MiB DRAM · 4f Rewind)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-pce-color-space">VCE Color Space (9-bit 512 Colors)</label>
            <select id="wmul-pce-color-space" class="wmul-select" data-el="pce-color-space">
              <option value="rgb">RGB (Linear 9-bit VCE Output)</option>
              <option value="composite">Composite (NTSC Composite Color Matrix)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="pce-sprite-limit" />
            <span>16-Sprite / Scanline Limit (uncheck for No-Sprite-Limit)</span>
          </label>
          <p class="wmul-hint">Dynamic 256 / 341 / 512 px × 224–242 px @ 59.86 Hz. Defaults to 4:3 DAR with optional 1:1 PAR and overscan crop.</p>
        </div>

        <div class="wmul-port-card" data-el="pc88-video-card" hidden>
          <h4>PC-8801 Hardware Profile &amp; CRT Display (640×400 · 4:3)</h4>
          <div class="wmul-field">
            <label for="wmul-pc88-profile">Machine Profile</label>
            <select id="wmul-pc88-profile" class="wmul-select" data-el="pc88-profile">
              <option value="mk2sr">PC-8801mkII SR (4 MHz · YM2203 OPN)</option>
              <option value="ma">PC-8801MA (8 MHz · YM2608 OPNA Sound Board II)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-pc88-mode">Boot Mode (DIP Switch)</label>
            <select id="wmul-pc88-mode" class="wmul-select" data-el="pc88-mode">
              <option value="v2">V2 (SR Analog 512-Color · 55.42 Hz)</option>
              <option value="v1h">V1H (High-Speed 8801 · 55.42 Hz)</option>
              <option value="v1s">V1S (Standard 4 MHz Compat · 55.42 Hz)</option>
              <option value="n">N (N-BASIC · 15 kHz 200-Line · 60.05 Hz)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="pc88-scanlines200" />
            <span>200-Line CRT Scanlines (Interleaved Dark Lines)</span>
          </label>
          <p class="wmul-hint">640×200 (line-doubled or scanlined) &amp; native 640×400 high-res text/Kanji at 4:3 DAR with 8-of-512 analog RGB palette.</p>
        </div>

        <div class="wmul-port-card" data-el="pc98-video-card" hidden>
          <h4>PC-9801 / PC-9821 Profile, Sound Board &amp; CRT (640×400 / 640×480 · 4:3)</h4>
          <div class="wmul-field">
            <label for="wmul-pc98-profile">Machine Profile</label>
            <select id="wmul-pc98-profile" class="wmul-select" data-el="pc98-profile">
              <option value="pc9801vm">PC-9801VM (NEC V30 · 26K OPN · GRCG)</option>
              <option value="pc9801vx">PC-9801VX (80286 · 86 OPNA · GRCG/EGC)</option>
              <option value="pc9821">PC-9821 (80386DX + x87 · PEGC 256-Color · JIT)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-pc98-sound">Sound Board</label>
            <select id="wmul-pc98-sound" class="wmul-select" data-el="pc98-sound">
              <option value="auto">Auto (Profile Default)</option>
              <option value="26k">PC-9801-26K (YM2203 OPN)</option>
              <option value="86">PC-9801-86 (YM2608 OPNA + PCM FIFO)</option>
              <option value="86-cs4231">PC-9801-86 + CS4231 WSS (PC-9821)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="pc98-scanlines24k" />
            <span>24 kHz Scanlines (24.8 kHz 400-Line CRT Effect)</span>
          </label>
          <p class="wmul-hint">Supports 24.8 kHz 640×400 (56.42 Hz) 16-color GDC/GRCG/EGC &amp; 31.4 kHz 640×480 (60.0 Hz) 256-color PC-9821 PEGC at 4:3 DAR.</p>
        </div>

        <div class="wmul-port-card" data-el="md-video-card" hidden>
          <h4>Mega Drive Video &amp; Audio Calibration (320×224 / 448i · 4:3)</h4>
          <div class="wmul-field">
            <label for="wmul-md-region">Console Region</label>
            <select id="wmul-md-region" class="wmul-select" data-el="md-region">
              <option value="auto">Auto (Cartridge Header)</option>
              <option value="ntsc-u">NTSC-U (59.92 Hz · Export)</option>
              <option value="ntsc-j">NTSC-J (59.92 Hz · Domestic)</option>
              <option value="pal">PAL (49.70 Hz · Europe)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-md-deinterlace">Deinterlace (Mode 2 · 320×448i)</label>
            <select id="wmul-md-deinterlace" class="wmul-select" data-el="md-deinterlace">
              <option value="weave">Weave (Full Field Merge)</option>
              <option value="bob">Bob (Field Line-Double)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="md-composite-blend" />
            <span>Composite / Dither Horizontal Blend</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="md-sprite-limit" />
            <span>20-Sprite / Scanline Limit (uncheck for No-Sprite-Limit)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="md-ym2612-ladder" />
            <span>YM2612 Hardware DAC Ladder Effect</span>
          </label>
          <p class="wmul-hint">Supports H40 (320×224), H32 (256×224), and Interlace Mode 2 (320×448) at 4:3 DAR with 9-bit CRAM nonlinear DAC.</p>
        </div>

        <div class="wmul-port-card" data-el="sms-video-card" hidden>
          <h4>SMS / Game Gear Profile, FM &amp; LCD Calibration</h4>
          <div class="wmul-field">
            <label for="wmul-sms-profile">Hardware Profile</label>
            <select id="wmul-sms-profile" class="wmul-select" data-el="sms-profile">
              <option value="auto">Auto (Extension &amp; Header)</option>
              <option value="sms-ntsc">Master System (NTSC · 59.92 Hz)</option>
              <option value="sms-pal">Master System (PAL · 49.70 Hz)</option>
              <option value="sms-japan-fm">Master System Japan + FM Sound Unit</option>
              <option value="game-gear">Game Gear (160×144 · 12-Bit Color)</option>
              <option value="sg1000">SG-1000 (TMS9918A Compat)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-sms-fm-mode">YM2413 FM Sound Unit</label>
            <select id="wmul-sms-fm-mode" class="wmul-select" data-el="sms-fm-mode">
              <option value="auto">Auto (Profile Default)</option>
              <option value="on">Force On (YM2413 + PSG)</option>
              <option value="off">Off (PSG Only)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="sms-sprite-limit" />
            <span>8-Sprite / Scanline Limit (uncheck for No-Sprite-Limit)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="sms-gg-lcd-cc" />
            <span>Game Gear LCD Color Correction</span>
          </label>
          <p class="wmul-hint">SMS Mode 4 (256×192 / 224 / 240 · 4:3 DAR) &amp; Game Gear (160×144 · 4096 colors · stereo PSG).</p>
        </div>

        <div class="wmul-port-card" data-el="x68k-video-card" hidden>
          <h4>X68000 / X68030 Hardware &amp; CRTC Layers (4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-x68k-profile">Machine Profile</label>
            <select id="wmul-x68k-profile" class="wmul-select" data-el="x68k-profile">
              <option value="x68000-ace">X68000 Ace (10 MHz MC68000)</option>
              <option value="x68000-xvi">X68000 XVI (16 MHz MC68000)</option>
              <option value="x68030">X68030 (25 MHz MC68030 + PMMU + 68881/68882 FPU)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-x68k-ram">Main RAM Size (2–12 MiB)</label>
            <select id="wmul-x68k-ram" class="wmul-select" data-el="x68k-ram">
              ${X68K_RAM_SIZES_MB.map((mb) => `<option value="${mb}">${mb} MiB Main RAM</option>`).join("")}
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="x68k-scanlines" />
            <span>CRT Scanlines (MIT Lightweight CRT)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="x68k-layer-text" />
            <span>Text Plane (1024×1024 TVRAM)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="x68k-layer-gvram" />
            <span>Graphics Plane (GVRAM 16 / 256 / 65536 Colors)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="x68k-layer-sprites" />
            <span>Cynthia Sprites (128 × 16×16)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="x68k-layer-bg" />
            <span>Cynthia Tile BG0 / BG1</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="x68k-extended-sprites" />
            <span>Extended Sprite Limit (Bypass 32/Scanline Cap)</span>
          </label>
          <p class="wmul-hint">Dynamic CRTC resolutions (256×256 @ 61.46 Hz, 512×512 / 768×512 / 1024×512 @ 55.45 Hz, progressive &amp; interlaced). Defaults to 4:3 DAR with 1:1 PAR toggle above.</p>
        </div>

        <div class="wmul-port-card" data-el="n64-video-card" hidden>
          <h4>N64 RCP / RDP (SHADER_N64_RDP · 4:3 / 16:9)</h4>
          <div class="wmul-field">
            <label for="wmul-n64-region">Video Region</label>
            <select id="wmul-n64-region" class="wmul-select" data-el="n64-region">
              <option value="auto">Auto (Cartridge Header)</option>
              <option value="ntsc">NTSC (59.94 Hz)</option>
              <option value="pal">PAL (50.00 Hz)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-n64-rsp-mode">RSP Execution Mode</label>
            <select id="wmul-n64-rsp-mode" class="wmul-select" data-el="n64-rsp-mode">
              <option value="lle">RSP LLE (Exact Microcode / VU)</option>
              <option value="hle">RSP HLE (Fast Audio/Graphics ABI)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-n64-rdp-mode">RDP Renderer Pipeline</label>
            <select id="wmul-n64-rdp-mode" class="wmul-select" data-el="n64-rdp-mode">
              <option value="webgpu-lle">WebGPU Compute Parallel LLE RDP</option>
              <option value="hle">HLE SHADER_N64_RDP (WebGPU / WebGL2 Fallback)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-n64-3d-scale">Internal Resolution Scale (1×–4×)</label>
            <select id="wmul-n64-3d-scale" class="wmul-select" data-el="n64-3d-scale">
              <option value="1">1× Native (320×240 – 640×480)</option>
              <option value="2">2× HD (640×480 – 1280×960)</option>
              <option value="3">3× (960×720 – 1920×1440)</option>
              <option value="4">4× Ultra (1280×960 – 2560×1920)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-n64-expansion-pak">RDRAM Memory (Expansion Pak)</label>
            <select id="wmul-n64-expansion-pak" class="wmul-select" data-el="n64-expansion-pak">
              <option value="8mb">8 MiB (Expansion Pak Enabled)</option>
              <option value="4mb">4 MiB (Standard Jumper Pak)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="n64-vi-aa-divot" />
            <span>VI Anti-Aliasing &amp; Divot Filter</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="n64-vi-gamma" />
            <span>VI Hardware Gamma Curve</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="n64-widescreen" />
            <span>16:9 Widescreen Aspect (Off by default; 4:3 DAR native)</span>
          </label>
          <p class="wmul-hint">Executes 64-bit RDP command lists via WebGPU Compute Parallel LLE RDP with automatic HLE SHADER_N64_RDP fallback on WebGL2.</p>
        </div>

        <div class="wmul-port-card" data-el="dc-video-card" hidden>
          <h4>Dreamcast PowerVR2 CLX2 (SHADER_DC_PVR2 · VGA 480p / OIT)</h4>
          <div class="wmul-field">
            <label for="wmul-dc-region">Console Region</label>
            <select id="wmul-dc-region" class="wmul-select" data-el="dc-region">
              <option value="auto">Auto (IP.BIN Header)</option>
              <option value="ntsc-u">NTSC-U (USA)</option>
              <option value="ntsc-j">NTSC-J (Japan)</option>
              <option value="pal">PAL (50.00 Hz)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-dc-cable">Video Output Cable</label>
            <select id="wmul-dc-cable" class="wmul-select" data-el="dc-cable">
              <option value="vga">VGA Box (640×480p · 60.00 Hz)</option>
              <option value="rgb">RGB SCART (59.94 / 50.00 Hz)</option>
              <option value="composite">Composite (59.94 / 50.00 Hz)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-dc-3d-scale">PowerVR2 Internal Scale (1×–4×)</label>
            <select id="wmul-dc-3d-scale" class="wmul-select" data-el="dc-3d-scale">
              <option value="1">1× Native (640×480)</option>
              <option value="2">2× HD (1280×960)</option>
              <option value="3">3× (1920×1440)</option>
              <option value="4">4× Ultra (2560×1920)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="dc-oit" />
            <span>WebGPU Per-Pixel OIT (Order-Independent Transparency)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="dc-modvol" />
            <span>2-Volume Modifier Shadows</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="dc-widescreen" />
            <span>16:9 Widescreen Aspect (Off by default; 4:3 DAR native)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="dc-show-vmu-lcd" />
            <span>Show 48×32 VMU Secondary LCD Bezel (display_id = 1)</span>
          </label>
          <p class="wmul-hint">WebGPU First-Class per-pixel OIT &amp; 2-volume modifier shadows with clean approximate WebGL2 multi-pass alpha fallback.</p>
        </div>

        <div class="wmul-port-card" data-el="saturn-video-card" hidden>
          <h4>Sega Saturn VDP1 / VDP2 (SHADER_SATURN_VDP1 · 4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-saturn-region">Console Region</label>
            <select id="wmul-saturn-region" class="wmul-select" data-el="saturn-region">
              <option value="auto">Auto (IP.BIN Header)</option>
              <option value="ntsc-j">NTSC-J (Japan · 59.94 Hz)</option>
              <option value="ntsc-u">NTSC-U (USA · 59.94 Hz)</option>
              <option value="pal">PAL (Europe · 50.00 Hz)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-saturn-cart-slot">Cartridge Slot</label>
            <select id="wmul-saturn-cart-slot" class="wmul-select" data-el="saturn-cart-slot">
              <option value="auto">Auto (Game-Detected)</option>
              <option value="none">None (Empty Slot)</option>
              <option value="ram-1m">1 MiB Extended RAM Cart</option>
              <option value="ram-4m">4 MiB Extended RAM Cart</option>
              <option value="bup-512k">512 KiB Backup Memory Cart</option>
              <option value="bup-4m">4 MiB Backup Memory Cart</option>
              <option value="rom">ROM Cartridge (CS0)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-saturn-display-pad-mode">Controller Mode</label>
            <select id="wmul-saturn-display-pad-mode" class="wmul-select" data-el="saturn-display-pad-mode">
              <option value="standard-6btn">Standard 6-Button Control Pad</option>
              <option value="3d-pad">3D Control Pad (Analog LX/LY + LT/RT)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-saturn-3d-scale">VDP1 Internal Scale (1×–4×)</label>
            <select id="wmul-saturn-3d-scale" class="wmul-select" data-el="saturn-3d-scale">
              <option value="1">1× Native (320×224 – 704×480)</option>
              <option value="2">2× HD (640×448 – 1408×960)</option>
              <option value="3">3× (960×672 – 2112×1440)</option>
              <option value="4">4× Ultra (1280×896 – 2816×1920)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="saturn-mesh-smooth" />
            <span>VDP1 Mesh Smooth 50% Alpha (replaces checkerboard dither)</span>
          </label>
          <div class="wmul-field wmul-mt">
            <label for="wmul-saturn-deinterlace">Deinterlace (448i / 480i Hi-Res)</label>
            <select id="wmul-saturn-deinterlace" class="wmul-select" data-el="saturn-deinterlace">
              <option value="weave">Weave (Full Field Merge)</option>
              <option value="bob">Bob (Field Line-Double)</option>
            </select>
          </div>
          <label class="wmul-check wmul-mt">
            <input type="checkbox" data-el="saturn-wasm-jit" />
            <span>Dual-SH-2 WASM JIT (disable for pure interpreter)</span>
          </label>
          <p class="wmul-hint">Unified WebGPU + WebGL2 SHADER_SATURN_VDP1 with distorted-quad projective UVs, Gouraud tint, VDP1 Virtual RTT compositing, and VDP2 scroll/RBG0 layers.</p>
        </div>

        <div class="wmul-port-card" data-el="32x-video-card" hidden>
          <h4>Sega 32X SuperVDP + Mega Drive VDP (320×224 · 4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-32x-region">Console Region</label>
            <select id="wmul-32x-region" class="wmul-select" data-el="32x-region">
              <option value="auto">Auto (Cartridge Header)</option>
              <option value="ntsc-u">NTSC-U (59.92 Hz · Export)</option>
              <option value="ntsc-j">NTSC-J (59.92 Hz · Domestic)</option>
              <option value="pal">PAL (49.70 Hz · Europe)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="32x-composite-blend" />
            <span>Composite / Dither Horizontal Blend</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="32x-wasm-jit" />
            <span>Dual-SH-2 WASM JIT (disable for pure interpreter)</span>
          </label>
          <p class="wmul-hint">Composites 32X SuperVDP (RGB555 Direct / Packed / RLE) with Mega Drive VDP &amp; PWM stereo audio at 4:3 DAR.</p>
        </div>

        <div class="wmul-port-card" data-el="neogeo-video-card" hidden>
          <h4>SNK Neo Geo LSPC2 Video &amp; Hardware (320×224 · 4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-neogeo-machine-mode">Machine Mode</label>
            <select id="wmul-neogeo-machine-mode" class="wmul-select" data-el="neogeo-machine-mode">
              <option value="aes">AES Home Console (59.5995 Hz · Memory Card)</option>
              <option value="mvs">MVS Arcade System (59.1856 Hz · NVRAM &amp; DIPs)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-neogeo-region">Region</label>
            <select id="wmul-neogeo-region" class="wmul-select" data-el="neogeo-region">
              <option value="us">USA / Export</option>
              <option value="jp">Japan</option>
              <option value="eu">Europe</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-neogeo-bios-mode">BIOS Mode</label>
            <select id="wmul-neogeo-bios-mode" class="wmul-select" data-el="neogeo-bios-mode">
              <option value="auto">Auto (BYO if loaded, else Clean-Room HLE)</option>
              <option value="hle">Clean-Room HLE BIOS</option>
              <option value="bios">Local BYO 128 KiB BIOS</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="neogeo-crop-overscan" />
            <span>Crop Horizontal Overscan (320×224 → 304×224)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="neogeo-sprite-limit" />
            <span>Hardware 96 Sprites / Scanline Limit</span>
          </label>
          <div class="wmul-field wmul-mt">
            <label for="wmul-neogeo-dip-switches">MVS Hardware DIP Switches (<code>0x00</code>–<code>0xFF</code> or 0–255) · <code data-el="neogeo-dip-hex">0x00</code></label>
            <input id="wmul-neogeo-dip-switches" type="text" inputmode="text" spellcheck="false" autocomplete="off" placeholder="0x00" class="wmul-input wmul-input--sm" data-el="neogeo-dip-switches" />
          </div>
          <p class="wmul-hint">LSPC2 380-sprite vertical-strip renderer with shrink tables, Fix layer, YM2610 OPNB audio &amp; zero proprietary decryption keys.</p>
        </div>

        <div class="wmul-port-card" data-el="cps-video-card" hidden>
          <h4>Capcom CPS-1 / CPS-2 PPU, TATE Rotation &amp; Board (59.6374 Hz)</h4>
          <div class="wmul-field">
            <label for="wmul-cps-board">Hardware Board Profile</label>
            <select id="wmul-cps-board" class="wmul-select" data-el="cps-board">
              <option value="auto">Auto (ROM-Detected)</option>
              <option value="cps1">CPS-1 (10 MHz · YM2151 + OKI6295)</option>
              <option value="cps1-qsound">CPS-1 QSound (12 MHz · Clean-Room HLE QSound)</option>
              <option value="cps2">CPS-2 (16 MHz · HLE QSound · Extended Objects)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-cps-rotation">Screen Orientation (TATE Support)</label>
            <select id="wmul-cps-rotation" class="wmul-select" data-el="cps-rotation">
              <option value="normal">Normal 0° (384×224 · 4:3 DAR Landscape)</option>
              <option value="tate-cw">TATE 90° CW (224×384 · 3:4 DAR Vertical)</option>
              <option value="tate-ccw">TATE 270° CCW (224×384 · 3:4 DAR Vertical)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="cps-tate-rotate-controls" />
            <span>Auto-Rotate D-Pad Axes in TATE Mode</span>
          </label>
          <div class="wmul-field wmul-mt">
            <label for="wmul-cps-players">Player Ports</label>
            <select id="wmul-cps-players" class="wmul-select" data-el="cps-players">
              <option value="2">2P (6-Button Fighting Layout)</option>
              <option value="4">4P (Arcade Co-Op Layout)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-cps-region">Region</label>
            <select id="wmul-cps-region" class="wmul-select" data-el="cps-region">
              <option value="us">USA / World</option>
              <option value="jp">Japan</option>
              <option value="eu">Europe</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="cps-qsound-echo" />
            <span>Clean-Room HLE QSound Spatial Echo</span>
          </label>
          <div class="wmul-row wmul-mt">
            <label class="wmul-field">
              <span>DIP A (<code data-el="cps-dip-a-hex">0xFF</code>)</span>
              <input type="text" inputmode="text" spellcheck="false" autocomplete="off" placeholder="0xFF" class="wmul-input wmul-input--sm" data-el="cps-dip-a" />
            </label>
            <label class="wmul-field">
              <span>DIP B (<code data-el="cps-dip-b-hex">0xFF</code>)</span>
              <input type="text" inputmode="text" spellcheck="false" autocomplete="off" placeholder="0xFF" class="wmul-input wmul-input--sm" data-el="cps-dip-b" />
            </label>
            <label class="wmul-field">
              <span>DIP C (<code data-el="cps-dip-c-hex">0xFF</code>)</span>
              <input type="text" inputmode="text" spellcheck="false" autocomplete="off" placeholder="0xFF" class="wmul-input wmul-input--sm" data-el="cps-dip-c" />
            </label>
          </div>
          <p class="wmul-hint">Scroll 1/2/3 + Rowscroll + Objects + Starfield with crisp 224×384 (3:4 DAR) TATE vertical mode. Zero Kabuki/CPS-2 XOR keys or QSound DSP ROMs.</p>
        </div>

        <div class="wmul-port-card" data-el="ws-video-card" hidden>
          <h4>Bandai WonderSwan / Color Display &amp; TATE (75.4717 Hz · 1:1 PAR)</h4>
          <div class="wmul-field">
            <label for="wmul-ws-model">Hardware Model</label>
            <select id="wmul-ws-model" class="wmul-select" data-el="ws-model">
              <option value="auto">Auto (Cartridge Footer)</option>
              <option value="mono">WonderSwan Mono (16 KiB RAM · 8-Shade)</option>
              <option value="color">WonderSwan Color (64 KiB RAM · 4096 Colors)</option>
              <option value="swancrystal">SwanCrystal (TFT LCD)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-ws-orientation">Screen Orientation (Dynamic TATE 90° CCW)</label>
            <select id="wmul-ws-orientation" class="wmul-select" data-el="ws-orientation">
              <option value="auto">Auto (Cartridge Header)</option>
              <option value="horizontal">Horizontal Landscape (224×144 · 14:9)</option>
              <option value="vertical">Vertical TATE 90° CCW (144×224 · 9:14)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="ws-auto-rotate-controls" />
            <span>Auto-Rotate Dual-D-Pad (X1–X4 / Y1–Y4) in Vertical TATE</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="ws-lcd-color-correction" />
            <span>Reflective TFT LCD Color Correction</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="ws-lcd-persistence" />
            <span>Mono LCD Frame Persistence (Anti-Flicker)</span>
          </label>
          <div class="wmul-field wmul-mt">
            <label for="wmul-ws-mono-palette">Mono 8-Shade Palette</label>
            <select id="wmul-ws-mono-palette" class="wmul-select" data-el="ws-mono-palette">
              <option value="classic">Classic FSTN Olive</option>
              <option value="grayscale">Neutral Grayscale</option>
              <option value="amber">Warm Amber</option>
            </select>
          </div>
          <p class="wmul-hint">Supports live mid-game Horizontal ↔ Vertical 90° CCW TATE switching (224×144 ↔ 144×224) at 75.4717 Hz.</p>
        </div>

        <div class="wmul-port-card" data-el="ngp-video-card" hidden>
          <h4>SNK Neo Geo Pocket / Color K1GE / K2GE (160×152 · 59.9502 Hz)</h4>
          <div class="wmul-field">
            <label for="wmul-ngp-model">Hardware Model</label>
            <select id="wmul-ngp-model" class="wmul-select" data-el="ngp-model">
              <option value="auto">Auto (Cartridge Header)</option>
              <option value="mono">Neo Geo Pocket Mono (K1GE 8-Shade)</option>
              <option value="color">Neo Geo Pocket Color (K2GE 4096 Colors)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-ngp-language">System Language</label>
            <select id="wmul-ngp-language" class="wmul-select" data-el="ngp-language">
              <option value="en">English (EN)</option>
              <option value="jp">Japanese (JP)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-ngp-bios-mode">BIOS Mode</label>
            <select id="wmul-ngp-bios-mode" class="wmul-select" data-el="ngp-bios-mode">
              <option value="auto">Auto (BYO if loaded, else Clean-Room HLE)</option>
              <option value="hle">Clean-Room HLE BIOS</option>
              <option value="bios">Local BYO 64 KiB BIOS</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="ngp-lcd-color-correction" />
            <span>K2GE Reflective LCD Color Correction</span>
          </label>
          <div class="wmul-field wmul-mt">
            <label for="wmul-ngp-mono-palette">K1GE Monochrome Palette</label>
            <select id="wmul-ngp-mono-palette" class="wmul-select" data-el="ngp-mono-palette">
              <option value="grayscale">Grayscale</option>
              <option value="k1ge-green">K1GE Green</option>
              <option value="k1ge-amber">K1GE Amber</option>
              <option value="k1ge-red">K1GE Red</option>
            </select>
          </div>
          <p class="wmul-hint">160×152 (20:19 · 1:1 PAR) with HBlank MicroDMA, T6W28 stereo PSG + Dual DAC, and sparse OPFS Flash saves.</p>
        </div>

        <div class="wmul-port-card" data-el="vb-video-card" hidden>
          <h4>Nintendo Virtual Boy VIP Stereoscopic 3D (50.2715 Hz)</h4>
          <div class="wmul-field">
            <label for="wmul-vb-stereo-mode">Stereoscopic Presentation Mode</label>
            <select id="wmul-vb-stereo-mode" class="wmul-select" data-el="vb-stereo-mode">
              <option value="anaglyph-red-cyan">Anaglyph 3D (Red / Cyan · 384×224)</option>
              <option value="anaglyph-red-blue">Anaglyph 3D (Red / Blue · 384×224)</option>
              <option value="sbs-3d">Side-by-Side 3D (Full Dual-Eye · 768×224)</option>
              <option value="2d-red">2D Monochrome Red (384×224)</option>
              <option value="2d-grayscale">2D High-Contrast Grayscale (384×224)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-vb-eye-select">2D Single-Eye Select</label>
            <select id="wmul-vb-eye-select" class="wmul-select" data-el="vb-eye-select">
              <option value="left">Left Eye</option>
              <option value="right">Right Eye</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-vb-ghosting">Anaglyph Anti-Ghosting: <strong data-el="vb-ghosting-val">0%</strong></label>
            <input id="wmul-vb-ghosting" type="range" min="0" max="100" step="1" value="0" data-el="vb-ghosting" />
          </div>
          <div class="wmul-field">
            <label for="wmul-vb-parallax">Stereo Parallax Scale: <strong data-el="vb-parallax-val">100%</strong></label>
            <input id="wmul-vb-parallax" type="range" min="0" max="200" step="5" value="100" data-el="vb-parallax" />
          </div>
          <p class="wmul-hint">Dual-eye VIP renderer (384×224 12:7 in 2D/Anaglyph, 768×224 24:7 in Side-by-Side 3D) with 6-ch VSU audio.</p>
        </div>

        <div class="wmul-port-card" data-el="dos-video-card" hidden>
          <h4>IBM PC / MS-DOS Hardware, VGA/CGA &amp; JIT (4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-dos-profile">Machine Profile</label>
            <select id="wmul-dos-profile" class="wmul-select" data-el="dos-profile">
              <option value="pcxt8086">IBM PC/XT (8086 · 4.77 MHz · CGA)</option>
              <option value="pcat286">IBM PC/AT (80286 · 12 MHz · EGA/VGA)</option>
              <option value="pc386dx">IBM PC 386DX (33 MHz + x87 · VGA/SVGA)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-dos-ram">System RAM (1–64 MiB)</label>
            <select id="wmul-dos-ram" class="wmul-select" data-el="dos-ram">
              ${DOS_RAM_SIZES_MB.map((mb) => `<option value="${mb}">${mb} MiB RAM</option>`).join("")}
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="dos-cga-composite" />
            <span>CGA NTSC Composite Artifact Color Blend</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="dos-wasm-jit" />
            <span>x86 Stage 2 WASM JIT (experimental; off by default)</span>
          </label>
          <p class="wmul-hint">Supports CGA/EGA/VGA Mode 13h (320×200), Mode X, 640×400 text @ 70.086 Hz, and 800×600 SVGA at 4:3 DAR.</p>
        </div>

        <div class="wmul-port-card" data-el="fmtowns-video-card" hidden>
          <h4>Fujitsu FM Towns Hardware, CRTC &amp; JIT (640×480 · 4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-fmtowns-profile">Machine Profile</label>
            <select id="wmul-fmtowns-profile" class="wmul-select" data-el="fmtowns-profile">
              <option value="fmtowns16">FM Towns Model 1/2 (16 MHz 386DX)</option>
              <option value="fmtowns20">FM Towns II UX/MX (20 MHz 386DX)</option>
              <option value="fmtowns33">FM Towns II Marty/Fresh (33 MHz 386DX)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-fmtowns-ram">Main RAM (2–32 MiB)</label>
            <select id="wmul-fmtowns-ram" class="wmul-select" data-el="fmtowns-ram">
              ${FMTOWNS_RAM_SIZES_MB.map((mb) => `<option value="${mb}">${mb} MiB RAM</option>`).join("")}
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-fmtowns-scanline">CRT Scanline Mode (15 / 31 kHz)</label>
            <select id="wmul-fmtowns-scanline" class="wmul-select" data-el="fmtowns-scanline">
              <option value="off">Off (Progressive Crisp)</option>
              <option value="15khz">15 kHz Arcade CRT (Strong Scanlines)</option>
              <option value="31khz">31 kHz Monitor CRT (Fine Scanlines)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="fmtowns-wasm-jit" />
            <span>x86 Stage 2 WASM JIT (experimental; off by default)</span>
          </label>
          <p class="wmul-hint">Dual-layer Towns CRTC (16 / 256 / 32,768 RGB555) + 1024-sprite engine + YM2612 OPN2 &amp; RF5C68 8-ch PCM.</p>
        </div>

        <div class="wmul-port-card" data-el="mcd-video-card" hidden>
          <h4>Sega Mega-CD / Sega CD Video, Region &amp; BRAM Cart (4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-mcd-region">Console Region</label>
            <select id="wmul-mcd-region" class="wmul-select" data-el="mcd-region">
              <option value="auto">Auto (Disc Header)</option>
              <option value="jp">Japan (NTSC-J · 59.92 Hz)</option>
              <option value="us">USA (NTSC-U · 59.92 Hz)</option>
              <option value="eu">Europe (PAL · 49.70 Hz)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-mcd-display-pad-mode">Controller Mode</label>
            <select id="wmul-mcd-display-pad-mode" class="wmul-select" data-el="mcd-display-pad-mode">
              <option value="6button">6-Button Pad (A/B/C/X/Y/Z, Start, Mode)</option>
              <option value="3button">3-Button Pad (A/B/C, Start)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-mcd-deinterlace">Deinterlace (Mode 2 · 320×448i)</label>
            <select id="wmul-mcd-deinterlace" class="wmul-select" data-el="mcd-deinterlace">
              <option value="weave">Weave (Full Field Merge)</option>
              <option value="bob">Bob (Field Line-Double)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="mcd-composite-blend" />
            <span>Composite / Dither Horizontal Blend</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="mcd-bram-cart-enabled" />
            <span>128 KiB Backup RAM Cartridge Enabled</span>
          </label>
          <p class="wmul-hint">Dual 68000 + ASIC affine scaling/rotation + RF5C164 8-ch PCM + CD-DA audio at 4:3 DAR.</p>
        </div>

        <div class="wmul-port-card" data-el="c64-video-card" hidden>
          <h4>Commodore 64 VIC-II, SID &amp; 1541 Drive (4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-c64-region">VIC-II Video Standard</label>
            <select id="wmul-c64-region" class="wmul-select" data-el="c64-region">
              <option value="pal">PAL (6569 · 50.12 Hz · 384×272)</option>
              <option value="ntsc">NTSC (6567R8 · 59.83 Hz · 384×242)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-c64-sid-model">SID Synthesizer Chip</label>
            <select id="wmul-c64-sid-model" class="wmul-select" data-el="c64-sid-model">
              <option value="6581">MOS 6581 (Classic Filter &amp; Warmth)</option>
              <option value="8580">MOS 8580 (Clean Linear Filter)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="c64-digi-boost" />
            <span>8580 Digi-Boost (Restore 6581 Volume-Register Sample Playback)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="c64-show-borders" />
            <span>Show VIC-II Borders (384×272 PAL / 384×242 NTSC; off = 320×200)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="c64-joy-swap" />
            <span>Swap Joystick Ports 1 / 2 (Alt+J; default Port 2 Primary)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="c64-mouse-1351" />
            <span>Commodore 1351 Proportional Mouse (SID POTX/POTY)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="c64-true-drive-1541" />
            <span>True 1541 Drive Emulation (Cycle-Synced 6502/VIA IEC vs Fast HLE)</span>
          </label>
          <p class="wmul-hint">MOS 6510 + VIC-II (sprites, FLI/AFLI, opened borders) + 6581/8580 SID + 1541 IEC floppy &amp; EasyFlash.</p>
        </div>

        <div class="wmul-port-card" data-el="amiga-video-card" hidden>
          <h4>Commodore Amiga 500 / 1200 OCS/ECS/AGA, RAM &amp; Paula Audio</h4>
          <div class="wmul-field">
            <label for="wmul-amiga-model">Amiga Hardware Model</label>
            <select id="wmul-amiga-model" class="wmul-select" data-el="amiga-model">
              <option value="a500">Amiga 500 (68000 · OCS/ECS · 512K Chip + 512K Slow)</option>
              <option value="a1200">Amiga 1200 (68EC020 · AGA 24-bit · 2M Chip + 4M Fast)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-amiga-region">Video Standard</label>
            <select id="wmul-amiga-region" class="wmul-select" data-el="amiga-region">
              <option value="pal">PAL (50.00 Hz · 256/512 lines)</option>
              <option value="ntsc">NTSC (59.94 Hz · 200/400 lines)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-amiga-chip-ram">Chip RAM</label>
            <select id="wmul-amiga-chip-ram" class="wmul-select" data-el="amiga-chip-ram">
              ${AMIGA_CHIP_RAM_OPTIONS_KB.map((kb) => `<option value="${kb}">${kb >= 1024 ? `${kb / 1024} MiB` : `${kb} KiB`} Chip RAM</option>`).join("")}
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-amiga-slow-ram">Slow / Ranger RAM ($C00000)</label>
            <select id="wmul-amiga-slow-ram" class="wmul-select" data-el="amiga-slow-ram">
              ${AMIGA_SLOW_RAM_OPTIONS_KB.map((kb) => `<option value="${kb}">${kb === 0 ? "None (0 KiB)" : `${kb} KiB Slow RAM`}</option>`).join("")}
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-amiga-fast-ram">Fast RAM (Zorro II Autoconfig)</label>
            <select id="wmul-amiga-fast-ram" class="wmul-select" data-el="amiga-fast-ram">
              ${AMIGA_FAST_RAM_OPTIONS_MB.map((mb) => `<option value="${mb}">${mb === 0 ? "None (0 MiB)" : `${mb} MiB Fast RAM`}</option>`).join("")}
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-amiga-deinterlace">Interlace Deinterlacer (LACE 640×512i / 640×400i)</label>
            <select id="wmul-amiga-deinterlace" class="wmul-select" data-el="amiga-deinterlace">
              <option value="weave">Weave (Full Field Merge)</option>
              <option value="bob">Bob (Field Line-Double)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-amiga-audio-filter">Paula LED Low-Pass Audio Filter</label>
            <select id="wmul-amiga-audio-filter" class="wmul-select" data-el="amiga-audio-filter">
              <option value="auto">Auto (CIA-A Power LED Controlled)</option>
              <option value="on">Always On (3.3 kHz Warm Filter)</option>
              <option value="off">Always Off (Crisp Unfiltered)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-amiga-stereo-sep">Paula Stereo Separation: <strong data-el="amiga-stereo-sep-val">70%</strong></label>
            <input id="wmul-amiga-stereo-sep" type="range" min="0" max="100" step="5" value="70" data-el="amiga-stereo-sep" />
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="amiga-floppy-turbo" />
            <span>Floppy Turbo Speed (Fast ADF Track Load vs 300 RPM)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="amiga-cd32-pad" />
            <span>CD32 7-Button Pad Mode (Port 1)</span>
          </label>
          <p class="wmul-hint">Copper/Blitter/HAM6/HAM8/EHB/DPF + 4-ch Paula DMA stereo audio + 4× ADF drives &amp; HDF0 CoW.</p>
        </div>

        <div class="wmul-port-card" data-el="coleco-video-card" hidden>
          <h4>ColecoVision TMS9928A/29A, SGM &amp; Controller (4:3 DAR)</h4>
          <div class="wmul-field">
            <label for="wmul-coleco-region">Video Standard</label>
            <select id="wmul-coleco-region" class="wmul-select" data-el="coleco-region">
              <option value="ntsc">NTSC (TMS9928A · 59.92 Hz)</option>
              <option value="pal">PAL (TMS9929A · 49.70 Hz)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="coleco-sgm" />
            <span>Super Game Module (SGM: 32 KiB RAM + AY-3-8910 PSG)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="coleco-sprite-limit" />
            <span>4-Sprite/Scanline Hardware Limit (uncheck = No-Sprite-Limit)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="coleco-overscan-border" />
            <span>Show TMS9928A Overscan Border (288×216; off = 256×192)</span>
          </label>
          <div class="wmul-field">
            <label for="wmul-coleco-bios-mode">OS7 BIOS Mode</label>
            <select id="wmul-coleco-bios-mode" class="wmul-select" data-el="coleco-bios-mode">
              <option value="auto">Auto (Use BYO coleco-bios if loaded, else HLE OS7)</option>
              <option value="hle">Clean-Room HLE OS7 (Zero BIOS Required)</option>
              <option value="bios">Force BYO 8 KiB coleco-bios</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-coleco-controller">Controller Mode</label>
            <select id="wmul-coleco-controller" class="wmul-select" data-el="coleco-controller">
              <option value="standard">Standard 2-Button + 12-Key Keypad</option>
              <option value="super-action">Super Action (4 Fire + Spinner + Keypad)</option>
              <option value="roller">Roller Controller (Trackball / Pointer Lock)</option>
            </select>
          </div>
          <p class="wmul-hint">Z80A + TMS9928A/29A VDP + SN76489 PSG + optional SGM AY-3-8910. Toggle the compact 12-key keypad on the virtual touch pad.</p>
        </div>

        <div class="wmul-port-card" data-el="atari-video-card" hidden>
          <h4>Atari 2600 (VCS) / 7800 (ProSystem) Video &amp; Hardware (4:3 DAR)</h4>
          <p class="wmul-hint">Active Hardware: <strong data-el="atari-active-model-badge">Atari 2600 (VCS)</strong></p>
          <div class="wmul-field">
            <label for="wmul-atari-model">Console Model</label>
            <select id="wmul-atari-model" class="wmul-select" data-el="atari-model">
              <option value="auto">Auto (.a26 → 2600 / .a78 → 7800)</option>
              <option value="atari2600">Atari 2600 (VCS · 6507 + TIA + RIOT)</option>
              <option value="atari7800">Atari 7800 (ProSystem · 6502C + MARIA)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-atari-region">Video Standard</label>
            <select id="wmul-atari-region" class="wmul-select" data-el="atari-region">
              <option value="ntsc">NTSC (59.94 Hz · 128-Color TIA / 256-Color MARIA)</option>
              <option value="pal">PAL (50.00 Hz · 256/288 Lines)</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="atari-phosphor-blend" />
            <span>2600 Phosphor Blend (Anti-Flicker Frame Decay)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="atari-artifact-colors" />
            <span>7800 NTSC Composite Artifact Colors (320A/320C Modes)</span>
          </label>
          <div class="wmul-field">
            <label for="wmul-atari-controller">Controller Profile</label>
            <select id="wmul-atari-controller" class="wmul-select" data-el="atari-controller">
              <option value="joystick">CX40 1-Button Joystick (2600 / 7800)</option>
              <option value="proline">CX24 ProLine 2-Button Joystick (7800)</option>
              <option value="paddle">CX30 Analog Paddles (Axes / Pointer Lock)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-atari-pokey">7800 Cart POKEY Audio</label>
            <select id="wmul-atari-pokey" class="wmul-select" data-el="atari-pokey">
              <option value="auto">Auto (.a78 Header Flags)</option>
              <option value="off">Off (TIA Audio Only)</option>
              <option value="4000">Force POKEY @ $4000</option>
              <option value="0450">Force POKEY @ $0450</option>
            </select>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="atari-hsc-enabled" />
            <span>7800 High Score Cartridge (4 KiB Persistent OPFS NVRAM)</span>
          </label>
          <p class="wmul-hint">Console switches (Color/B&amp;W, Difficulty A/B, Reset, Select, 7800 Pause) are available live in the Input tab.</p>
        </div>

        <div class="wmul-port-card" data-el="lynx-video-card" hidden>
          <h4>Atari Lynx I / II, TATE Rotation &amp; 12-Bit LCD (1:1 PAR)</h4>
          <div class="wmul-field">
            <label for="wmul-lynx-model">Hardware Model</label>
            <select id="wmul-lynx-model" class="wmul-select" data-el="lynx-model">
              <option value="lynx2">Atari Lynx II (Stereo Panning + Hardware Audio)</option>
              <option value="lynx1">Atari Lynx I (Original Mono Hardware)</option>
            </select>
          </div>
          <div class="wmul-field">
            <label for="wmul-lynx-orientation">Screen Orientation (TATE)</label>
            <div class="wmul-row">
              <select id="wmul-lynx-orientation" class="wmul-select" data-el="lynx-orientation">
                <option value="auto">Auto (.lnx Header Byte 58)</option>
                <option value="normal">Normal Landscape (160×102)</option>
                <option value="left-90">TATE Left 90° Vertical (102×160)</option>
                <option value="right-90">TATE Right 90° Vertical (102×160)</option>
              </select>
              <button type="button" class="wmul-btn" data-el="lynx-rotate-btn" title="Cycle Lynx TATE Orientation (Alt+R)">Rotate</button>
            </div>
          </div>
          <label class="wmul-check">
            <input type="checkbox" data-el="lynx-auto-rotate-controls" />
            <span>Auto-Rotate D-Pad Axes in Left-90 / Right-90 TATE Mode</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="lynx-lcd-color-correction" />
            <span>12-Bit Lynx LCD Color Calibration (Core Native)</span>
          </label>
          <label class="wmul-check">
            <input type="checkbox" data-el="lynx-lcd-grid" />
            <span>Lynx Passive-Matrix LCD Dot-Grid Overlay</span>
          </label>
          <div class="wmul-field">
            <label for="wmul-lynx-bios-mode">Boot ROM Mode</label>
            <select id="wmul-lynx-bios-mode" class="wmul-select" data-el="lynx-bios-mode">
              <option value="auto">Auto (Use BYO lynx-boot if loaded, else HLE Boot)</option>
              <option value="hle">Clean-Room HLE Boot (Zero BIOS Required)</option>
              <option value="bios">Force BYO 512 B lynx-boot</option>
            </select>
          </div>
          <p class="wmul-hint">Press <strong>Alt+R</strong> anytime to cycle Normal / Left-90 / Right-90 TATE live without resetting gameplay or rewind history.</p>
        </div>

        <label class="wmul-check" data-el="overscan-wrap">
          <input type="checkbox" data-el="overscan" />
          <span data-el="overscan-label">NES Overscan Crop (8px top &amp; bottom)</span>
        </label>

        <label class="wmul-check">
          <input type="checkbox" data-el="integer-scale" />
          <span>Integer Scaling Lock</span>
        </label>

        <label class="wmul-check" data-el="lcd-gamma-wrap">
          <input type="checkbox" data-el="lcd-gamma" />
          <span>LCD Color / Gamma Correction</span>
        </label>

        <label class="wmul-check">
          <input type="checkbox" data-el="auto-frameskip" />
          <span>Auto-Frameskip (optional catch-up skip)</span>
        </label>

        <div data-el="nes-palette-wrap">
          <hr class="wmul-sep" />

          <div class="wmul-field">
            <label>NES Palette (<code>.pal</code> 192B / 1536B)</label>
            <div class="wmul-row">
              <input type="file" accept=".pal" data-el="pal-file" class="wmul-file-input" />
              <button type="button" class="wmul-btn" data-el="pal-reset">Reset YIQ</button>
            </div>
            <p class="wmul-hint">Current: <strong data-el="pal-name">Built-in NTSC YIQ</strong></p>
          </div>
        </div>
      </section>
    `;

    this.querySelector<HTMLSelectElement>('[data-el="shader-select"]')?.addEventListener("change", (ev) => {
      const id = (ev.target as HTMLSelectElement).value as BuiltInShaderId;
      const meta = getBuiltInShaderMeta(id);
      this.state.shaderId = id;
      this.state.params = [...meta.defaultParams];
      this.emit("wmul:shader-select", { shaderId: id, params: [...this.state.params] });
      this.sync();
    });

    this.querySelector<HTMLInputElement>('[data-el="custom-shader-file"]')?.addEventListener("change", async (ev) => {
      const input = ev.target as HTMLInputElement;
      const file = input.files?.[0];
      if (!file) return;
      const text = await file.text();
      this.emit("wmul:custom-shader-upload", { filename: file.name, jsonText: text });
      input.value = "";
    });

    this.querySelector<HTMLSelectElement>('[data-el="par"]')?.addEventListener("change", (ev) => {
      this.state.calibration.parMode = (ev.target as HTMLSelectElement).value as ParMode;
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLSelectElement>('[data-el="snes-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as SnesRegion;
      this.state.snesRegion = region;
      this.emit("wmul:snes-region-change", { region });
    });

    this.querySelector<HTMLInputElement>('[data-el="snes-pseudo-hires"]')?.addEventListener("change", (ev) => {
      this.state.snesVideoOptions = {
        ...this.state.snesVideoOptions,
        pseudoHiresBlend: (ev.target as HTMLInputElement).checked,
      };
      this.emit("wmul:snes-video-options-change", { options: { ...this.state.snesVideoOptions } });
    });

    this.querySelector<HTMLSelectElement>('[data-el="snes-deinterlace"]')?.addEventListener("change", (ev) => {
      const deinterlace = (ev.target as HTMLSelectElement).value as SnesDeinterlaceMode;
      this.state.snesVideoOptions = {
        ...this.state.snesVideoOptions,
        deinterlace,
      };
      this.emit("wmul:snes-video-options-change", { options: { ...this.state.snesVideoOptions } });
    });

    this.querySelector<HTMLSelectElement>('[data-el="nds-layout"]')?.addEventListener("change", (ev) => {
      this.state.calibration.dualScreenLayout = (ev.target as HTMLSelectElement).value as NdsDualScreenLayout;
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="nds-hinge-gap"]')?.addEventListener("input", (ev) => {
      const gap = Math.max(0, Math.min(96, Number((ev.target as HTMLInputElement).value) || 0));
      this.state.calibration.hingeGapPx = gap;
      const valEl = this.querySelector<HTMLElement>('[data-el="nds-hinge-val"]');
      if (valEl) valEl.textContent = `${gap} px`;
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLSelectElement>('[data-el="nds-3d-scale"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const scale: Nds3dScale = raw === 2 || raw === 3 || raw === 4 ? raw : 1;
      this.state.calibration.scale3d = scale;
      this.emit("wmul:nds-3d-scale-change", { scale });
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLSelectElement>('[data-el="psp-3d-scale"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const scale: Psp3dScale = raw === 2 || raw === 3 || raw === 4 ? raw : 1;
      this.state.calibration.scale3d = scale;
      this.emit("wmul:psp-3d-scale-change", { scale });
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="gba-lcd-color-correction"]')?.addEventListener("change", (ev) => {
      this.state.gbaVideoOptions = {
        lcdColorCorrection: (ev.target as HTMLInputElement).checked,
      };
      this.emit("wmul:gba-video-options-change", { options: { ...this.state.gbaVideoOptions } });
    });

    this.querySelector<HTMLSelectElement>('[data-el="gb-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as GbHardwareProfile;
      this.state.gbConfig = { ...this.state.gbConfig, hardwareProfile: profile };
      this.emit("wmul:gb-profile-change", { profile });
    });

    this.querySelector<HTMLSelectElement>('[data-el="gb-dmg-palette"]')?.addEventListener("change", (ev) => {
      const preset = (ev.target as HTMLSelectElement).value as GbDmgPalettePreset;
      this.state.gbConfig = { ...this.state.gbConfig, dmgPalettePreset: preset };
      this.emit("wmul:gb-dmg-palette-change", {
        preset,
        customColors: cloneGbDmgPalette(this.state.gbConfig.customDmgPalette),
      });
      this.sync();
    });

    this.querySelectorAll<HTMLInputElement>("[data-gb-shade]").forEach((input) => {
      input.addEventListener("input", () => {
        const idx = Number(input.dataset.gbShade);
        if (idx < 0 || idx > 3) return;
        const base = resolveGbDmgPalette(
          this.state.gbConfig.dmgPalettePreset,
          this.state.gbConfig.customDmgPalette,
        );
        base[idx] = parseHexToGbRgbTriple(input.value, base[idx]);
        this.state.gbConfig = {
          ...this.state.gbConfig,
          dmgPalettePreset: "custom",
          customDmgPalette: cloneGbDmgPalette(base),
        };
        this.emit("wmul:gb-dmg-palette-change", {
          preset: "custom" satisfies GbDmgPalettePreset,
          customColors: cloneGbDmgPalette(base),
        });
        const palSel = this.querySelector<HTMLSelectElement>('[data-el="gb-dmg-palette"]');
        if (palSel) palSel.value = "custom";
      });
    });

    this.querySelector<HTMLInputElement>('[data-el="gb-cgb-color-correction"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.state.gbConfig = { ...this.state.gbConfig, cgbLcdColorCorrection: enabled };
      this.state.calibration.lcdColorCorrection = enabled;
      this.emit("wmul:gb-color-correction-change", { enabled });
    });

    this.querySelector<HTMLInputElement>('[data-el="gb-lcd-dot-grid"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.state.gbConfig = { ...this.state.gbConfig, lcdDotGridShader: enabled };
      this.emit("wmul:gb-lcd-dot-grid-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="psx-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as PsxRegion;
      this.state.psxRegion = region;
      this.emit("wmul:psx-region-change", { region });
    });

    const emitPsxVideo = (): void => {
      this.emit("wmul:psx-video-options-change", { options: { ...this.state.psxVideoOptions } });
    };

    this.querySelector<HTMLSelectElement>('[data-el="psx-3d-scale"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const resolutionScale: Psx3dScale = raw === 2 || raw === 3 || raw === 4 ? raw : 1;
      this.state.psxVideoOptions = { ...this.state.psxVideoOptions, resolutionScale };
      this.state.calibration.scale3d = resolutionScale;
      emitPsxVideo();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="psx-pgxp"]')?.addEventListener("change", (ev) => {
      this.state.psxVideoOptions = {
        ...this.state.psxVideoOptions,
        pgxpEnabled: (ev.target as HTMLInputElement).checked,
      };
      emitPsxVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="psx-dithering"]')?.addEventListener("change", (ev) => {
      this.state.psxVideoOptions = {
        ...this.state.psxVideoOptions,
        dithering: (ev.target as HTMLInputElement).checked,
      };
      emitPsxVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="psx-true-color-24"]')?.addEventListener("change", (ev) => {
      this.state.psxVideoOptions = {
        ...this.state.psxVideoOptions,
        trueColor24: (ev.target as HTMLInputElement).checked,
      };
      emitPsxVideo();
    });

    this.querySelector<HTMLSelectElement>('[data-el="psx-deinterlace"]')?.addEventListener("change", (ev) => {
      const deinterlace = (ev.target as HTMLSelectElement).value as PsxDeinterlaceMode;
      this.state.psxVideoOptions = { ...this.state.psxVideoOptions, deinterlace };
      emitPsxVideo();
    });

    this.querySelector<HTMLSelectElement>('[data-el="pce-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as PceHardwareProfile;
      this.state.pceConfig = { ...this.state.pceConfig, hardwareProfile: profile };
      this.emit("wmul:pce-profile-change", { profile });
    });

    this.querySelector<HTMLSelectElement>('[data-el="pce-color-space"]')?.addEventListener("change", (ev) => {
      const colorSpace = (ev.target as HTMLSelectElement).value as PceColorSpace;
      this.state.pceConfig = {
        ...this.state.pceConfig,
        videoOptions: { ...this.state.pceConfig.videoOptions, colorSpace },
      };
      this.emit("wmul:pce-video-options-change", { options: { ...this.state.pceConfig.videoOptions } });
    });

    this.querySelector<HTMLInputElement>('[data-el="pce-sprite-limit"]')?.addEventListener("change", (ev) => {
      const spriteLimit = (ev.target as HTMLInputElement).checked;
      this.state.pceConfig = {
        ...this.state.pceConfig,
        videoOptions: { ...this.state.pceConfig.videoOptions, spriteLimit },
      };
      this.emit("wmul:pce-video-options-change", { options: { ...this.state.pceConfig.videoOptions } });
    });

    const emitPc88Profile = (): void => {
      this.emit("wmul:pc88-profile-change", { ...this.state.pc88Config });
    };

    this.querySelector<HTMLSelectElement>('[data-el="pc88-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as Pc88MachineProfile;
      this.state.pc88Config = { ...this.state.pc88Config, profile };
      emitPc88Profile();
    });

    this.querySelector<HTMLSelectElement>('[data-el="pc88-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as Pc88BootMode;
      this.state.pc88Config = { ...this.state.pc88Config, mode };
      emitPc88Profile();
    });

    this.querySelector<HTMLInputElement>('[data-el="pc88-scanlines200"]')?.addEventListener("change", (ev) => {
      this.state.pc88Config = {
        ...this.state.pc88Config,
        scanlines200: (ev.target as HTMLInputElement).checked,
      };
      emitPc88Profile();
    });

    const emitPc98Profile = (): void => {
      this.emit("wmul:pc98-profile-change", { ...this.state.pc98Config });
    };

    this.querySelector<HTMLSelectElement>('[data-el="pc98-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as Pc98MachineProfile;
      this.state.pc98Config = { ...this.state.pc98Config, profile };
      emitPc98Profile();
    });

    this.querySelector<HTMLSelectElement>('[data-el="pc98-sound"]')?.addEventListener("change", (ev) => {
      const soundBoard = (ev.target as HTMLSelectElement).value as Pc98SoundBoard;
      this.state.pc98Config = { ...this.state.pc98Config, soundBoard };
      emitPc98Profile();
    });

    this.querySelector<HTMLInputElement>('[data-el="pc98-scanlines24k"]')?.addEventListener("change", (ev) => {
      this.state.pc98Config = {
        ...this.state.pc98Config,
        scanlines24k: (ev.target as HTMLInputElement).checked,
      };
      emitPc98Profile();
    });

    this.querySelector<HTMLSelectElement>('[data-el="md-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as MdRegion;
      this.state.mdConfig = { ...this.state.mdConfig, region };
      this.emit("wmul:md-region-change", { region });
    });

    const emitMdVideo = (): void => {
      this.emit("wmul:md-video-options-change", { options: { ...this.state.mdConfig.videoOptions } });
    };

    this.querySelector<HTMLSelectElement>('[data-el="md-deinterlace"]')?.addEventListener("change", (ev) => {
      const deinterlace = (ev.target as HTMLSelectElement).value as MdDeinterlaceMode;
      this.state.mdConfig = {
        ...this.state.mdConfig,
        videoOptions: { ...this.state.mdConfig.videoOptions, deinterlace },
      };
      emitMdVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="md-composite-blend"]')?.addEventListener("change", (ev) => {
      this.state.mdConfig = {
        ...this.state.mdConfig,
        videoOptions: {
          ...this.state.mdConfig.videoOptions,
          compositeBlend: (ev.target as HTMLInputElement).checked,
        },
      };
      emitMdVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="md-sprite-limit"]')?.addEventListener("change", (ev) => {
      this.state.mdConfig = {
        ...this.state.mdConfig,
        videoOptions: {
          ...this.state.mdConfig.videoOptions,
          spriteLimit: (ev.target as HTMLInputElement).checked,
        },
      };
      emitMdVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="md-ym2612-ladder"]')?.addEventListener("change", (ev) => {
      this.state.mdConfig = {
        ...this.state.mdConfig,
        videoOptions: {
          ...this.state.mdConfig.videoOptions,
          ym2612Ladder: (ev.target as HTMLInputElement).checked,
        },
      };
      emitMdVideo();
    });

    this.querySelector<HTMLSelectElement>('[data-el="sms-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as SmsProfile;
      this.state.smsConfig = { ...this.state.smsConfig, profile };
      this.emit("wmul:sms-profile-change", { profile });
    });

    const emitSmsVideo = (): void => {
      this.emit("wmul:sms-video-options-change", { options: { ...this.state.smsConfig.videoOptions } });
    };

    this.querySelector<HTMLSelectElement>('[data-el="sms-fm-mode"]')?.addEventListener("change", (ev) => {
      const fmSoundUnit = (ev.target as HTMLSelectElement).value as SmsFmMode;
      this.state.smsConfig = {
        ...this.state.smsConfig,
        videoOptions: { ...this.state.smsConfig.videoOptions, fmSoundUnit },
      };
      emitSmsVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="sms-sprite-limit"]')?.addEventListener("change", (ev) => {
      this.state.smsConfig = {
        ...this.state.smsConfig,
        videoOptions: {
          ...this.state.smsConfig.videoOptions,
          spriteLimit: (ev.target as HTMLInputElement).checked,
        },
      };
      emitSmsVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="sms-gg-lcd-cc"]')?.addEventListener("change", (ev) => {
      this.state.smsConfig = {
        ...this.state.smsConfig,
        videoOptions: {
          ...this.state.smsConfig.videoOptions,
          ggLcdColorCorrection: (ev.target as HTMLInputElement).checked,
        },
      };
      emitSmsVideo();
    });

    this.querySelector<HTMLSelectElement>('[data-el="x68k-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as X68kMachineProfile;
      this.state.x68kConfig = { ...this.state.x68kConfig, profile };
      this.emit("wmul:x68k-profile-change", {
        profile,
        ramMb: this.state.x68kConfig.ramMb,
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="x68k-ram"]')?.addEventListener("change", (ev) => {
      const ramMb = Number((ev.target as HTMLSelectElement).value);
      if (!Number.isFinite(ramMb)) return;
      this.state.x68kConfig = { ...this.state.x68kConfig, ramMb };
      this.emit("wmul:x68k-ram-change", { ramMb });
    });

    this.querySelector<HTMLInputElement>('[data-el="x68k-scanlines"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.state.x68kConfig = { ...this.state.x68kConfig, scanlines: enabled };
      this.emit("wmul:x68k-scanlines-change", { enabled });
    });

    const emitX68kVideoOptions = (): void => {
      this.emit("wmul:x68k-video-options-change", {
        options: { ...this.state.x68kConfig.videoOptions } satisfies X68kVideoOptions,
      });
    };

    const bindX68kLayerCheckbox = (
      selector: string,
      field: keyof X68kVideoOptions,
    ): void => {
      this.querySelector<HTMLInputElement>(selector)?.addEventListener("change", (ev) => {
        this.state.x68kConfig = {
          ...this.state.x68kConfig,
          videoOptions: {
            ...this.state.x68kConfig.videoOptions,
            [field]: (ev.target as HTMLInputElement).checked,
          },
        };
        emitX68kVideoOptions();
      });
    };
    bindX68kLayerCheckbox('[data-el="x68k-layer-text"]', "textEnabled");
    bindX68kLayerCheckbox('[data-el="x68k-layer-gvram"]', "gvramEnabled");
    bindX68kLayerCheckbox('[data-el="x68k-layer-sprites"]', "spritesEnabled");
    bindX68kLayerCheckbox('[data-el="x68k-layer-bg"]', "bgEnabled");
    bindX68kLayerCheckbox('[data-el="x68k-extended-sprites"]', "extendedSpriteLimit");

    this.querySelector<HTMLSelectElement>('[data-el="n64-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as N64Region;
      this.state.n64Config = { ...this.state.n64Config, region };
      this.emit("wmul:n64-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="n64-rsp-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as N64RspMode;
      this.state.n64Config = { ...this.state.n64Config, rspMode: mode };
      this.emit("wmul:n64-rsp-mode-change", { mode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="n64-rdp-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as N64RdpMode;
      this.state.n64Config = {
        ...this.state.n64Config,
        videoOptions: { ...this.state.n64Config.videoOptions, rdpMode: mode },
      };
      this.emit("wmul:n64-rdp-mode-change", { mode });
    });

    const emitN64Video = (): void => {
      this.emit("wmul:n64-video-options-change", {
        options: { ...this.state.n64Config.videoOptions },
      });
    };

    this.querySelector<HTMLSelectElement>('[data-el="n64-3d-scale"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const internalScale: N643dScale = raw === 2 || raw === 3 || raw === 4 ? raw : 1;
      this.state.n64Config = {
        ...this.state.n64Config,
        videoOptions: { ...this.state.n64Config.videoOptions, internalScale },
      };
      this.state.calibration.scale3d = internalScale;
      emitN64Video();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLSelectElement>('[data-el="n64-expansion-pak"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLSelectElement).value === "8mb";
      this.state.n64Config = { ...this.state.n64Config, expansionPak: enabled };
      this.emit("wmul:n64-expansion-pak-change", { enabled });
    });

    this.querySelector<HTMLInputElement>('[data-el="n64-vi-aa-divot"]')?.addEventListener("change", (ev) => {
      const viAaDivot = (ev.target as HTMLInputElement).checked;
      this.state.n64Config = {
        ...this.state.n64Config,
        videoOptions: { ...this.state.n64Config.videoOptions, viAaDivot },
      };
      this.state.calibration.viAaDivot = viAaDivot;
      emitN64Video();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="n64-vi-gamma"]')?.addEventListener("change", (ev) => {
      const viGamma = (ev.target as HTMLInputElement).checked;
      this.state.n64Config = {
        ...this.state.n64Config,
        videoOptions: { ...this.state.n64Config.videoOptions, viGamma },
      };
      this.state.calibration.viGamma = viGamma;
      emitN64Video();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="n64-widescreen"]')?.addEventListener("change", (ev) => {
      const widescreen16x9 = (ev.target as HTMLInputElement).checked;
      this.state.n64Config = {
        ...this.state.n64Config,
        videoOptions: { ...this.state.n64Config.videoOptions, widescreen16x9 },
      };
      this.state.calibration.widescreen16x9 = widescreen16x9;
      this.state.calibration.parMode = widescreen16x9 ? "16:9" : "4:3";
      emitN64Video();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
      this.sync();
    });

    this.querySelector<HTMLSelectElement>('[data-el="dc-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as DcRegion;
      this.state.dcConfig = { ...this.state.dcConfig, region };
      this.emit("wmul:dc-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="dc-cable"]')?.addEventListener("change", (ev) => {
      const cable = (ev.target as HTMLSelectElement).value as DcCableKind;
      this.state.dcConfig = { ...this.state.dcConfig, cable };
      this.emit("wmul:dc-cable-change", { cable });
    });

    const emitDcVideo = (): void => {
      this.emit("wmul:dc-video-options-change", {
        options: { ...this.state.dcConfig.videoOptions },
      });
    };

    this.querySelector<HTMLSelectElement>('[data-el="dc-3d-scale"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const internalScale: Dc3dScale = raw === 2 || raw === 3 || raw === 4 ? raw : 1;
      this.state.dcConfig = {
        ...this.state.dcConfig,
        videoOptions: { ...this.state.dcConfig.videoOptions, internalScale },
      };
      this.state.calibration.scale3d = internalScale;
      emitDcVideo();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="dc-oit"]')?.addEventListener("change", (ev) => {
      const oitEnabled = (ev.target as HTMLInputElement).checked;
      this.state.dcConfig = {
        ...this.state.dcConfig,
        videoOptions: { ...this.state.dcConfig.videoOptions, oitEnabled },
      };
      emitDcVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="dc-modvol"]')?.addEventListener("change", (ev) => {
      const modifierVolumes = (ev.target as HTMLInputElement).checked;
      this.state.dcConfig = {
        ...this.state.dcConfig,
        videoOptions: { ...this.state.dcConfig.videoOptions, modifierVolumes },
      };
      emitDcVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="dc-widescreen"]')?.addEventListener("change", (ev) => {
      const widescreen16x9 = (ev.target as HTMLInputElement).checked;
      this.state.dcConfig = {
        ...this.state.dcConfig,
        videoOptions: { ...this.state.dcConfig.videoOptions, widescreen16x9 },
      };
      this.state.calibration.widescreen16x9 = widescreen16x9;
      this.state.calibration.parMode = widescreen16x9 ? "16:9" : "4:3";
      emitDcVideo();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
      this.sync();
    });

    this.querySelector<HTMLInputElement>('[data-el="dc-show-vmu-lcd"]')?.addEventListener("change", (ev) => {
      const showVmuLcd = (ev.target as HTMLInputElement).checked;
      this.state.dcConfig = {
        ...this.state.dcConfig,
        videoOptions: { ...this.state.dcConfig.videoOptions, showVmuLcd },
      };
      emitDcVideo();
    });

    this.querySelector<HTMLSelectElement>('[data-el="saturn-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as SaturnRegion;
      this.state.saturnConfig = { ...this.state.saturnConfig, region };
      this.emit("wmul:saturn-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="saturn-cart-slot"]')?.addEventListener("change", (ev) => {
      const cartSlot = (ev.target as HTMLSelectElement).value as SaturnCartSlot;
      this.state.saturnConfig = { ...this.state.saturnConfig, cartSlot };
      this.emit("wmul:saturn-cart-slot-change", { cartSlot });
    });

    this.querySelector<HTMLSelectElement>('[data-el="saturn-display-pad-mode"]')?.addEventListener("change", (ev) => {
      const padMode = (ev.target as HTMLSelectElement).value as SaturnPadMode;
      this.state.saturnConfig = { ...this.state.saturnConfig, padMode };
      this.emit("wmul:saturn-pad-mode-change", { padMode });
    });

    const emitSaturnVideo = (): void => {
      this.emit("wmul:saturn-video-options-change", {
        options: { ...this.state.saturnConfig.videoOptions },
      });
    };

    this.querySelector<HTMLSelectElement>('[data-el="saturn-3d-scale"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const internalScale: Saturn3dScale = raw === 2 || raw === 3 || raw === 4 ? raw : 1;
      this.state.saturnConfig = {
        ...this.state.saturnConfig,
        videoOptions: { ...this.state.saturnConfig.videoOptions, internalScale },
      };
      this.state.calibration.scale3d = internalScale;
      emitSaturnVideo();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="saturn-mesh-smooth"]')?.addEventListener("change", (ev) => {
      const meshSmoothAlpha = (ev.target as HTMLInputElement).checked;
      this.state.saturnConfig = {
        ...this.state.saturnConfig,
        videoOptions: { ...this.state.saturnConfig.videoOptions, meshSmoothAlpha },
      };
      emitSaturnVideo();
    });

    this.querySelector<HTMLSelectElement>('[data-el="saturn-deinterlace"]')?.addEventListener("change", (ev) => {
      const deinterlace = (ev.target as HTMLSelectElement).value as SaturnDeinterlaceMode;
      this.state.saturnConfig = {
        ...this.state.saturnConfig,
        videoOptions: { ...this.state.saturnConfig.videoOptions, deinterlace },
      };
      this.state.calibration.deinterlace = deinterlace;
      emitSaturnVideo();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="saturn-wasm-jit"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.state.saturnConfig = { ...this.state.saturnConfig, useWasmJit: enabled };
      this.emit("wmul:saturn-wasm-jit-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="32x-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as Sega32xRegion;
      this.state.sega32xConfig = { ...this.state.sega32xConfig, region };
      this.emit("wmul:32x-region-change", { region });
    });

    this.querySelector<HTMLInputElement>('[data-el="32x-composite-blend"]')?.addEventListener("change", (ev) => {
      const compositeBlend = (ev.target as HTMLInputElement).checked;
      this.state.sega32xConfig = {
        ...this.state.sega32xConfig,
        videoOptions: { ...this.state.sega32xConfig.videoOptions, compositeBlend },
      };
      this.emit("wmul:32x-video-options-change", {
        options: { ...this.state.sega32xConfig.videoOptions },
      });
    });

    this.querySelector<HTMLInputElement>('[data-el="32x-wasm-jit"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.state.sega32xConfig = { ...this.state.sega32xConfig, useWasmJit: enabled };
      this.emit("wmul:32x-wasm-jit-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="neogeo-machine-mode"]')?.addEventListener("change", (ev) => {
      const machineMode = (ev.target as HTMLSelectElement).value as NeoGeoMachineMode;
      this.state.neogeoConfig = { ...this.state.neogeoConfig, machineMode };
      this.emit("wmul:neogeo-machine-mode-change", { machineMode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="neogeo-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as NeoGeoRegion;
      this.state.neogeoConfig = { ...this.state.neogeoConfig, region };
      this.emit("wmul:neogeo-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="neogeo-bios-mode"]')?.addEventListener("change", (ev) => {
      const biosMode = (ev.target as HTMLSelectElement).value as NeoGeoBiosMode;
      this.state.neogeoConfig = { ...this.state.neogeoConfig, biosMode };
      this.emit("wmul:neogeo-bios-mode-change", { biosMode });
    });

    const emitNeoGeoVideo = (): void => {
      this.emit("wmul:neogeo-video-options-change", {
        cropOverscan: this.state.neogeoConfig.cropOverscan,
        spriteLimit: this.state.neogeoConfig.spriteLimit,
      });
    };

    this.querySelector<HTMLInputElement>('[data-el="neogeo-crop-overscan"]')?.addEventListener("change", (ev) => {
      this.state.neogeoConfig = {
        ...this.state.neogeoConfig,
        cropOverscan: (ev.target as HTMLInputElement).checked,
      };
      emitNeoGeoVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="neogeo-sprite-limit"]')?.addEventListener("change", (ev) => {
      this.state.neogeoConfig = {
        ...this.state.neogeoConfig,
        spriteLimit: (ev.target as HTMLInputElement).checked,
      };
      emitNeoGeoVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="neogeo-dip-switches"]')?.addEventListener("change", (ev) => {
      const input = ev.target as HTMLInputElement;
      const dipSwitches = parseDipSwitchByte(input.value, this.state.neogeoConfig.dipSwitches);
      const formatted = formatDipSwitchHex(dipSwitches);
      input.value = formatted;
      const hexBadge = this.querySelector<HTMLElement>('[data-el="neogeo-dip-hex"]');
      if (hexBadge) hexBadge.textContent = formatted;
      this.state.neogeoConfig = { ...this.state.neogeoConfig, dipSwitches };
      this.emit("wmul:neogeo-dip-switches-change", { dipSwitches });
    });

    this.querySelector<HTMLSelectElement>('[data-el="cps-board"]')?.addEventListener("change", (ev) => {
      const board = (ev.target as HTMLSelectElement).value as CpsBoardProfile;
      this.state.cpsConfig = { ...this.state.cpsConfig, board };
      this.emit("wmul:cps-board-change", { board });
    });

    const emitCpsRotation = (): void => {
      const isTate = this.state.cpsConfig.rotation !== "normal";
      this.state.calibration.tateRotation = this.state.cpsConfig.rotation;
      this.state.calibration.parMode = isTate ? "3:4" : "4:3";
      this.emit("wmul:cps-rotation-change", {
        rotation: this.state.cpsConfig.rotation,
        tateRotateControls: this.state.cpsConfig.tateRotateControls,
      });
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    };

    this.querySelector<HTMLSelectElement>('[data-el="cps-rotation"]')?.addEventListener("change", (ev) => {
      const rotation = (ev.target as HTMLSelectElement).value as CpsRotation;
      this.state.cpsConfig = { ...this.state.cpsConfig, rotation };
      emitCpsRotation();
    });

    this.querySelector<HTMLInputElement>('[data-el="cps-tate-rotate-controls"]')?.addEventListener("change", (ev) => {
      const tateRotateControls = (ev.target as HTMLInputElement).checked;
      this.state.cpsConfig = { ...this.state.cpsConfig, tateRotateControls };
      this.emit("wmul:cps-rotation-change", {
        rotation: this.state.cpsConfig.rotation,
        tateRotateControls,
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="cps-players"]')?.addEventListener("change", (ev) => {
      const players: CpsPlayers = Number((ev.target as HTMLSelectElement).value) === 4 ? 4 : 2;
      this.state.cpsConfig = { ...this.state.cpsConfig, players };
      this.emit("wmul:cps-players-change", { players });
    });

    this.querySelector<HTMLSelectElement>('[data-el="cps-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as CpsRegion;
      this.state.cpsConfig = { ...this.state.cpsConfig, region };
      this.emit("wmul:cps-region-change", { region });
    });

    this.querySelector<HTMLInputElement>('[data-el="cps-qsound-echo"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.state.cpsConfig = { ...this.state.cpsConfig, qsoundEcho: enabled };
      this.emit("wmul:cps-qsound-echo-change", { enabled });
    });

    const emitCpsDips = (): void => {
      const parseDip = (sel: string, hexSel: string, fb: number): number => {
        const input = this.querySelector<HTMLInputElement>(sel);
        const val = parseDipSwitchByte(input?.value ?? "", fb);
        const formatted = formatDipSwitchHex(val);
        if (input) input.value = formatted;
        const badge = this.querySelector<HTMLElement>(hexSel);
        if (badge) badge.textContent = formatted;
        return val;
      };
      const dipA = parseDip('[data-el="cps-dip-a"]', '[data-el="cps-dip-a-hex"]', this.state.cpsConfig.dipA);
      const dipB = parseDip('[data-el="cps-dip-b"]', '[data-el="cps-dip-b-hex"]', this.state.cpsConfig.dipB);
      const dipC = parseDip('[data-el="cps-dip-c"]', '[data-el="cps-dip-c-hex"]', this.state.cpsConfig.dipC);
      this.state.cpsConfig = { ...this.state.cpsConfig, dipA, dipB, dipC };
      this.emit("wmul:cps-dips-change", { dipA, dipB, dipC });
    };
    this.querySelector<HTMLInputElement>('[data-el="cps-dip-a"]')?.addEventListener("change", emitCpsDips);
    this.querySelector<HTMLInputElement>('[data-el="cps-dip-b"]')?.addEventListener("change", emitCpsDips);
    this.querySelector<HTMLInputElement>('[data-el="cps-dip-c"]')?.addEventListener("change", emitCpsDips);

    this.querySelector<HTMLSelectElement>('[data-el="ws-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as WsModel;
      this.state.wsConfig = { ...this.state.wsConfig, model };
      this.emit("wmul:ws-model-change", { model });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ws-orientation"]')?.addEventListener("change", (ev) => {
      const orientation = (ev.target as HTMLSelectElement).value as WsOrientation;
      this.state.wsConfig = { ...this.state.wsConfig, orientation };
      this.emit("wmul:ws-orientation-change", {
        orientation,
        autoRotateControls: this.state.wsConfig.autoRotateControls,
      });
    });

    this.querySelector<HTMLInputElement>('[data-el="ws-auto-rotate-controls"]')?.addEventListener("change", (ev) => {
      const autoRotateControls = (ev.target as HTMLInputElement).checked;
      this.state.wsConfig = { ...this.state.wsConfig, autoRotateControls };
      this.emit("wmul:ws-orientation-change", {
        orientation: this.state.wsConfig.orientation,
        autoRotateControls,
      });
    });

    const emitWsVideoOptions = (): void => {
      const lcdColorCorrection = Boolean(
        this.querySelector<HTMLInputElement>('[data-el="ws-lcd-color-correction"]')?.checked,
      );
      const lcdPersistence = Boolean(
        this.querySelector<HTMLInputElement>('[data-el="ws-lcd-persistence"]')?.checked,
      );
      this.state.wsConfig = { ...this.state.wsConfig, lcdColorCorrection, lcdPersistence };
      this.emit("wmul:ws-video-options-change", { lcdColorCorrection, lcdPersistence });
    };
    this.querySelector<HTMLInputElement>('[data-el="ws-lcd-color-correction"]')?.addEventListener("change", emitWsVideoOptions);
    this.querySelector<HTMLInputElement>('[data-el="ws-lcd-persistence"]')?.addEventListener("change", emitWsVideoOptions);

    this.querySelector<HTMLSelectElement>('[data-el="ws-mono-palette"]')?.addEventListener("change", (ev) => {
      const monoPalette = (ev.target as HTMLSelectElement).value as WsMonoPalette;
      this.state.wsConfig = { ...this.state.wsConfig, monoPalette };
      this.emit("wmul:ws-mono-palette-change", { monoPalette });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ngp-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as NgpModel;
      this.state.ngpConfig = { ...this.state.ngpConfig, model };
      this.emit("wmul:ngp-model-change", { model });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ngp-language"]')?.addEventListener("change", (ev) => {
      const language = (ev.target as HTMLSelectElement).value as NgpLanguage;
      this.state.ngpConfig = { ...this.state.ngpConfig, language };
      this.emit("wmul:ngp-language-change", { language });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ngp-bios-mode"]')?.addEventListener("change", (ev) => {
      const biosMode = (ev.target as HTMLSelectElement).value as NgpBiosMode;
      this.state.ngpConfig = { ...this.state.ngpConfig, biosMode };
      this.emit("wmul:ngp-bios-mode-change", { biosMode });
    });

    const emitNgpVideoOptions = (): void => {
      const lcdColorCorrection = Boolean(
        this.querySelector<HTMLInputElement>('[data-el="ngp-lcd-color-correction"]')?.checked,
      );
      const monoPalette = (this.querySelector<HTMLSelectElement>('[data-el="ngp-mono-palette"]')
        ?.value ?? this.state.ngpConfig.monoPalette) as NgpMonoPalette;
      this.state.ngpConfig = { ...this.state.ngpConfig, lcdColorCorrection, monoPalette };
      this.emit("wmul:ngp-video-options-change", { lcdColorCorrection, monoPalette });
    };
    this.querySelector<HTMLInputElement>('[data-el="ngp-lcd-color-correction"]')?.addEventListener("change", emitNgpVideoOptions);
    this.querySelector<HTMLSelectElement>('[data-el="ngp-mono-palette"]')?.addEventListener("change", emitNgpVideoOptions);

    this.querySelector<HTMLSelectElement>('[data-el="vb-stereo-mode"]')?.addEventListener("change", (ev) => {
      const stereoMode = (ev.target as HTMLSelectElement).value as VbStereoMode;
      this.state.vbConfig = { ...this.state.vbConfig, stereoMode };
      this.emit("wmul:vb-stereo-mode-change", { stereoMode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="vb-eye-select"]')?.addEventListener("change", (ev) => {
      const eyeSelect = (ev.target as HTMLSelectElement).value as VbEyeSelect;
      this.state.vbConfig = { ...this.state.vbConfig, eyeSelect };
      this.emit("wmul:vb-eye-select-change", { eyeSelect });
    });

    this.querySelector<HTMLInputElement>('[data-el="vb-ghosting"]')?.addEventListener("input", (ev) => {
      const anaglyphGhosting = Math.max(0, Math.min(100, Math.round(Number((ev.target as HTMLInputElement).value) || 0)));
      this.state.vbConfig = { ...this.state.vbConfig, anaglyphGhosting };
      const lbl = this.querySelector<HTMLElement>('[data-el="vb-ghosting-val"]');
      if (lbl) lbl.textContent = `${anaglyphGhosting}%`;
      this.emit("wmul:vb-anaglyph-ghosting-change", { anaglyphGhosting });
    });

    this.querySelector<HTMLInputElement>('[data-el="vb-parallax"]')?.addEventListener("input", (ev) => {
      const parallaxScale = Math.max(0, Math.min(200, Math.round(Number((ev.target as HTMLInputElement).value) || 100)));
      this.state.vbConfig = { ...this.state.vbConfig, parallaxScale };
      const lbl = this.querySelector<HTMLElement>('[data-el="vb-parallax-val"]');
      if (lbl) lbl.textContent = `${parallaxScale}%`;
      this.emit("wmul:vb-parallax-scale-change", { parallaxScale });
    });

    this.querySelector<HTMLSelectElement>('[data-el="dos-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as DosMachineProfile;
      const cur = this.state.dosConfig ?? DEFAULT_DOS_RUNTIME_CONFIG;
      this.state.dosConfig = { ...cur, profile };
      this.emit("wmul:dos-profile-change", { profile, ramMb: cur.ramMb });
    });

    this.querySelector<HTMLSelectElement>('[data-el="dos-ram"]')?.addEventListener("change", (ev) => {
      const ramMb = Number((ev.target as HTMLSelectElement).value);
      if (!Number.isFinite(ramMb)) return;
      const cur = this.state.dosConfig ?? DEFAULT_DOS_RUNTIME_CONFIG;
      this.state.dosConfig = { ...cur, ramMb };
      this.emit("wmul:dos-profile-change", { profile: cur.profile, ramMb });
    });

    this.querySelector<HTMLInputElement>('[data-el="dos-cga-composite"]')?.addEventListener("change", (ev) => {
      const cgaComposite = (ev.target as HTMLInputElement).checked;
      const cur = this.state.dosConfig ?? DEFAULT_DOS_RUNTIME_CONFIG;
      this.state.dosConfig = { ...cur, cgaComposite };
      this.emit("wmul:dos-video-options-change", { cgaComposite });
    });

    this.querySelector<HTMLInputElement>('[data-el="dos-wasm-jit"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      const cur = this.state.dosConfig ?? DEFAULT_DOS_RUNTIME_CONFIG;
      this.state.dosConfig = { ...cur, useWasmJit: enabled };
      this.emit("wmul:dos-wasm-jit-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="fmtowns-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as FmTownsMachineProfile;
      const cur = this.state.fmtownsConfig ?? DEFAULT_FMTOWNS_RUNTIME_CONFIG;
      this.state.fmtownsConfig = { ...cur, profile };
      this.emit("wmul:fmtowns-profile-change", { profile, ramMb: cur.ramMb });
    });

    this.querySelector<HTMLSelectElement>('[data-el="fmtowns-ram"]')?.addEventListener("change", (ev) => {
      const ramMb = Number((ev.target as HTMLSelectElement).value);
      if (!Number.isFinite(ramMb)) return;
      const cur = this.state.fmtownsConfig ?? DEFAULT_FMTOWNS_RUNTIME_CONFIG;
      this.state.fmtownsConfig = { ...cur, ramMb };
      this.emit("wmul:fmtowns-profile-change", { profile: cur.profile, ramMb });
    });

    this.querySelector<HTMLSelectElement>('[data-el="fmtowns-scanline"]')?.addEventListener("change", (ev) => {
      const scanlineMode = (ev.target as HTMLSelectElement).value as FmTownsScanlineMode;
      const cur = this.state.fmtownsConfig ?? DEFAULT_FMTOWNS_RUNTIME_CONFIG;
      this.state.fmtownsConfig = { ...cur, scanlineMode };
      this.emit("wmul:fmtowns-video-options-change", { scanlineMode });
    });

    this.querySelector<HTMLInputElement>('[data-el="fmtowns-wasm-jit"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      const cur = this.state.fmtownsConfig ?? DEFAULT_FMTOWNS_RUNTIME_CONFIG;
      this.state.fmtownsConfig = { ...cur, useWasmJit: enabled };
      this.emit("wmul:fmtowns-wasm-jit-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="mcd-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as McdRegion;
      const cur = this.state.mcdConfig ?? DEFAULT_MCD_RUNTIME_CONFIG;
      this.state.mcdConfig = { ...cur, region };
      this.emit("wmul:mcd-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="mcd-display-pad-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as McdPadMode;
      const cur = this.state.mcdConfig ?? DEFAULT_MCD_RUNTIME_CONFIG;
      this.state.mcdConfig = { ...cur, padMode: mode };
      this.emit("wmul:mcd-pad-mode-change", { mode });
    });

    const emitMcdVideo = (): void => {
      const cur = this.state.mcdConfig ?? DEFAULT_MCD_RUNTIME_CONFIG;
      this.emit("wmul:mcd-video-options-change", { options: { ...cur.videoOptions } });
    };

    this.querySelector<HTMLSelectElement>('[data-el="mcd-deinterlace"]')?.addEventListener("change", (ev) => {
      const deinterlace = (ev.target as HTMLSelectElement).value as McdDeinterlaceMode;
      const cur = this.state.mcdConfig ?? DEFAULT_MCD_RUNTIME_CONFIG;
      this.state.mcdConfig = { ...cur, videoOptions: { ...cur.videoOptions, deinterlace } };
      this.state.calibration.deinterlace = deinterlace;
      emitMcdVideo();
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="mcd-composite-blend"]')?.addEventListener("change", (ev) => {
      const compositeBlend = (ev.target as HTMLInputElement).checked;
      const cur = this.state.mcdConfig ?? DEFAULT_MCD_RUNTIME_CONFIG;
      this.state.mcdConfig = { ...cur, videoOptions: { ...cur.videoOptions, compositeBlend } };
      emitMcdVideo();
    });

    this.querySelector<HTMLInputElement>('[data-el="mcd-bram-cart-enabled"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      const cur = this.state.mcdConfig ?? DEFAULT_MCD_RUNTIME_CONFIG;
      this.state.mcdConfig = { ...cur, bramCartEnabled: enabled };
      this.emit("wmul:mcd-bram-cart-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="c64-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as C64Region;
      const cur = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      this.state.c64Config = { ...cur, region };
      this.emit("wmul:c64-region-change", { region });
    });

    const emitC64Sid = (): void => {
      const cur = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      this.emit("wmul:c64-sid-change", { sidModel: cur.sidModel, digiBoost: cur.digiBoost });
    };

    this.querySelector<HTMLSelectElement>('[data-el="c64-sid-model"]')?.addEventListener("change", (ev) => {
      const sidModel = (ev.target as HTMLSelectElement).value as C64SidModel;
      const cur = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      this.state.c64Config = { ...cur, sidModel };
      emitC64Sid();
    });

    this.querySelector<HTMLInputElement>('[data-el="c64-digi-boost"]')?.addEventListener("change", (ev) => {
      const digiBoost = (ev.target as HTMLInputElement).checked;
      const cur = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      this.state.c64Config = { ...cur, digiBoost };
      emitC64Sid();
    });

    this.querySelector<HTMLInputElement>('[data-el="c64-show-borders"]')?.addEventListener("change", (ev) => {
      const showBorders = (ev.target as HTMLInputElement).checked;
      const cur = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      this.state.c64Config = { ...cur, showBorders };
      this.emit("wmul:c64-video-options-change", { showBorders });
    });

    this.querySelector<HTMLInputElement>('[data-el="c64-joy-swap"]')?.addEventListener("change", (ev) => {
      const joySwap = (ev.target as HTMLInputElement).checked;
      const cur = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      this.state.c64Config = { ...cur, joySwap };
      this.emit("wmul:c64-joy-swap-change", { joySwap });
    });

    this.querySelector<HTMLInputElement>('[data-el="c64-mouse-1351"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      const cur = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      this.state.c64Config = { ...cur, mouse1351: enabled };
      this.emit("wmul:c64-mouse-1351-change", { enabled });
    });

    this.querySelector<HTMLInputElement>('[data-el="c64-true-drive-1541"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      const cur = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      this.state.c64Config = { ...cur, trueDrive1541: enabled };
      this.emit("wmul:c64-true-drive-1541-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="amiga-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as AmigaModel;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      const chipRamKb: AmigaChipRamKb = model === "a1200" ? 2048 : 512;
      const slowRamKb: AmigaSlowRamKb = model === "a1200" ? 0 : 512;
      const fastRamMb: AmigaFastRamMb = model === "a1200" ? 4 : 0;
      this.state.amigaConfig = { ...cur, model, chipRamKb, slowRamKb, fastRamMb };
      this.emit("wmul:amiga-model-change", { model, chipRamKb, slowRamKb, fastRamMb });
      this.sync();
    });

    this.querySelector<HTMLSelectElement>('[data-el="amiga-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as AmigaRegion;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, region };
      this.emit("wmul:amiga-region-change", { region });
    });

    const emitAmigaRamChange = (): void => {
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.emit("wmul:amiga-model-change", {
        model: cur.model,
        chipRamKb: cur.chipRamKb,
        slowRamKb: cur.slowRamKb,
        fastRamMb: cur.fastRamMb,
      });
    };

    this.querySelector<HTMLSelectElement>('[data-el="amiga-chip-ram"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const chipRamKb: AmigaChipRamKb = raw === 2048 ? 2048 : raw === 1024 ? 1024 : 512;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, chipRamKb };
      emitAmigaRamChange();
    });

    this.querySelector<HTMLSelectElement>('[data-el="amiga-slow-ram"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const slowRamKb: AmigaSlowRamKb = raw === 512 ? 512 : 0;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, slowRamKb };
      emitAmigaRamChange();
    });

    this.querySelector<HTMLSelectElement>('[data-el="amiga-fast-ram"]')?.addEventListener("change", (ev) => {
      const raw = Number((ev.target as HTMLSelectElement).value);
      const fastRamMb: AmigaFastRamMb =
        raw === 8 ? 8 : raw === 4 ? 4 : raw === 2 ? 2 : 0;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, fastRamMb };
      emitAmigaRamChange();
    });

    this.querySelector<HTMLSelectElement>('[data-el="amiga-deinterlace"]')?.addEventListener("change", (ev) => {
      const deinterlace = (ev.target as HTMLSelectElement).value as AmigaDeinterlaceMode;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, deinterlace };
      this.state.calibration.deinterlace = deinterlace;
      this.emit("wmul:amiga-video-options-change", { deinterlace });
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLSelectElement>('[data-el="amiga-audio-filter"]')?.addEventListener("change", (ev) => {
      const audioFilter = (ev.target as HTMLSelectElement).value as AmigaAudioFilterMode;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, audioFilter };
      this.emit("wmul:amiga-audio-options-change", {
        audioFilter,
        stereoSeparation: cur.stereoSeparation,
      });
    });

    this.querySelector<HTMLInputElement>('[data-el="amiga-stereo-sep"]')?.addEventListener("input", (ev) => {
      const stereoSeparation = Math.max(
        0,
        Math.min(100, Math.round(Number((ev.target as HTMLInputElement).value) || 0)),
      );
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, stereoSeparation };
      const lbl = this.querySelector<HTMLElement>('[data-el="amiga-stereo-sep-val"]');
      if (lbl) lbl.textContent = `${stereoSeparation}%`;
      this.emit("wmul:amiga-audio-options-change", {
        audioFilter: cur.audioFilter,
        stereoSeparation,
      });
    });

    this.querySelector<HTMLInputElement>('[data-el="amiga-floppy-turbo"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, floppyTurbo: enabled };
      this.emit("wmul:amiga-floppy-turbo-change", { enabled });
    });

    this.querySelector<HTMLInputElement>('[data-el="amiga-cd32-pad"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      const cur = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      this.state.amigaConfig = { ...cur, cd32Pad: enabled };
      this.emit("wmul:amiga-cd32-pad-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="coleco-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as ColecoRegion;
      const cur = this.state.colecoConfig ?? DEFAULT_COLECO_RUNTIME_CONFIG;
      this.state.colecoConfig = { ...cur, region };
      this.emit("wmul:coleco-region-change", { region });
    });

    this.querySelector<HTMLInputElement>('[data-el="coleco-sgm"]')?.addEventListener("change", (ev) => {
      const sgm = (ev.target as HTMLInputElement).checked;
      const cur = this.state.colecoConfig ?? DEFAULT_COLECO_RUNTIME_CONFIG;
      this.state.colecoConfig = { ...cur, sgm };
      this.emit("wmul:coleco-sgm-change", { sgm });
    });

    const emitColecoVideoOptions = (): void => {
      const cur = this.state.colecoConfig ?? DEFAULT_COLECO_RUNTIME_CONFIG;
      this.emit("wmul:coleco-video-options-change", {
        spriteLimit: cur.spriteLimit,
        overscanBorder: cur.overscanBorder,
      });
    };

    this.querySelector<HTMLInputElement>('[data-el="coleco-sprite-limit"]')?.addEventListener("change", (ev) => {
      const spriteLimit = (ev.target as HTMLInputElement).checked;
      const cur = this.state.colecoConfig ?? DEFAULT_COLECO_RUNTIME_CONFIG;
      this.state.colecoConfig = { ...cur, spriteLimit };
      emitColecoVideoOptions();
    });

    this.querySelector<HTMLInputElement>('[data-el="coleco-overscan-border"]')?.addEventListener("change", (ev) => {
      const overscanBorder = (ev.target as HTMLInputElement).checked;
      const cur = this.state.colecoConfig ?? DEFAULT_COLECO_RUNTIME_CONFIG;
      this.state.colecoConfig = { ...cur, overscanBorder };
      emitColecoVideoOptions();
    });

    this.querySelector<HTMLSelectElement>('[data-el="coleco-bios-mode"]')?.addEventListener("change", (ev) => {
      const biosMode = (ev.target as HTMLSelectElement).value as ColecoBiosMode;
      const cur = this.state.colecoConfig ?? DEFAULT_COLECO_RUNTIME_CONFIG;
      this.state.colecoConfig = { ...cur, biosMode };
      this.emit("wmul:coleco-bios-mode-change", { biosMode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="coleco-controller"]')?.addEventListener("change", (ev) => {
      const controller = (ev.target as HTMLSelectElement).value as ColecoControllerMode;
      const cur = this.state.colecoConfig ?? DEFAULT_COLECO_RUNTIME_CONFIG;
      this.state.colecoConfig = { ...cur, controller };
      this.emit("wmul:coleco-controller-change", { controller });
    });

    this.querySelector<HTMLSelectElement>('[data-el="atari-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as AtariModel;
      const cur = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      this.state.atariConfig = { ...cur, model };
      this.emit("wmul:atari-model-change", { model });
    });

    this.querySelector<HTMLSelectElement>('[data-el="atari-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as AtariRegion;
      const cur = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      this.state.atariConfig = { ...cur, region };
      this.emit("wmul:atari-region-change", { region });
    });

    const emitAtariVideoOptions = (): void => {
      const cur = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      this.emit("wmul:atari-video-options-change", {
        phosphorBlend: cur.phosphorBlend,
        artifactColors: cur.artifactColors,
      });
    };

    this.querySelector<HTMLInputElement>('[data-el="atari-phosphor-blend"]')?.addEventListener("change", (ev) => {
      const phosphorBlend = (ev.target as HTMLInputElement).checked;
      const cur = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      this.state.atariConfig = { ...cur, phosphorBlend };
      emitAtariVideoOptions();
    });

    this.querySelector<HTMLInputElement>('[data-el="atari-artifact-colors"]')?.addEventListener("change", (ev) => {
      const artifactColors = (ev.target as HTMLInputElement).checked;
      const cur = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      this.state.atariConfig = { ...cur, artifactColors };
      emitAtariVideoOptions();
    });

    this.querySelector<HTMLSelectElement>('[data-el="atari-controller"]')?.addEventListener("change", (ev) => {
      const controller = (ev.target as HTMLSelectElement).value as AtariControllerMode;
      const cur = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      this.state.atariConfig = { ...cur, controller };
      this.emit("wmul:atari-controller-change", { controller });
    });

    this.querySelector<HTMLSelectElement>('[data-el="atari-pokey"]')?.addEventListener("change", (ev) => {
      const pokey = (ev.target as HTMLSelectElement).value as AtariPokeyMode;
      const cur = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      this.state.atariConfig = { ...cur, pokey };
      this.emit("wmul:atari-pokey-change", { pokey });
    });

    this.querySelector<HTMLInputElement>('[data-el="atari-hsc-enabled"]')?.addEventListener("change", (ev) => {
      const hscEnabled = (ev.target as HTMLInputElement).checked;
      const cur = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      this.state.atariConfig = { ...cur, hscEnabled };
      this.emit("wmul:atari-hsc-change", { enabled: hscEnabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="lynx-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as LynxModel;
      const cur = this.state.lynxConfig ?? DEFAULT_LYNX_RUNTIME_CONFIG;
      this.state.lynxConfig = { ...cur, model };
      this.emit("wmul:lynx-model-change", { model });
    });

    this.querySelector<HTMLSelectElement>('[data-el="lynx-orientation"]')?.addEventListener("change", (ev) => {
      const orientation = (ev.target as HTMLSelectElement).value as LynxOrientation;
      const cur = this.state.lynxConfig ?? DEFAULT_LYNX_RUNTIME_CONFIG;
      this.state.lynxConfig = { ...cur, orientation };
      this.emit("wmul:lynx-orientation-change", {
        orientation,
        autoRotateControls: cur.autoRotateControls,
      });
    });

    this.querySelector<HTMLButtonElement>('[data-el="lynx-rotate-btn"]')?.addEventListener("click", () => {
      this.emit("wmul:lynx-rotate-cycle");
    });

    this.querySelector<HTMLInputElement>('[data-el="lynx-auto-rotate-controls"]')?.addEventListener("change", (ev) => {
      const autoRotateControls = (ev.target as HTMLInputElement).checked;
      const cur = this.state.lynxConfig ?? DEFAULT_LYNX_RUNTIME_CONFIG;
      this.state.lynxConfig = { ...cur, autoRotateControls };
      this.emit("wmul:lynx-orientation-change", {
        orientation: cur.orientation,
        autoRotateControls,
      });
    });

    const emitLynxVideoOptions = (): void => {
      const cur = this.state.lynxConfig ?? DEFAULT_LYNX_RUNTIME_CONFIG;
      this.emit("wmul:lynx-video-options-change", {
        lcdColorCorrection: cur.lcdColorCorrection,
        lcdGrid: cur.lcdGrid,
      });
    };

    this.querySelector<HTMLInputElement>('[data-el="lynx-lcd-color-correction"]')?.addEventListener("change", (ev) => {
      const lcdColorCorrection = (ev.target as HTMLInputElement).checked;
      const cur = this.state.lynxConfig ?? DEFAULT_LYNX_RUNTIME_CONFIG;
      this.state.lynxConfig = { ...cur, lcdColorCorrection };
      emitLynxVideoOptions();
    });

    this.querySelector<HTMLInputElement>('[data-el="lynx-lcd-grid"]')?.addEventListener("change", (ev) => {
      const lcdGrid = (ev.target as HTMLInputElement).checked;
      const cur = this.state.lynxConfig ?? DEFAULT_LYNX_RUNTIME_CONFIG;
      this.state.lynxConfig = { ...cur, lcdGrid };
      emitLynxVideoOptions();
    });

    this.querySelector<HTMLSelectElement>('[data-el="lynx-bios-mode"]')?.addEventListener("change", (ev) => {
      const biosMode = (ev.target as HTMLSelectElement).value as LynxBiosMode;
      const cur = this.state.lynxConfig ?? DEFAULT_LYNX_RUNTIME_CONFIG;
      this.state.lynxConfig = { ...cur, biosMode };
      this.emit("wmul:lynx-bios-mode-change", { biosMode });
    });

    this.querySelector<HTMLInputElement>('[data-el="overscan"]')?.addEventListener("change", (ev) => {
      this.state.calibration.overscanCrop = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="integer-scale"]')?.addEventListener("change", (ev) => {
      this.state.calibration.integerScale = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="lcd-gamma"]')?.addEventListener("change", (ev) => {
      this.state.calibration.lcdColorCorrection = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:calibration-change", { calibration: { ...this.state.calibration } });
    });

    this.querySelector<HTMLInputElement>('[data-el="auto-frameskip"]')?.addEventListener("change", (ev) => {
      this.state.autoFrameskip = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:auto-frameskip-change", { enabled: this.state.autoFrameskip });
    });

    this.querySelector<HTMLInputElement>('[data-el="pal-file"]')?.addEventListener("change", async (ev) => {
      const input = ev.target as HTMLInputElement;
      const file = input.files?.[0];
      if (!file) return;
      const bytes = new Uint8Array(await file.arrayBuffer());
      this.emit("wmul:palette-upload", { filename: file.name, bytes });
      input.value = "";
    });

    this.querySelector<HTMLButtonElement>('[data-el="pal-reset"]')?.addEventListener("click", () => {
      this.emit("wmul:palette-reset");
    });

    this.sync();
  }

  private sync(): void {
    const meta = getBuiltInShaderMeta(this.state.shaderId);
    const sel = this.querySelector<HTMLSelectElement>('[data-el="shader-select"]');
    if (sel) sel.value = this.state.shaderId;

    const desc = this.querySelector<HTMLElement>('[data-el="shader-desc"]');
    if (desc) desc.textContent = meta.description;

    const activeEl = this.querySelector<HTMLElement>('[data-el="active-shader"]');
    if (activeEl) activeEl.textContent = this.state.activeShaderName;

    const par = this.querySelector<HTMLSelectElement>('[data-el="par"]');
    if (par) par.value = this.state.calibration.parMode;

    const isSnes = this.state.systemSlug === "snes";
    const isNes = this.state.systemSlug === "nes";
    const isNds = this.state.systemSlug === "nds";
    const isPsp = this.state.systemSlug === "psp";
    const isGba = this.state.systemSlug === "gba";
    const isGb = this.state.systemSlug === "gb";
    const isPsx = this.state.systemSlug === "psx";
    const isPce = this.state.systemSlug === "pce";
    const isPc88 = this.state.systemSlug === "pc88";
    const isPc98 = this.state.systemSlug === "pc98";
    const isMd = this.state.systemSlug === "md";
    const isSms = this.state.systemSlug === "sms";
    const isX68k = this.state.systemSlug === "x68k";
    const isN64 = this.state.systemSlug === "n64";
    const isDc = this.state.systemSlug === "dc";
    const isSaturn = this.state.systemSlug === "saturn";
    const is32x = this.state.systemSlug === "32x";
    const isNeoGeo = this.state.systemSlug === "neogeo";
    const isCps = this.state.systemSlug === "cps";
    const isWs = this.state.systemSlug === "ws";
    const isNgp = this.state.systemSlug === "ngp";
    const isVb = this.state.systemSlug === "vb";
    const isDos = this.state.systemSlug === "dos";
    const isFmTowns = this.state.systemSlug === "fmtowns";
    const isMcd = this.state.systemSlug === "mcd";
    const isC64 = this.state.systemSlug === "c64";
    const isAmiga = this.state.systemSlug === "amiga";
    const isColeco = this.state.systemSlug === "coleco";
    const isAtari = this.state.systemSlug === "atari";
    const isLynx = this.state.systemSlug === "lynx";
    const secondaryPolicy = resolveSecondaryDisplayUiPolicy(this.state.displays ?? []);
    const showSecondaryCard = isNds || (secondaryPolicy.hasSecondaryDisplay && !isDc);

    const snesCard = this.querySelector<HTMLElement>('[data-el="snes-video-card"]');
    if (snesCard) snesCard.hidden = !isSnes;

    const ndsCard = this.querySelector<HTMLElement>('[data-el="nds-video-card"]');
    if (ndsCard) ndsCard.hidden = !showSecondaryCard;

    const dualTitle = this.querySelector<HTMLElement>('[data-el="dual-display-title"]');
    if (dualTitle) {
      dualTitle.textContent = isNds
        ? "NDS Dual-Screen & Hardware 3D"
        : secondaryPolicy.sectionTitle || "Secondary Display";
    }

    const dualHint = this.querySelector<HTMLElement>('[data-el="dual-display-hint"]');
    if (dualHint && secondaryPolicy.hasSecondaryDisplay) {
      dualHint.textContent = secondaryPolicy.hintText;
    }

    const ndsHingeWrap = this.querySelector<HTMLElement>('[data-el="nds-hinge-wrap"]');
    if (ndsHingeWrap) {
      ndsHingeWrap.hidden = secondaryPolicy.hasSecondaryDisplay
        ? !secondaryPolicy.showHingeGapControl
        : !isNds;
    }

    const nds3dScaleWrap = this.querySelector<HTMLElement>('[data-el="nds-3d-scale-wrap"]');
    if (nds3dScaleWrap) nds3dScaleWrap.hidden = !isNds;

    const pspCard = this.querySelector<HTMLElement>('[data-el="psp-video-card"]');
    if (pspCard) pspCard.hidden = !isPsp;

    const gbCard = this.querySelector<HTMLElement>('[data-el="gb-video-card"]');
    if (gbCard) gbCard.hidden = !isGb;

    const psxCard = this.querySelector<HTMLElement>('[data-el="psx-video-card"]');
    if (psxCard) psxCard.hidden = !isPsx;

    const pc88Card = this.querySelector<HTMLElement>('[data-el="pc88-video-card"]');
    if (pc88Card) pc88Card.hidden = !isPc88;

    const pc98Card = this.querySelector<HTMLElement>('[data-el="pc98-video-card"]');
    if (pc98Card) pc98Card.hidden = !isPc98;

    if (isPc98) {
      const pc98ProfSel = this.querySelector<HTMLSelectElement>('[data-el="pc98-profile"]');
      if (pc98ProfSel) pc98ProfSel.value = this.state.pc98Config.profile;

      const pc98SoundSel = this.querySelector<HTMLSelectElement>('[data-el="pc98-sound"]');
      if (pc98SoundSel) pc98SoundSel.value = this.state.pc98Config.soundBoard;

      const pc98Scan = this.querySelector<HTMLInputElement>('[data-el="pc98-scanlines24k"]');
      if (pc98Scan) pc98Scan.checked = this.state.pc98Config.scanlines24k;
    }

    const x68kCard = this.querySelector<HTMLElement>('[data-el="x68k-video-card"]');
    if (x68kCard) x68kCard.hidden = !isX68k;

    if (isX68k) {
      const x68kProfSel = this.querySelector<HTMLSelectElement>('[data-el="x68k-profile"]');
      if (x68kProfSel) x68kProfSel.value = this.state.x68kConfig.profile;

      const x68kRamSel = this.querySelector<HTMLSelectElement>('[data-el="x68k-ram"]');
      if (x68kRamSel) x68kRamSel.value = String(this.state.x68kConfig.ramMb);

      const x68kScan = this.querySelector<HTMLInputElement>('[data-el="x68k-scanlines"]');
      if (x68kScan) {
        x68kScan.checked =
          this.state.x68kConfig.scanlines || this.state.shaderId === "lightweight-crt";
      }

      const vo = this.state.x68kConfig.videoOptions;
      const setCb = (sel: string, val: boolean): void => {
        const el = this.querySelector<HTMLInputElement>(sel);
        if (el) el.checked = val;
      };
      setCb('[data-el="x68k-layer-text"]', vo.textEnabled);
      setCb('[data-el="x68k-layer-gvram"]', vo.gvramEnabled);
      setCb('[data-el="x68k-layer-sprites"]', vo.spritesEnabled);
      setCb('[data-el="x68k-layer-bg"]', vo.bgEnabled);
      setCb('[data-el="x68k-extended-sprites"]', vo.extendedSpriteLimit);
    }

    if (isPc88) {
      const pc88ProfSel = this.querySelector<HTMLSelectElement>('[data-el="pc88-profile"]');
      if (pc88ProfSel) pc88ProfSel.value = this.state.pc88Config.profile;

      const pc88ModeSel = this.querySelector<HTMLSelectElement>('[data-el="pc88-mode"]');
      if (pc88ModeSel) pc88ModeSel.value = this.state.pc88Config.mode;

      const pc88Scan = this.querySelector<HTMLInputElement>('[data-el="pc88-scanlines200"]');
      if (pc88Scan) pc88Scan.checked = this.state.pc88Config.scanlines200;
    }

    if (isPsx) {
      const psxRegSel = this.querySelector<HTMLSelectElement>('[data-el="psx-region"]');
      if (psxRegSel) psxRegSel.value = this.state.psxRegion;

      const psxScaleSel = this.querySelector<HTMLSelectElement>('[data-el="psx-3d-scale"]');
      if (psxScaleSel) psxScaleSel.value = String(this.state.psxVideoOptions.resolutionScale);

      const psxPgxp = this.querySelector<HTMLInputElement>('[data-el="psx-pgxp"]');
      if (psxPgxp) psxPgxp.checked = this.state.psxVideoOptions.pgxpEnabled;

      const psxDither = this.querySelector<HTMLInputElement>('[data-el="psx-dithering"]');
      if (psxDither) psxDither.checked = this.state.psxVideoOptions.dithering;

      const psxTc24 = this.querySelector<HTMLInputElement>('[data-el="psx-true-color-24"]');
      if (psxTc24) psxTc24.checked = this.state.psxVideoOptions.trueColor24;

      const psxDeint = this.querySelector<HTMLSelectElement>('[data-el="psx-deinterlace"]');
      if (psxDeint) psxDeint.value = this.state.psxVideoOptions.deinterlace;
    }

    if (isGb) {
      const gbProfSel = this.querySelector<HTMLSelectElement>('[data-el="gb-profile"]');
      if (gbProfSel) gbProfSel.value = this.state.gbConfig.hardwareProfile;

      const gbPalSel = this.querySelector<HTMLSelectElement>('[data-el="gb-dmg-palette"]');
      if (gbPalSel) gbPalSel.value = this.state.gbConfig.dmgPalettePreset;

      const activeDmgPal = resolveGbDmgPalette(
        this.state.gbConfig.dmgPalettePreset,
        this.state.gbConfig.customDmgPalette,
      );
      for (let i = 0; i < 4; i++) {
        const swatch = this.querySelector<HTMLInputElement>(`[data-gb-shade="${i}"]`);
        if (swatch) swatch.value = gbRgbTripleToHex(activeDmgPal[i]!);
      }

      const gbCgbCorr = this.querySelector<HTMLInputElement>('[data-el="gb-cgb-color-correction"]');
      if (gbCgbCorr) gbCgbCorr.checked = this.state.gbConfig.cgbLcdColorCorrection;

      const gbDotGrid = this.querySelector<HTMLInputElement>('[data-el="gb-lcd-dot-grid"]');
      if (gbDotGrid) {
        gbDotGrid.checked =
          this.state.gbConfig.lcdDotGridShader || this.state.shaderId === "lcd-dot-grid";
      }
    }

    const pceCard = this.querySelector<HTMLElement>('[data-el="pce-video-card"]');
    if (pceCard) pceCard.hidden = !isPce;

    if (isPce) {
      const pceProfSel = this.querySelector<HTMLSelectElement>('[data-el="pce-profile"]');
      if (pceProfSel) pceProfSel.value = this.state.pceConfig.hardwareProfile;

      const pceCsSel = this.querySelector<HTMLSelectElement>('[data-el="pce-color-space"]');
      if (pceCsSel) pceCsSel.value = this.state.pceConfig.videoOptions.colorSpace;

      const pceSprCb = this.querySelector<HTMLInputElement>('[data-el="pce-sprite-limit"]');
      if (pceSprCb) pceSprCb.checked = this.state.pceConfig.videoOptions.spriteLimit;
    }

    const mdCard = this.querySelector<HTMLElement>('[data-el="md-video-card"]');
    if (mdCard) mdCard.hidden = !isMd;

    if (isMd) {
      const mdRegSel = this.querySelector<HTMLSelectElement>('[data-el="md-region"]');
      if (mdRegSel) mdRegSel.value = this.state.mdConfig.region;

      const mdDeintSel = this.querySelector<HTMLSelectElement>('[data-el="md-deinterlace"]');
      if (mdDeintSel) mdDeintSel.value = this.state.mdConfig.videoOptions.deinterlace;

      const mdCompCb = this.querySelector<HTMLInputElement>('[data-el="md-composite-blend"]');
      if (mdCompCb) mdCompCb.checked = this.state.mdConfig.videoOptions.compositeBlend;

      const mdSprCb = this.querySelector<HTMLInputElement>('[data-el="md-sprite-limit"]');
      if (mdSprCb) mdSprCb.checked = this.state.mdConfig.videoOptions.spriteLimit;

      const mdLadCb = this.querySelector<HTMLInputElement>('[data-el="md-ym2612-ladder"]');
      if (mdLadCb) mdLadCb.checked = this.state.mdConfig.videoOptions.ym2612Ladder;
    }

    const smsCard = this.querySelector<HTMLElement>('[data-el="sms-video-card"]');
    if (smsCard) smsCard.hidden = !isSms;

    if (isSms) {
      const smsProfSel = this.querySelector<HTMLSelectElement>('[data-el="sms-profile"]');
      if (smsProfSel) smsProfSel.value = this.state.smsConfig.profile;

      const smsFmSel = this.querySelector<HTMLSelectElement>('[data-el="sms-fm-mode"]');
      if (smsFmSel) smsFmSel.value = this.state.smsConfig.videoOptions.fmSoundUnit;

      const smsSprCb = this.querySelector<HTMLInputElement>('[data-el="sms-sprite-limit"]');
      if (smsSprCb) smsSprCb.checked = this.state.smsConfig.videoOptions.spriteLimit;

      const smsGgCc = this.querySelector<HTMLInputElement>('[data-el="sms-gg-lcd-cc"]');
      if (smsGgCc) smsGgCc.checked = this.state.smsConfig.videoOptions.ggLcdColorCorrection;
    }

    const n64Card = this.querySelector<HTMLElement>('[data-el="n64-video-card"]');
    if (n64Card) n64Card.hidden = !isN64;

    if (isN64) {
      const n64RegSel = this.querySelector<HTMLSelectElement>('[data-el="n64-region"]');
      if (n64RegSel) n64RegSel.value = this.state.n64Config.region;

      const n64RspSel = this.querySelector<HTMLSelectElement>('[data-el="n64-rsp-mode"]');
      if (n64RspSel) n64RspSel.value = this.state.n64Config.rspMode;

      const n64RdpSel = this.querySelector<HTMLSelectElement>('[data-el="n64-rdp-mode"]');
      if (n64RdpSel) n64RdpSel.value = this.state.n64Config.videoOptions.rdpMode;

      const n64ScaleSel = this.querySelector<HTMLSelectElement>('[data-el="n64-3d-scale"]');
      if (n64ScaleSel) n64ScaleSel.value = String(this.state.n64Config.videoOptions.internalScale);

      const n64ExpSel = this.querySelector<HTMLSelectElement>('[data-el="n64-expansion-pak"]');
      if (n64ExpSel) n64ExpSel.value = this.state.n64Config.expansionPak ? "8mb" : "4mb";

      const n64Aa = this.querySelector<HTMLInputElement>('[data-el="n64-vi-aa-divot"]');
      if (n64Aa) n64Aa.checked = this.state.n64Config.videoOptions.viAaDivot;

      const n64Gamma = this.querySelector<HTMLInputElement>('[data-el="n64-vi-gamma"]');
      if (n64Gamma) n64Gamma.checked = this.state.n64Config.videoOptions.viGamma;

      const n64Wide = this.querySelector<HTMLInputElement>('[data-el="n64-widescreen"]');
      if (n64Wide) n64Wide.checked = this.state.n64Config.videoOptions.widescreen16x9;
    }

    const dcCard = this.querySelector<HTMLElement>('[data-el="dc-video-card"]');
    if (dcCard) dcCard.hidden = !isDc;

    if (isDc) {
      const dcRegSel = this.querySelector<HTMLSelectElement>('[data-el="dc-region"]');
      if (dcRegSel) dcRegSel.value = this.state.dcConfig.region;

      const dcCableSel = this.querySelector<HTMLSelectElement>('[data-el="dc-cable"]');
      if (dcCableSel) dcCableSel.value = this.state.dcConfig.cable;

      const dcScaleSel = this.querySelector<HTMLSelectElement>('[data-el="dc-3d-scale"]');
      if (dcScaleSel) dcScaleSel.value = String(this.state.dcConfig.videoOptions.internalScale);

      const dcOit = this.querySelector<HTMLInputElement>('[data-el="dc-oit"]');
      if (dcOit) dcOit.checked = this.state.dcConfig.videoOptions.oitEnabled;

      const dcMv = this.querySelector<HTMLInputElement>('[data-el="dc-modvol"]');
      if (dcMv) dcMv.checked = this.state.dcConfig.videoOptions.modifierVolumes;

      const dcWide = this.querySelector<HTMLInputElement>('[data-el="dc-widescreen"]');
      if (dcWide) dcWide.checked = this.state.dcConfig.videoOptions.widescreen16x9;

      const dcVmu = this.querySelector<HTMLInputElement>('[data-el="dc-show-vmu-lcd"]');
      if (dcVmu) dcVmu.checked = this.state.dcConfig.videoOptions.showVmuLcd;
    }

    const saturnCard = this.querySelector<HTMLElement>('[data-el="saturn-video-card"]');
    if (saturnCard) saturnCard.hidden = !isSaturn;

    if (isSaturn) {
      const satReg = this.querySelector<HTMLSelectElement>('[data-el="saturn-region"]');
      if (satReg) satReg.value = this.state.saturnConfig.region;

      const satCart = this.querySelector<HTMLSelectElement>('[data-el="saturn-cart-slot"]');
      if (satCart) satCart.value = this.state.saturnConfig.cartSlot;

      const satPad = this.querySelector<HTMLSelectElement>('[data-el="saturn-display-pad-mode"]');
      if (satPad) satPad.value = this.state.saturnConfig.padMode;

      const satScale = this.querySelector<HTMLSelectElement>('[data-el="saturn-3d-scale"]');
      if (satScale) satScale.value = String(this.state.saturnConfig.videoOptions.internalScale);

      const satMesh = this.querySelector<HTMLInputElement>('[data-el="saturn-mesh-smooth"]');
      if (satMesh) satMesh.checked = this.state.saturnConfig.videoOptions.meshSmoothAlpha;

      const satDeint = this.querySelector<HTMLSelectElement>('[data-el="saturn-deinterlace"]');
      if (satDeint) satDeint.value = this.state.saturnConfig.videoOptions.deinterlace;

      const satJit = this.querySelector<HTMLInputElement>('[data-el="saturn-wasm-jit"]');
      if (satJit) satJit.checked = this.state.saturnConfig.useWasmJit;
    }

    const s32xCard = this.querySelector<HTMLElement>('[data-el="32x-video-card"]');
    if (s32xCard) s32xCard.hidden = !is32x;

    if (is32x) {
      const reg32x = this.querySelector<HTMLSelectElement>('[data-el="32x-region"]');
      if (reg32x) reg32x.value = this.state.sega32xConfig.region;

      const comp32x = this.querySelector<HTMLInputElement>('[data-el="32x-composite-blend"]');
      if (comp32x) comp32x.checked = this.state.sega32xConfig.videoOptions.compositeBlend;

      const jit32x = this.querySelector<HTMLInputElement>('[data-el="32x-wasm-jit"]');
      if (jit32x) jit32x.checked = this.state.sega32xConfig.useWasmJit;
    }

    const neogeoCard = this.querySelector<HTMLElement>('[data-el="neogeo-video-card"]');
    if (neogeoCard) neogeoCard.hidden = !isNeoGeo;

    if (isNeoGeo) {
      const ngMode = this.querySelector<HTMLSelectElement>('[data-el="neogeo-machine-mode"]');
      if (ngMode) ngMode.value = this.state.neogeoConfig.machineMode;

      const ngReg = this.querySelector<HTMLSelectElement>('[data-el="neogeo-region"]');
      if (ngReg) ngReg.value = this.state.neogeoConfig.region;

      const ngBios = this.querySelector<HTMLSelectElement>('[data-el="neogeo-bios-mode"]');
      if (ngBios) ngBios.value = this.state.neogeoConfig.biosMode;

      const ngCrop = this.querySelector<HTMLInputElement>('[data-el="neogeo-crop-overscan"]');
      if (ngCrop) ngCrop.checked = this.state.neogeoConfig.cropOverscan;

      const ngSpr = this.querySelector<HTMLInputElement>('[data-el="neogeo-sprite-limit"]');
      if (ngSpr) ngSpr.checked = this.state.neogeoConfig.spriteLimit;

      const ngDipHex = formatDipSwitchHex(this.state.neogeoConfig.dipSwitches);
      const ngDip = this.querySelector<HTMLInputElement>('[data-el="neogeo-dip-switches"]');
      if (ngDip) ngDip.value = ngDipHex;
      const ngDipBadge = this.querySelector<HTMLElement>('[data-el="neogeo-dip-hex"]');
      if (ngDipBadge) ngDipBadge.textContent = ngDipHex;
    }

    const cpsCard = this.querySelector<HTMLElement>('[data-el="cps-video-card"]');
    if (cpsCard) cpsCard.hidden = !isCps;

    if (isCps) {
      const cpsBoard = this.querySelector<HTMLSelectElement>('[data-el="cps-board"]');
      if (cpsBoard) cpsBoard.value = this.state.cpsConfig.board;

      const cpsRot = this.querySelector<HTMLSelectElement>('[data-el="cps-rotation"]');
      if (cpsRot) cpsRot.value = this.state.cpsConfig.rotation;

      const cpsRotCtrl = this.querySelector<HTMLInputElement>('[data-el="cps-tate-rotate-controls"]');
      if (cpsRotCtrl) cpsRotCtrl.checked = this.state.cpsConfig.tateRotateControls;

      const cpsPl = this.querySelector<HTMLSelectElement>('[data-el="cps-players"]');
      if (cpsPl) cpsPl.value = String(this.state.cpsConfig.players);

      const cpsReg = this.querySelector<HTMLSelectElement>('[data-el="cps-region"]');
      if (cpsReg) cpsReg.value = this.state.cpsConfig.region;

      const cpsEcho = this.querySelector<HTMLInputElement>('[data-el="cps-qsound-echo"]');
      if (cpsEcho) cpsEcho.checked = this.state.cpsConfig.qsoundEcho;

      const dipAHex = formatDipSwitchHex(this.state.cpsConfig.dipA);
      const dipA = this.querySelector<HTMLInputElement>('[data-el="cps-dip-a"]');
      if (dipA) dipA.value = dipAHex;
      const dipABadge = this.querySelector<HTMLElement>('[data-el="cps-dip-a-hex"]');
      if (dipABadge) dipABadge.textContent = dipAHex;

      const dipBHex = formatDipSwitchHex(this.state.cpsConfig.dipB);
      const dipB = this.querySelector<HTMLInputElement>('[data-el="cps-dip-b"]');
      if (dipB) dipB.value = dipBHex;
      const dipBBadge = this.querySelector<HTMLElement>('[data-el="cps-dip-b-hex"]');
      if (dipBBadge) dipBBadge.textContent = dipBHex;

      const dipCHex = formatDipSwitchHex(this.state.cpsConfig.dipC);
      const dipC = this.querySelector<HTMLInputElement>('[data-el="cps-dip-c"]');
      if (dipC) dipC.value = dipCHex;
      const dipCBadge = this.querySelector<HTMLElement>('[data-el="cps-dip-c-hex"]');
      if (dipCBadge) dipCBadge.textContent = dipCHex;
    }

    const wsCard = this.querySelector<HTMLElement>('[data-el="ws-video-card"]');
    if (wsCard) wsCard.hidden = !isWs;

    if (isWs) {
      const wsModel = this.querySelector<HTMLSelectElement>('[data-el="ws-model"]');
      if (wsModel) wsModel.value = this.state.wsConfig.model;
      const wsOri = this.querySelector<HTMLSelectElement>('[data-el="ws-orientation"]');
      if (wsOri) wsOri.value = this.state.wsConfig.orientation;
      const wsRot = this.querySelector<HTMLInputElement>('[data-el="ws-auto-rotate-controls"]');
      if (wsRot) wsRot.checked = this.state.wsConfig.autoRotateControls;
      const wsCc = this.querySelector<HTMLInputElement>('[data-el="ws-lcd-color-correction"]');
      if (wsCc) wsCc.checked = this.state.wsConfig.lcdColorCorrection;
      const wsPers = this.querySelector<HTMLInputElement>('[data-el="ws-lcd-persistence"]');
      if (wsPers) wsPers.checked = this.state.wsConfig.lcdPersistence;
      const wsPal = this.querySelector<HTMLSelectElement>('[data-el="ws-mono-palette"]');
      if (wsPal) wsPal.value = this.state.wsConfig.monoPalette;
    }

    const ngpCard = this.querySelector<HTMLElement>('[data-el="ngp-video-card"]');
    if (ngpCard) ngpCard.hidden = !isNgp;

    if (isNgp) {
      const ngpModel = this.querySelector<HTMLSelectElement>('[data-el="ngp-model"]');
      if (ngpModel) ngpModel.value = this.state.ngpConfig.model;
      const ngpLang = this.querySelector<HTMLSelectElement>('[data-el="ngp-language"]');
      if (ngpLang) ngpLang.value = this.state.ngpConfig.language;
      const ngpBios = this.querySelector<HTMLSelectElement>('[data-el="ngp-bios-mode"]');
      if (ngpBios) ngpBios.value = this.state.ngpConfig.biosMode;
      const ngpCc = this.querySelector<HTMLInputElement>('[data-el="ngp-lcd-color-correction"]');
      if (ngpCc) ngpCc.checked = this.state.ngpConfig.lcdColorCorrection;
      const ngpPal = this.querySelector<HTMLSelectElement>('[data-el="ngp-mono-palette"]');
      if (ngpPal) ngpPal.value = this.state.ngpConfig.monoPalette;
    }

    const vbCard = this.querySelector<HTMLElement>('[data-el="vb-video-card"]');
    if (vbCard) vbCard.hidden = !isVb;

    if (isVb) {
      const vbMode = this.querySelector<HTMLSelectElement>('[data-el="vb-stereo-mode"]');
      if (vbMode) vbMode.value = this.state.vbConfig.stereoMode;
      const vbEye = this.querySelector<HTMLSelectElement>('[data-el="vb-eye-select"]');
      if (vbEye) vbEye.value = this.state.vbConfig.eyeSelect;
      const vbGhost = this.querySelector<HTMLInputElement>('[data-el="vb-ghosting"]');
      if (vbGhost) vbGhost.value = String(this.state.vbConfig.anaglyphGhosting);
      const vbGhostVal = this.querySelector<HTMLElement>('[data-el="vb-ghosting-val"]');
      if (vbGhostVal) vbGhostVal.textContent = `${this.state.vbConfig.anaglyphGhosting}%`;
      const vbPar = this.querySelector<HTMLInputElement>('[data-el="vb-parallax"]');
      if (vbPar) vbPar.value = String(this.state.vbConfig.parallaxScale);
      const vbParVal = this.querySelector<HTMLElement>('[data-el="vb-parallax-val"]');
      if (vbParVal) vbParVal.textContent = `${this.state.vbConfig.parallaxScale}%`;
    }

    const dosCard = this.querySelector<HTMLElement>('[data-el="dos-video-card"]');
    if (dosCard) dosCard.hidden = !isDos;
    if (isDos) {
      const cfg = this.state.dosConfig ?? DEFAULT_DOS_RUNTIME_CONFIG;
      const prof = this.querySelector<HTMLSelectElement>('[data-el="dos-profile"]');
      if (prof) prof.value = cfg.profile;
      const ram = this.querySelector<HTMLSelectElement>('[data-el="dos-ram"]');
      if (ram) ram.value = String(cfg.ramMb);
      const cga = this.querySelector<HTMLInputElement>('[data-el="dos-cga-composite"]');
      if (cga) cga.checked = cfg.cgaComposite;
      const jit = this.querySelector<HTMLInputElement>('[data-el="dos-wasm-jit"]');
      if (jit) jit.checked = cfg.useWasmJit;
    }

    const fmtownsCard = this.querySelector<HTMLElement>('[data-el="fmtowns-video-card"]');
    if (fmtownsCard) fmtownsCard.hidden = !isFmTowns;
    if (isFmTowns) {
      const cfg = this.state.fmtownsConfig ?? DEFAULT_FMTOWNS_RUNTIME_CONFIG;
      const prof = this.querySelector<HTMLSelectElement>('[data-el="fmtowns-profile"]');
      if (prof) prof.value = cfg.profile;
      const ram = this.querySelector<HTMLSelectElement>('[data-el="fmtowns-ram"]');
      if (ram) ram.value = String(cfg.ramMb);
      const scan = this.querySelector<HTMLSelectElement>('[data-el="fmtowns-scanline"]');
      if (scan) scan.value = cfg.scanlineMode;
      const jit = this.querySelector<HTMLInputElement>('[data-el="fmtowns-wasm-jit"]');
      if (jit) jit.checked = cfg.useWasmJit;
    }

    const mcdCard = this.querySelector<HTMLElement>('[data-el="mcd-video-card"]');
    if (mcdCard) mcdCard.hidden = !isMcd;
    if (isMcd) {
      const cfg = this.state.mcdConfig ?? DEFAULT_MCD_RUNTIME_CONFIG;
      const reg = this.querySelector<HTMLSelectElement>('[data-el="mcd-region"]');
      if (reg) reg.value = cfg.region;
      const pad = this.querySelector<HTMLSelectElement>('[data-el="mcd-display-pad-mode"]');
      if (pad) pad.value = cfg.padMode;
      const deint = this.querySelector<HTMLSelectElement>('[data-el="mcd-deinterlace"]');
      if (deint) deint.value = cfg.videoOptions.deinterlace;
      const comp = this.querySelector<HTMLInputElement>('[data-el="mcd-composite-blend"]');
      if (comp) comp.checked = cfg.videoOptions.compositeBlend;
      const cart = this.querySelector<HTMLInputElement>('[data-el="mcd-bram-cart-enabled"]');
      if (cart) cart.checked = cfg.bramCartEnabled;
    }

    const c64Card = this.querySelector<HTMLElement>('[data-el="c64-video-card"]');
    if (c64Card) c64Card.hidden = !isC64;
    if (isC64) {
      const cfg = this.state.c64Config ?? DEFAULT_C64_RUNTIME_CONFIG;
      const reg = this.querySelector<HTMLSelectElement>('[data-el="c64-region"]');
      if (reg) reg.value = cfg.region;
      const sid = this.querySelector<HTMLSelectElement>('[data-el="c64-sid-model"]');
      if (sid) sid.value = cfg.sidModel;
      const digi = this.querySelector<HTMLInputElement>('[data-el="c64-digi-boost"]');
      if (digi) digi.checked = cfg.digiBoost;
      const borders = this.querySelector<HTMLInputElement>('[data-el="c64-show-borders"]');
      if (borders) borders.checked = cfg.showBorders;
      const joy = this.querySelector<HTMLInputElement>('[data-el="c64-joy-swap"]');
      if (joy) joy.checked = cfg.joySwap;
      const m1351 = this.querySelector<HTMLInputElement>('[data-el="c64-mouse-1351"]');
      if (m1351) m1351.checked = cfg.mouse1351;
      const td = this.querySelector<HTMLInputElement>('[data-el="c64-true-drive-1541"]');
      if (td) td.checked = cfg.trueDrive1541;
    }

    const amigaCard = this.querySelector<HTMLElement>('[data-el="amiga-video-card"]');
    if (amigaCard) amigaCard.hidden = !isAmiga;
    if (isAmiga) {
      const cfg = this.state.amigaConfig ?? DEFAULT_AMIGA_RUNTIME_CONFIG;
      const mod = this.querySelector<HTMLSelectElement>('[data-el="amiga-model"]');
      if (mod) mod.value = cfg.model;
      const reg = this.querySelector<HTMLSelectElement>('[data-el="amiga-region"]');
      if (reg) reg.value = cfg.region;
      const chip = this.querySelector<HTMLSelectElement>('[data-el="amiga-chip-ram"]');
      if (chip) chip.value = String(cfg.chipRamKb);
      const slow = this.querySelector<HTMLSelectElement>('[data-el="amiga-slow-ram"]');
      if (slow) slow.value = String(cfg.slowRamKb);
      const fast = this.querySelector<HTMLSelectElement>('[data-el="amiga-fast-ram"]');
      if (fast) fast.value = String(cfg.fastRamMb);
      const deint = this.querySelector<HTMLSelectElement>('[data-el="amiga-deinterlace"]');
      if (deint) deint.value = cfg.deinterlace;
      const flt = this.querySelector<HTMLSelectElement>('[data-el="amiga-audio-filter"]');
      if (flt) flt.value = cfg.audioFilter;
      const sep = this.querySelector<HTMLInputElement>('[data-el="amiga-stereo-sep"]');
      if (sep) sep.value = String(cfg.stereoSeparation);
      const sepVal = this.querySelector<HTMLElement>('[data-el="amiga-stereo-sep-val"]');
      if (sepVal) sepVal.textContent = `${cfg.stereoSeparation}%`;
      const turbo = this.querySelector<HTMLInputElement>('[data-el="amiga-floppy-turbo"]');
      if (turbo) turbo.checked = cfg.floppyTurbo;
      const cd32 = this.querySelector<HTMLInputElement>('[data-el="amiga-cd32-pad"]');
      if (cd32) cd32.checked = cfg.cd32Pad;
    }

    const colecoCard = this.querySelector<HTMLElement>('[data-el="coleco-video-card"]');
    if (colecoCard) colecoCard.hidden = !isColeco;
    if (isColeco) {
      const cfg = this.state.colecoConfig ?? DEFAULT_COLECO_RUNTIME_CONFIG;
      const reg = this.querySelector<HTMLSelectElement>('[data-el="coleco-region"]');
      if (reg) reg.value = cfg.region;
      const sgm = this.querySelector<HTMLInputElement>('[data-el="coleco-sgm"]');
      if (sgm) sgm.checked = cfg.sgm;
      const spr = this.querySelector<HTMLInputElement>('[data-el="coleco-sprite-limit"]');
      if (spr) spr.checked = cfg.spriteLimit;
      const ov = this.querySelector<HTMLInputElement>('[data-el="coleco-overscan-border"]');
      if (ov) ov.checked = cfg.overscanBorder;
      const bios = this.querySelector<HTMLSelectElement>('[data-el="coleco-bios-mode"]');
      if (bios) bios.value = cfg.biosMode;
      const ctrl = this.querySelector<HTMLSelectElement>('[data-el="coleco-controller"]');
      if (ctrl) ctrl.value = cfg.controller;
    }

    const atariCard = this.querySelector<HTMLElement>('[data-el="atari-video-card"]');
    if (atariCard) atariCard.hidden = !isAtari;
    if (isAtari) {
      const cfg = this.state.atariConfig ?? DEFAULT_ATARI_RUNTIME_CONFIG;
      const activeBadge = this.querySelector<HTMLElement>('[data-el="atari-active-model-badge"]');
      if (activeBadge) {
        const active =
          cfg.model === "atari7800"
            ? "atari7800"
            : cfg.model === "atari2600"
              ? "atari2600"
              : (this.state.atariActiveModel ?? "atari2600");
        activeBadge.textContent =
          active === "atari7800" ? "Atari 7800 (ProSystem · MARIA)" : "Atari 2600 (VCS · TIA)";
      }
      const mod = this.querySelector<HTMLSelectElement>('[data-el="atari-model"]');
      if (mod) mod.value = cfg.model;
      const reg = this.querySelector<HTMLSelectElement>('[data-el="atari-region"]');
      if (reg) reg.value = cfg.region;
      const phos = this.querySelector<HTMLInputElement>('[data-el="atari-phosphor-blend"]');
      if (phos) phos.checked = cfg.phosphorBlend;
      const art = this.querySelector<HTMLInputElement>('[data-el="atari-artifact-colors"]');
      if (art) art.checked = cfg.artifactColors;
      const ctrl = this.querySelector<HTMLSelectElement>('[data-el="atari-controller"]');
      if (ctrl) ctrl.value = cfg.controller;
      const pokey = this.querySelector<HTMLSelectElement>('[data-el="atari-pokey"]');
      if (pokey) pokey.value = cfg.pokey;
      const hsc = this.querySelector<HTMLInputElement>('[data-el="atari-hsc-enabled"]');
      if (hsc) hsc.checked = cfg.hscEnabled;
    }

    const lynxCard = this.querySelector<HTMLElement>('[data-el="lynx-video-card"]');
    if (lynxCard) lynxCard.hidden = !isLynx;
    if (isLynx) {
      const cfg = this.state.lynxConfig ?? DEFAULT_LYNX_RUNTIME_CONFIG;
      const mod = this.querySelector<HTMLSelectElement>('[data-el="lynx-model"]');
      if (mod) mod.value = cfg.model;
      const ori = this.querySelector<HTMLSelectElement>('[data-el="lynx-orientation"]');
      if (ori) ori.value = cfg.orientation;
      const rot = this.querySelector<HTMLInputElement>('[data-el="lynx-auto-rotate-controls"]');
      if (rot) rot.checked = cfg.autoRotateControls;
      const cc = this.querySelector<HTMLInputElement>('[data-el="lynx-lcd-color-correction"]');
      if (cc) cc.checked = cfg.lcdColorCorrection;
      const grid = this.querySelector<HTMLInputElement>('[data-el="lynx-lcd-grid"]');
      if (grid) grid.checked = cfg.lcdGrid;
      const bios = this.querySelector<HTMLSelectElement>('[data-el="lynx-bios-mode"]');
      if (bios) bios.value = cfg.biosMode;
    }

    const lcdGammaWrap = this.querySelector<HTMLElement>('[data-el="lcd-gamma-wrap"]');
    if (lcdGammaWrap) {
      lcdGammaWrap.hidden =
        isGb ||
        isGba ||
        isPsx ||
        isPce ||
        isMd ||
        isSms ||
        isX68k ||
        isPc98 ||
        isN64 ||
        isDc ||
        isSaturn ||
        is32x ||
        isNeoGeo ||
        isCps ||
        isWs ||
        isNgp ||
        isVb ||
        isDos ||
        isFmTowns ||
        isMcd ||
        isC64 ||
        isAmiga ||
        isColeco ||
        isAtari ||
        isLynx;
    }

    const pspScaleSel = this.querySelector<HTMLSelectElement>('[data-el="psp-3d-scale"]');
    if (pspScaleSel) pspScaleSel.value = String(this.state.calibration.scale3d);

    const gbaCard = this.querySelector<HTMLElement>('[data-el="gba-video-card"]');
    if (gbaCard) gbaCard.hidden = !isGba;

    const gbaLcdCb = this.querySelector<HTMLInputElement>('[data-el="gba-lcd-color-correction"]');
    if (gbaLcdCb) gbaLcdCb.checked = this.state.gbaVideoOptions.lcdColorCorrection;

    const ndsLayoutSel = this.querySelector<HTMLSelectElement>('[data-el="nds-layout"]');
    if (ndsLayoutSel) ndsLayoutSel.value = this.state.calibration.dualScreenLayout;

    const ndsHingeInput = this.querySelector<HTMLInputElement>('[data-el="nds-hinge-gap"]');
    if (ndsHingeInput) ndsHingeInput.value = String(this.state.calibration.hingeGapPx);

    const ndsHingeVal = this.querySelector<HTMLElement>('[data-el="nds-hinge-val"]');
    if (ndsHingeVal) ndsHingeVal.textContent = `${this.state.calibration.hingeGapPx} px`;

    const ndsScaleSel = this.querySelector<HTMLSelectElement>('[data-el="nds-3d-scale"]');
    if (ndsScaleSel) ndsScaleSel.value = String(this.state.calibration.scale3d);

    const snesRegionSel = this.querySelector<HTMLSelectElement>('[data-el="snes-region"]');
    if (snesRegionSel) snesRegionSel.value = this.state.snesRegion;

    const snesPseudo = this.querySelector<HTMLInputElement>('[data-el="snes-pseudo-hires"]');
    if (snesPseudo) snesPseudo.checked = this.state.snesVideoOptions.pseudoHiresBlend;

    const snesDeint = this.querySelector<HTMLSelectElement>('[data-el="snes-deinterlace"]');
    if (snesDeint) snesDeint.value = this.state.snesVideoOptions.deinterlace;

    const overscanWrap = this.querySelector<HTMLElement>('[data-el="overscan-wrap"]');
    if (overscanWrap) overscanWrap.hidden = !(isNes || isPce);

    const overscanLabel = this.querySelector<HTMLElement>('[data-el="overscan-label"]');
    if (overscanLabel) {
      overscanLabel.textContent = isPce
        ? "Overscan Crop (trim 240–242p to 224 visible lines)"
        : "NES Overscan Crop (8px top & bottom)";
    }

    const nesPalWrap = this.querySelector<HTMLElement>('[data-el="nes-palette-wrap"]');
    if (nesPalWrap) nesPalWrap.hidden = !isNes;

    const ov = this.querySelector<HTMLInputElement>('[data-el="overscan"]');
    if (ov) ov.checked = this.state.calibration.overscanCrop;

    const intS = this.querySelector<HTMLInputElement>('[data-el="integer-scale"]');
    if (intS) intS.checked = this.state.calibration.integerScale;

    const lcd = this.querySelector<HTMLInputElement>('[data-el="lcd-gamma"]');
    if (lcd) lcd.checked = this.state.calibration.lcdColorCorrection;

    const af = this.querySelector<HTMLInputElement>('[data-el="auto-frameskip"]');
    if (af) af.checked = this.state.autoFrameskip;

    const pal = this.querySelector<HTMLElement>('[data-el="pal-name"]');
    if (pal) pal.textContent = this.state.paletteName;

    const grid = this.querySelector<HTMLElement>('[data-el="param-grid"]');
    const wrap = this.querySelector<HTMLElement>('[data-el="params-wrap"]');
    if (grid) {
      grid.innerHTML = "";
      let activeParamCount = 0;
      meta.paramLabels.forEach((label, idx) => {
        if (label === "Unused") return;
        activeParamCount++;
        const row = document.createElement("label");
        row.className = "wmul-slider-row";
        const val = this.state.params[idx] ?? 0;
        const max = label === "Sharpness" ? 2.0 : 0.75;
        row.innerHTML = `<span>${label}: <strong>${val.toFixed(2)}</strong></span>`;
        const range = document.createElement("input");
        range.type = "range";
        range.min = "0";
        range.max = String(max);
        range.step = "0.01";
        range.value = String(val);
        range.addEventListener("input", () => {
          const nextVal = Number(range.value);
          this.state.params[idx] = nextVal;
          const strong = row.querySelector("strong");
          if (strong) strong.textContent = nextVal.toFixed(2);
          this.emit("wmul:shader-select", {
            shaderId: this.state.shaderId,
            params: [...this.state.params],
          });
        });
        row.appendChild(range);
        grid.appendChild(row);
      });
      if (wrap) {
        wrap.hidden = activeParamCount === 0;
      }
    }
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-display-panel")) {
  customElements.define("wmul-display-panel", WmulDisplayPanelElement);
}
