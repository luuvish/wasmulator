// SPDX-License-Identifier: MIT
// <wmul-storage-panel> Web Component: MSX Machine Profile & SNES Console/HLE status, Multi-slot
// media manager (Cart A/B, writable Floppy A/B, SNES Cartridge + Battery SRAM with OPFS persistence
// & export, Cassette .cas deck controls), OPFS quota, SaveState slots, battery debounced auto-flush,
// Pin to OPFS Library / eviction, and local BYO Firmware / BIOS / DSP / OPL4 wavebank management.

import {
  AMIGA_MEDIA_SLOT,
  ATARI_MEDIA_SLOT,
  C64_MEDIA_SLOT,
  COLECO_MEDIA_SLOT,
  CPS_MEDIA_SLOT,
  DC_MEDIA_SLOT,
  DEFAULT_MSX_EXPANSION_AUDIO,
  DOS_MEDIA_SLOT,
  DOS_RAM_SIZES_MB,
  FMTOWNS_MEDIA_SLOT,
  FMTOWNS_RAM_SIZES_MB,
  GB_MEDIA_SLOT,
  GBA_MEDIA_SLOT,
  LYNX_MEDIA_SLOT,
  MCD_MEDIA_SLOT,
  MD_MEDIA_SLOT,
  MSX_MEDIA_SLOT,
  N64_MEDIA_SLOT,
  NDS_MEDIA_SLOT,
  NEOGEO_MEDIA_SLOT,
  NGP_MEDIA_SLOT,
  PC88_MEDIA_SLOT,
  PC98_MEDIA_SLOT,
  PCE_MEDIA_SLOT,
  PSX_MEDIA_SLOT,
  SATURN_MEDIA_SLOT,
  SEGA32X_MEDIA_SLOT,
  SMS_MEDIA_SLOT,
  SNES_MEDIA_SLOT,
  VB_MEDIA_SLOT,
  WS_MEDIA_SLOT,
  X68K_MEDIA_SLOT,
  X68K_RAM_SIZES_MB,
  type AmigaCowStats,
  type AmigaModel,
  type AmigaRegion,
  type AmigaRuntimeConfig,
  type AtariModel,
  type AtariRegion,
  type AtariRuntimeConfig,
  type C64Region,
  type C64RuntimeConfig,
  type C64SidModel,
  type CassetteStatus,
  type ColecoRegion,
  type ColecoRuntimeConfig,
  type CpsBoardProfile,
  type CpsRegion,
  type CpsRotation,
  type CpsRuntimeConfig,
  type DcCableKind,
  type DcRegion,
  type DcRuntimeConfig,
  type DosCowStats,
  type DosJitStats,
  type DosMachineProfile,
  type DosRuntimeConfig,
  type FirmwareSlotDescriptor,
  type FmTownsCowStats,
  type FmTownsJitStats,
  type FmTownsMachineProfile,
  type FmTownsRuntimeConfig,
  type FmTownsScanlineMode,
  type GbHardwareProfile,
  type LynxModel,
  type LynxOrientation,
  type LynxRuntimeConfig,
  type McdPadMode,
  type McdRegion,
  type McdRuntimeConfig,
  type MdRegion,
  type MediaSlotDescriptor,
  type MsxExpansionAudioConfig,
  type MsxMachineProfile,
  type MsxProfileConfig,
  type MsxRegion,
  type N64Region,
  type N64RuntimeConfig,
  type NeoGeoMachineMode,
  type NeoGeoRegion,
  type NeoGeoRuntimeConfig,
  type NgpLanguage,
  type NgpModel,
  type NgpRuntimeConfig,
  type Pc88BootMode,
  type Pc88MachineProfile,
  type Pc88RuntimeConfig,
  type Pc98CowStats,
  type Pc98JitStats,
  type Pc98MachineProfile,
  type Pc98RuntimeConfig,
  type Pc98SoundBoard,
  type PceHardwareProfile,
  type PsxControllerMode,
  type PsxRegion,
  type SaturnCartSlot,
  type SaturnPadMode,
  type SaturnRegion,
  type SaturnRuntimeConfig,
  type Sega32xRegion,
  type Sega32xRuntimeConfig,
  type SmsProfile,
  type SnesRegion,
  type SystemSlug,
  type VbRuntimeConfig,
  type VbStereoMode,
  type WsModel,
  type WsOrientation,
  type WsRuntimeConfig,
  type X68kCowOverlayStats,
  type X68kMachineProfile,
  type X68kRuntimeConfig,
} from "../../abi/types.js";
import type { FlushStatus } from "../../storage/debounced-flush.js";
import {
  classifyFirmwareSlotStatus,
  type OpfsQuotaInfo,
  type StoredFileMeta,
  type VirtualMs0Snapshot,
} from "../../storage/opfs-store.js";
import { getFirmwareSlotSizeHint } from "../firmware-registry.js";
import {
  formatAmigaCowStatsSummary,
  formatAmigaFirmwareStatus,
  formatAtariFirmwareStatus,
  formatC64FirmwareStatus,
  formatColecoFirmwareStatus,
  formatDcFirmwareStatus,
  formatDosCowStatsSummary,
  formatDosFirmwareStatus,
  formatFmTownsCowStatsSummary,
  formatFmTownsFirmwareStatus,
  formatGbFirmwareStatus,
  formatGbaFirmwareStatus,
  formatLynxFirmwareStatus,
  formatMcdFirmwareStatus,
  formatNdsFirmwareStatus,
  formatNeoGeoFirmwareStatus,
  formatNgpFirmwareStatus,
  formatPc88FirmwareStatus,
  formatPc88SubDiskOptionLabel,
  formatPc98CowStatsSummary,
  formatPc98FirmwareStatus,
  formatPc98SubDiskOptionLabel,
  formatPceFirmwareStatus,
  formatPspFirmwareStatus,
  formatPsxFirmwareStatus,
  formatSaturnFirmwareStatus,
  formatSega32xFirmwareStatus,
  formatSmsFirmwareStatus,
  formatSnesDspFirmwareStatus,
  formatWsFirmwareStatus,
  formatX68kFirmwareStatus,
  CPS_DIRECT_BOOT_BADGE,
  MD_DIRECT_BOOT_BADGE,
  N64_HLE_PIF_BOOT_BADGE,
  VB_DIRECT_BOOT_BADGE,
} from "../shell-policy.js";

export { classifyFirmwareSlotStatus };

export interface MountedMediaSlotInfo {
  readonly slotId: number;
  readonly name: string;
  readonly sizeBytes: number;
  readonly writable: boolean;
  readonly dirty: boolean;
  readonly diskCount?: number;
  readonly currentDisk?: number;
  readonly diskNames?: readonly string[];
}

export interface StoragePanelState {
  systemSlug: SystemSlug;
  quota: OpfsQuotaInfo;
  flushStatus: FlushStatus;
  readOnlyConflict: boolean;
  mediaName: string | null;
  mediaBacking?: string;
  canPinCurrentMedia: boolean;
  mediaSlots: readonly MediaSlotDescriptor[];
  mountedMediaBySlot: ReadonlyMap<number, MountedMediaSlotInfo>;
  cassetteStatus: CassetteStatus | null;
  msxProfile: MsxProfileConfig | null;
  msxExpansionAudio: MsxExpansionAudioConfig;
  snesRegion: SnesRegion | null;
  gbProfile?: GbHardwareProfile | null;
  psxRegion?: PsxRegion | null;
  psxControllerMode?: PsxControllerMode | null;
  pceProfile?: PceHardwareProfile | null;
  pc88Config?: Pc88RuntimeConfig | null;
  pc98Config?: Pc98RuntimeConfig | null;
  pc98CowStats?: Pc98CowStats | null;
  pc98CowReadOnly?: boolean;
  pc98JitStats?: Pc98JitStats | null;
  mdRegion?: MdRegion | null;
  smsProfile?: SmsProfile | null;
  x68kConfig?: X68kRuntimeConfig | null;
  x68kCowStats?: X68kCowOverlayStats | null;
  x68kCowReadOnly?: boolean;
  n64Config?: N64RuntimeConfig | null;
  dcConfig?: DcRuntimeConfig | null;
  saturnConfig?: SaturnRuntimeConfig | null;
  sega32xConfig?: Sega32xRuntimeConfig | null;
  neogeoConfig?: NeoGeoRuntimeConfig | null;
  cpsConfig?: CpsRuntimeConfig | null;
  wsConfig?: WsRuntimeConfig | null;
  ngpConfig?: NgpRuntimeConfig | null;
  vbConfig?: VbRuntimeConfig | null;
  dosConfig?: DosRuntimeConfig | null;
  dosCowStats?: DosCowStats | null;
  dosCowReadOnly?: boolean;
  dosJitStats?: DosJitStats | null;
  fmtownsConfig?: FmTownsRuntimeConfig | null;
  fmtownsCowStats?: FmTownsCowStats | null;
  fmtownsCowReadOnly?: boolean;
  fmtownsJitStats?: FmTownsJitStats | null;
  mcdConfig?: McdRuntimeConfig | null;
  c64Config?: C64RuntimeConfig | null;
  amigaConfig?: AmigaRuntimeConfig | null;
  amigaCowStats?: AmigaCowStats | null;
  amigaCowReadOnly?: boolean;
  colecoConfig?: ColecoRuntimeConfig | null;
  atariConfig?: AtariRuntimeConfig | null;
  lynxConfig?: LynxRuntimeConfig | null;
  stateSlots: ReadonlyArray<{ slot: number; present: boolean; updatedAt?: number; sizeBytes?: number }>;
  pinnedFiles: readonly StoredFileMeta[];
  firmwareSlots: readonly FirmwareSlotDescriptor[];
  installedFirmwareKeys: ReadonlySet<string>;
  installedFirmwareSizes: ReadonlyMap<string, number>;
  opl4WavebankLoaded: boolean;
  ms0Snapshot?: VirtualMs0Snapshot | null;
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtBytes(n: number): string {
  if (n >= 1024 * 1024 * 1024) return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

export class WmulStoragePanelElement extends HTMLElement {
  private state: StoragePanelState = {
    systemSlug: "nes",
    quota: { backend: "opfs", usageBytes: 0, quotaBytes: 0 },
    flushStatus: { dirty: false, flushing: false, flushCount: 0, lastFlushedAt: null, lastReason: null },
    readOnlyConflict: false,
    mediaName: null,
    canPinCurrentMedia: false,
    mediaSlots: [],
    mountedMediaBySlot: new Map(),
    cassetteStatus: null,
    msxProfile: null,
    msxExpansionAudio: { ...DEFAULT_MSX_EXPANSION_AUDIO },
    snesRegion: null,
    gbProfile: null,
    psxRegion: null,
    psxControllerMode: null,
    pceProfile: null,
    pc88Config: null,
    pc98Config: null,
    pc98CowStats: null,
    pc98CowReadOnly: false,
    pc98JitStats: null,
    mdRegion: null,
    smsProfile: null,
    x68kConfig: null,
    x68kCowStats: null,
    x68kCowReadOnly: false,
    n64Config: null,
    dcConfig: null,
    saturnConfig: null,
    sega32xConfig: null,
    neogeoConfig: null,
    cpsConfig: null,
    stateSlots: [1, 2, 3, 4].map((slot) => ({ slot, present: false })),
    pinnedFiles: [],
    firmwareSlots: [],
    installedFirmwareKeys: new Set(),
    installedFirmwareSizes: new Map(),
    opl4WavebankLoaded: false,
    ms0Snapshot: null,
  };

  update(patch: Partial<StoragePanelState>): void {
    this.state = { ...this.state, ...patch };
    this.render();
  }

  private emit<T>(name: string, detail?: T): void {
    this.dispatchEvent(new CustomEvent(name, { detail, bubbles: true }));
  }

  private render(): void {
    const q = this.state.quota;
    const f = this.state.flushStatus;
    const isMsx = this.state.systemSlug === "msx";
    const isSnes = this.state.systemSlug === "snes";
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
    const snesDspStatus = isSnes
      ? formatSnesDspFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const ndsFwStatus = isNds
      ? formatNdsFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const pspFwStatus = isPsp
      ? formatPspFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const gbaFwStatus = isGba
      ? formatGbaFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const gbFwStatus = isGb
      ? formatGbFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const psxFwStatus = isPsx
      ? formatPsxFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const pceFwStatus = isPce
      ? formatPceFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const pc88FwStatus = isPc88
      ? formatPc88FirmwareStatus(
          this.state.installedFirmwareKeys,
          this.state.installedFirmwareSizes,
        )
      : null;
    const pc98FwStatus = isPc98
      ? formatPc98FirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const smsFwStatus = isSms
      ? formatSmsFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const dcFwStatus = isDc
      ? formatDcFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const saturnFwStatus = isSaturn
      ? formatSaturnFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const sega32xFwStatus = is32x
      ? formatSega32xFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const neogeoFwStatus = isNeoGeo
      ? formatNeoGeoFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const wsFwStatus = isWs
      ? formatWsFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const ngpFwStatus = isNgp
      ? formatNgpFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const x68kFwStatus = isX68k
      ? formatX68kFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const dosFwStatus = isDos
      ? formatDosFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const fmtownsFwStatus = isFmTowns
      ? formatFmTownsFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const mcdFwStatus = isMcd
      ? formatMcdFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const c64FwStatus = isC64
      ? formatC64FirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const amigaFwStatus = isAmiga
      ? formatAmigaFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const colecoFwStatus = isColeco
      ? formatColecoFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const atariFwStatus = isAtari
      ? formatAtariFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const lynxFwStatus = isLynx
      ? formatLynxFirmwareStatus(this.state.installedFirmwareKeys)
      : null;
    const flushLabel = this.state.readOnlyConflict
      ? "Read-Only Lock Conflict"
      : f.flushing
        ? "Flushing..."
        : f.dirty
          ? "Dirty (auto-flush in 2s)"
          : f.lastFlushedAt
            ? `Saved (${f.lastReason ?? "ok"})`
            : "Clean";

    const msxProfileHtml =
      isMsx && this.state.msxProfile
        ? `
          <div class="wmul-port-card" data-el="msx-profile-card">
            <h4>MSX Machine Profile</h4>
            <div class="wmul-field">
              <label for="wmul-msx-profile">Hardware Model</label>
              <select id="wmul-msx-profile" class="wmul-select" data-el="msx-profile">
                <option value="msx1" ${this.state.msxProfile.profile === "msx1" ? "selected" : ""}>MSX1 (TMS9918A · 64 KiB)</option>
                <option value="msx2" ${this.state.msxProfile.profile === "msx2" ? "selected" : ""}>MSX2 (V9938 · Memory Mapper · FDD)</option>
                <option value="msx2plus" ${this.state.msxProfile.profile === "msx2plus" ? "selected" : ""}>MSX2+ (V9958 YJK/YAE · MSX-MUSIC)</option>
                <option value="korean-msx2" ${this.state.msxProfile.profile === "korean-msx2" ? "selected" : ""}>Korean MSX2 (Hangul Slot · 2-bulsik)</option>
                <option value="korean-msx2plus" ${this.state.msxProfile.profile === "korean-msx2plus" ? "selected" : ""}>Korean MSX2+ (V9958 · Hangul · 2-bulsik)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-msx-region">Video Timing</label>
              <select id="wmul-msx-region" class="wmul-select" data-el="msx-region">
                <option value="ntsc" ${this.state.msxProfile.region === "ntsc" ? "selected" : ""}>NTSC (60 Hz)</option>
                <option value="pal" ${this.state.msxProfile.region === "pal" ? "selected" : ""}>PAL (50 Hz)</option>
              </select>
            </div>
            <div class="wmul-expansion-group" data-el="msx-expansion-audio">
              <span class="wmul-expansion-heading">Expansion Audio</span>
              <label class="wmul-check">
                <input
                  type="checkbox"
                  data-el="msx-audio-toggle"
                  ${this.state.msxExpansionAudio.msxAudio ? "checked" : ""}
                />
                <span>MSX-AUDIO (Y8950 FM + ADPCM)</span>
              </label>
              <label class="wmul-check">
                <input
                  type="checkbox"
                  data-el="msx-moonsound-toggle"
                  ${this.state.msxExpansionAudio.moonsound ? "checked" : ""}
                />
                <span>MoonSound (OPL4 FM + 24ch PCM)</span>
              </label>
              <p class="wmul-hint">
                ${
                  this.state.msxExpansionAudio.moonsound
                    ? this.state.opl4WavebankLoaded
                      ? "MoonSound active with OPL4 PCM wavebank ROM + 512 KiB SRAM."
                      : "MoonSound active: OPL3 FM + 512 KiB PCM SRAM ready without a wavebank (load opl4_wavebank below for ROM wavetable)."
                    : "Toggle MoonSound ON to use OPL4 FM/OPL3 + 512 KiB PCM SRAM even with no wavebank ROM."
                }
              </p>
            </div>
          </div>
        `
        : "";

    const snesConfigHtml =
      isSnes && this.state.snesRegion
        ? `
          <div class="wmul-port-card" data-el="snes-config-card">
            <h4>SNES Console &amp; Coprocessors</h4>
            <div class="wmul-field">
              <label for="wmul-snes-storage-region">Video Region</label>
              <select id="wmul-snes-storage-region" class="wmul-select" data-el="snes-storage-region">
                <option value="ntsc" ${this.state.snesRegion === "ntsc" ? "selected" : ""}>NTSC (60.10 Hz)</option>
                <option value="pal" ${this.state.snesRegion === "pal" ? "selected" : ""}>PAL (50.01 Hz)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${snesDspStatus?.mode ?? "hle"}" data-el="snes-hle-badge" role="status">
              ${escapeHtml(snesDspStatus?.badgeText ?? "Clean-Room HLE Active (No BIOS/DSP ROM required)")}
            </div>
            <p class="wmul-hint">Base console requires zero BIOS. DSP-1~4, Cx4, SuperFX, SA-1, S-DD1 &amp; OBC1 run clean-room by default; optional BYO 8 KiB uPD77C25 DSP ROMs enable LLE.</p>
          </div>
        `
        : "";

    const ndsConfigHtml =
      isNds && ndsFwStatus
        ? `
          <div class="wmul-port-card" data-el="nds-config-card">
            <h4>NDS BIOS &amp; Large-ROM Streaming</h4>
            <div class="wmul-hle-badge wmul-hle-badge--${ndsFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="nds-hle-badge" role="status">
              ${escapeHtml(ndsFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(ndsFwStatus.noticeText)}</p>
            <p class="wmul-hint">ROMs &gt;64 MiB stream instantaneously via Worker <code>FileReaderSync</code> (0s copy, 0 OPFS quota). Click <strong>Pin to OPFS Library</strong> below for offline one-click resume.</p>
          </div>
        `
        : "";

    const ms0 = this.state.ms0Snapshot;
    const pspMs0FilesHtml =
      ms0 && ms0.files.length > 0
        ? ms0.files
            .slice(0, 12)
            .map(
              (file) => `
              <div class="wmul-slot-row">
                <div class="wmul-slot-meta">
                  <strong><code>ms0:/${escapeHtml(file.key)}</code></strong>
                  <span class="wmul-hint">${fmtBytes(file.sizeBytes)}</span>
                </div>
                <div class="wmul-row">
                  <button type="button" class="wmul-btn" data-ms0-export="${escapeHtml(file.key)}">Export</button>
                  <button type="button" class="wmul-btn wmul-btn--danger" data-ms0-delete="${escapeHtml(file.key)}" ${ms0.readOnly ? "disabled" : ""}>×</button>
                </div>
              </div>
            `,
            )
            .join("")
        : `<p class="wmul-hint">Virtual Memory Stick <code>ms0:/</code> is ready (OPFS tree with 2s debounced auto-flush &amp; multi-tab lock guard).</p>`;

    const pspConfigHtml =
      isPsp && pspFwStatus
        ? `
          <div class="wmul-port-card" data-el="psp-config-card">
            <h4>PSP HLE Kernel, UMD Streaming &amp; <code>ms0:/</code></h4>
            <div class="wmul-hle-badge wmul-hle-badge--${pspFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="psp-hle-badge" role="status">
              ${escapeHtml(pspFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(pspFwStatus.noticeText)}</p>
            <p class="wmul-hint">UMD <code>.iso</code>/<code>.cso</code> images (&gt;64 MiB up to 1.8+ GiB) stream instantaneously via Worker <code>FileReaderSync</code> (0s copy, 0 OPFS quota).</p>
            <div class="wmul-info-card wmul-mt">
              <div class="wmul-hud-row"><span>ms0:/ Files</span><strong>${ms0 ? ms0.files.length : 0} (${fmtBytes(ms0?.totalBytes ?? 0)})</strong></div>
              <div class="wmul-hud-row"><span>ms0:/ Lock</span><strong>${ms0?.readOnly ? "Read-Only Conflict" : "Exclusive OPFS"}</strong></div>
              <div class="wmul-hud-row"><span>ms0:/ Sync</span><strong>${ms0?.dirtyCount ? `${ms0.dirtyCount} dirty (2s flush)` : "Clean"}</strong></div>
            </div>
            <div class="wmul-row wmul-mt">
              <button type="button" class="wmul-btn" data-el="ms0-flush" ${ms0?.readOnly ? "disabled" : ""}>Flush ms0:/</button>
              <button type="button" class="wmul-btn" data-el="psp-demo-savedata">Test sceUtility Dialog</button>
            </div>
            <div class="wmul-mt" data-el="ms0-file-list">${pspMs0FilesHtml}</div>
          </div>
        `
        : "";

    const gbaConfigHtml =
      isGba && gbaFwStatus
        ? `
          <div class="wmul-port-card" data-el="gba-config-card">
            <h4>GBA BIOS &amp; Cartridge Save Persistence</h4>
            <div class="wmul-hle-badge wmul-hle-badge--${gbaFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="gba-hle-badge" role="status">
              ${escapeHtml(gbaFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(gbaFwStatus.noticeText)}</p>
            <p class="wmul-hint">SRAM (32 KiB), EEPROM (512 B / 8 KiB), Flash (64 / 128 KiB), and GPIO RTC auto-detect and persist automatically to OPFS (2s debounced flush).</p>
          </div>
        `
        : "";

    const gbProfileVal = this.state.gbProfile ?? "auto";
    const gbConfigHtml =
      isGb && gbFwStatus
        ? `
          <div class="wmul-port-card" data-el="gb-config-card">
            <h4>GB / GBC Hardware &amp; Boot ROMs</h4>
            <div class="wmul-field">
              <label for="wmul-gb-storage-profile">Hardware Profile</label>
              <select id="wmul-gb-storage-profile" class="wmul-select" data-el="gb-storage-profile">
                <option value="auto" ${gbProfileVal === "auto" ? "selected" : ""}>Auto (Header $0143)</option>
                <option value="dmg" ${gbProfileVal === "dmg" ? "selected" : ""}>DMG (Monochrome)</option>
                <option value="cgb" ${gbProfileVal === "cgb" ? "selected" : ""}>CGB (Color)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${gbFwStatus.mode === "fast-boot" ? "hle" : "lle-partial"}" data-el="gb-fastboot-badge" role="status">
              ${escapeHtml(gbFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(gbFwStatus.noticeText)}</p>
            <p class="wmul-hint">Battery RAM and MBC3 RTC state persist automatically to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
        : "";

    const psxRegionVal = this.state.psxRegion ?? "auto";
    const psxCtrlVal = this.state.psxControllerMode ?? "dualshock";
    const psxConfigHtml =
      isPsx && psxFwStatus
        ? `
          <div class="wmul-port-card" data-el="psx-config-card">
            <h4>PSX Disc Swap, Memory Cards &amp; BIOS</h4>
            <div class="wmul-field">
              <label for="wmul-psx-storage-region">Video Region</label>
              <select id="wmul-psx-storage-region" class="wmul-select" data-el="psx-storage-region">
                <option value="auto" ${psxRegionVal === "auto" ? "selected" : ""}>Auto (Disc Header)</option>
                <option value="ntsc" ${psxRegionVal === "ntsc" ? "selected" : ""}>NTSC (59.94 Hz)</option>
                <option value="pal" ${psxRegionVal === "pal" ? "selected" : ""}>PAL (50.00 Hz)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-psx-controller-mode">Controller Mode</label>
              <select id="wmul-psx-controller-mode" class="wmul-select" data-el="psx-controller-mode">
                <option value="dualshock" ${psxCtrlVal === "dualshock" ? "selected" : ""}>DualShock (Dual Analog + Rumble)</option>
                <option value="digital" ${psxCtrlVal === "digital" ? "selected" : ""}>Digital Pad (Classic)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${psxFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="psx-hle-badge" role="status">
              ${escapeHtml(psxFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(psxFwStatus.noticeText)}</p>
            <div class="wmul-row wmul-mt">
              <label class="wmul-btn wmul-btn--accent" data-el="psx-swap-disc-btn">
                Hot-Swap Disc (.cue/.chd/.iso/.bin)
                <input type="file" hidden accept=".cue,.chd,.iso,.bin,.psexe,.psx,.m3u" data-el="psx-disc-swap-input" />
              </label>
            </div>
            <p class="wmul-hint wmul-mt">Discs &gt;64 MiB stream instantaneously via Worker <code>FileReaderSync</code> (0s copy, optional Pin to OPFS). Dual <code>128 KiB</code> Memory Cards (<code>mc0</code> / <code>mc1</code>) auto-flush to OPFS.</p>
          </div>
        `
        : "";

    const pceProfileVal = this.state.pceProfile ?? "auto";
    const pceConfigHtml =
      isPce && pceFwStatus
        ? `
          <div class="wmul-port-card" data-el="pce-config-card">
            <h4>PCE / SuperGrafx / CD-ROM² &amp; System Card</h4>
            <div class="wmul-field">
              <label for="wmul-pce-storage-profile">Hardware Profile</label>
              <select id="wmul-pce-storage-profile" class="wmul-select" data-el="pce-storage-profile">
                <option value="auto" ${pceProfileVal === "auto" ? "selected" : ""}>Auto (HuCard / SGX / CD-ROM²)</option>
                <option value="pce" ${pceProfileVal === "pce" ? "selected" : ""}>PC Engine / TG-16</option>
                <option value="supergrafx" ${pceProfileVal === "supergrafx" ? "selected" : ""}>SuperGrafx (Dual VDC + VPC)</option>
                <option value="cdrom2" ${pceProfileVal === "cdrom2" ? "selected" : ""}>CD-ROM² (64 KiB CD RAM)</option>
                <option value="super-cdrom2" ${pceProfileVal === "super-cdrom2" ? "selected" : ""}>Super CD-ROM² (256 KiB CD RAM)</option>
                <option value="arcade-card" ${pceProfileVal === "arcade-card" ? "selected" : ""}>Arcade Card (2 MiB DRAM)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${pceFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="pce-hle-badge" role="status">
              ${escapeHtml(pceFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(pceFwStatus.noticeText)}</p>
            <p class="wmul-hint">CD-ROM² <code>.cue</code>/<code>.bin</code>/<code>.chd</code> images (&gt;64 MiB) stream instantaneously via Worker <code>FileReaderSync</code> + 64 KiB LRU (optional Pin to OPFS). 2 KiB BRAM persists to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
        : "";

    const pc88ProfileVal = this.state.pc88Config?.profile ?? "mk2sr";
    const pc88ModeVal = this.state.pc88Config?.mode ?? "v2";
    const pc88ConfigHtml =
      isPc88 && pc88FwStatus
        ? `
          <div class="wmul-port-card" data-el="pc88-config-card">
            <h4>PC-8801 Machine Profile &amp; HLE BIOS</h4>
            <div class="wmul-field">
              <label for="wmul-pc88-storage-profile">Hardware Model</label>
              <select id="wmul-pc88-storage-profile" class="wmul-select" data-el="pc88-storage-profile">
                <option value="mk2sr" ${pc88ProfileVal === "mk2sr" ? "selected" : ""}>PC-8801mkII SR (4 MHz · YM2203 OPN)</option>
                <option value="ma" ${pc88ProfileVal === "ma" ? "selected" : ""}>PC-8801MA (8 MHz · YM2608 OPNA Sound Board II)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-pc88-storage-mode">Boot Mode</label>
              <select id="wmul-pc88-storage-mode" class="wmul-select" data-el="pc88-storage-mode">
                <option value="v2" ${pc88ModeVal === "v2" ? "selected" : ""}>V2 (SR Analog 512-Color · 55.42 Hz)</option>
                <option value="v1h" ${pc88ModeVal === "v1h" ? "selected" : ""}>V1H (High-Speed 8801 · 55.42 Hz)</option>
                <option value="v1s" ${pc88ModeVal === "v1s" ? "selected" : ""}>V1S (Standard 4 MHz · 55.42 Hz)</option>
                <option value="n" ${pc88ModeVal === "n" ? "selected" : ""}>N (15 kHz 200-Line · 60.05 Hz)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${pc88FwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="pc88-hle-badge" role="status">
              ${escapeHtml(pc88FwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(pc88FwStatus.noticeText)}</p>
            <p class="wmul-hint">Dual 5.25&quot; Floppy Drives (<code>.d88</code> / <code>.d77</code> / <code>.dsk</code>) support mid-game hot-swap &amp; debounced OPFS persistence; <code>.t88</code> / <code>.cmt</code> cassette tapes load in Slot 2.</p>
          </div>
        `
        : "";

    const pc98ProfileVal = this.state.pc98Config?.profile ?? "pc9821";
    const pc98SoundVal = this.state.pc98Config?.soundBoard ?? "auto";
    const pc98ScanVal = Boolean(this.state.pc98Config?.scanlines24k);
    const pc98Jit = this.state.pc98JitStats;
    const pc98ConfigHtml =
      isPc98 && pc98FwStatus
        ? `
          <div class="wmul-port-card" data-el="pc98-config-card">
            <h4>PC-9801 / PC-9821 Machine Profile, Audio &amp; HLE BIOS</h4>
            <div class="wmul-field">
              <label for="wmul-pc98-storage-profile">Hardware Profile</label>
              <select id="wmul-pc98-storage-profile" class="wmul-select" data-el="pc98-storage-profile">
                <option value="pc9801vm" ${pc98ProfileVal === "pc9801vm" ? "selected" : ""}>PC-9801VM (NEC V30 · 26K OPN)</option>
                <option value="pc9801vx" ${pc98ProfileVal === "pc9801vx" ? "selected" : ""}>PC-9801VX (80286 · 86 OPNA + EGC)</option>
                <option value="pc9821" ${pc98ProfileVal === "pc9821" ? "selected" : ""}>PC-9821 (80386DX + x87 · PEGC + JIT)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-pc98-storage-sound">Sound Board</label>
              <select id="wmul-pc98-storage-sound" class="wmul-select" data-el="pc98-storage-sound">
                <option value="auto" ${pc98SoundVal === "auto" ? "selected" : ""}>Auto (Profile Default)</option>
                <option value="26k" ${pc98SoundVal === "26k" ? "selected" : ""}>PC-9801-26K (YM2203 OPN)</option>
                <option value="86" ${pc98SoundVal === "86" ? "selected" : ""}>PC-9801-86 (YM2608 OPNA + PCM FIFO)</option>
                <option value="86-cs4231" ${pc98SoundVal === "86-cs4231" ? "selected" : ""}>PC-9801-86 + CS4231 WSS (PC-9821)</option>
              </select>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="pc98-storage-scanlines24k" ${pc98ScanVal ? "checked" : ""} />
              <span>24 kHz Scanlines (400-Line CRT Effect)</span>
            </label>
            <div class="wmul-hle-badge wmul-hle-badge--${pc98FwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="pc98-hle-badge" role="status">
              ${escapeHtml(pc98FwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(pc98FwStatus.noticeText)}</p>
            <p class="wmul-hint">HDD0 (<code>.hdi</code>/<code>.nhd</code>/<code>.thd</code>) streams &gt;64 MiB via Worker <code>FileReaderSync</code> with sparse <code>WCOV</code> Copy-on-Write OPFS overlays (zero full-HDD duplication).</p>
            ${
              pc98Jit
                ? `<p class="wmul-hint" data-el="pc98-jit-telemetry">Stage 2 JIT: <strong>${pc98Jit.enabled ? "Active" : "Idle"}</strong> · ${pc98Jit.blocksCompiled} compiled · ${pc98Jit.blocksExecuted} exec · ${pc98Jit.smcInvalidations} SMC</p>`
                : ""
            }
          </div>
        `
        : "";

    const mdRegionVal = this.state.mdRegion ?? "auto";
    const mdConfigHtml = isMd
      ? `
          <div class="wmul-port-card" data-el="md-config-card">
            <h4>Mega Drive Region &amp; Cartridge Saves</h4>
            <div class="wmul-field">
              <label for="wmul-md-storage-region">Console Region</label>
              <select id="wmul-md-storage-region" class="wmul-select" data-el="md-storage-region">
                <option value="auto" ${mdRegionVal === "auto" ? "selected" : ""}>Auto (Cartridge Header)</option>
                <option value="ntsc-u" ${mdRegionVal === "ntsc-u" ? "selected" : ""}>NTSC-U (59.92 Hz)</option>
                <option value="ntsc-j" ${mdRegionVal === "ntsc-j" ? "selected" : ""}>NTSC-J (59.92 Hz)</option>
                <option value="pal" ${mdRegionVal === "pal" ? "selected" : ""}>PAL (49.70 Hz)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--hle" data-el="md-direct-boot-badge" role="status">
              ${escapeHtml(MD_DIRECT_BOOT_BADGE)}
            </div>
            <p class="wmul-hint">Cartridge SRAM/FRAM and serial EEPROM (24Cxx) saves persist automatically to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
      : "";

    const smsProfileVal = this.state.smsProfile ?? "auto";
    const smsConfigHtml =
      isSms && smsFwStatus
        ? `
          <div class="wmul-port-card" data-el="sms-config-card">
            <h4>SMS / Game Gear Profile, Saves &amp; Optional BIOS</h4>
            <div class="wmul-field">
              <label for="wmul-sms-storage-profile">Hardware Profile</label>
              <select id="wmul-sms-storage-profile" class="wmul-select" data-el="sms-storage-profile">
                <option value="auto" ${smsProfileVal === "auto" ? "selected" : ""}>Auto (Extension &amp; Header)</option>
                <option value="sms-ntsc" ${smsProfileVal === "sms-ntsc" ? "selected" : ""}>SMS NTSC (59.92 Hz)</option>
                <option value="sms-pal" ${smsProfileVal === "sms-pal" ? "selected" : ""}>SMS PAL (49.70 Hz)</option>
                <option value="sms-japan-fm" ${smsProfileVal === "sms-japan-fm" ? "selected" : ""}>SMS Japan + YM2413 FM</option>
                <option value="game-gear" ${smsProfileVal === "game-gear" ? "selected" : ""}>Game Gear (160×144)</option>
                <option value="sg1000" ${smsProfileVal === "sg1000" ? "selected" : ""}>SG-1000 (TMS9918A)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${smsFwStatus.mode === "direct-boot" ? "hle" : "lle-partial"}" data-el="sms-fw-badge" role="status">
              ${escapeHtml(smsFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(smsFwStatus.noticeText)}</p>
            <p class="wmul-hint">Battery SRAM (up to 32 KiB) and Game Gear 93C46 EEPROM persist automatically to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
        : "";

    const x68kProfileVal = this.state.x68kConfig?.profile ?? "x68000-xvi";
    const x68kRamVal = this.state.x68kConfig?.ramMb ?? 4;
    const x68kCow = this.state.x68kCowStats;
    const x68kCowRo = Boolean(this.state.x68kCowReadOnly || x68kCow?.readOnlyLockConflict || this.state.readOnlyConflict);
    const x68kCowSyncLabel = x68kCowRo
      ? "Read-Only Lock Conflict"
      : !x68kCow?.mounted
        ? "No HDD Mounted"
        : x68kCow.dirty
          ? "Dirty (2s debounced OPFS flush)"
          : "Synced (OPFS WCOV)";
    const x68kConfigHtml =
      isX68k && x68kFwStatus
        ? `
          <div class="wmul-port-card" data-el="x68k-config-card">
            <h4>X68000 / X68030 Profile, CoW OPFS HDD &amp; HLE IPL/IOCS</h4>
            <div class="wmul-field">
              <label for="wmul-x68k-storage-profile">Hardware Model</label>
              <select id="wmul-x68k-storage-profile" class="wmul-select" data-el="x68k-storage-profile">
                <option value="x68000-ace" ${x68kProfileVal === "x68000-ace" ? "selected" : ""}>X68000 Ace (10 MHz MC68000)</option>
                <option value="x68000-xvi" ${x68kProfileVal === "x68000-xvi" ? "selected" : ""}>X68000 XVI (16 MHz MC68000)</option>
                <option value="x68030" ${x68kProfileVal === "x68030" ? "selected" : ""}>X68030 (25 MHz MC68030 + PMMU + FPU)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-x68k-storage-ram">Main RAM (2–12 MiB)</label>
              <select id="wmul-x68k-storage-ram" class="wmul-select" data-el="x68k-storage-ram">
                ${X68K_RAM_SIZES_MB.map((mb) => `<option value="${mb}" ${x68kRamVal === mb ? "selected" : ""}>${mb} MiB Main RAM</option>`).join("")}
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${x68kFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="x68k-hle-badge" role="status">
              ${escapeHtml(x68kFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(x68kFwStatus.noticeText)}</p>
            <div class="wmul-info-card wmul-mt" data-el="x68k-cow-telemetry">
              <div class="wmul-hud-row"><span>SASI/SCSI HDD</span><strong>${x68kCow?.mounted ? `${escapeHtml(x68kCow.hddName ?? this.state.mountedMediaBySlot.get(X68K_MEDIA_SLOT.HDD0)?.name ?? "Mounted HDD")} (${fmtBytes(x68kCow.baseByteLength)})` : "None (.hdf / .hds)"}</strong></div>
              <div class="wmul-hud-row"><span>CoW Dirty Blocks</span><strong data-el="x68k-cow-dirty-blocks">${x68kCow?.dirtyBlockCount ?? 0} × ${fmtBytes(x68kCow?.blockSizeBytes ?? 4096)}</strong></div>
              <div class="wmul-hud-row"><span>CoW Overlay Size</span><strong data-el="x68k-cow-overlay-bytes">${fmtBytes(x68kCow?.overlayBytes ?? 0)}</strong></div>
              <div class="wmul-hud-row"><span>CoW OPFS Sync</span><strong>${x68kCowSyncLabel}</strong></div>
            </div>
            <div class="wmul-row wmul-mt">
              <button type="button" class="wmul-btn" data-el="x68k-cow-flush" ${!x68kCow?.mounted || x68kCowRo ? "disabled" : ""}>Flush CoW Now</button>
              <button type="button" class="wmul-btn wmul-btn--danger" data-el="x68k-cow-reset" ${!x68kCow?.mounted || x68kCowRo ? "disabled" : ""}>Reset CoW Overlay</button>
            </div>
            <p class="wmul-hint wmul-mt">Dual 5.25&quot; FDD0/FDD1 (<code>.xdf</code> / <code>.dim</code>) support live hot-swap &amp; debounced OPFS saves. SASI/SCSI HDDs (&gt;64 MiB <code>.hdf</code> / <code>.hds</code>) boot 0-copy via <code>FileReaderSync</code> (optional Pin to OPFS) with sparse <code>WCOV</code> OPFS overlay persistence.</p>
          </div>
        `
        : "";

    const n64RegionVal = this.state.n64Config?.region ?? "auto";
    const n64ExpVal = this.state.n64Config?.expansionPak ?? true;
    const n64ConfigHtml = isN64
      ? `
          <div class="wmul-port-card" data-el="n64-config-card">
            <h4>N64 Console, Expansion Pak &amp; Cartridge / Pak Saves</h4>
            <div class="wmul-field">
              <label for="wmul-n64-storage-region">Video Region</label>
              <select id="wmul-n64-storage-region" class="wmul-select" data-el="n64-storage-region">
                <option value="auto" ${n64RegionVal === "auto" ? "selected" : ""}>Auto (Cartridge Header)</option>
                <option value="ntsc" ${n64RegionVal === "ntsc" ? "selected" : ""}>NTSC (59.94 Hz)</option>
                <option value="pal" ${n64RegionVal === "pal" ? "selected" : ""}>PAL (50.00 Hz)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-n64-storage-exp">RDRAM (Expansion Pak)</label>
              <select id="wmul-n64-storage-exp" class="wmul-select" data-el="n64-storage-exp">
                <option value="8mb" ${n64ExpVal ? "selected" : ""}>8 MiB (Expansion Pak)</option>
                <option value="4mb" ${!n64ExpVal ? "selected" : ""}>4 MiB (Standard Jumper Pak)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--hle" data-el="n64-hle-badge" role="status">
              ${escapeHtml(N64_HLE_PIF_BOOT_BADGE)}
            </div>
            <p class="wmul-hint">Auto-detects Big-Endian (<code>.z64</code>), Byte-Swapped (<code>.v64</code>), and Little-Endian (<code>.n64</code>) ROMs. EEPROM (4k/16k), 32 KiB SRAM, 128 KiB FlashRAM, and 4× 32 KiB Controller Paks persist to OPFS with 2s debounced flush.</p>
          </div>
        `
      : "";

    const dcRegionVal = this.state.dcConfig?.region ?? "auto";
    const dcCableVal = this.state.dcConfig?.cable ?? "vga";
    const dcConfigHtml =
      isDc && dcFwStatus
        ? `
          <div class="wmul-port-card" data-el="dc-config-card">
            <h4>Dreamcast GD-ROM, Region/Cable &amp; 4× 128 KiB VMU Saves</h4>
            <div class="wmul-field">
              <label for="wmul-dc-storage-region">Console Region</label>
              <select id="wmul-dc-storage-region" class="wmul-select" data-el="dc-storage-region">
                <option value="auto" ${dcRegionVal === "auto" ? "selected" : ""}>Auto (IP.BIN Header)</option>
                <option value="ntsc-u" ${dcRegionVal === "ntsc-u" ? "selected" : ""}>NTSC-U (USA)</option>
                <option value="ntsc-j" ${dcRegionVal === "ntsc-j" ? "selected" : ""}>NTSC-J (Japan)</option>
                <option value="pal" ${dcRegionVal === "pal" ? "selected" : ""}>PAL (Europe · 50 Hz)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-dc-storage-cable">Video Cable</label>
              <select id="wmul-dc-storage-cable" class="wmul-select" data-el="dc-storage-cable">
                <option value="vga" ${dcCableVal === "vga" ? "selected" : ""}>VGA Box (640×480p · 60.00 Hz)</option>
                <option value="rgb" ${dcCableVal === "rgb" ? "selected" : ""}>RGB SCART (59.94 / 50 Hz)</option>
                <option value="composite" ${dcCableVal === "composite" ? "selected" : ""}>Composite (59.94 / 50 Hz)</option>
              </select>
            </div>
            <div class="wmul-row wmul-mt">
              <label class="wmul-btn" title="Hot-swap multi-disc GD-ROM image (.gdi + companion .bin/.raw tracks, .chd, or .cdi) without resetting">
                Swap GD-ROM Disc
                <input type="file" multiple hidden accept=".gdi,.chd,.cdi,.elf,.bin,.raw" data-el="dc-disc-swap-input" />
              </label>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${dcFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="dc-hle-badge" role="status">
              ${escapeHtml(dcFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(dcFwStatus.noticeText)}</p>
            <p class="wmul-hint">Large GD-ROM discs (<code>.gdi</code>, <code>.chd</code>, <code>.cdi</code>) stream instantaneously via <code>FileReaderSync</code> (zero OOM). Four 128 KiB VMU flash cards persist to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
        : "";

    const saturnRegionVal = this.state.saturnConfig?.region ?? "auto";
    const saturnCartVal = this.state.saturnConfig?.cartSlot ?? "auto";
    const saturnPadVal = this.state.saturnConfig?.padMode ?? "standard-6btn";
    const saturnConfigHtml =
      isSaturn && saturnFwStatus
        ? `
          <div class="wmul-port-card" data-el="saturn-config-card">
            <h4>Sega Saturn CD-ROM, Cartridge Slot &amp; Backup RAM</h4>
            <div class="wmul-field">
              <label for="wmul-saturn-storage-region">Console Region</label>
              <select id="wmul-saturn-storage-region" class="wmul-select" data-el="saturn-storage-region">
                <option value="auto" ${saturnRegionVal === "auto" ? "selected" : ""}>Auto (IP.BIN Header)</option>
                <option value="ntsc-j" ${saturnRegionVal === "ntsc-j" ? "selected" : ""}>NTSC-J (Japan · 59.94 Hz)</option>
                <option value="ntsc-u" ${saturnRegionVal === "ntsc-u" ? "selected" : ""}>NTSC-U (USA · 59.94 Hz)</option>
                <option value="pal" ${saturnRegionVal === "pal" ? "selected" : ""}>PAL (Europe · 50.00 Hz)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-saturn-storage-cart">Cartridge Slot</label>
              <select id="wmul-saturn-storage-cart" class="wmul-select" data-el="saturn-storage-cart">
                <option value="auto" ${saturnCartVal === "auto" ? "selected" : ""}>Auto</option>
                <option value="none" ${saturnCartVal === "none" ? "selected" : ""}>None</option>
                <option value="ram-1m" ${saturnCartVal === "ram-1m" ? "selected" : ""}>1 MiB Extended RAM Cart</option>
                <option value="ram-4m" ${saturnCartVal === "ram-4m" ? "selected" : ""}>4 MiB Extended RAM Cart</option>
                <option value="bup-512k" ${saturnCartVal === "bup-512k" ? "selected" : ""}>512 KiB Backup Memory Cart</option>
                <option value="bup-4m" ${saturnCartVal === "bup-4m" ? "selected" : ""}>4 MiB Backup Memory Cart</option>
                <option value="rom" ${saturnCartVal === "rom" ? "selected" : ""}>ROM Cartridge (CS0)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-saturn-storage-pad">Controller Mode</label>
              <select id="wmul-saturn-storage-pad" class="wmul-select" data-el="saturn-storage-pad">
                <option value="standard-6btn" ${saturnPadVal === "standard-6btn" ? "selected" : ""}>Standard 6-Button Control Pad</option>
                <option value="3d-pad" ${saturnPadVal === "3d-pad" ? "selected" : ""}>3D Control Pad (Analog LX/LY + LT/RT)</option>
              </select>
            </div>
            <div class="wmul-row wmul-mt">
              <label class="wmul-btn wmul-btn--accent" title="Hot-swap multi-disc Saturn CD-ROM image (.cue + companion .bin/.iso/.wav/.raw tracks, .chd, or .iso) without resetting">
                Swap Saturn Disc (.cue/.chd/.iso)
                <input type="file" multiple hidden accept=".cue,.chd,.iso,.bin,.wav,.raw,.m3u" data-el="saturn-disc-swap-input" />
              </label>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${saturnFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="saturn-hle-badge" role="status">
              ${escapeHtml(saturnFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(saturnFwStatus.noticeText)}</p>
            <p class="wmul-hint">CD-ROM discs (&gt;64 MiB) stream instantaneously via Worker <code>FileReaderSync</code>. Internal 32 KiB (<code>saturn-bup-int.sav</code>) and Cartridge Backup RAM (<code>saturn-bup-cart.sav</code>) persist automatically to OPFS with 2s debounced flush.</p>
          </div>
        `
        : "";

    const s32xRegionVal = this.state.sega32xConfig?.region ?? "auto";
    const sega32xConfigHtml =
      is32x && sega32xFwStatus
        ? `
          <div class="wmul-port-card" data-el="32x-config-card">
            <h4>Sega 32X Region, Boot ROMs &amp; Cartridge Saves</h4>
            <div class="wmul-field">
              <label for="wmul-32x-storage-region">Console Region</label>
              <select id="wmul-32x-storage-region" class="wmul-select" data-el="32x-storage-region">
                <option value="auto" ${s32xRegionVal === "auto" ? "selected" : ""}>Auto (Cartridge Header)</option>
                <option value="ntsc-u" ${s32xRegionVal === "ntsc-u" ? "selected" : ""}>NTSC-U (59.92 Hz)</option>
                <option value="ntsc-j" ${s32xRegionVal === "ntsc-j" ? "selected" : ""}>NTSC-J (59.92 Hz)</option>
                <option value="pal" ${s32xRegionVal === "pal" ? "selected" : ""}>PAL (49.70 Hz)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${sega32xFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="32x-hle-badge" role="status">
              ${escapeHtml(sega32xFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(sega32xFwStatus.noticeText)}</p>
            <p class="wmul-hint">Cartridge <code>.32x</code> SRAM and serial EEPROM saves persist automatically to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
        : "";

    const ngModeVal = this.state.neogeoConfig?.machineMode ?? "aes";
    const ngRegionVal = this.state.neogeoConfig?.region ?? "us";
    const neogeoConfigHtml =
      isNeoGeo && neogeoFwStatus
        ? `
          <div class="wmul-port-card" data-el="neogeo-config-card">
            <h4>SNK Neo Geo Mode, BIOS &amp; Memory Card / MVS NVRAM</h4>
            <div class="wmul-field">
              <label for="wmul-neogeo-storage-mode">Machine Mode</label>
              <select id="wmul-neogeo-storage-mode" class="wmul-select" data-el="neogeo-storage-mode">
                <option value="aes" ${ngModeVal === "aes" ? "selected" : ""}>AES Home Console (59.60 Hz)</option>
                <option value="mvs" ${ngModeVal === "mvs" ? "selected" : ""}>MVS Arcade System (59.19 Hz)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-neogeo-storage-region">Region</label>
              <select id="wmul-neogeo-storage-region" class="wmul-select" data-el="neogeo-storage-region">
                <option value="us" ${ngRegionVal === "us" ? "selected" : ""}>USA / Export</option>
                <option value="jp" ${ngRegionVal === "jp" ? "selected" : ""}>Japan</option>
                <option value="eu" ${ngRegionVal === "eu" ? "selected" : ""}>Europe</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${neogeoFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="neogeo-hle-badge" role="status">
              ${escapeHtml(neogeoFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(neogeoFwStatus.noticeText)}</p>
            <p class="wmul-hint">Drop unencrypted <code>.neo</code>, <code>.zip</code>, or multi-file P/C/S/M/V sets (&gt;64 MiB sets stream via <code>FileReaderSync</code>; strictly zero decryption keys). AES 2 KiB Memory Card &amp; MVS 64 KiB NVRAM persist automatically to OPFS.</p>
          </div>
        `
        : "";

    const cpsBoardVal = this.state.cpsConfig?.board ?? "auto";
    const cpsRotVal = this.state.cpsConfig?.rotation ?? "normal";
    const cpsRegionVal = this.state.cpsConfig?.region ?? "us";
    const cpsConfigHtml = isCps
      ? `
          <div class="wmul-port-card" data-el="cps-config-card">
            <h4>Capcom CPS-1 / CPS-2 Board, TATE &amp; 93C46 EEPROM</h4>
            <div class="wmul-field">
              <label for="wmul-cps-storage-board">Board Profile</label>
              <select id="wmul-cps-storage-board" class="wmul-select" data-el="cps-storage-board">
                <option value="auto" ${cpsBoardVal === "auto" ? "selected" : ""}>Auto</option>
                <option value="cps1" ${cpsBoardVal === "cps1" ? "selected" : ""}>CPS-1 (10 MHz · YM2151 + OKI6295)</option>
                <option value="cps1-qsound" ${cpsBoardVal === "cps1-qsound" ? "selected" : ""}>CPS-1 QSound (12 MHz · HLE QSound)</option>
                <option value="cps2" ${cpsBoardVal === "cps2" ? "selected" : ""}>CPS-2 (16 MHz · HLE QSound)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-cps-storage-rotation">Display Orientation</label>
              <select id="wmul-cps-storage-rotation" class="wmul-select" data-el="cps-storage-rotation">
                <option value="normal" ${cpsRotVal === "normal" ? "selected" : ""}>Normal 0° (384×224 · 4:3)</option>
                <option value="tate-cw" ${cpsRotVal === "tate-cw" ? "selected" : ""}>TATE 90° CW (224×384 · 3:4)</option>
                <option value="tate-ccw" ${cpsRotVal === "tate-ccw" ? "selected" : ""}>TATE 270° CCW (224×384 · 3:4)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-cps-storage-region">Region</label>
              <select id="wmul-cps-storage-region" class="wmul-select" data-el="cps-storage-region">
                <option value="us" ${cpsRegionVal === "us" ? "selected" : ""}>USA / World</option>
                <option value="jp" ${cpsRegionVal === "jp" ? "selected" : ""}>Japan</option>
                <option value="eu" ${cpsRegionVal === "eu" ? "selected" : ""}>Europe</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--hle" data-el="cps-direct-badge" role="status">
              ${escapeHtml(CPS_DIRECT_BOOT_BADGE)}
            </div>
            <p class="wmul-hint">Drop unencrypted/decrypted <code>.cps</code>, <code>.cps1</code>, <code>.cps2</code>, <code>.zip</code>, or multi-file ROM sets (zero Kabuki/CPS-2 XOR keys; zero QSound DSP ROMs). 93C46 Serial EEPROM / Board NVRAM persists automatically to OPFS.</p>
          </div>
        `
      : "";

    const wsModelVal = this.state.wsConfig?.model ?? "auto";
    const wsOriVal = this.state.wsConfig?.orientation ?? "auto";
    const wsConfigHtml =
      isWs && wsFwStatus
        ? `
          <div class="wmul-port-card" data-el="ws-config-card">
            <h4>Bandai WonderSwan / Color Model, TATE &amp; Save RAM</h4>
            <div class="wmul-field">
              <label for="wmul-ws-storage-model">Hardware Model</label>
              <select id="wmul-ws-storage-model" class="wmul-select" data-el="ws-storage-model">
                <option value="auto" ${wsModelVal === "auto" ? "selected" : ""}>Auto (Cartridge Footer)</option>
                <option value="mono" ${wsModelVal === "mono" ? "selected" : ""}>WonderSwan Mono</option>
                <option value="color" ${wsModelVal === "color" ? "selected" : ""}>WonderSwan Color</option>
                <option value="swancrystal" ${wsModelVal === "swancrystal" ? "selected" : ""}>SwanCrystal</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-ws-storage-orientation">Screen Orientation</label>
              <select id="wmul-ws-storage-orientation" class="wmul-select" data-el="ws-storage-orientation">
                <option value="auto" ${wsOriVal === "auto" ? "selected" : ""}>Auto (Cartridge Header)</option>
                <option value="horizontal" ${wsOriVal === "horizontal" ? "selected" : ""}>Horizontal (224×144 · 14:9)</option>
                <option value="vertical" ${wsOriVal === "vertical" ? "selected" : ""}>Vertical TATE 90° CCW (144×224 · 9:14)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${wsFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="ws-hle-badge" role="status">
              ${escapeHtml(wsFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(wsFwStatus.noticeText)}</p>
            <p class="wmul-hint">Cartridge SRAM, EEPROM &amp; Seiko S-3511A RTC persist automatically to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
        : "";

    const ngpModelVal = this.state.ngpConfig?.model ?? "auto";
    const ngpLangVal = this.state.ngpConfig?.language ?? "en";
    const ngpConfigHtml =
      isNgp && ngpFwStatus
        ? `
          <div class="wmul-port-card" data-el="ngp-config-card">
            <h4>SNK Neo Geo Pocket / Color Model, BIOS &amp; Flash Save</h4>
            <div class="wmul-field">
              <label for="wmul-ngp-storage-model">Hardware Model</label>
              <select id="wmul-ngp-storage-model" class="wmul-select" data-el="ngp-storage-model">
                <option value="auto" ${ngpModelVal === "auto" ? "selected" : ""}>Auto (Cartridge Header)</option>
                <option value="mono" ${ngpModelVal === "mono" ? "selected" : ""}>NGP Mono (K1GE)</option>
                <option value="color" ${ngpModelVal === "color" ? "selected" : ""}>NGP Color (K2GE)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-ngp-storage-language">Language</label>
              <select id="wmul-ngp-storage-language" class="wmul-select" data-el="ngp-storage-language">
                <option value="en" ${ngpLangVal === "en" ? "selected" : ""}>English (EN)</option>
                <option value="jp" ${ngpLangVal === "jp" ? "selected" : ""}>Japanese (JP)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${ngpFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="ngp-hle-badge" role="status">
              ${escapeHtml(ngpFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(ngpFwStatus.noticeText)}</p>
            <p class="wmul-hint">Modified Toshiba/AMD Flash blocks persist cleanly as sparse <code>.ngf</code> diffs in OPFS without duplicating the cartridge ROM.</p>
          </div>
        `
        : "";

    const vbStereoVal = this.state.vbConfig?.stereoMode ?? "anaglyph-red-cyan";
    const vbConfigHtml = isVb
      ? `
          <div class="wmul-port-card" data-el="vb-config-card">
            <h4>Nintendo Virtual Boy Stereoscopic 3D &amp; Battery SRAM</h4>
            <div class="wmul-field">
              <label for="wmul-vb-storage-stereo">Stereo Mode</label>
              <select id="wmul-vb-storage-stereo" class="wmul-select" data-el="vb-storage-stereo">
                <option value="anaglyph-red-cyan" ${vbStereoVal === "anaglyph-red-cyan" ? "selected" : ""}>Anaglyph 3D (Red / Cyan · 384×224)</option>
                <option value="anaglyph-red-blue" ${vbStereoVal === "anaglyph-red-blue" ? "selected" : ""}>Anaglyph 3D (Red / Blue · 384×224)</option>
                <option value="sbs-3d" ${vbStereoVal === "sbs-3d" ? "selected" : ""}>Side-by-Side 3D (768×224)</option>
                <option value="2d-red" ${vbStereoVal === "2d-red" ? "selected" : ""}>2D Monochrome Red (384×224)</option>
                <option value="2d-grayscale" ${vbStereoVal === "2d-grayscale" ? "selected" : ""}>2D Grayscale (384×224)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--hle" data-el="vb-direct-badge" role="status">
              ${escapeHtml(VB_DIRECT_BOOT_BADGE)}
            </div>
            <p class="wmul-hint">Cartridge <code>.vb</code> / <code>.vboy</code> battery SRAM (8 KiB–64 KiB) persists automatically to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
      : "";

    const dosProfileVal = this.state.dosConfig?.profile ?? "pc386dx";
    const dosRamVal = this.state.dosConfig?.ramMb ?? 16;
    const dosJit = this.state.dosJitStats;
    const dosConfigHtml =
      isDos && dosFwStatus
        ? `
          <div class="wmul-port-card" data-el="dos-config-card">
            <h4>IBM PC / MS-DOS Profile, CoW IDE HDD &amp; CD-ROM</h4>
            <div class="wmul-field">
              <label for="wmul-dos-storage-profile">Machine Profile</label>
              <select id="wmul-dos-storage-profile" class="wmul-select" data-el="dos-storage-profile">
                <option value="pcxt8086" ${dosProfileVal === "pcxt8086" ? "selected" : ""}>IBM PC/XT (8086 · 1 MiB)</option>
                <option value="pcat286" ${dosProfileVal === "pcat286" ? "selected" : ""}>IBM PC/AT (80286 · 1–4 MiB)</option>
                <option value="pc386dx" ${dosProfileVal === "pc386dx" ? "selected" : ""}>IBM PC 386DX (1–64 MiB)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-dos-storage-ram">System RAM</label>
              <select id="wmul-dos-storage-ram" class="wmul-select" data-el="dos-storage-ram">
                ${DOS_RAM_SIZES_MB.map((mb) => `<option value="${mb}" ${dosRamVal === mb ? "selected" : ""}>${mb} MiB RAM</option>`).join("")}
              </select>
            </div>
            <div class="wmul-row wmul-mt">
              <label class="wmul-btn" title="Hot-swap DOS CD-ROM image (.cue + companion .bin/.iso/.wav/.raw tracks, .chd, or .iso)">
                Swap CD-ROM Disc (D:)
                <input type="file" multiple hidden accept=".cue,.bin,.chd,.iso,.wav,.raw" data-el="dos-disc-swap-input" />
              </label>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${dosFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="dos-hle-badge" role="status">
              ${escapeHtml(dosFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(dosFwStatus.noticeText)}</p>
            <p class="wmul-hint">IDE HDD C: (<code>.img</code>/<code>.vhd</code>) streams &gt;64 MiB via Worker <code>FileReaderSync</code> with sparse <code>WCOV</code> Copy-on-Write OPFS overlays. Drop <code>.exe</code>/<code>.com</code> directly into Slot 4.</p>
            ${
              dosJit
                ? `<p class="wmul-hint" data-el="dos-jit-telemetry">Stage 2 JIT: <strong>${dosJit.enabled ? "Active" : "Interpreter"}</strong> · ${dosJit.blocksCompiled} compiled · ${dosJit.blocksExecuted} exec · ${dosJit.smcInvalidations} SMC</p>`
                : ""
            }
          </div>
        `
        : "";

    const fmtownsProfileVal = this.state.fmtownsConfig?.profile ?? "fmtowns33";
    const fmtownsRamVal = this.state.fmtownsConfig?.ramMb ?? 16;
    const fmtownsScanVal = this.state.fmtownsConfig?.scanlineMode ?? "off";
    const fmtownsJit = this.state.fmtownsJitStats;
    const fmtownsConfigHtml =
      isFmTowns && fmtownsFwStatus
        ? `
          <div class="wmul-port-card" data-el="fmtowns-config-card">
            <h4>Fujitsu FM Towns CD-ROM Boot, CoW SCSI HDD &amp; CMOS</h4>
            <div class="wmul-field">
              <label for="wmul-fmtowns-storage-profile">Machine Profile</label>
              <select id="wmul-fmtowns-storage-profile" class="wmul-select" data-el="fmtowns-storage-profile">
                <option value="fmtowns16" ${fmtownsProfileVal === "fmtowns16" ? "selected" : ""}>FM Towns (16 MHz 386DX)</option>
                <option value="fmtowns20" ${fmtownsProfileVal === "fmtowns20" ? "selected" : ""}>FM Towns II (20 MHz 386DX)</option>
                <option value="fmtowns33" ${fmtownsProfileVal === "fmtowns33" ? "selected" : ""}>FM Towns II (33 MHz 386DX)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-fmtowns-storage-ram">Main RAM</label>
              <select id="wmul-fmtowns-storage-ram" class="wmul-select" data-el="fmtowns-storage-ram">
                ${FMTOWNS_RAM_SIZES_MB.map((mb) => `<option value="${mb}" ${fmtownsRamVal === mb ? "selected" : ""}>${mb} MiB RAM</option>`).join("")}
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-fmtowns-storage-scanline">CRT Scanline Mode</label>
              <select id="wmul-fmtowns-storage-scanline" class="wmul-select" data-el="fmtowns-storage-scanline">
                <option value="off" ${fmtownsScanVal === "off" ? "selected" : ""}>Off</option>
                <option value="15khz" ${fmtownsScanVal === "15khz" ? "selected" : ""}>15 kHz Arcade</option>
                <option value="31khz" ${fmtownsScanVal === "31khz" ? "selected" : ""}>31 kHz Monitor</option>
              </select>
            </div>
            <div class="wmul-row wmul-mt">
              <label class="wmul-btn wmul-btn--accent" title="Hot-swap FM Towns CD-ROM disc (.cue + companion .bin/.iso/.wav/.raw tracks, .chd, or .iso)">
                Swap FM Towns CD-ROM
                <input type="file" multiple hidden accept=".cue,.bin,.chd,.iso,.wav,.raw" data-el="fmtowns-disc-swap-input" />
              </label>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${fmtownsFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="fmtowns-hle-badge" role="status">
              ${escapeHtml(fmtownsFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(fmtownsFwStatus.noticeText)}</p>
            <p class="wmul-hint">SCSI HDD (<code>.hdi</code>/<code>.hd0</code>) uses sparse <code>WCOV</code> Copy-on-Write OPFS overlays. 8 KiB CMOS RAM (<code>fmtowns-cmos.sav</code>) persists automatically to OPFS.</p>
            ${
              fmtownsJit
                ? `<p class="wmul-hint" data-el="fmtowns-jit-telemetry">Stage 2 JIT: <strong>${fmtownsJit.enabled ? "Active" : "Interpreter"}</strong> · ${fmtownsJit.blocksCompiled} compiled · ${fmtownsJit.blocksExecuted} exec · ${fmtownsJit.smcInvalidations} SMC</p>`
                : ""
            }
          </div>
        `
        : "";

    const mcdRegionVal = this.state.mcdConfig?.region ?? "auto";
    const mcdPadVal = this.state.mcdConfig?.padMode ?? "6button";
    const mcdCartEnabled = this.state.mcdConfig?.bramCartEnabled ?? true;
    const mcdConfigHtml =
      isMcd && mcdFwStatus
        ? `
          <div class="wmul-port-card" data-el="mcd-config-card">
            <h4>Sega Mega-CD Disc Swap, Region &amp; Dual Backup RAM</h4>
            <div class="wmul-field">
              <label for="wmul-mcd-storage-region">Console Region</label>
              <select id="wmul-mcd-storage-region" class="wmul-select" data-el="mcd-storage-region">
                <option value="auto" ${mcdRegionVal === "auto" ? "selected" : ""}>Auto (Disc Header)</option>
                <option value="jp" ${mcdRegionVal === "jp" ? "selected" : ""}>Japan (NTSC-J · 59.92 Hz)</option>
                <option value="us" ${mcdRegionVal === "us" ? "selected" : ""}>USA (NTSC-U · 59.92 Hz)</option>
                <option value="eu" ${mcdRegionVal === "eu" ? "selected" : ""}>Europe (PAL · 49.70 Hz)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-mcd-storage-pad">Controller Mode</label>
              <select id="wmul-mcd-storage-pad" class="wmul-select" data-el="mcd-storage-pad">
                <option value="6button" ${mcdPadVal === "6button" ? "selected" : ""}>6-Button Pad (A/B/C/X/Y/Z)</option>
                <option value="3button" ${mcdPadVal === "3button" ? "selected" : ""}>3-Button Pad (A/B/C)</option>
              </select>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="mcd-storage-bram-cart" ${mcdCartEnabled ? "checked" : ""} />
              <span>128 KiB Backup RAM Cartridge Enabled</span>
            </label>
            <div class="wmul-row wmul-mt">
              <label class="wmul-btn wmul-btn--accent" title="Hot-swap Mega-CD disc (.cue + companion .bin/.iso/.wav/.raw tracks, .chd, .iso, or .m3u)">
                Swap Mega-CD Disc (.cue/.chd/.iso)
                <input type="file" multiple hidden accept=".cue,.bin,.chd,.iso,.wav,.raw,.m3u" data-el="mcd-disc-swap-input" />
              </label>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${mcdFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="mcd-hle-badge" role="status">
              ${escapeHtml(mcdFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(mcdFwStatus.noticeText)}</p>
            <p class="wmul-hint">Internal 8 KiB BRAM (<code>mcd-bram-int.brm</code>) and 128 KiB BRAM Cartridge (<code>mcd-bram-cart.brm</code>) persist automatically to OPFS with 2s debounced flush.</p>
          </div>
        `
        : "";

    const c64RegionVal = this.state.c64Config?.region ?? "pal";
    const c64SidVal = this.state.c64Config?.sidModel ?? "6581";
    const c64TrueDriveVal = this.state.c64Config?.trueDrive1541 ?? false;
    const c64ConfigHtml =
      isC64 && c64FwStatus
        ? `
          <div class="wmul-port-card" data-el="c64-config-card">
            <h4>Commodore 64 Media, 1541 Drive &amp; EasyFlash</h4>
            <div class="wmul-field">
              <label for="wmul-c64-storage-region">VIC-II Video Standard</label>
              <select id="wmul-c64-storage-region" class="wmul-select" data-el="c64-storage-region">
                <option value="pal" ${c64RegionVal === "pal" ? "selected" : ""}>PAL (6569 · 50.12 Hz)</option>
                <option value="ntsc" ${c64RegionVal === "ntsc" ? "selected" : ""}>NTSC (6567R8 · 59.83 Hz)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-c64-storage-sid">SID Synthesizer</label>
              <select id="wmul-c64-storage-sid" class="wmul-select" data-el="c64-storage-sid">
                <option value="6581" ${c64SidVal === "6581" ? "selected" : ""}>MOS 6581</option>
                <option value="8580" ${c64SidVal === "8580" ? "selected" : ""}>MOS 8580</option>
              </select>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="c64-storage-true-drive" ${c64TrueDriveVal ? "checked" : ""} />
              <span>True 1541 Drive Emulation (Cycle-Synced IEC vs Fast HLE)</span>
            </label>
            <div class="wmul-hle-badge wmul-hle-badge--${c64FwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="c64-hle-badge" role="status">
              ${escapeHtml(c64FwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(c64FwStatus.noticeText)}</p>
            <p class="wmul-hint">1541 Drive 8 (<code>.d64</code>/<code>.g64</code>) and EasyFlash flash saves persist to OPFS with multi-tab lock protection &amp; 2s debounced flush. Instant <code>.prg</code> inject boots straight to BASIC RUN.</p>
          </div>
        `
        : "";

    const amigaModelVal = this.state.amigaConfig?.model ?? "a500";
    const amigaRegionVal = this.state.amigaConfig?.region ?? "pal";
    const amigaTurboVal = this.state.amigaConfig?.floppyTurbo ?? false;
    const amigaConfigHtml =
      isAmiga && amigaFwStatus
        ? `
          <div class="wmul-port-card" data-el="amiga-config-card">
            <h4>Amiga 500 / 1200 Floppies (DF0–DF3) &amp; HDF0 CoW</h4>
            <div class="wmul-field">
              <label for="wmul-amiga-storage-model">Hardware Model</label>
              <select id="wmul-amiga-storage-model" class="wmul-select" data-el="amiga-storage-model">
                <option value="a500" ${amigaModelVal === "a500" ? "selected" : ""}>Amiga 500 (OCS/ECS · 68000)</option>
                <option value="a1200" ${amigaModelVal === "a1200" ? "selected" : ""}>Amiga 1200 (AGA · 68EC020)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-amiga-storage-region">Video Region</label>
              <select id="wmul-amiga-storage-region" class="wmul-select" data-el="amiga-storage-region">
                <option value="pal" ${amigaRegionVal === "pal" ? "selected" : ""}>PAL (50.00 Hz)</option>
                <option value="ntsc" ${amigaRegionVal === "ntsc" ? "selected" : ""}>NTSC (59.94 Hz)</option>
              </select>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="amiga-storage-floppy-turbo" ${amigaTurboVal ? "checked" : ""} />
              <span>Floppy Turbo Speed (Fast ADF Track Load)</span>
            </label>
            <div class="wmul-hle-badge wmul-hle-badge--${amigaFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="amiga-hle-badge" role="status">
              ${escapeHtml(amigaFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(amigaFwStatus.noticeText)}</p>
            <p class="wmul-hint">Up to 4 writable <code>.adf</code> floppy drives (DF0–DF3) plus <code>.hdf</code> hard disk with sparse Copy-on-Write (<code>WCOV</code>) OPFS overlay &amp; multi-tab lock protection.</p>
          </div>
        `
        : "";

    const colecoRegionVal = this.state.colecoConfig?.region ?? "ntsc";
    const colecoSgmVal = this.state.colecoConfig?.sgm ?? false;
    const colecoConfigHtml =
      isColeco && colecoFwStatus
        ? `
          <div class="wmul-port-card" data-el="coleco-config-card">
            <h4>ColecoVision Profile, SGM &amp; EEPROM Persistence</h4>
            <div class="wmul-field">
              <label for="wmul-coleco-storage-region">Video Standard</label>
              <select id="wmul-coleco-storage-region" class="wmul-select" data-el="coleco-storage-region">
                <option value="ntsc" ${colecoRegionVal === "ntsc" ? "selected" : ""}>NTSC (TMS9928A · 59.92 Hz)</option>
                <option value="pal" ${colecoRegionVal === "pal" ? "selected" : ""}>PAL (TMS9929A · 49.70 Hz)</option>
              </select>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="coleco-storage-sgm" ${colecoSgmVal ? "checked" : ""} />
              <span>Super Game Module (32 KiB RAM + AY-3-8910)</span>
            </label>
            <div class="wmul-hle-badge wmul-hle-badge--${colecoFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="coleco-hle-badge" role="status">
              ${escapeHtml(colecoFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(colecoFwStatus.noticeText)}</p>
            <p class="wmul-hint">MegaCart EEPROM / battery saves (<code>.eep</code>) persist automatically to OPFS with 2s debounced flush &amp; multi-tab lock protection.</p>
          </div>
        `
        : "";

    const atariModelVal = this.state.atariConfig?.model ?? "auto";
    const atariRegionVal = this.state.atariConfig?.region ?? "ntsc";
    const atariHscVal = this.state.atariConfig?.hscEnabled ?? true;
    const atariConfigHtml =
      isAtari && atariFwStatus
        ? `
          <div class="wmul-port-card" data-el="atari-config-card">
            <h4>Atari 2600 / 7800 Hardware, High Score Cart &amp; SaveKey</h4>
            <div class="wmul-field">
              <label for="wmul-atari-storage-model">Console Model</label>
              <select id="wmul-atari-storage-model" class="wmul-select" data-el="atari-storage-model">
                <option value="auto" ${atariModelVal === "auto" ? "selected" : ""}>Auto (.a26 → 2600 / .a78 → 7800)</option>
                <option value="atari2600" ${atariModelVal === "atari2600" ? "selected" : ""}>Atari 2600 (VCS)</option>
                <option value="atari7800" ${atariModelVal === "atari7800" ? "selected" : ""}>Atari 7800 (ProSystem)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-atari-storage-region">Video Region</label>
              <select id="wmul-atari-storage-region" class="wmul-select" data-el="atari-storage-region">
                <option value="ntsc" ${atariRegionVal === "ntsc" ? "selected" : ""}>NTSC (59.94 Hz)</option>
                <option value="pal" ${atariRegionVal === "pal" ? "selected" : ""}>PAL (50.00 Hz)</option>
              </select>
            </div>
            <label class="wmul-check">
              <input type="checkbox" data-el="atari-storage-hsc" ${atariHscVal ? "checked" : ""} />
              <span>7800 High Score Cartridge (4 KiB Global OPFS NVRAM)</span>
            </label>
            <div class="wmul-hle-badge wmul-hle-badge--${atariFwStatus.mode === "direct-boot" ? "hle" : "lle-all"}" data-el="atari-hle-badge" role="status">
              ${escapeHtml(atariFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(atariFwStatus.noticeText)}</p>
            <p class="wmul-hint">7800 High Score Cart 4 KiB NVRAM (<code>atari-hsc.nv</code>) and 2600/7800 SaveKey / AtariVox 32 KiB EEPROM persist automatically to OPFS with multi-tab lock protection.</p>
          </div>
        `
        : "";

    const lynxModelVal = this.state.lynxConfig?.model ?? "lynx2";
    const lynxOrientationVal = this.state.lynxConfig?.orientation ?? "auto";
    const lynxConfigHtml =
      isLynx && lynxFwStatus
        ? `
          <div class="wmul-port-card" data-el="lynx-config-card">
            <h4>Atari Lynx Model, TATE &amp; 93Cxx EEPROM Persistence</h4>
            <div class="wmul-field">
              <label for="wmul-lynx-storage-model">Hardware Model</label>
              <select id="wmul-lynx-storage-model" class="wmul-select" data-el="lynx-storage-model">
                <option value="lynx2" ${lynxModelVal === "lynx2" ? "selected" : ""}>Atari Lynx II (Stereo)</option>
                <option value="lynx1" ${lynxModelVal === "lynx1" ? "selected" : ""}>Atari Lynx I (Mono)</option>
              </select>
            </div>
            <div class="wmul-field">
              <label for="wmul-lynx-storage-orientation">TATE Orientation</label>
              <select id="wmul-lynx-storage-orientation" class="wmul-select" data-el="lynx-storage-orientation">
                <option value="auto" ${lynxOrientationVal === "auto" ? "selected" : ""}>Auto (.lnx Header Byte 58)</option>
                <option value="normal" ${lynxOrientationVal === "normal" ? "selected" : ""}>Normal Landscape (160×102)</option>
                <option value="left-90" ${lynxOrientationVal === "left-90" ? "selected" : ""}>TATE Left-90 (102×160)</option>
                <option value="right-90" ${lynxOrientationVal === "right-90" ? "selected" : ""}>TATE Right-90 (102×160)</option>
              </select>
            </div>
            <div class="wmul-hle-badge wmul-hle-badge--${lynxFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="lynx-hle-badge" role="status">
              ${escapeHtml(lynxFwStatus.badgeText)}
            </div>
            <p class="wmul-hint">${escapeHtml(lynxFwStatus.noticeText)}</p>
            <p class="wmul-hint">Cartridge 93C46/93C56/93C66/93C76/93C86 EEPROM saves (<code>.eep</code>) persist automatically to OPFS with 2s debounced flush &amp; multi-tab lock guard.</p>
          </div>
        `
        : "";

    const mediaSlotsHtml =
      this.state.mediaSlots.length > 0
        ? `
          <hr class="wmul-sep" />
          <h4>Media Slots</h4>
          ${this.state.mediaSlots
            .map((slot) => {
              const mounted = this.state.mountedMediaBySlot.get(slot.slotId);
              const accept = slot.extensions.join(",");
              const isPc98HddSlot = isPc98 && slot.slotId === PC98_MEDIA_SLOT.HDD0;
              const isDosHddSlot = isDos && slot.slotId === DOS_MEDIA_SLOT.HDD_C;
              const isFmTownsHddSlot = isFmTowns && slot.slotId === FMTOWNS_MEDIA_SLOT.HDD0;
              const isAmigaHddSlot = isAmiga && slot.slotId === AMIGA_MEDIA_SLOT.HDF0;
              const exportExt =
                isPc98HddSlot || isDosHddSlot || isFmTownsHddSlot || isAmigaHddSlot
                  ? ".wcov"
                  : (slot.extensions[0] ?? ".bin");
              const loadLabel = mounted ? (slot.hotSwappable ? "Swap" : "Replace") : "Load";
              const isX68kHddSlot = isX68k && slot.slotId === X68K_MEDIA_SLOT.HDD0;
              const canExportSlot =
                slot.writable &&
                !isX68kHddSlot &&
                (Boolean(mounted) ||
                  (isSnes && slot.slotId === SNES_MEDIA_SLOT.SRAM && Boolean(this.state.mediaName)) ||
                  (isNds && slot.slotId === NDS_MEDIA_SLOT.SAVE_BACKUP && Boolean(this.state.mediaName)) ||
                  (isGba && slot.slotId === GBA_MEDIA_SLOT.SAVE && Boolean(this.state.mediaName)) ||
                  (isGb && slot.slotId === GB_MEDIA_SLOT.SAVE_RAM && Boolean(this.state.mediaName)) ||
                  (isPsx && (slot.slotId === PSX_MEDIA_SLOT.MC0 || slot.slotId === PSX_MEDIA_SLOT.MC1)) ||
                  (isPce && slot.slotId === PCE_MEDIA_SLOT.BRAM && Boolean(this.state.mediaName)) ||
                  (isMd && slot.slotId === MD_MEDIA_SLOT.SAVE && Boolean(this.state.mediaName)) ||
                  (isSms && slot.slotId === SMS_MEDIA_SLOT.SAVE && Boolean(this.state.mediaName)) ||
                  (isN64 &&
                    ((slot.slotId === N64_MEDIA_SLOT.SAVE && Boolean(this.state.mediaName)) ||
                      (slot.slotId >= N64_MEDIA_SLOT.MEMPAK1 &&
                        slot.slotId <= N64_MEDIA_SLOT.MEMPAK4))) ||
                  (isDc &&
                    slot.slotId >= DC_MEDIA_SLOT.VMU_A1 &&
                    slot.slotId <= DC_MEDIA_SLOT.VMU_D1) ||
                  (isSaturn &&
                    (slot.slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL ||
                      slot.slotId === SATURN_MEDIA_SLOT.BUP_CART)) ||
                  (is32x && slot.slotId === SEGA32X_MEDIA_SLOT.SAVE && Boolean(this.state.mediaName)) ||
                  (isNeoGeo &&
                    (slot.slotId === NEOGEO_MEDIA_SLOT.MEMCARD ||
                      slot.slotId === NEOGEO_MEDIA_SLOT.NVRAM)) ||
                  (isCps && slot.slotId === CPS_MEDIA_SLOT.EEPROM && Boolean(this.state.mediaName)) ||
                  (isWs && slot.slotId === WS_MEDIA_SLOT.SRAM && Boolean(this.state.mediaName)) ||
                  (isNgp && slot.slotId === NGP_MEDIA_SLOT.FLASH && Boolean(this.state.mediaName)) ||
                  (isVb && slot.slotId === VB_MEDIA_SLOT.SRAM && Boolean(this.state.mediaName)) ||
                  (isFmTowns && slot.slotId === FMTOWNS_MEDIA_SLOT.CMOS) ||
                  (isMcd &&
                    (slot.slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL ||
                      slot.slotId === MCD_MEDIA_SLOT.BRAM_CART)) ||
                  (isC64 && slot.slotId === C64_MEDIA_SLOT.EASYFLASH && Boolean(this.state.mediaName)) ||
                  (isColeco && slot.slotId === COLECO_MEDIA_SLOT.SAVE && Boolean(this.state.mediaName)) ||
                  (isAtari &&
                    (slot.slotId === ATARI_MEDIA_SLOT.HSC_NVRAM ||
                      (slot.slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM &&
                        Boolean(this.state.mediaName)))) ||
                  (isLynx && slot.slotId === LYNX_MEDIA_SLOT.EEPROM && Boolean(this.state.mediaName)));
              const metaText = mounted
                ? `${escapeHtml(mounted.name)} (${fmtBytes(mounted.sizeBytes)})${
                    isX68kHddSlot
                      ? ` · CoW Overlay (${x68kCow?.dirtyBlockCount ?? 0} blk · ${fmtBytes(x68kCow?.overlayBytes ?? 0)})`
                      : mounted.writable
                        ? mounted.dirty
                          ? " · Dirty"
                          : " · Writable"
                        : ""
                  }`
                : isSnes && slot.slotId === SNES_MEDIA_SLOT.SRAM && this.state.mediaName
                  ? `Auto OPFS Battery SRAM (${slot.extensions.join(", ")})`
                  : isNds && slot.slotId === NDS_MEDIA_SLOT.SAVE_BACKUP && this.state.mediaName
                    ? `Auto OPFS SPI Save Backup (${slot.extensions.join(", ")})`
                    : isGba && slot.slotId === GBA_MEDIA_SLOT.SAVE && this.state.mediaName
                      ? `Auto OPFS Cartridge Save (${slot.extensions.join(", ")})`
                      : isGb && slot.slotId === GB_MEDIA_SLOT.SAVE_RAM && this.state.mediaName
                        ? `Auto OPFS Battery RAM + MBC3 RTC (${slot.extensions.join(", ")})`
                        : isPsx && slot.slotId === PSX_MEDIA_SLOT.MC0
                          ? `Auto OPFS 128 KiB Memory Card 1 (mc0 · .mcr)`
                          : isPsx && slot.slotId === PSX_MEDIA_SLOT.MC1
                            ? `Auto OPFS 128 KiB Memory Card 2 (mc1 · .mcr)`
                            : isPce && slot.slotId === PCE_MEDIA_SLOT.BRAM && this.state.mediaName
                              ? `Auto OPFS 2 KiB Backup RAM (${slot.extensions.join(", ")})`
                              : isMd && slot.slotId === MD_MEDIA_SLOT.SAVE && this.state.mediaName
                                ? `Auto OPFS Battery SRAM / EEPROM (${slot.extensions.join(", ")})`
                                : isSms && slot.slotId === SMS_MEDIA_SLOT.SAVE && this.state.mediaName
                                  ? `Auto OPFS Battery SRAM / EEPROM (${slot.extensions.join(", ")})`
                                  : isN64 && slot.slotId === N64_MEDIA_SLOT.SAVE && this.state.mediaName
                                    ? `Auto OPFS EEPROM / SRAM / FlashRAM (${slot.extensions.join(", ")})`
                                    : isN64 &&
                                        slot.slotId >= N64_MEDIA_SLOT.MEMPAK1 &&
                                        slot.slotId <= N64_MEDIA_SLOT.MEMPAK4
                                      ? `Auto OPFS 32 KiB Controller Pak P${slot.slotId - N64_MEDIA_SLOT.MEMPAK1 + 1} (.mpk)`
                                      : isDc &&
                                          slot.slotId >= DC_MEDIA_SLOT.VMU_A1 &&
                                          slot.slotId <= DC_MEDIA_SLOT.VMU_D1
                                        ? `Auto OPFS 128 KiB VMU ${["A1", "B1", "C1", "D1"][slot.slotId - DC_MEDIA_SLOT.VMU_A1]} (.vmu)`
                                        : isSaturn && slot.slotId === SATURN_MEDIA_SLOT.BUP_INTERNAL
                                          ? `Auto OPFS 32 KiB Internal Backup RAM (saturn-bup-int.sav)`
                                          : isSaturn && slot.slotId === SATURN_MEDIA_SLOT.BUP_CART
                                            ? `Auto OPFS Cart Backup RAM (saturn-bup-cart.sav)`
                                            : is32x &&
                                                slot.slotId === SEGA32X_MEDIA_SLOT.SAVE &&
                                                this.state.mediaName
                                              ? `Auto OPFS 32X Battery SRAM / EEPROM (${slot.extensions.join(", ")})`
                                              : isNeoGeo && slot.slotId === NEOGEO_MEDIA_SLOT.MEMCARD
                                                ? `Auto OPFS 2 KiB AES Memory Card (neogeo-memcard.mem)`
                                                : isNeoGeo && slot.slotId === NEOGEO_MEDIA_SLOT.NVRAM
                                                  ? `Auto OPFS 64 KiB MVS Backup NVRAM (neogeo-mvs-nvram.nv)`
                                                  : isCps &&
                                                      slot.slotId === CPS_MEDIA_SLOT.EEPROM &&
                                                      this.state.mediaName
                                                    ? `Auto OPFS 93C46 Serial EEPROM / Board NVRAM (${slot.extensions.join(", ")})`
                                                    : isWs &&
                                                        slot.slotId === WS_MEDIA_SLOT.SRAM &&
                                                        this.state.mediaName
                                                      ? `Auto OPFS WonderSwan SRAM / EEPROM (${slot.extensions.join(", ")})`
                                                      : isNgp &&
                                                          slot.slotId === NGP_MEDIA_SLOT.FLASH &&
                                                          this.state.mediaName
                                                        ? `Auto OPFS Sparse NGP Flash Save (${slot.extensions.join(", ")})`
                                                        : isVb &&
                                                            slot.slotId === VB_MEDIA_SLOT.SRAM &&
                                                            this.state.mediaName
                                                          ? `Auto OPFS Virtual Boy Battery SRAM (${slot.extensions.join(", ")})`
                                                          : isFmTowns &&
                                                              slot.slotId === FMTOWNS_MEDIA_SLOT.CMOS
                                                            ? `Auto OPFS 8 KiB CMOS RAM (fmtowns-cmos.sav)`
                                                            : isMcd &&
                                                                slot.slotId === MCD_MEDIA_SLOT.BRAM_INTERNAL
                                                              ? `Auto OPFS 8 KiB Internal BRAM (mcd-bram-int.brm)`
                                                              : isMcd &&
                                                                  slot.slotId === MCD_MEDIA_SLOT.BRAM_CART
                                                                ? `Auto OPFS 128 KiB BRAM Cart (mcd-bram-cart.brm)`
                                                                : isC64 &&
                                                                    slot.slotId === C64_MEDIA_SLOT.EASYFLASH &&
                                                                    this.state.mediaName
                                                                  ? `Auto OPFS EasyFlash Flash Save (.ef/.sav)`
                                                                  : isColeco &&
                                                                      slot.slotId === COLECO_MEDIA_SLOT.SAVE &&
                                                                      this.state.mediaName
                                                                    ? `Auto OPFS ColecoVision EEPROM / MegaCart Save (.eep)`
                                                                    : isAtari &&
                                                                        slot.slotId === ATARI_MEDIA_SLOT.HSC_NVRAM
                                                                      ? `Auto OPFS 4 KiB High Score Cart NVRAM (atari-hsc.nv)`
                                                                      : isAtari &&
                                                                          slot.slotId === ATARI_MEDIA_SLOT.SAVEKEY_EEPROM &&
                                                                          this.state.mediaName
                                                                        ? `Auto OPFS 32 KiB SaveKey / AtariVox EEPROM (.eep)`
                                                                        : isLynx &&
                                                                            slot.slotId === LYNX_MEDIA_SLOT.EEPROM &&
                                                                            this.state.mediaName
                                                                          ? `Auto OPFS Lynx 93Cxx Cartridge EEPROM (.eep)`
                      : `Empty (${slot.extensions.join(", ")})`;

              const casStatus = this.state.cassetteStatus;
              const casBlockSelect =
                casStatus && casStatus.blockCount > 1
                  ? `<select class="wmul-select" data-cas-seek aria-label="Cassette Block Index">
                      ${Array.from({ length: casStatus.blockCount }, (_, idx) =>
                        `<option value="${idx}" ${idx === casStatus.blockIndex ? "selected" : ""}>Block ${idx + 1}</option>`,
                      ).join("")}
                    </select>`
                  : "";
              const isCassetteSlot =
                (isMsx && slot.slotId === MSX_MEDIA_SLOT.CASSETTE) ||
                (isPc88 && slot.slotId === PC88_MEDIA_SLOT.CASSETTE) ||
                (isC64 && slot.slotId === C64_MEDIA_SLOT.TAPE);
              const casControls =
                isCassetteSlot && casStatus?.loaded
                  ? `
                    <div class="wmul-cas-bar" data-el="cassette-controls">
                      <span class="wmul-hint">
                        Tape Block <strong>${casStatus.blockIndex + 1} / ${Math.max(1, casStatus.blockCount)}</strong>
                        · Offset ${fmtBytes(casStatus.byteOffset)}
                        ${casStatus.motorOn ? " · Motor ON" : ""}
                      </span>
                      <div class="wmul-row">
                        <button type="button" class="wmul-btn" data-cas-action="rewind" title="Rewind cassette to start">Rewind</button>
                        <button type="button" class="wmul-btn" data-cas-action="fast-forward" title="Advance to next tape block">FF</button>
                        ${casBlockSelect}
                      </div>
                    </div>
                  `
                  : "";

              const isPc88FloppySlot =
                isPc88 &&
                (slot.slotId === PC88_MEDIA_SLOT.DRIVE_1 || slot.slotId === PC88_MEDIA_SLOT.DRIVE_2);
              const isPc98FloppySlot =
                isPc98 &&
                (slot.slotId === PC98_MEDIA_SLOT.FDD0 || slot.slotId === PC98_MEDIA_SLOT.FDD1);
              const diskCount = mounted?.diskCount ?? 0;
              const currentDisk = mounted?.currentDisk ?? 0;
              const diskNames = mounted?.diskNames ?? [];
              const pc88DiskSelector =
                isPc88FloppySlot && mounted && diskCount > 1
                  ? `
                    <div class="wmul-cas-bar" data-el="pc88-disk-selector" data-pc88-disk-slot="${slot.slotId}">
                      <span class="wmul-hint">
                        Multi-Disk Archive <strong>${currentDisk + 1} / ${diskCount}</strong>
                      </span>
                      <select
                        class="wmul-select"
                        data-pc88-select-disk="${slot.slotId}"
                        aria-label="${escapeHtml(slot.label)} Sub-Disk"
                      >
                        ${Array.from({ length: diskCount }, (_, idx) => {
                          const label = formatPc88SubDiskOptionLabel(idx, diskNames[idx]);
                          return `<option value="${idx}" ${idx === currentDisk ? "selected" : ""}>${escapeHtml(label)}</option>`;
                        }).join("")}
                      </select>
                    </div>
                  `
                  : "";

              const pc98DiskSelector =
                isPc98FloppySlot && mounted && diskCount > 1
                  ? `
                    <div class="wmul-cas-bar" data-el="pc98-disk-selector" data-pc98-disk-slot="${slot.slotId}">
                      <span class="wmul-hint">
                        Multi-Disk Archive <strong>${currentDisk + 1} / ${diskCount}</strong>
                      </span>
                      <select
                        class="wmul-select"
                        data-pc98-select-disk="${slot.slotId}"
                        aria-label="${escapeHtml(slot.label)} Sub-Disk"
                      >
                        ${Array.from({ length: diskCount }, (_, idx) => {
                          const label = formatPc98SubDiskOptionLabel(idx, diskNames[idx]);
                          return `<option value="${idx}" ${idx === currentDisk ? "selected" : ""}>${escapeHtml(label)}</option>`;
                        }).join("")}
                      </select>
                    </div>
                  `
                  : "";

              const pc98CowBar =
                isPc98HddSlot && mounted
                  ? `
                    <div class="wmul-cas-bar" data-el="pc98-cow-bar">
                      <span class="wmul-hint" data-el="pc98-cow-summary">
                        CoW Overlay: <strong>${escapeHtml(formatPc98CowStatsSummary(this.state.pc98CowStats))}</strong>
                      </span>
                      <button
                        type="button"
                        class="wmul-btn wmul-btn--danger"
                        data-el="pc98-reset-cow-overlay"
                        title="Discard sparse CoW OPFS overlay and revert HDD0 to clean base image"
                        ${this.state.readOnlyConflict || this.state.pc98CowReadOnly ? "disabled" : ""}
                      >Reset CoW Overlay</button>
                    </div>
                  `
                  : "";

              const dosCowBar =
                isDosHddSlot && mounted
                  ? `
                    <div class="wmul-cas-bar" data-el="dos-cow-bar">
                      <span class="wmul-hint" data-el="dos-cow-summary">
                        CoW Overlay: <strong>${escapeHtml(formatDosCowStatsSummary(this.state.dosCowStats))}</strong>
                      </span>
                      <button
                        type="button"
                        class="wmul-btn wmul-btn--danger"
                        data-el="dos-reset-cow-overlay"
                        title="Discard sparse CoW OPFS overlay and revert IDE HDD C: to clean base image"
                        ${this.state.readOnlyConflict || this.state.dosCowReadOnly ? "disabled" : ""}
                      >Reset CoW Overlay</button>
                    </div>
                  `
                  : "";

              const fmtownsCowBar =
                isFmTownsHddSlot && mounted
                  ? `
                    <div class="wmul-cas-bar" data-el="fmtowns-cow-bar">
                      <span class="wmul-hint" data-el="fmtowns-cow-summary">
                        CoW Overlay: <strong>${escapeHtml(formatFmTownsCowStatsSummary(this.state.fmtownsCowStats))}</strong>
                      </span>
                      <button
                        type="button"
                        class="wmul-btn wmul-btn--danger"
                        data-el="fmtowns-reset-cow-overlay"
                        title="Discard sparse CoW OPFS overlay and revert SCSI HDD to clean base image"
                        ${this.state.readOnlyConflict || this.state.fmtownsCowReadOnly ? "disabled" : ""}
                      >Reset CoW Overlay</button>
                    </div>
                  `
                  : "";

              const amigaCowBar =
                isAmigaHddSlot && mounted
                  ? `
                    <div class="wmul-cas-bar" data-el="amiga-cow-bar">
                      <span class="wmul-hint" data-el="amiga-cow-summary">
                        CoW Overlay: <strong>${escapeHtml(formatAmigaCowStatsSummary(this.state.amigaCowStats))}</strong>
                      </span>
                      <button
                        type="button"
                        class="wmul-btn wmul-btn--danger"
                        data-el="amiga-reset-cow-overlay"
                        title="Discard sparse CoW OPFS overlay and revert Amiga HDF0 to clean base image"
                        ${this.state.readOnlyConflict || this.state.amigaCowReadOnly ? "disabled" : ""}
                      >Reset CoW Overlay</button>
                    </div>
                  `
                  : "";

              const isCueBundleSlot =
                (isSaturn && slot.slotId === SATURN_MEDIA_SLOT.DISC) ||
                (isDos && slot.slotId === DOS_MEDIA_SLOT.CDROM) ||
                (isFmTowns && slot.slotId === FMTOWNS_MEDIA_SLOT.CDROM) ||
                (isMcd && slot.slotId === MCD_MEDIA_SLOT.DISC);

              return `
                <div class="wmul-slot-card" data-media-slot="${slot.slotId}">
                  <div class="wmul-slot-row wmul-slot-row--bare">
                    <div class="wmul-slot-meta">
                      <strong>${escapeHtml(slot.label)}</strong>
                      <span class="wmul-hint">${metaText}</span>
                    </div>
                    <div class="wmul-row">
                      <label class="wmul-btn">
                        ${loadLabel}
                        <input type="file" ${(isDc && slot.slotId === DC_MEDIA_SLOT.DISC) || isCueBundleSlot || (isNeoGeo && slot.slotId === NEOGEO_MEDIA_SLOT.CART) || (isCps && slot.slotId === CPS_MEDIA_SLOT.ROMSET) ? "multiple " : ""}hidden accept="${isCueBundleSlot ? `${accept},.wav,.raw` : accept}" data-slot-upload="${slot.slotId}" />
                      </label>
                      ${
                        canExportSlot
                          ? `<button type="button" class="wmul-btn" data-slot-export="${slot.slotId}" title="Download updated ${escapeHtml(exportExt)} image">${escapeHtml(exportExt)}</button>`
                          : ""
                      }
                      ${
                        mounted
                          ? `<button type="button" class="wmul-btn wmul-btn--danger" data-slot-eject="${slot.slotId}">Eject</button>`
                          : ""
                      }
                    </div>
                  </div>
                  ${pc88DiskSelector}
                  ${pc98DiskSelector}
                  ${pc98CowBar}
                  ${dosCowBar}
                  ${fmtownsCowBar}
                  ${amigaCowBar}
                  ${casControls}
                </div>
              `;
            })
            .join("")}
        `
        : "";

    const slotsHtml = this.state.stateSlots
      .map(
        (s) => `
        <div class="wmul-slot-row">
          <div>
            <strong>Slot ${s.slot}</strong>
            <span class="wmul-hint">${s.present ? fmtBytes(s.sizeBytes ?? 0) : "Empty"}</span>
          </div>
          <div class="wmul-row">
            <button type="button" class="wmul-btn" data-state-save="${s.slot}">Save</button>
            <button type="button" class="wmul-btn" data-state-load="${s.slot}" ${s.present ? "" : "disabled"}>Load</button>
            <button type="button" class="wmul-btn" data-state-export="${s.slot}" ${s.present ? "" : "disabled"}>.wstate</button>
          </div>
        </div>
      `,
      )
      .join("");

    const pinnedHtml =
      this.state.pinnedFiles.length === 0
        ? `<p class="wmul-hint">No pinned media in OPFS Library. Large files (&gt;64 MiB) stream directly via FileReaderSync with 0s copy.</p>`
        : this.state.pinnedFiles
            .map(
              (p) => `
              <div class="wmul-slot-row">
                <div><strong>${escapeHtml(p.name)}</strong> <span class="wmul-hint">${fmtBytes(p.sizeBytes)}</span></div>
                <div class="wmul-row">
                  <button type="button" class="wmul-btn" data-pin-mount="${escapeHtml(p.key)}" data-pin-name="${escapeHtml(p.name)}" data-pin-size="${p.sizeBytes}">Boot</button>
                  <button type="button" class="wmul-btn wmul-btn--danger" data-pin-evict="${escapeHtml(p.key)}">Evict</button>
                </div>
              </div>
            `,
            )
            .join("");

    const opl4NoticeHtml =
      isMsx && !this.state.opl4WavebankLoaded
        ? `
          <div class="wmul-notice-banner" data-el="opl4-notice" role="status">
            ${
              this.state.msxExpansionAudio.moonsound
                ? `MoonSound is ON without an OPL4 wavebank ROM: FM/OPL3 + 512 KiB PCM SRAM work normally; ROM wavetable channels emit safe silence until a local BYO or open CC0/MIT wavebank is loaded in <code>opl4_wavebank</code>.`
                : `OPL4 PCM wavebank not loaded: MoonSound FM/OPL3 + 512 KiB PCM SRAM works even with no wavebank when <strong>MoonSound (OPL4 FM + 24ch PCM)</strong> is toggled ON above. Loading a local BYO or open CC0/MIT wavebank in <code>opl4_wavebank</code> auto-enables MoonSound and unlocks ROM wavetable channels.`
            }
          </div>
        `
        : "";

    const snesFwNoticeHtml =
      isSnes && snesDspStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${snesDspStatus.mode}" data-el="snes-fw-hle-notice" role="status">
            ${escapeHtml(snesDspStatus.badgeText)}
          </div>
        `
        : "";

    const ndsFwNoticeHtml =
      isNds && ndsFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${ndsFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="nds-fw-hle-notice" role="status">
            ${escapeHtml(ndsFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(ndsFwStatus.noticeText)}</p>
        `
        : "";

    const gbaFwNoticeHtml =
      isGba && gbaFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${gbaFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="gba-fw-hle-notice" role="status">
            ${escapeHtml(gbaFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(gbaFwStatus.noticeText)}</p>
        `
        : "";

    const gbFwNoticeHtml =
      isGb && gbFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${gbFwStatus.mode === "fast-boot" ? "hle" : "lle-partial"}" data-el="gb-fw-fastboot-notice" role="status">
            ${escapeHtml(gbFwStatus.badgeText)}
          </div>
        `
        : "";

    const psxFwNoticeHtml =
      isPsx && psxFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${psxFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="psx-fw-hle-notice" role="status">
            ${escapeHtml(psxFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(psxFwStatus.noticeText)}</p>
        `
        : "";

    const pceFwNoticeHtml =
      isPce && pceFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${pceFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="pce-fw-hle-notice" role="status">
            ${escapeHtml(pceFwStatus.badgeText)}
          </div>
        `
        : "";

    const pc88FwNoticeHtml =
      isPc88 && pc88FwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${pc88FwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="pc88-fw-hle-notice" role="status">
            ${escapeHtml(pc88FwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(pc88FwStatus.noticeText)}</p>
        `
        : "";

    const pc98FwNoticeHtml =
      isPc98 && pc98FwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${pc98FwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="pc98-fw-hle-notice" role="status">
            ${escapeHtml(pc98FwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(pc98FwStatus.noticeText)}</p>
        `
        : "";

    const smsFwNoticeHtml =
      isSms && smsFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${smsFwStatus.mode === "direct-boot" ? "hle" : "lle-partial"}" data-el="sms-fw-direct-notice" role="status">
            ${escapeHtml(smsFwStatus.badgeText)}
          </div>
        `
        : "";

    const x68kFwNoticeHtml =
      isX68k && x68kFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${x68kFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="x68k-fw-hle-notice" role="status">
            ${escapeHtml(x68kFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(x68kFwStatus.noticeText)}</p>
        `
        : "";

    const dcFwNoticeHtml =
      isDc && dcFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${dcFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="dc-fw-hle-notice" role="status">
            ${escapeHtml(dcFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(dcFwStatus.noticeText)}</p>
        `
        : "";

    const saturnFwNoticeHtml =
      isSaturn && saturnFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${saturnFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="saturn-fw-hle-notice" role="status">
            ${escapeHtml(saturnFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(saturnFwStatus.noticeText)}</p>
        `
        : "";

    const sega32xFwNoticeHtml =
      is32x && sega32xFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${sega32xFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="32x-fw-hle-notice" role="status">
            ${escapeHtml(sega32xFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(sega32xFwStatus.noticeText)}</p>
        `
        : "";

    const neogeoFwNoticeHtml =
      isNeoGeo && neogeoFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${neogeoFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="neogeo-fw-hle-notice" role="status">
            ${escapeHtml(neogeoFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(neogeoFwStatus.noticeText)}</p>
        `
        : "";

    const wsFwNoticeHtml =
      isWs && wsFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${wsFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="ws-fw-hle-notice" role="status">
            ${escapeHtml(wsFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(wsFwStatus.noticeText)}</p>
        `
        : "";

    const ngpFwNoticeHtml =
      isNgp && ngpFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${ngpFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="ngp-fw-hle-notice" role="status">
            ${escapeHtml(ngpFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(ngpFwStatus.noticeText)}</p>
        `
        : "";

    const dosFwNoticeHtml =
      isDos && dosFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${dosFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="dos-fw-hle-notice" role="status">
            ${escapeHtml(dosFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(dosFwStatus.noticeText)}</p>
        `
        : "";

    const fmtownsFwNoticeHtml =
      isFmTowns && fmtownsFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${fmtownsFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="fmtowns-fw-hle-notice" role="status">
            ${escapeHtml(fmtownsFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(fmtownsFwStatus.noticeText)}</p>
        `
        : "";

    const mcdFwNoticeHtml =
      isMcd && mcdFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${mcdFwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="mcd-fw-hle-notice" role="status">
            ${escapeHtml(mcdFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(mcdFwStatus.noticeText)}</p>
        `
        : "";

    const c64FwNoticeHtml =
      isC64 && c64FwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${c64FwStatus.mode === "hle" ? "hle" : "lle-partial"}" data-el="c64-fw-hle-notice" role="status">
            ${escapeHtml(c64FwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(c64FwStatus.noticeText)}</p>
        `
        : "";

    const amigaFwNoticeHtml =
      isAmiga && amigaFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${amigaFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="amiga-fw-hle-notice" role="status">
            ${escapeHtml(amigaFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(amigaFwStatus.noticeText)}</p>
        `
        : "";

    const colecoFwNoticeHtml =
      isColeco && colecoFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${colecoFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="coleco-fw-hle-notice" role="status">
            ${escapeHtml(colecoFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(colecoFwStatus.noticeText)}</p>
        `
        : "";

    const atariFwNoticeHtml =
      isAtari && atariFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${atariFwStatus.mode === "direct-boot" ? "hle" : "lle-all"}" data-el="atari-fw-hle-notice" role="status">
            ${escapeHtml(atariFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(atariFwStatus.noticeText)}</p>
        `
        : "";

    const lynxFwNoticeHtml =
      isLynx && lynxFwStatus
        ? `
          <div class="wmul-hle-badge wmul-hle-badge--${lynxFwStatus.mode === "hle" ? "hle" : "lle-all"}" data-el="lynx-fw-hle-notice" role="status">
            ${escapeHtml(lynxFwStatus.badgeText)}
          </div>
          <p class="wmul-hint">${escapeHtml(lynxFwStatus.noticeText)}</p>
        `
        : "";

    const biosHtml =
      this.state.firmwareSlots.length === 0
        ? `<p class="wmul-hint">No BIOS / firmware required for this system.</p>`
        : this.state.firmwareSlots
            .map((fw) => {
              const installed = this.state.installedFirmwareKeys.has(fw.key);
              const size = this.state.installedFirmwareSizes.get(fw.key);
              const status = classifyFirmwareSlotStatus(fw, installed);
              const sizeHint = getFirmwareSlotSizeHint(this.state.systemSlug, fw.key);
              const expectedHint = sizeHint
                ? ` · ${sizeHint}`
                : fw.expectedSizeBytes
                  ? ` · ${fmtBytes(fw.expectedSizeBytes)}`
                  : "";
              return `
                <div class="wmul-slot-row" data-fw-slot="${escapeHtml(fw.key)}">
                  <div class="wmul-slot-meta">
                    <div class="wmul-row">
                      <strong>${escapeHtml(fw.label)}</strong>
                      <span class="wmul-status-pill wmul-status-pill--${status.kind}">${status.label}</span>
                    </div>
                    <span class="wmul-hint"><code>firmware/${this.state.systemSlug}/${escapeHtml(fw.key)}</code>${size !== undefined ? ` · ${fmtBytes(size)}` : expectedHint}</span>
                  </div>
                  <div class="wmul-row">
                    <label class="wmul-btn">
                      ${installed ? "Replace" : "Load"}
                      <input type="file" hidden data-bios-key="${escapeHtml(fw.key)}" />
                    </label>
                    ${installed ? `<button type="button" class="wmul-btn wmul-btn--danger" data-bios-del="${escapeHtml(fw.key)}">Clear</button>` : ""}
                  </div>
                </div>
              `;
            })
            .join("");

    this.innerHTML = `
      <section class="wmul-panel">
        <h3 class="wmul-panel-title">Storage, Media &amp; Firmware</h3>

        ${msxProfileHtml}
        ${snesConfigHtml}
        ${ndsConfigHtml}
        ${pspConfigHtml}
        ${gbaConfigHtml}
        ${gbConfigHtml}
        ${psxConfigHtml}
        ${pceConfigHtml}
        ${pc88ConfigHtml}
        ${pc98ConfigHtml}
        ${mdConfigHtml}
        ${smsConfigHtml}
        ${x68kConfigHtml}
        ${n64ConfigHtml}
        ${dcConfigHtml}
        ${saturnConfigHtml}
        ${sega32xConfigHtml}
        ${neogeoConfigHtml}
        ${cpsConfigHtml}
        ${wsConfigHtml}
        ${ngpConfigHtml}
        ${vbConfigHtml}
        ${dosConfigHtml}
        ${fmtownsConfigHtml}
        ${mcdConfigHtml}
        ${c64ConfigHtml}
        ${amigaConfigHtml}
        ${colecoConfigHtml}
        ${atariConfigHtml}
        ${lynxConfigHtml}

        <div class="wmul-info-card wmul-mt">
          <div class="wmul-hud-row"><span>Backend</span><strong>${q.backend.toUpperCase()}</strong></div>
          <div class="wmul-hud-row"><span>Usage</span><strong>${fmtBytes(q.usageBytes)}${q.quotaBytes ? ` / ${fmtBytes(q.quotaBytes)}` : ""}</strong></div>
          <div class="wmul-hud-row"><span>Save / Disk Sync</span><strong>${flushLabel}</strong></div>
          <div class="wmul-hud-row"><span>Media Mode</span><strong>${this.state.mediaBacking ?? "None"}</strong></div>
        </div>

        <div class="wmul-row wmul-mt">
          <button type="button" class="wmul-btn" data-el="flush-now" ${this.state.readOnlyConflict ? "disabled" : ""}>Flush Saves Now</button>
          <button type="button" class="wmul-btn" data-el="pin-current" ${this.state.canPinCurrentMedia ? "" : "disabled"}>Pin to OPFS Library</button>
          ${this.state.mediaName ? `<button type="button" class="wmul-btn wmul-btn--danger" data-el="eject-media">Eject</button>` : ""}
        </div>

        ${mediaSlotsHtml}

        <hr class="wmul-sep" />
        <h4>SaveState Slots (WMLT)</h4>
        ${slotsHtml}
        <div class="wmul-field wmul-mt">
          <label>Import <code>.wstate</code> file</label>
          <input type="file" accept=".wstate" data-el="import-wstate" class="wmul-file-input" />
        </div>

        <hr class="wmul-sep" />
        <h4>Pinned OPFS Library</h4>
        ${pinnedHtml}

        <hr class="wmul-sep" />
        <h4>Local BYO Firmware / BIOS / Wavebanks (Never Uploaded)</h4>
        ${opl4NoticeHtml}
        ${snesFwNoticeHtml}
        ${ndsFwNoticeHtml}
        ${gbaFwNoticeHtml}
        ${gbFwNoticeHtml}
        ${psxFwNoticeHtml}
        ${pceFwNoticeHtml}
        ${pc88FwNoticeHtml}
        ${pc98FwNoticeHtml}
        ${smsFwNoticeHtml}
        ${x68kFwNoticeHtml}
        ${dcFwNoticeHtml}
        ${saturnFwNoticeHtml}
        ${sega32xFwNoticeHtml}
        ${neogeoFwNoticeHtml}
        ${wsFwNoticeHtml}
        ${ngpFwNoticeHtml}
        ${dosFwNoticeHtml}
        ${fmtownsFwNoticeHtml}
        ${mcdFwNoticeHtml}
        ${c64FwNoticeHtml}
        ${amigaFwNoticeHtml}
        ${colecoFwNoticeHtml}
        ${atariFwNoticeHtml}
        ${lynxFwNoticeHtml}
        ${biosHtml}
      </section>
    `;

    const profileSel = this.querySelector<HTMLSelectElement>('[data-el="msx-profile"]');
    const regionSel = this.querySelector<HTMLSelectElement>('[data-el="msx-region"]');
    const emitProfile = (): void => {
      if (!profileSel || !regionSel) return;
      this.emit("wmul:msx-profile-change", {
        profile: profileSel.value as MsxMachineProfile,
        region: regionSel.value as MsxRegion,
      });
    };
    profileSel?.addEventListener("change", emitProfile);
    regionSel?.addEventListener("change", emitProfile);

    const msxAudioToggle = this.querySelector<HTMLInputElement>('[data-el="msx-audio-toggle"]');
    const moonsoundToggle = this.querySelector<HTMLInputElement>('[data-el="msx-moonsound-toggle"]');
    const emitExpansionAudio = (): void => {
      if (!msxAudioToggle || !moonsoundToggle) return;
      this.emit("wmul:msx-expansion-audio-change", {
        msxAudio: msxAudioToggle.checked,
        moonsound: moonsoundToggle.checked,
      });
    };
    msxAudioToggle?.addEventListener("change", emitExpansionAudio);
    moonsoundToggle?.addEventListener("change", emitExpansionAudio);

    this.querySelector<HTMLSelectElement>('[data-el="snes-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as SnesRegion;
      this.emit("wmul:snes-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="gb-storage-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as GbHardwareProfile;
      this.emit("wmul:gb-profile-change", { profile });
    });

    this.querySelector<HTMLSelectElement>('[data-el="psx-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as PsxRegion;
      this.emit("wmul:psx-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="psx-controller-mode"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as PsxControllerMode;
      this.emit("wmul:psx-controller-mode-change", { mode });
    });

    this.querySelector<HTMLInputElement>('[data-el="psx-disc-swap-input"]')?.addEventListener("change", (ev) => {
      const input = ev.target as HTMLInputElement;
      const file = input.files?.[0];
      if (!file) return;
      this.emit("wmul:psx-disc-swap", { file });
      input.value = "";
    });

    this.querySelector<HTMLSelectElement>('[data-el="pce-storage-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as PceHardwareProfile;
      this.emit("wmul:pce-profile-change", { profile });
    });

    const pc88ProfSel = this.querySelector<HTMLSelectElement>('[data-el="pc88-storage-profile"]');
    const pc88ModeSel = this.querySelector<HTMLSelectElement>('[data-el="pc88-storage-mode"]');
    const emitPc88StorageProfile = (): void => {
      if (!pc88ProfSel || !pc88ModeSel) return;
      this.emit("wmul:pc88-profile-change", {
        profile: pc88ProfSel.value as Pc88MachineProfile,
        mode: pc88ModeSel.value as Pc88BootMode,
        scanlines200: this.state.pc88Config?.scanlines200 ?? false,
      });
    };
    pc88ProfSel?.addEventListener("change", emitPc88StorageProfile);
    pc88ModeSel?.addEventListener("change", emitPc88StorageProfile);

    const pc98ProfSel = this.querySelector<HTMLSelectElement>('[data-el="pc98-storage-profile"]');
    const pc98SoundSel = this.querySelector<HTMLSelectElement>('[data-el="pc98-storage-sound"]');
    const pc98ScanCb = this.querySelector<HTMLInputElement>('[data-el="pc98-storage-scanlines24k"]');
    const emitPc98StorageProfile = (): void => {
      if (!pc98ProfSel || !pc98SoundSel) return;
      this.emit("wmul:pc98-profile-change", {
        profile: pc98ProfSel.value as Pc98MachineProfile,
        soundBoard: pc98SoundSel.value as Pc98SoundBoard,
        scanlines24k: pc98ScanCb ? pc98ScanCb.checked : Boolean(this.state.pc98Config?.scanlines24k),
      });
    };
    pc98ProfSel?.addEventListener("change", emitPc98StorageProfile);
    pc98SoundSel?.addEventListener("change", emitPc98StorageProfile);
    pc98ScanCb?.addEventListener("change", emitPc98StorageProfile);

    this.querySelector<HTMLSelectElement>('[data-el="md-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as MdRegion;
      this.emit("wmul:md-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="sms-storage-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as SmsProfile;
      this.emit("wmul:sms-profile-change", { profile });
    });

    this.querySelector<HTMLSelectElement>('[data-el="x68k-storage-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as X68kMachineProfile;
      this.emit("wmul:x68k-profile-change", {
        profile,
        ramMb: this.state.x68kConfig?.ramMb ?? 4,
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="x68k-storage-ram"]')?.addEventListener("change", (ev) => {
      const ramMb = Number((ev.target as HTMLSelectElement).value);
      if (!Number.isFinite(ramMb)) return;
      this.emit("wmul:x68k-ram-change", { ramMb });
    });

    this.querySelector('[data-el="x68k-cow-flush"]')?.addEventListener("click", () => {
      this.emit("wmul:x68k-cow-flush");
    });

    this.querySelector('[data-el="x68k-cow-reset"]')?.addEventListener("click", () => {
      this.emit("wmul:x68k-cow-reset");
    });

    this.querySelector<HTMLSelectElement>('[data-el="n64-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as N64Region;
      this.emit("wmul:n64-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="n64-storage-exp"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLSelectElement).value === "8mb";
      this.emit("wmul:n64-expansion-pak-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="dc-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as DcRegion;
      this.emit("wmul:dc-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="dc-storage-cable"]')?.addEventListener("change", (ev) => {
      const cable = (ev.target as HTMLSelectElement).value as DcCableKind;
      this.emit("wmul:dc-cable-change", { cable });
    });

    this.querySelector<HTMLInputElement>('[data-el="dc-disc-swap-input"]')?.addEventListener("change", (ev) => {
      const input = ev.target as HTMLInputElement;
      const files = Array.from(input.files ?? []);
      const file = files[0];
      if (!file) return;
      this.emit("wmul:dc-disc-swap", { file, files });
      input.value = "";
    });

    this.querySelector<HTMLSelectElement>('[data-el="saturn-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as SaturnRegion;
      this.emit("wmul:saturn-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="saturn-storage-cart"]')?.addEventListener("change", (ev) => {
      const cartSlot = (ev.target as HTMLSelectElement).value as SaturnCartSlot;
      this.emit("wmul:saturn-cart-slot-change", { cartSlot });
    });

    this.querySelector<HTMLSelectElement>('[data-el="saturn-storage-pad"]')?.addEventListener("change", (ev) => {
      const padMode = (ev.target as HTMLSelectElement).value as SaturnPadMode;
      this.emit("wmul:saturn-pad-mode-change", { padMode });
    });

    this.querySelector<HTMLInputElement>('[data-el="saturn-disc-swap-input"]')?.addEventListener("change", (ev) => {
      const input = ev.target as HTMLInputElement;
      const files = Array.from(input.files ?? []);
      const file = files[0];
      if (!file) return;
      this.emit("wmul:saturn-disc-swap", { file, files });
      input.value = "";
    });

    this.querySelector<HTMLSelectElement>('[data-el="32x-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as Sega32xRegion;
      this.emit("wmul:32x-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="neogeo-storage-mode"]')?.addEventListener("change", (ev) => {
      const machineMode = (ev.target as HTMLSelectElement).value as NeoGeoMachineMode;
      this.emit("wmul:neogeo-machine-mode-change", { machineMode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="neogeo-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as NeoGeoRegion;
      this.emit("wmul:neogeo-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="cps-storage-board"]')?.addEventListener("change", (ev) => {
      const board = (ev.target as HTMLSelectElement).value as CpsBoardProfile;
      this.emit("wmul:cps-board-change", { board });
    });

    this.querySelector<HTMLSelectElement>('[data-el="cps-storage-rotation"]')?.addEventListener("change", (ev) => {
      const rotation = (ev.target as HTMLSelectElement).value as CpsRotation;
      this.emit("wmul:cps-rotation-change", { rotation });
    });

    this.querySelector<HTMLSelectElement>('[data-el="cps-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as CpsRegion;
      this.emit("wmul:cps-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ws-storage-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as WsModel;
      this.emit("wmul:ws-model-change", { model });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ws-storage-orientation"]')?.addEventListener("change", (ev) => {
      const orientation = (ev.target as HTMLSelectElement).value as WsOrientation;
      this.emit("wmul:ws-orientation-change", { orientation });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ngp-storage-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as NgpModel;
      this.emit("wmul:ngp-model-change", { model });
    });

    this.querySelector<HTMLSelectElement>('[data-el="ngp-storage-language"]')?.addEventListener("change", (ev) => {
      const language = (ev.target as HTMLSelectElement).value as NgpLanguage;
      this.emit("wmul:ngp-language-change", { language });
    });

    this.querySelector<HTMLSelectElement>('[data-el="vb-storage-stereo"]')?.addEventListener("change", (ev) => {
      const stereoMode = (ev.target as HTMLSelectElement).value as VbStereoMode;
      this.emit("wmul:vb-stereo-mode-change", { stereoMode });
    });

    this.querySelector<HTMLSelectElement>('[data-el="dos-storage-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as DosMachineProfile;
      this.emit("wmul:dos-profile-change", {
        profile,
        ramMb: this.state.dosConfig?.ramMb ?? 16,
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="dos-storage-ram"]')?.addEventListener("change", (ev) => {
      const ramMb = Number((ev.target as HTMLSelectElement).value);
      if (!Number.isFinite(ramMb)) return;
      this.emit("wmul:dos-profile-change", {
        profile: this.state.dosConfig?.profile ?? "pc386dx",
        ramMb,
      });
    });

    this.querySelector<HTMLInputElement>('[data-el="dos-disc-swap-input"]')?.addEventListener("change", (ev) => {
      const input = ev.target as HTMLInputElement;
      const files = Array.from(input.files ?? []);
      const file = files[0];
      if (!file) return;
      this.emit("wmul:dos-disc-swap", { file, files });
      input.value = "";
    });

    this.querySelector<HTMLSelectElement>('[data-el="fmtowns-storage-profile"]')?.addEventListener("change", (ev) => {
      const profile = (ev.target as HTMLSelectElement).value as FmTownsMachineProfile;
      this.emit("wmul:fmtowns-profile-change", {
        profile,
        ramMb: this.state.fmtownsConfig?.ramMb ?? 16,
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="fmtowns-storage-ram"]')?.addEventListener("change", (ev) => {
      const ramMb = Number((ev.target as HTMLSelectElement).value);
      if (!Number.isFinite(ramMb)) return;
      this.emit("wmul:fmtowns-profile-change", {
        profile: this.state.fmtownsConfig?.profile ?? "fmtowns33",
        ramMb,
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="fmtowns-storage-scanline"]')?.addEventListener("change", (ev) => {
      const scanlineMode = (ev.target as HTMLSelectElement).value as FmTownsScanlineMode;
      this.emit("wmul:fmtowns-video-options-change", { scanlineMode });
    });

    this.querySelector<HTMLInputElement>('[data-el="fmtowns-disc-swap-input"]')?.addEventListener("change", (ev) => {
      const input = ev.target as HTMLInputElement;
      const files = Array.from(input.files ?? []);
      const file = files[0];
      if (!file) return;
      this.emit("wmul:fmtowns-disc-swap", { file, files });
      input.value = "";
    });

    this.querySelector<HTMLSelectElement>('[data-el="mcd-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as McdRegion;
      this.emit("wmul:mcd-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="mcd-storage-pad"]')?.addEventListener("change", (ev) => {
      const mode = (ev.target as HTMLSelectElement).value as McdPadMode;
      this.emit("wmul:mcd-pad-mode-change", { mode });
    });

    this.querySelector<HTMLInputElement>('[data-el="mcd-storage-bram-cart"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:mcd-bram-cart-change", { enabled });
    });

    this.querySelector<HTMLInputElement>('[data-el="mcd-disc-swap-input"]')?.addEventListener("change", (ev) => {
      const input = ev.target as HTMLInputElement;
      const files = Array.from(input.files ?? []);
      const file = files[0];
      if (!file) return;
      this.emit("wmul:mcd-disc-swap", { file, files });
      input.value = "";
    });

    this.querySelector<HTMLSelectElement>('[data-el="c64-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as C64Region;
      this.emit("wmul:c64-region-change", { region });
    });

    this.querySelector<HTMLSelectElement>('[data-el="c64-storage-sid"]')?.addEventListener("change", (ev) => {
      const sidModel = (ev.target as HTMLSelectElement).value as C64SidModel;
      const digiBoost = this.state.c64Config?.digiBoost ?? false;
      this.emit("wmul:c64-sid-change", { sidModel, digiBoost });
    });

    this.querySelector<HTMLInputElement>('[data-el="c64-storage-true-drive"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:c64-true-drive-1541-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="amiga-storage-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as AmigaModel;
      this.emit("wmul:amiga-model-change", {
        model,
        chipRamKb: model === "a1200" ? 2048 : 512,
        slowRamKb: model === "a1200" ? 0 : 512,
        fastRamMb: model === "a1200" ? 4 : 0,
      });
    });

    this.querySelector<HTMLSelectElement>('[data-el="amiga-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as AmigaRegion;
      this.emit("wmul:amiga-region-change", { region });
    });

    this.querySelector<HTMLInputElement>('[data-el="amiga-storage-floppy-turbo"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:amiga-floppy-turbo-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="coleco-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as ColecoRegion;
      this.emit("wmul:coleco-region-change", { region });
    });

    this.querySelector<HTMLInputElement>('[data-el="coleco-storage-sgm"]')?.addEventListener("change", (ev) => {
      const sgm = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:coleco-sgm-change", { sgm });
    });

    this.querySelector<HTMLSelectElement>('[data-el="atari-storage-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as AtariModel;
      this.emit("wmul:atari-model-change", { model });
    });

    this.querySelector<HTMLSelectElement>('[data-el="atari-storage-region"]')?.addEventListener("change", (ev) => {
      const region = (ev.target as HTMLSelectElement).value as AtariRegion;
      this.emit("wmul:atari-region-change", { region });
    });

    this.querySelector<HTMLInputElement>('[data-el="atari-storage-hsc"]')?.addEventListener("change", (ev) => {
      const enabled = (ev.target as HTMLInputElement).checked;
      this.emit("wmul:atari-hsc-change", { enabled });
    });

    this.querySelector<HTMLSelectElement>('[data-el="lynx-storage-model"]')?.addEventListener("change", (ev) => {
      const model = (ev.target as HTMLSelectElement).value as LynxModel;
      this.emit("wmul:lynx-model-change", { model });
    });

    this.querySelector<HTMLSelectElement>('[data-el="lynx-storage-orientation"]')?.addEventListener("change", (ev) => {
      const orientation = (ev.target as HTMLSelectElement).value as LynxOrientation;
      this.emit("wmul:lynx-orientation-change", { orientation });
    });

    this.querySelector('[data-el="flush-now"]')?.addEventListener("click", () => {
      this.emit("wmul:flush-saves");
    });
    this.querySelector('[data-el="ms0-flush"]')?.addEventListener("click", () => {
      this.emit("wmul:ms0-flush");
    });
    this.querySelector('[data-el="psp-demo-savedata"]')?.addEventListener("click", () => {
      this.emit("wmul:psp-test-utility");
    });
    this.querySelectorAll<HTMLButtonElement>("[data-ms0-export]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:ms0-export", { path: btn.dataset.ms0Export }),
      );
    });
    this.querySelectorAll<HTMLButtonElement>("[data-ms0-delete]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:ms0-delete", { path: btn.dataset.ms0Delete }),
      );
    });
    this.querySelector('[data-el="pin-current"]')?.addEventListener("click", () => {
      this.emit("wmul:pin-media");
    });
    this.querySelector('[data-el="eject-media"]')?.addEventListener("click", () => {
      this.emit("wmul:eject-media");
    });

    this.querySelectorAll<HTMLInputElement>("[data-slot-upload]").forEach((input) => {
      input.addEventListener("change", () => {
        const files = Array.from(input.files ?? []);
        const file = files[0];
        const slotId = Number(input.dataset.slotUpload);
        if (!file || Number.isNaN(slotId)) return;
        this.emit("wmul:slot-upload", { slotId, file, files });
        input.value = "";
      });
    });

    this.querySelectorAll<HTMLButtonElement>("[data-slot-eject]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:slot-eject", { slotId: Number(btn.dataset.slotEject) }),
      );
    });

    this.querySelectorAll<HTMLButtonElement>("[data-slot-export]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:slot-export", { slotId: Number(btn.dataset.slotExport) }),
      );
    });

    this.querySelectorAll<HTMLSelectElement>("[data-pc88-select-disk]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const slotId = Number(sel.dataset.pc88SelectDisk);
        const diskIndex = Number(sel.value);
        if (!Number.isNaN(slotId) && !Number.isNaN(diskIndex)) {
          this.emit("wmul:pc88-select-disk", { slotId, diskIndex });
        }
      });
    });

    this.querySelectorAll<HTMLSelectElement>("[data-pc98-select-disk]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const slotId = Number(sel.dataset.pc98SelectDisk);
        const diskIndex = Number(sel.value);
        if (!Number.isNaN(slotId) && !Number.isNaN(diskIndex)) {
          this.emit("wmul:pc98-select-disk", { slotId, diskIndex });
        }
      });
    });

    this.querySelector<HTMLButtonElement>('[data-el="pc98-reset-cow-overlay"]')?.addEventListener("click", () => {
      this.emit("wmul:pc98-reset-cow-overlay", { slotId: PC98_MEDIA_SLOT.HDD0 });
    });

    this.querySelector<HTMLButtonElement>('[data-el="dos-reset-cow-overlay"]')?.addEventListener("click", () => {
      this.emit("wmul:dos-reset-cow-overlay", { slotId: DOS_MEDIA_SLOT.HDD_C });
    });

    this.querySelector<HTMLButtonElement>('[data-el="fmtowns-reset-cow-overlay"]')?.addEventListener("click", () => {
      this.emit("wmul:fmtowns-reset-cow-overlay", { slotId: FMTOWNS_MEDIA_SLOT.HDD0 });
    });

    this.querySelector<HTMLButtonElement>('[data-el="amiga-reset-cow-overlay"]')?.addEventListener("click", () => {
      this.emit("wmul:amiga-reset-cow-overlay", { slotId: AMIGA_MEDIA_SLOT.HDF0 });
    });

    this.querySelectorAll<HTMLButtonElement>("[data-cas-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const action = btn.dataset.casAction as "rewind" | "fast-forward";
        this.emit("wmul:cassette-control", { action });
      });
    });

    this.querySelector<HTMLSelectElement>("[data-cas-seek]")?.addEventListener("change", (ev) => {
      const blockIndex = Number((ev.target as HTMLSelectElement).value);
      if (!Number.isNaN(blockIndex)) {
        this.emit("wmul:cassette-control", { action: "seek", blockIndex });
      }
    });

    this.querySelectorAll<HTMLButtonElement>("[data-state-save]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:state-save", { slot: Number(btn.dataset.stateSave) }),
      );
    });
    this.querySelectorAll<HTMLButtonElement>("[data-state-load]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:state-load", { slot: Number(btn.dataset.stateLoad) }),
      );
    });
    this.querySelectorAll<HTMLButtonElement>("[data-state-export]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:state-export", { slot: Number(btn.dataset.stateExport) }),
      );
    });

    this.querySelector<HTMLInputElement>('[data-el="import-wstate"]')?.addEventListener("change", async (ev) => {
      const input = ev.target as HTMLInputElement;
      const file = input.files?.[0];
      if (!file) return;
      const bytes = new Uint8Array(await file.arrayBuffer());
      this.emit("wmul:state-import", { bytes, filename: file.name });
      input.value = "";
    });

    this.querySelectorAll<HTMLButtonElement>("[data-pin-mount]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:pin-mount", {
          key: btn.dataset.pinMount,
          name: btn.dataset.pinName,
          sizeBytes: Number(btn.dataset.pinSize ?? 0) || 0,
        }),
      );
    });
    this.querySelectorAll<HTMLButtonElement>("[data-pin-evict]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:pin-evict", { key: btn.dataset.pinEvict }),
      );
    });

    this.querySelectorAll<HTMLInputElement>("[data-bios-key]").forEach((input) => {
      input.addEventListener("change", async () => {
        const file = input.files?.[0];
        const key = input.dataset.biosKey;
        if (!file || !key) return;
        const bytes = new Uint8Array(await file.arrayBuffer());
        this.emit("wmul:bios-upload", { key, filename: file.name, bytes });
        input.value = "";
      });
    });

    this.querySelectorAll<HTMLButtonElement>("[data-bios-del]").forEach((btn) => {
      btn.addEventListener("click", () =>
        this.emit("wmul:bios-delete", { key: btn.dataset.biosDel }),
      );
    });
  }
}

if (typeof customElements !== "undefined" && !customElements.get("wmul-storage-panel")) {
  customElements.define("wmul-storage-panel", WmulStoragePanelElement);
}
