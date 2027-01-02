// SPDX-License-Identifier: MIT
// Centralized BYO firmware slot metadata, size validation hints, and HLE/BYO status helpers
// shared by UI components and storage validation (zero proprietary ROMs shipped).

import {
  AMIGA_FIRMWARE_KEYS,
  AMIGA_FIRMWARE_SIZES,
  ATARI_7800_BIOS_NTSC_SIZE_BYTES,
  ATARI_7800_BIOS_PAL_SIZE_BYTES,
  ATARI_FIRMWARE_KEYS,
  C64_FIRMWARE_KEYS,
  C64_FIRMWARE_SIZES,
  COLECO_BIOS_SIZE_BYTES,
  COLECO_FIRMWARE_KEYS,
  DC_BIOS_SIZE_BYTES,
  DC_FIRMWARE_KEYS,
  DC_FLASH_SIZE_BYTES,
  DOS_FIRMWARE_KEYS,
  DOS_FIRMWARE_SIZES,
  FMTOWNS_FIRMWARE_KEYS,
  FMTOWNS_FIRMWARE_SIZES,
  LYNX_BOOT_ROM_SIZE_BYTES,
  LYNX_FIRMWARE_KEYS,
  MCD_BIOS_SIZE_BYTES,
  MCD_FIRMWARE_KEYS,
  NEOGEO_BIOS_SIZE_BYTES,
  NEOGEO_FIRMWARE_KEYS,
  NGP_BIOS_SIZE_BYTES,
  NGP_FIRMWARE_KEYS,
  PC98_FIRMWARE_KEYS,
  PC98_FIRMWARE_SIZES,
  SATURN_BIOS_SIZE_BYTES,
  SATURN_FIRMWARE_KEYS,
  SEGA32X_BOOT_G_SIZE_BYTES,
  SEGA32X_BOOT_M_SIZE_BYTES,
  SEGA32X_BOOT_S_SIZE_BYTES,
  SEGA32X_FIRMWARE_KEYS,
  WS_BOOT_COLOR_SIZE_BYTES,
  WS_BOOT_MONO_SIZE_BYTES,
  WS_FIRMWARE_KEYS,
  type FirmwareSlotDescriptor,
  type SystemSlug,
} from "../abi/types.js";
import {
  classifyFirmwareSlotStatus,
  getAmigaFirmwareSlotHint,
  getAtariFirmwareSlotHint,
  getC64FirmwareSlotHint,
  getColecoFirmwareSlotHint,
  getDcFirmwareSlotHint,
  getDosFirmwareSlotHint,
  getFmTownsFirmwareSlotHint,
  getLynxFirmwareSlotHint,
  getMcdFirmwareSlotHint,
  getNeoGeoFirmwareSlotHint,
  getNgpFirmwareSlotHint,
  getPc88FirmwareSlotHint,
  getPc98FirmwareSlotHint,
  getSaturnFirmwareSlotHint,
  getSega32xFirmwareSlotHint,
  getWsFirmwareSlotHint,
  validateAmigaFirmwareBytes,
  validateAtariFirmwareBytes,
  validateC64FirmwareBytes,
  validateColecoFirmwareBytes,
  validateDcFirmwareBytes,
  validateDosFirmwareBytes,
  validateFmTownsFirmwareBytes,
  validateLynxFirmwareBytes,
  validateMcdFirmwareBytes,
  validateNeoGeoFirmwareBytes,
  validateNgpFirmwareBytes,
  validatePc88FirmwareBytes,
  validatePc98FirmwareBytes,
  validateSaturnFirmwareBytes,
  validateSega32xFirmwareBytes,
  validateWsFirmwareBytes,
} from "../storage/opfs-store.js";

export {
  AMIGA_FIRMWARE_KEYS,
  AMIGA_FIRMWARE_SIZES,
  ATARI_7800_BIOS_NTSC_SIZE_BYTES,
  ATARI_7800_BIOS_PAL_SIZE_BYTES,
  ATARI_FIRMWARE_KEYS,
  C64_FIRMWARE_KEYS,
  C64_FIRMWARE_SIZES,
  classifyFirmwareSlotStatus,
  COLECO_BIOS_SIZE_BYTES,
  COLECO_FIRMWARE_KEYS,
  DC_BIOS_SIZE_BYTES,
  DC_FIRMWARE_KEYS,
  DC_FLASH_SIZE_BYTES,
  DOS_FIRMWARE_KEYS,
  DOS_FIRMWARE_SIZES,
  FMTOWNS_FIRMWARE_KEYS,
  FMTOWNS_FIRMWARE_SIZES,
  getAmigaFirmwareSlotHint,
  getAtariFirmwareSlotHint,
  getC64FirmwareSlotHint,
  getColecoFirmwareSlotHint,
  getDcFirmwareSlotHint,
  getDosFirmwareSlotHint,
  getFmTownsFirmwareSlotHint,
  getLynxFirmwareSlotHint,
  getMcdFirmwareSlotHint,
  getNeoGeoFirmwareSlotHint,
  getNgpFirmwareSlotHint,
  getPc88FirmwareSlotHint,
  getPc98FirmwareSlotHint,
  getSaturnFirmwareSlotHint,
  getSega32xFirmwareSlotHint,
  getWsFirmwareSlotHint,
  LYNX_BOOT_ROM_SIZE_BYTES,
  LYNX_FIRMWARE_KEYS,
  MCD_BIOS_SIZE_BYTES,
  MCD_FIRMWARE_KEYS,
  NEOGEO_BIOS_SIZE_BYTES,
  NEOGEO_FIRMWARE_KEYS,
  NGP_BIOS_SIZE_BYTES,
  NGP_FIRMWARE_KEYS,
  PC98_FIRMWARE_KEYS,
  PC98_FIRMWARE_SIZES,
  SATURN_BIOS_SIZE_BYTES,
  SATURN_FIRMWARE_KEYS,
  SEGA32X_BOOT_G_SIZE_BYTES,
  SEGA32X_BOOT_M_SIZE_BYTES,
  SEGA32X_BOOT_S_SIZE_BYTES,
  SEGA32X_FIRMWARE_KEYS,
  validateAmigaFirmwareBytes,
  validateAtariFirmwareBytes,
  validateC64FirmwareBytes,
  validateColecoFirmwareBytes,
  validateDcFirmwareBytes,
  validateDosFirmwareBytes,
  validateFmTownsFirmwareBytes,
  validateLynxFirmwareBytes,
  validateMcdFirmwareBytes,
  validateNeoGeoFirmwareBytes,
  validateNgpFirmwareBytes,
  validatePc88FirmwareBytes,
  validatePc98FirmwareBytes,
  validateSaturnFirmwareBytes,
  validateSega32xFirmwareBytes,
  validateWsFirmwareBytes,
  WS_BOOT_COLOR_SIZE_BYTES,
  WS_BOOT_MONO_SIZE_BYTES,
  WS_FIRMWARE_KEYS,
};

export const PC98_HLE_DEFAULT_BADGE =
  "Clean-Room HLE PC-98 BIOS Active (INT 18h–1Fh + Embedded JIS Font)";

export interface Pc98FirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

/**
 * Returns the canonical optional BYO firmware slot descriptors for NEC PC-9801 / PC-9821.
 * All 4 slots are optional (`required: false`) with full clean-room HLE fallback (`hleAvailable: true`).
 */
export function getPc98FirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "pc98-bios",
      label: "PC-98 System BIOS ROM (96 KiB)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: PC98_FIRMWARE_SIZES.BIOS,
      category: "bios",
    },
    {
      slotId: 1,
      key: "pc98-font",
      label: "PC-98 JIS Kanji Font ROM (256 KiB / 288 KiB)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: PC98_FIRMWARE_SIZES.FONT_288K,
      category: "extension",
    },
    {
      slotId: 2,
      key: "pc98-sound",
      label: "PC-9801-26K / 86 Sound BIOS ROM (16 KiB)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: PC98_FIRMWARE_SIZES.SOUND,
      category: "bios",
    },
    {
      slotId: 3,
      key: "pc98-itf",
      label: "PC-98 ITF Boot ROM (32 KiB)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: PC98_FIRMWARE_SIZES.ITF,
      category: "bios",
    },
  ];
}

/**
 * Returns a human-readable size hint for a firmware slot on systems with multi-size BYO slots.
 */
export function getFirmwareSlotSizeHint(
  systemSlug: SystemSlug,
  slotKey: string,
): string | undefined {
  if (systemSlug === "pc98") {
    return getPc98FirmwareSlotHint(slotKey);
  }
  if (systemSlug === "pc88") {
    return getPc88FirmwareSlotHint(slotKey);
  }
  if (systemSlug === "dc") {
    return getDcFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "saturn") {
    return getSaturnFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "32x") {
    return getSega32xFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "neogeo") {
    return getNeoGeoFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "ws") {
    return getWsFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "ngp") {
    return getNgpFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "dos") {
    return getDosFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "fmtowns") {
    return getFmTownsFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "mcd") {
    return getMcdFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "c64") {
    return getC64FirmwareSlotHint(slotKey);
  }
  if (systemSlug === "amiga") {
    return getAmigaFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "coleco") {
    return getColecoFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "atari") {
    return getAtariFirmwareSlotHint(slotKey);
  }
  if (systemSlug === "lynx") {
    return getLynxFirmwareSlotHint(slotKey);
  }
  return undefined;
}

export const DC_HLE_BIOS_BADGE =
  "Clean-Room HLE Dreamcast BIOS Active (IP.BIN / Syscalls / Font)";

export interface DcFirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

/**
 * Returns the canonical optional BYO firmware slot descriptors for Sega Dreamcast.
 * Both slots (`dc-bios` 2 MiB, `dc-flash` 128 KiB) are optional (`required: false`)
 * with full Clean-Room HLE BIOS fallback (`hleAvailable: true`).
 */
export function getDcFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "dc-bios",
      label: "Dreamcast Boot BIOS ROM (2 MiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: DC_BIOS_SIZE_BYTES,
      category: "bios",
    },
    {
      slotId: 1,
      key: "dc-flash",
      label: "Dreamcast System Flash (128 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: DC_FLASH_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatDcFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): DcFirmwareStatusSummary {
  const loadedKeys = DC_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: DC_HLE_BIOS_BADGE,
      noticeText:
        "Clean-Room HLE Dreamcast BIOS boots IP.BIN / 1ST_READ.BIN and unencrypted homebrew ELF/BIN out of the box (zero proprietary BIOS bytes or keys shipped). Optional local BYO dc-bios (2 MiB) & dc-flash (128 KiB) stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === DC_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO Dreamcast BIOS & Flash Loaded (${loadedKeys.length}/${DC_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO Dreamcast Boot BIOS (2 MiB) and Flash (128 KiB) are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE BIOS.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO Dreamcast Firmware Loaded (${loadedKeys.length}/${DC_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for remaining slot`,
    noticeText:
      "Optional local BYO dc-bios / dc-flash override HLE per slot while unpopulated slots continue running Clean-Room HLE Dreamcast BIOS.",
    loadedKeys,
  };
}

/**
 * Formats the PC-9801 / PC-9821 HLE vs local BYO firmware status summary for Storage Panel UI.
 */
export function formatPc98FirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): Pc98FirmwareStatusSummary {
  const loadedKeys = PC98_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: PC98_HLE_DEFAULT_BADGE,
      noticeText:
        "Clean-Room HLE PC-98 BIOS (IPL, INT 18h/19h/1Ah/1Bh/1Ch/1Fh) + embedded permissive JIS Kanji font run out of the box with zero proprietary ROMs. Optional local BYO ROMs (pc98-bios, pc98-font, pc98-sound, pc98-itf) stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === PC98_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO PC-98 ROMs Loaded (${loadedKeys.length}/${PC98_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO PC-98 System BIOS, JIS Font, Sound BIOS, and ITF ROMs are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO PC-98 ROMs Loaded (${loadedKeys.length}/${PC98_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for remaining slots`,
    noticeText:
      "Optional local BYO PC-98 ROMs override HLE cleanly per slot while unpopulated slots continue running Clean-Room HLE BIOS + embedded JIS font.",
    loadedKeys,
  };
}

export const SATURN_HLE_BIOS_BADGE =
  "Clean-Room HLE Saturn BIOS Active (IP.BIN / SYS / Backup RAM)";

export interface SaturnFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getSaturnFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "saturn-bios",
      label: "Saturn Boot BIOS ROM (512 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: SATURN_BIOS_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatSaturnFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): SaturnFirmwareStatusSummary {
  const loadedKeys = SATURN_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO Saturn BIOS Loaded (512 KiB)",
      noticeText:
        "Local BYO Sega Saturn Boot BIOS (512 KiB) is active in OPFS (strictly local, never uploaded). Clear saturn-bios below to return to Clean-Room HLE BIOS.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: SATURN_HLE_BIOS_BADGE,
    noticeText:
      "Clean-Room HLE Saturn BIOS implements IP.BIN bootstrap, CD Block, SYS_*, SMPC, and Backup RAM vectors out of the box (zero proprietary BIOS shipped). Optional local 512 KiB saturn-bios stays strictly in OPFS.",
    loadedKeys,
  };
}

export const SEGA32X_HLE_BOOT_BADGE =
  "Clean-Room HLE 32X MARS Boot Active (Zero Proprietary Boot ROMs)";

export interface Sega32xFirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getSega32xFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "32x-g",
      label: "32X 68k Genesis Boot ROM (256 B, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: SEGA32X_BOOT_G_SIZE_BYTES,
      category: "bios",
    },
    {
      slotId: 1,
      key: "32x-m",
      label: "32X Master SH-2 Boot ROM (2 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: SEGA32X_BOOT_M_SIZE_BYTES,
      category: "bios",
    },
    {
      slotId: 2,
      key: "32x-s",
      label: "32X Slave SH-2 Boot ROM (1 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: SEGA32X_BOOT_S_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatSega32xFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): Sega32xFirmwareStatusSummary {
  const loadedKeys = SEGA32X_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: SEGA32X_HLE_BOOT_BADGE,
      noticeText:
        "Clean-Room HLE 32X MARS bootstrap runs deterministic 68k adapter handoff and Master/Slave SH-2 entry out of the box (zero proprietary boot ROMs shipped). Optional local BYO 32x-g (256 B), 32x-m (2 KiB) & 32x-s (1 KiB) stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === SEGA32X_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO 32X Boot ROMs Loaded (${loadedKeys.length}/${SEGA32X_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO 32X 68k, Master SH-2, and Slave SH-2 boot ROMs are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE Boot.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO 32X Boot ROMs Loaded (${loadedKeys.length}/${SEGA32X_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for remaining slots`,
    noticeText:
      "Optional local BYO 32x-g / 32x-m / 32x-s override HLE per slot while unpopulated slots continue running Clean-Room HLE MARS boot.",
    loadedKeys,
  };
}

export const NEOGEO_HLE_BIOS_BADGE =
  "Clean-Room HLE Neo Geo BIOS Active (AES / MVS · Zero Proprietary BIOS)";

export interface NeoGeoFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getNeoGeoFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "neogeo-bios",
      label: "Neo Geo System BIOS ROM (128 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: NEOGEO_BIOS_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatNeoGeoFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): NeoGeoFirmwareStatusSummary {
  const loadedKeys = NEOGEO_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO Neo Geo BIOS Loaded (128 KiB)",
      noticeText:
        "Local BYO Neo Geo System BIOS (128 KiB) is active in OPFS (strictly local, never uploaded; zero proprietary decryption keys). Clear neogeo-bios below to return to Clean-Room HLE BIOS.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: NEOGEO_HLE_BIOS_BADGE,
    noticeText:
      "Clean-Room HLE Neo Geo BIOS boots unencrypted .neo cartridges and P/C/S/M/V ROM sets out of the box with AES Memory Card & MVS Soft-DIP/NVRAM support (zero proprietary BIOS bytes or encryption keys). Optional local 128 KiB neogeo-bios stays strictly in OPFS.",
    loadedKeys,
  };
}

export const WS_DIRECT_BOOT_BADGE =
  "Clean-Room Direct Boot Active (Zero Proprietary Boot ROM)";

export interface WsFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getWsFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "ws-boot",
      label: "WonderSwan Boot ROM (4 KiB Mono / 8 KiB Color, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: WS_BOOT_COLOR_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatWsFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): WsFirmwareStatusSummary {
  const loadedKeys = WS_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO WonderSwan Boot ROM Loaded (ws-boot)",
      noticeText:
        "Local BYO WonderSwan Boot ROM (4 KiB Mono or 8 KiB Color) is active in OPFS (strictly local, never uploaded). Clear ws-boot below to return to Clean-Room Direct Boot.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: WS_DIRECT_BOOT_BADGE,
    noticeText:
      "Clean-Room Direct Boot initializes post-boot V30MZ, PPU, and internal EEPROM state out of the box (zero proprietary boot ROMs shipped). Optional local BYO ws-boot (4 KiB Mono / 8 KiB Color) stays strictly in OPFS.",
    loadedKeys,
  };
}

export const NGP_HLE_BIOS_BADGE =
  "Clean-Room HLE NGP BIOS Active (System Vectors / Flash / RTC / Font)";

export interface NgpFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getNgpFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "ngp-bios",
      label: "Neo Geo Pocket BIOS ROM (64 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: NGP_BIOS_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatNgpFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): NgpFirmwareStatusSummary {
  const loadedKeys = NGP_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO Neo Geo Pocket BIOS Loaded (64 KiB)",
      noticeText:
        "Local BYO Neo Geo Pocket BIOS (64 KiB) is active in OPFS (strictly local, never uploaded). Clear ngp-bios below to return to Clean-Room HLE BIOS.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: NGP_HLE_BIOS_BADGE,
    noticeText:
      "Clean-Room HLE NGP BIOS implements System Vector Table syscalls, Flash write/erase, RTC, and embedded 8×8 font out of the box (zero proprietary BIOS shipped). Optional local 64 KiB ngp-bios stays strictly in OPFS.",
    loadedKeys,
  };
}

// ---------------------------------------------------------------------------
// Phase 19: MS-DOS, FM Towns, and Sega Mega-CD BYO Firmware Registries
// ---------------------------------------------------------------------------

export const DOS_HLE_BIOS_BADGE =
  "Clean-Room HLE PC BIOS & DOS Kernel Active (INT 10h–21h / EMS / XMS / DPMI / MSCDEX + CP437 Font)";

export interface DosFirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getDosFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "dos-bios",
      label: "PC/AT System BIOS ROM (64 KiB / 128 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: DOS_FIRMWARE_SIZES.BIOS_64K,
      category: "bios",
    },
    {
      slotId: 1,
      key: "dos-vgabios",
      label: "VGA / VBE Video BIOS ROM (32 KiB / 64 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: DOS_FIRMWARE_SIZES.VGABIOS_32K,
      category: "bios",
    },
  ];
}

export function formatDosFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): DosFirmwareStatusSummary {
  const loadedKeys = DOS_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: DOS_HLE_BIOS_BADGE,
      noticeText:
        "Clean-Room HLE PC BIOS & DOS Kernel (INT 10h/13h/15h/16h/21h, INT 33h mouse, EMS/XMS/DPMI/MSCDEX) + embedded permissive CP437 bitmap font run standalone .exe/.com, floppies, HDDs, and CD-ROMs out of the box (zero proprietary ROMs shipped). Optional local BYO dos-bios & dos-vgabios stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === DOS_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO MS-DOS BIOS & VGA BIOS Loaded (${loadedKeys.length}/${DOS_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO PC/AT System BIOS and VGA BIOS are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE PC BIOS & DOS Kernel.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO MS-DOS BIOS Loaded (${loadedKeys.length}/${DOS_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for remaining slot`,
    noticeText:
      "Optional local BYO dos-bios / dos-vgabios override HLE cleanly per slot while unpopulated slots continue running Clean-Room HLE PC BIOS & CP437 font.",
    loadedKeys,
  };
}

export const FMTOWNS_HLE_BIOS_BADGE =
  "Clean-Room HLE Towns BIOS & Towns OS Boot Stub Active (Embedded JIS Kanji Font)";

export interface FmTownsFirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getFmTownsFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "fmtowns-sys",
      label: "FM Towns System Boot ROM (256 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: FMTOWNS_FIRMWARE_SIZES.SYS,
      category: "bios",
    },
    {
      slotId: 1,
      key: "fmtowns-dos",
      label: "FM Towns DOS / OS ROM (512 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: FMTOWNS_FIRMWARE_SIZES.DOS,
      category: "bios",
    },
    {
      slotId: 2,
      key: "fmtowns-f20",
      label: "FM Towns 20-dot Kanji Font ROM (512 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: FMTOWNS_FIRMWARE_SIZES.F20,
      category: "extension",
    },
    {
      slotId: 3,
      key: "fmtowns-fnt",
      label: "FM Towns 16-dot Kanji Font ROM (256 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: FMTOWNS_FIRMWARE_SIZES.FNT,
      category: "extension",
    },
  ];
}

export function formatFmTownsFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): FmTownsFirmwareStatusSummary {
  const loadedKeys = FMTOWNS_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: FMTOWNS_HLE_BIOS_BADGE,
      noticeText:
        "Clean-Room HLE Towns BIOS / Towns OS IPL boot stub ($FFFC0000+) + embedded permissive JIS Kanji font run out of the box with zero proprietary ROMs. Optional local BYO fmtowns-sys, fmtowns-dos, fmtowns-f20 & fmtowns-fnt stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === FMTOWNS_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO FM Towns ROMs Loaded (${loadedKeys.length}/${FMTOWNS_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO FM Towns System, DOS, 20-dot Font, and 16-dot Font ROMs are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO FM Towns ROMs Loaded (${loadedKeys.length}/${FMTOWNS_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for remaining slots`,
    noticeText:
      "Optional local BYO FM Towns ROMs override HLE cleanly per slot while unpopulated slots continue running Clean-Room HLE Towns BIOS + embedded JIS font.",
    loadedKeys,
  };
}

export const MCD_HLE_BIOS_BADGE =
  "Clean-Room HLE Mega-CD Boot Stub Active (_CDBIOS / _CDBOOT / BRAM)";

export interface McdFirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getMcdFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "mcd-bios-jp",
      label: "Mega-CD Japan BIOS ROM (128 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: MCD_BIOS_SIZE_BYTES,
      category: "bios",
    },
    {
      slotId: 1,
      key: "mcd-bios-us",
      label: "Sega CD USA BIOS ROM (128 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: MCD_BIOS_SIZE_BYTES,
      category: "bios",
    },
    {
      slotId: 2,
      key: "mcd-bios-eu",
      label: "Mega-CD Europe BIOS ROM (128 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: MCD_BIOS_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatMcdFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): McdFirmwareStatusSummary {
  const loadedKeys = MCD_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: MCD_HLE_BIOS_BADGE,
      noticeText:
        "Clean-Room HLE Mega-CD boot stub handles IP/SP disc bootstrap, PRG-RAM/Word RAM setup, and _CDBIOS/_CDBOOT/BRAM entry points out of the box (zero proprietary BIOS shipped). Optional local BYO mcd-bios-jp / mcd-bios-us / mcd-bios-eu (128 KiB each) stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === MCD_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO Mega-CD BIOS ROMs Loaded (${loadedKeys.length}/${MCD_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO Mega-CD JP, US, and EU BIOS ROMs (128 KiB each) are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE Boot Stub.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO Mega-CD BIOS Loaded (${loadedKeys.length}/${MCD_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for other regions`,
    noticeText:
      "Optional local BYO Mega-CD BIOS images auto-select by disc region or profile while unpopulated regions continue running Clean-Room HLE Boot Stub.",
    loadedKeys,
  };
}

// ---------------------------------------------------------------------------
// Phase 20: Commodore 64 & Commodore Amiga BYO Firmware Registries
// ---------------------------------------------------------------------------

export const C64_HLE_KERNAL_BADGE =
  "Clean-Room HLE Kernal / BASIC & Embedded PETSCII Font Active";

export interface C64FirmwareStatusSummary {
  readonly mode: "hle" | "byo-partial" | "byo-all";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getC64FirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "c64-kernal",
      label: "C64 Kernal ROM (8 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: C64_FIRMWARE_SIZES.KERNAL,
      category: "bios",
    },
    {
      slotId: 1,
      key: "c64-basic",
      label: "C64 BASIC v2 ROM (8 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: C64_FIRMWARE_SIZES.BASIC,
      category: "bios",
    },
    {
      slotId: 2,
      key: "c64-chargen",
      label: "C64 Character Generator ROM (4 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: C64_FIRMWARE_SIZES.CHARGEN,
      category: "extension",
    },
    {
      slotId: 3,
      key: "c64-1541",
      label: "Commodore 1541 Drive ROM (16 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: C64_FIRMWARE_SIZES.DRIVE_1541,
      category: "bios",
    },
  ];
}

export function formatC64FirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): C64FirmwareStatusSummary {
  const loadedKeys = C64_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length === 0) {
    return {
      mode: "hle",
      badgeText: C64_HLE_KERNAL_BADGE,
      noticeText:
        "Clean-Room HLE Kernal / BASIC + embedded permissive PETSCII font run .prg, .crt, .t64, and standard .d64 software out of the box with zero proprietary ROMs. Optional local BYO c64-kernal, c64-basic, c64-chargen, and c64-1541 stay strictly in OPFS.",
      loadedKeys,
    };
  }
  if (loadedKeys.length === C64_FIRMWARE_KEYS.length) {
    return {
      mode: "byo-all",
      badgeText: `BYO C64 ROMs Loaded (${loadedKeys.length}/${C64_FIRMWARE_KEYS.length})`,
      noticeText:
        "Local BYO C64 Kernal, BASIC, Character, and 1541 Drive ROMs are active in OPFS (strictly local, never uploaded). Clear slots below to return to Clean-Room HLE Kernal / BASIC.",
      loadedKeys,
    };
  }
  return {
    mode: "byo-partial",
    badgeText: `BYO C64 ROMs Loaded (${loadedKeys.length}/${C64_FIRMWARE_KEYS.length}) · Clean-Room HLE Active for remaining slots`,
    noticeText:
      "Optional local BYO C64 ROMs override HLE cleanly per slot while unpopulated slots continue running Clean-Room HLE Kernal / BASIC & PETSCII font.",
    loadedKeys,
  };
}

export const AMIGA_HLE_KICKSTART_BADGE =
  "Clean-Room HLE Kickstart Boot Stub Active (DF0: Bootblock / Autoconfig)";

export interface AmigaFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getAmigaFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "amiga-kickstart",
      label: "Amiga Kickstart ROM (256 KiB / 512 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: AMIGA_FIRMWARE_SIZES.KICKSTART_512K,
      category: "bios",
    },
  ];
}

export function formatAmigaFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): AmigaFirmwareStatusSummary {
  const loadedKeys = AMIGA_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO Amiga Kickstart ROM Loaded (amiga-kickstart)",
      noticeText:
        "Local BYO Amiga Kickstart ROM (256 KiB or 512 KiB) is active in OPFS (strictly local, never uploaded) for full Kickstart 1.3 / 3.x OS & Workbench compatibility. Clear amiga-kickstart below to return to Clean-Room HLE Boot Stub.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: AMIGA_HLE_KICKSTART_BADGE,
    noticeText:
      "Clean-Room HLE Kickstart boot stub handles cold reset, Autoconfig RAM, and DF0: bootblock execution for open homebrew & NDOS trackloaders with zero proprietary ROMs. Optional local BYO amiga-kickstart (256 KiB / 512 KiB) stays strictly in OPFS.",
    loadedKeys,
  };
}

// ---------------------------------------------------------------------------
// Phase 21: ColecoVision, Atari 2600/7800, and Atari Lynx BYO Firmware Registries
// ---------------------------------------------------------------------------

export const COLECO_HLE_OS7_BADGE =
  "Clean-Room HLE OS7 BIOS Active ($1F61–$1FFF Vectors + Permissive 8×8 Font)";

export interface ColecoFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getColecoFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "coleco-bios",
      label: "ColecoVision OS7 BIOS ROM (8 KiB, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: COLECO_BIOS_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatColecoFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): ColecoFirmwareStatusSummary {
  const loadedKeys = COLECO_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO ColecoVision OS7 BIOS Loaded (8 KiB)",
      noticeText:
        "Local BYO ColecoVision OS7 BIOS (8 KiB) is active in OPFS (strictly local, never uploaded). Clear coleco-bios below to return to Clean-Room HLE OS7 BIOS.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: COLECO_HLE_OS7_BADGE,
    noticeText:
      "Clean-Room HLE OS7 BIOS implements documented $1F61–$1FFF VDP/font/sound/controller/timer vectors and $AA55/$55AA cartridge boot out of the box (zero proprietary BIOS shipped). Optional local 8 KiB coleco-bios stays strictly in OPFS.",
    loadedKeys,
  };
}

export const ATARI_DIRECT_BOOT_BADGE =
  "Direct Clean-Room Cartridge Boot Active (Zero BIOS Required for 2600 & 7800)";

export interface AtariFirmwareStatusSummary {
  readonly mode: "direct-boot" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getAtariFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "a7800-bios",
      label: "Atari 7800 Boot BIOS ROM (4 KiB NTSC / 16 KiB PAL, optional BYO)",
      required: false,
      hleAvailable: true,
      category: "bios",
    },
  ];
}

export function formatAtariFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): AtariFirmwareStatusSummary {
  const loadedKeys = ATARI_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO Atari 7800 BIOS Loaded (a7800-bios)",
      noticeText:
        "Local BYO Atari 7800 BIOS (4 KiB NTSC or 16 KiB PAL) is active in OPFS (strictly local, never uploaded). Clear a7800-bios below to return to direct clean-room cartridge boot.",
      loadedKeys,
    };
  }
  return {
    mode: "direct-boot",
    badgeText: ATARI_DIRECT_BOOT_BADGE,
    noticeText:
      "Both Atari 2600 (.a26/.bin) and Atari 7800 (.a78) cartridges boot directly with zero proprietary BIOS bytes shipped. Optional local BYO a7800-bios (4 KiB NTSC / 16 KiB PAL) stays strictly in OPFS.",
    loadedKeys,
  };
}

export const LYNX_HLE_BOOT_BADGE =
  "Clean-Room HLE Lynx Boot Active (Direct .lnx / .o RAM Loader · Zero Keys)";

export interface LynxFirmwareStatusSummary {
  readonly mode: "hle" | "byo";
  readonly badgeText: string;
  readonly noticeText: string;
  readonly loadedKeys: readonly string[];
}

export function getLynxFirmwareSlots(): readonly FirmwareSlotDescriptor[] {
  return [
    {
      slotId: 0,
      key: "lynx-boot",
      label: "Atari Lynx Boot ROM (512 B, optional BYO)",
      required: false,
      hleAvailable: true,
      expectedSizeBytes: LYNX_BOOT_ROM_SIZE_BYTES,
      category: "bios",
    },
  ];
}

export function formatLynxFirmwareStatus(
  installedFirmwareKeys: ReadonlySet<string>,
): LynxFirmwareStatusSummary {
  const loadedKeys = LYNX_FIRMWARE_KEYS.filter((k) => installedFirmwareKeys.has(k));
  if (loadedKeys.length > 0) {
    return {
      mode: "byo",
      badgeText: "BYO Atari Lynx Boot ROM Loaded (512 B)",
      noticeText:
        "Local BYO Atari Lynx Boot ROM (512 B) is active in OPFS (strictly local, never uploaded; zero proprietary decryption keys). Clear lynx-boot below to return to Clean-Room HLE Boot.",
      loadedKeys,
    };
  }
  return {
    mode: "hle",
    badgeText: LYNX_HLE_BOOT_BADGE,
    noticeText:
      "Clean-Room HLE Lynx Boot loads .lnx and .o/.lyx cartridge directories directly into 64 KiB RAM with exact post-boot Mikey/Suzy state (zero proprietary Boot ROMs or cryptographic keys shipped). Optional local 512 B lynx-boot stays strictly in OPFS.",
    loadedKeys,
  };
}
