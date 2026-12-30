// SPDX-License-Identifier: MIT
// Centralized BYO firmware slot metadata, size validation hints, and HLE/BYO status helpers
// shared by UI components and storage validation (zero proprietary ROMs shipped).

import {
  DC_BIOS_SIZE_BYTES,
  DC_FIRMWARE_KEYS,
  DC_FLASH_SIZE_BYTES,
  PC98_FIRMWARE_KEYS,
  PC98_FIRMWARE_SIZES,
  type FirmwareSlotDescriptor,
  type SystemSlug,
} from "../abi/types.js";
import {
  classifyFirmwareSlotStatus,
  getDcFirmwareSlotHint,
  getPc88FirmwareSlotHint,
  getPc98FirmwareSlotHint,
  validateDcFirmwareBytes,
  validatePc88FirmwareBytes,
  validatePc98FirmwareBytes,
} from "../storage/opfs-store.js";

export {
  classifyFirmwareSlotStatus,
  DC_BIOS_SIZE_BYTES,
  DC_FIRMWARE_KEYS,
  DC_FLASH_SIZE_BYTES,
  getDcFirmwareSlotHint,
  getPc88FirmwareSlotHint,
  getPc98FirmwareSlotHint,
  PC98_FIRMWARE_KEYS,
  PC98_FIRMWARE_SIZES,
  validateDcFirmwareBytes,
  validatePc88FirmwareBytes,
  validatePc98FirmwareBytes,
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
