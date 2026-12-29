#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Clean-room deterministic Sharp X68000 / X68030 open test image generator.

Synthesizes 6 clean-room bootable test images (`.xdf`, `.dim`, and `.hdf`) containing
100% original MC68000, MC68030 (32-bit ISA + PMMU), and MC68881/68882 FPU machine-code
programs exercising authentic Sharp X68000 / X68030 hardware registers and HLE IPL/IOCS
interfaces:

1. `x68k-video-crtc-cynthia-vicon.xdf` (1,261,568 B 2HD floppy):
   X68000 Ace/XVI MC68000 + CRTC (`$E80000`, 512x512 31 kHz + `R09` raster compare IRQ),
   GVRAM (`$C00000`: 16-color / 256-color / 65536-color RGB555I cycling + bars),
   Text VRAM (`$E00000`: 4-plane stripes), Cynthia 128 sprites (`$EB0000`) & dual BG0/BG1
   tilemaps (`$EB0800`/`$EB8000`/`$EBC000`/`$EBE000`), and Vicon priority (`$E82400-$E82600`).
2. `x68030-isa-pmmu-fpu.xdf` (1,261,568 B 2HD floppy):
   MC68030 32-bit ISA (`MULS.L` 32/64-bit, `DIVSL.L`, `EXTB.L`, `BFEXTU`, `BFINS`, `CAS.L`,
   `MOVEC` `VBR`, 32-bit base displacement `(bd32,An)`), on-chip PMMU (`CRP`, `TC`, `PFLUSHA`
   with 2-level page table translation & TLB invalidation check), and MC68881/68882 FPU
   Line-F arithmetic (`FMOVE.L`/`FMOVE.D`, `FADD.X`, `FMUL.X`, `FSQRT.X`, `FCMP.X`, `FBcc.W`),
   writing verifiable pass masks to RAM (`$00010000`) and colored pass/fail bars to GVRAM.
3. `x68k-audio-opm-mfp-dmac-adpcm.xdf` (1,261,568 B 2HD floppy):
   Yamaha YM2151 OPM (`$E90001/$E90003`: stereo FM chord + LFO + Timer A/B IRQ),
   Motorola MC68901 MFP (`$E88001..`: OPM IRQ & Timer C IRQ ISRs), Hitachi HD63450 DMAC
   Ch3 (`$E840C0..`) streaming synthesized 4-bit ADPCM audio to OKI MSM6258 (`$E92001/$E92003`)
   with i8255 PPI Port C (`$E9A005`) stereo 15.6 kHz clock/pan control and live status bars.
4. `x68k-hle-iocs-kanji-fdd.xdf` (1,261,568 B 2HD floppy):
   Boots via HLE IPL (`$002000`), exercises documented `TRAP #15` IOCS calls (`_CRTMOD`,
   `_TPALET`, `_GPALET`, `_B_COLOR`, `_B_LOCATE`, `_B_PUTC`, `_B_PRINT`, `_FNTGET` JIS Kanji
   from embedded `jis-font` CGROM, `_JOYGET`, `_MS_GETDT`, and `_B_READ`/`_B_WRITE` Drive 0
   sector round-trip verification).
5. `x68k-hle-iocs-kanji-fdd.dim` (1,261,824 B 2HD `.dim` container):
   Same clean-room HLE IPL/IOCS + JIS Kanji + FDD R/W program packaged in a valid 256-byte
   `DIFC HEADER  ` `.dim` container (media `0x00` 2HD, 154 present tracks).
6. `x68k-hle-iocs-cow-hdd.hdf` (2,097,152 B SASI/SCSI HDD image):
   Valid X68000 SASI/SCSI `.hdf` (`"X68SCSI1"` header at `0x0000`, position-independent HD IPL
   at `0x0400` loaded to `$002400`, `"X68K"` partition table at `0x0800`, pre-seeded blocks at
   LBA 32 & 48). Invokes `TRAP #15` IOCS console/Kanji/input calls and `_B_READ`/`_B_WRITE`
   against SASI Drive 0 (`$8000`) across multiple 4 KiB blocks to verify CoW HDD writes.

Uses strictly Python 3 standard library modules (zero external dependencies, 100% deterministic
across platforms). Generated images live strictly in git-ignored `local/test-suites/x68k/open/`
and must NEVER be committed to Git.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import struct
import sys
from pathlib import Path

# =============================================================================
# Sharp X68000 / X68030 Container Geometry Constants
# =============================================================================

# Standard X68000 2HD `.xdf` raw floppy geometry: 77 cyls x 2 heads x 8 secs x 1024 B
XDF_CYLINDERS = 77
XDF_HEADS = 2
XDF_TRACKS = XDF_CYLINDERS * XDF_HEADS  # 154 tracks
XDF_SECTORS_PER_TRACK = 8
XDF_SECTOR_SIZE = 1024
XDF_TRACK_BYTES = XDF_SECTORS_PER_TRACK * XDF_SECTOR_SIZE  # 8,192 B
XDF_IMAGE_SIZE = XDF_TRACKS * XDF_TRACK_BYTES  # 1,261,568 B

# Standard X68000 `.dim` container (256-byte DIFC header + 154 x 8,192 B tracks)
DIM_HEADER_SIZE = 256
DIM_MEDIA_2HD = 0x00
DIM_SIGNATURE = b"DIFC HEADER  "  # 13 bytes at offset 0xAB..0xB7
DIM_IMAGE_SIZE_2HD = DIM_HEADER_SIZE + XDF_IMAGE_SIZE  # 1,261,824 B

# Clean-room X68000 SASI/SCSI `.hdf` image (2 MiB: 8,192 x 256 B SASI sectors)
HDF_SECTOR_SIZE = 256
HDF_TOTAL_SECTORS = 8192
HDF_IMAGE_SIZE = HDF_TOTAL_SECTORS * HDF_SECTOR_SIZE  # 2,097,152 B (2 MiB)
HDF_MAGIC = b"X68SCSI1"
HDF_PART_MAGIC = b"X68K"
HDF_IPL_OFFSET = 0x0400  # Record 1 (1,024 B HD IPL loaded to $002400)
HDF_IPL_MAX_BYTES = 1024
HDF_PART_OFFSET = 0x0800  # Record 2 (Partition table)
HDF_DATA_OFFSET_A = 0x2000  # LBA 32 (256 B sectors) -> CoW block 2
HDF_DATA_OFFSET_B = 0x3000  # LBA 48 (256 B sectors) -> CoW block 3

# Boot load addresses (X68000 IPL convention)
FDD_BOOT_ORG = 0x002000
HDD_BOOT_ORG = 0x002400
BOOT_CODE_OFFSET = 0x3E  # BRA.S +$3C skips Human68k 62-byte header/BPB

# =============================================================================
# Authentic Sharp X68000 Hardware Memory-Mapped I/O Addresses
# =============================================================================

GVRAM_BASE = 0x00C00000
TVRAM_P0 = 0x00E00000
TVRAM_P1 = 0x00E20000
TVRAM_P2 = 0x00E40000
TVRAM_P3 = 0x00E60000

CRTC_BASE = 0x00E80000
CRTC_R09 = 0x00E80012  # Raster IRQ compare line
CRTC_R20 = 0x00E80028  # Memory / display mode

VICON_GPAL = 0x00E82000  # 256 x u16 GVRAM palette (GRB555I)
VICON_TPAL = 0x00E82200  # 256 x u16 Text / Sprite / BG palette (GRB555I)
VICON_R0 = 0x00E82400  # Screen color depth / size
VICON_R1 = 0x00E82500  # Layer priority
VICON_R2 = 0x00E82600  # Layer display enable / special priority

DMAC_CH3 = 0x00E840C0  # HD63450 DMAC Channel 3 (ADPCM)
DMAC_CH3_CSR = DMAC_CH3 + 0x00
DMAC_CH3_DCR = DMAC_CH3 + 0x04
DMAC_CH3_OCR = DMAC_CH3 + 0x05
DMAC_CH3_SCR = DMAC_CH3 + 0x06
DMAC_CH3_CCR = DMAC_CH3 + 0x07
DMAC_CH3_MTC = DMAC_CH3 + 0x0A
DMAC_CH3_MAR = DMAC_CH3 + 0x0C
DMAC_CH3_DAR = DMAC_CH3 + 0x14
DMAC_CH3_MFC = DMAC_CH3 + 0x29
DMAC_CH3_DFC = DMAC_CH3 + 0x31

MFP_BASE = 0x00E88000  # MC68901 MFP (odd byte addresses)
MFP_GPIP = MFP_BASE + 0x01
MFP_AER = MFP_BASE + 0x03
MFP_IERA = MFP_BASE + 0x07
MFP_IERB = MFP_BASE + 0x09
MFP_IPRA = MFP_BASE + 0x0B
MFP_IPRB = MFP_BASE + 0x0D
MFP_ISRA = MFP_BASE + 0x0F
MFP_ISRB = MFP_BASE + 0x11
MFP_IMRA = MFP_BASE + 0x13
MFP_IMRB = MFP_BASE + 0x15
MFP_VR = MFP_BASE + 0x17
MFP_TCDCR = MFP_BASE + 0x1D
MFP_TCDR = MFP_BASE + 0x23

OPM_REG = 0x00E90001  # Yamaha YM2151 register select
OPM_DATA = 0x00E90003  # Yamaha YM2151 data write / status read

ADPCM_CMD = 0x00E92001  # OKI MSM6258 command / status
ADPCM_DATA = 0x00E92003  # OKI MSM6258 4-bit ADPCM data port

PPI_PORTC = 0x00E9A005  # i8255 Port C (ADPCM clock divider & stereo pan)

CYNTHIA_SPRITES = 0x00EB0000  # 128 x 8-byte sprite attributes
CYNTHIA_BG0_X = 0x00EB0800
CYNTHIA_BG0_Y = 0x00EB0802
CYNTHIA_BG1_X = 0x00EB0804
CYNTHIA_BG1_Y = 0x00EB0806
CYNTHIA_BG_CTRL = 0x00EB0808
CYNTHIA_HTOTAL = 0x00EB080A
CYNTHIA_HDISP = 0x00EB080C
CYNTHIA_VDISP = 0x00EB080E
CYNTHIA_RES = 0x00EB0810
CYNTHIA_PCG = 0x00EB8000  # 256 x 128 B 4bpp 16x16 PCG patterns
CYNTHIA_BG0_MAP = 0x00EBC000  # 64 x 64 u16 BG0 tilemap
CYNTHIA_BG1_MAP = 0x00EBE000  # 64 x 64 u16 BG1 tilemap

# Sharp X68000 IOCS (`TRAP #15`) documented call numbers
IOCS_CRTMOD = 0x10
IOCS_TPALET = 0x13
IOCS_FNTGET = 0x19
IOCS_B_PUTC = 0x20
IOCS_B_PRINT = 0x21
IOCS_B_COLOR = 0x22
IOCS_B_LOCATE = 0x23
IOCS_JOYGET = 0x3B
IOCS_B_WRITE = 0x45
IOCS_B_READ = 0x46
IOCS_MS_GETDT = 0x74
IOCS_GPALET = 0x94

# X68000 GRB555I 16-bit palette helper
def grb555i(r: int, g: int, b: int, intensity: int = 0) -> int:
    """Encode 5-bit R, G, B (0..31) and 1-bit intensity into X68000 GRB555I."""
    return ((g & 0x1F) << 11) | ((r & 0x1F) << 6) | ((b & 0x1F) << 1) | (intensity & 1)


@dataclasses.dataclass(frozen=True)
class ImageSpec:
    """Metadata for one clean-room generated X68000 / X68030 test image."""

    filename: str
    kind: str  # "xdf" | "dim" | "hdf"
    expected_size: int
    description: str


IMAGE_SPECS: tuple[ImageSpec, ...] = (
    ImageSpec(
        filename="x68k-video-crtc-cynthia-vicon.xdf",
        kind="xdf",
        expected_size=XDF_IMAGE_SIZE,
        description=(
            "X68000 Ace/XVI MC68000 + CRTC R09 raster IRQ, 16/256/65536-color GVRAM, "
            "Text plane, 128 Cynthia sprites, BG0/BG1 & Vicon priority"
        ),
    ),
    ImageSpec(
        filename="x68030-isa-pmmu-fpu.xdf",
        kind="xdf",
        expected_size=XDF_IMAGE_SIZE,
        description=(
            "X68030 32-bit ISA (MULS.L/DIVSL.L/EXTB.L/BFEXTU/BFINS/CAS.L/VBR/bd32), "
            "PMMU (CRP/TC/PFLUSHA translation & TLB flush) & MC68881/68882 FPU"
        ),
    ),
    ImageSpec(
        filename="x68k-audio-opm-mfp-dmac-adpcm.xdf",
        kind="xdf",
        expected_size=XDF_IMAGE_SIZE,
        description=(
            "YM2151 OPM stereo FM + Timer A/B IRQ through MC68901 MFP + "
            "HD63450 DMAC Ch3 -> OKI MSM6258 ADPCM playback"
        ),
    ),
    ImageSpec(
        filename="x68k-hle-iocs-kanji-fdd.xdf",
        kind="xdf",
        expected_size=XDF_IMAGE_SIZE,
        description=(
            "Clean-room HLE IPL/IOCS (.xdf): TRAP #15 console/JIS Kanji (_FNTGET), "
            "palette/joypad/mouse queries & _B_READ/_B_WRITE FDD sector R/W"
        ),
    ),
    ImageSpec(
        filename="x68k-hle-iocs-kanji-fdd.dim",
        kind="dim",
        expected_size=DIM_IMAGE_SIZE_2HD,
        description=(
            "Clean-room HLE IPL/IOCS (.dim 256 B DIFC HEADER + 154 tracks): "
            "TRAP #15 JIS Kanji & writable FDD sector R/W"
        ),
    ),
    ImageSpec(
        filename="x68k-hle-iocs-cow-hdd.hdf",
        kind="hdf",
        expected_size=HDF_IMAGE_SIZE,
        description=(
            "Clean-room HLE IPL/IOCS (.hdf SASI/SCSI HDD): TRAP #15 JIS Kanji & "
            "multi-block _B_READ/_B_WRITE CoW HDD overlay write verification"
        ),
    ),
)

# Deterministic SHA-256 digests pinned across all 6 generated images (verified by `--verify`).
EXPECTED_SHA256: dict[str, str] = {
    "x68k-video-crtc-cynthia-vicon.xdf": "788467c7cfe8a21c3762461502181134e211cbb16c5ea623b50b760d9446c001",
    "x68030-isa-pmmu-fpu.xdf": "44dd1855a968dd17a7b726afe01dda313162edee8dcd135c2f414bc4eed8afe3",
    "x68k-audio-opm-mfp-dmac-adpcm.xdf": "11f2e9cb27a91e42f4eda30fb8e81206f2c514fe6caeb5a28d1f19662b1d86ee",
    "x68k-hle-iocs-kanji-fdd.xdf": "f9d8ac1314874f27203f9f810914652bead3bd4f92a20194f596321486a3a8a9",
    "x68k-hle-iocs-kanji-fdd.dim": "2278528745e9774bcfae364e325f440021ef7ad041bfb1f614fa505093b21407",
    "x68k-hle-iocs-cow-hdd.hdf": "109418c0407e125df0e43b8e8579036b9d6f98ab600b840a4990efb73ad4e4c8",
}


# =============================================================================
# Clean-Room Two-Pass MC68000 / MC68030 / PMMU / MC68881 Macro Assembler
# =============================================================================


class M68kAssembler:
    """Minimal clean-room big-endian two-pass MC68000/MC68030/PMMU/MC68881 assembler."""

    # Standard M68k condition codes for Bcc.W
    CC_HI = 0x2
    CC_LS = 0x3
    CC_CC = 0x4
    CC_CS = 0x5
    CC_NE = 0x6
    CC_EQ = 0x7
    CC_PL = 0xA
    CC_MI = 0xB
    CC_GE = 0xC
    CC_LT = 0xD
    CC_GT = 0xE
    CC_LE = 0xF

    # MC68881/68882 FBcc condition predicates
    FCC_EQ = 0x01
    FCC_OGT = 0x02
    FCC_OGE = 0x03
    FCC_OLT = 0x04
    FCC_OLE = 0x05
    FCC_NE = 0x0E

    # MC68020/MC68030 MOVEC control register codes
    CTRL_SFC = 0x000
    CTRL_DFC = 0x001
    CTRL_CACR = 0x002
    CTRL_USP = 0x800
    CTRL_VBR = 0x801
    CTRL_CAAR = 0x802
    CTRL_MSP = 0x803
    CTRL_ISP = 0x804

    def __init__(self, org: int) -> None:
        self.org = org & 0xFFFFFFFF
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self._rel16_fixups: list[tuple[int, int, str]] = []  # (patch_off, base_pc, label)
        self._rel8_fixups: list[tuple[int, int, str]] = []
        self._abs32_fixups: list[tuple[int, str]] = []

    @property
    def pc(self) -> int:
        return (self.org + len(self.buf)) & 0xFFFFFFFF

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate M68k label: {name}")
        self.labels[name] = self.pc

    def align_even(self) -> None:
        if len(self.buf) & 1:
            self.buf.append(0x00)

    def emit_u8(self, val: int) -> None:
        self.buf.append(val & 0xFF)

    def emit_u16(self, *vals: int) -> None:
        for v in vals:
            self.buf.extend(struct.pack(">H", v & 0xFFFF))

    def emit_u32(self, *vals: int) -> None:
        for v in vals:
            self.buf.extend(struct.pack(">I", v & 0xFFFFFFFF))

    def emit_bytes(self, data: bytes) -> None:
        self.buf.extend(data)

    def emit_cstr(self, data: bytes) -> None:
        self.buf.extend(data)
        self.buf.append(0x00)
        self.align_even()

    def _emit_rel16(self, target: str) -> None:
        base_pc = self.pc  # In M68k, disp16 is relative to extension-word PC (= opcode_pc + 2)
        patch_off = len(self.buf)
        self._rel16_fixups.append((patch_off, base_pc, target))
        self.emit_u16(0)

    def _emit_abs32(self, target: int | str) -> None:
        if isinstance(target, int):
            self.emit_u32(target)
        else:
            self._abs32_fixups.append((len(self.buf), target))
            self.emit_u32(0)

    # ---- Boot Sector Header Helper ----

    def emit_x68k_boot_header(self, volume_id: bytes = b"WASMUL68") -> None:
        """Emit valid X68000 boot header: BRA.S +$3C + clean-room Human68k 2HD BPB (62 B)."""
        assert len(self.buf) == 0, "Boot header must start at offset 0"
        vol = volume_id[:8].ljust(8, b" ")
        header = bytearray(BOOT_CODE_OFFSET)
        header[0x00] = 0x60  # BRA.S
        header[0x01] = BOOT_CODE_OFFSET - 2  # +$3C -> lands on offset $3E
        header[0x02:0x0A] = vol
        # Clean-room Human68k 2HD BPB metadata (big-endian)
        struct.pack_into(">H", header, 0x12, XDF_SECTOR_SIZE)  # 1024 B/sector
        header[0x14] = 1  # 1 sector/cluster
        header[0x15] = 2  # 2 FATs
        struct.pack_into(">H", header, 0x16, 1)  # 1 reserved sector
        struct.pack_into(">H", header, 0x18, 192)  # 192 root entries
        struct.pack_into(">H", header, 0x1A, XDF_TRACKS * XDF_SECTORS_PER_TRACK)  # 1232 sectors
        header[0x1C] = 0xFE  # X68000 2HD media descriptor
        struct.pack_into(">H", header, 0x1D, 2)  # 2 sectors/FAT
        self.emit_bytes(bytes(header))

    # ---- Core MC68000 Instructions ----

    def nop(self) -> None:
        self.emit_u16(0x4E71)

    def stop(self, sr_imm16: int) -> None:
        self.emit_u16(0x4E72, sr_imm16)

    def rte(self) -> None:
        self.emit_u16(0x4E73)

    def rts(self) -> None:
        self.emit_u16(0x4E75)

    def trap(self, vector: int) -> None:
        if not (0 <= vector <= 15):
            raise ValueError(f"TRAP vector out of range: {vector}")
        self.emit_u16(0x4E40 | vector)

    def move_sr_imm(self, imm16: int) -> None:
        """MOVE.W #imm16, SR."""
        self.emit_u16(0x46FC, imm16)

    def moveq(self, imm8: int, dn: int) -> None:
        if not (-128 <= imm8 <= 127):
            raise ValueError(f"MOVEQ immediate out of signed 8-bit range: {imm8}")
        self.emit_u16(0x7000 | ((dn & 7) << 9) | (imm8 & 0xFF))

    def move_l_imm_dn(self, imm32: int, dn: int) -> None:
        self.emit_u16(0x203C | ((dn & 7) << 9))
        self.emit_u32(imm32)

    def move_w_imm_dn(self, imm16: int, dn: int) -> None:
        self.emit_u16(0x303C | ((dn & 7) << 9), imm16)

    def move_b_imm_dn(self, imm8: int, dn: int) -> None:
        self.emit_u16(0x103C | ((dn & 7) << 9), imm8 & 0xFF)

    def movea_l_imm(self, target: int | str, an: int) -> None:
        self.emit_u16(0x207C | ((an & 7) << 9))
        self._emit_abs32(target)

    def lea_abs(self, target: int | str, an: int) -> None:
        self.emit_u16(0x41F9 | ((an & 7) << 9))
        self._emit_abs32(target)

    def lea_pc(self, target: str, an: int) -> None:
        """LEA (d16,PC), An — position-independent label address load."""
        self.emit_u16(0x41FA | ((an & 7) << 9))
        self._emit_rel16(target)

    def move_b_imm_abs(self, imm8: int, addr: int) -> None:
        self.emit_u16(0x13FC, imm8 & 0xFF)
        self.emit_u32(addr)

    def move_w_imm_abs(self, imm16: int, addr: int) -> None:
        self.emit_u16(0x33FC, imm16)
        self.emit_u32(addr)

    def move_l_imm_abs(self, imm32: int | str, addr: int) -> None:
        self.emit_u16(0x23FC)
        self._emit_abs32(imm32)
        self.emit_u32(addr)

    def move_b_dn_abs(self, dn: int, addr: int) -> None:
        self.emit_u16(0x13C0 | (dn & 7))
        self.emit_u32(addr)

    def move_w_dn_abs(self, dn: int, addr: int) -> None:
        self.emit_u16(0x33C0 | (dn & 7))
        self.emit_u32(addr)

    def move_l_dn_abs(self, dn: int, addr: int) -> None:
        self.emit_u16(0x23C0 | (dn & 7))
        self.emit_u32(addr)

    def move_l_an_abs(self, an: int, addr: int) -> None:
        """MOVE.L An, (abs32).L."""
        self.emit_u16(0x23C8 | (an & 7))
        self.emit_u32(addr)

    def move_b_abs_dn(self, addr: int, dn: int) -> None:
        self.emit_u16(0x1039 | ((dn & 7) << 9))
        self.emit_u32(addr)

    def move_w_abs_dn(self, addr: int, dn: int) -> None:
        self.emit_u16(0x3039 | ((dn & 7) << 9))
        self.emit_u32(addr)

    def move_l_abs_dn(self, addr: int, dn: int) -> None:
        self.emit_u16(0x2039 | ((dn & 7) << 9))
        self.emit_u32(addr)

    def move_b_imm_an(self, imm8: int, an: int) -> None:
        self.emit_u16(0x10BC | ((an & 7) << 9), imm8 & 0xFF)

    def move_w_imm_an_postinc(self, imm16: int, an: int) -> None:
        self.emit_u16(0x30FC | ((an & 7) << 9), imm16)

    def move_l_imm_an_postinc(self, imm32: int, an: int) -> None:
        self.emit_u16(0x20FC | ((an & 7) << 9))
        self.emit_u32(imm32)

    def move_b_imm_an_postinc(self, imm8: int, an: int) -> None:
        self.emit_u16(0x10FC | ((an & 7) << 9), imm8 & 0xFF)

    def move_b_dn_an_postinc(self, dn: int, an: int) -> None:
        self.emit_u16(0x10C0 | ((an & 7) << 9) | (dn & 7))

    def move_w_dn_an_postinc(self, dn: int, an: int) -> None:
        self.emit_u16(0x30C0 | ((an & 7) << 9) | (dn & 7))

    def move_l_dn_an_postinc(self, dn: int, an: int) -> None:
        self.emit_u16(0x20C0 | ((an & 7) << 9) | (dn & 7))

    def move_b_an_postinc_dn(self, an: int, dn: int) -> None:
        self.emit_u16(0x1018 | ((dn & 7) << 9) | (an & 7))

    def move_w_an_postinc_dn(self, an: int, dn: int) -> None:
        self.emit_u16(0x3018 | ((dn & 7) << 9) | (an & 7))

    def move_l_an_postinc_dn(self, an: int, dn: int) -> None:
        self.emit_u16(0x2018 | ((dn & 7) << 9) | (an & 7))

    def move_l_dn_an(self, dn: int, an: int) -> None:
        self.emit_u16(0x2080 | ((an & 7) << 9) | (dn & 7))

    def move_w_dn_an(self, dn: int, an: int) -> None:
        self.emit_u16(0x3080 | ((an & 7) << 9) | (dn & 7))

    def move_l_an_dn(self, an: int, dn: int) -> None:
        """MOVE.L (An), Dn."""
        self.emit_u16(0x2010 | ((dn & 7) << 9) | (an & 7))

    def move_l_dn_dn(self, src_dn: int, dst_dn: int) -> None:
        self.emit_u16(0x2000 | ((dst_dn & 7) << 9) | (src_dn & 7))

    def move_w_dn_dn(self, src_dn: int, dst_dn: int) -> None:
        self.emit_u16(0x3000 | ((dst_dn & 7) << 9) | (src_dn & 7))

    def move_b_imm_disp_an(self, imm8: int, disp16: int, an: int) -> None:
        self.emit_u16(0x117C | ((an & 7) << 9), imm8 & 0xFF, disp16 & 0xFFFF)

    def move_w_imm_disp_an(self, imm16: int, disp16: int, an: int) -> None:
        self.emit_u16(0x317C | ((an & 7) << 9), imm16, disp16 & 0xFFFF)

    def move_l_imm_disp_an(self, imm32: int, disp16: int, an: int) -> None:
        self.emit_u16(0x217C | ((an & 7) << 9))
        self.emit_u32(imm32)
        self.emit_u16(disp16 & 0xFFFF)

    def move_l_dn_disp_an(self, dn: int, disp16: int, an: int) -> None:
        self.emit_u16(0x2140 | ((an & 7) << 9) | (dn & 7), disp16 & 0xFFFF)

    def clr_l_dn(self, dn: int) -> None:
        self.emit_u16(0x4280 | (dn & 7))

    def clr_w_abs(self, addr: int) -> None:
        self.emit_u16(0x4279)
        self.emit_u32(addr)

    def clr_l_abs(self, addr: int) -> None:
        self.emit_u16(0x42B9)
        self.emit_u32(addr)

    def addq_w_dn(self, imm: int, dn: int) -> None:
        if not (1 <= imm <= 8):
            raise ValueError(f"ADDQ immediate must be 1..8: {imm}")
        self.emit_u16(0x5040 | ((imm & 7) << 9) | (dn & 7))

    def addq_l_dn(self, imm: int, dn: int) -> None:
        if not (1 <= imm <= 8):
            raise ValueError(f"ADDQ immediate must be 1..8: {imm}")
        self.emit_u16(0x5080 | ((imm & 7) << 9) | (dn & 7))

    def addq_l_an(self, imm: int, an: int) -> None:
        if not (1 <= imm <= 8):
            raise ValueError(f"ADDQ immediate must be 1..8: {imm}")
        self.emit_u16(0x5088 | ((imm & 7) << 9) | (an & 7))

    def addq_l_abs(self, imm: int, addr: int) -> None:
        if not (1 <= imm <= 8):
            raise ValueError(f"ADDQ immediate must be 1..8: {imm}")
        self.emit_u16(0x50B9 | ((imm & 7) << 9))
        self.emit_u32(addr)

    def addi_w_dn(self, imm16: int, dn: int) -> None:
        self.emit_u16(0x0640 | (dn & 7), imm16 & 0xFFFF)

    def addi_l_dn(self, imm32: int, dn: int) -> None:
        self.emit_u16(0x0680 | (dn & 7))
        self.emit_u32(imm32)

    def add_w_dn_dn(self, src: int, dst: int) -> None:
        self.emit_u16(0xD040 | ((dst & 7) << 9) | (src & 7))

    def add_l_dn_dn(self, src: int, dst: int) -> None:
        self.emit_u16(0xD080 | ((dst & 7) << 9) | (src & 7))

    def adda_l_imm(self, imm32: int, an: int) -> None:
        self.emit_u16(0xD1FC | ((an & 7) << 9))
        self.emit_u32(imm32)

    def andi_w_dn(self, imm16: int, dn: int) -> None:
        self.emit_u16(0x0240 | (dn & 7), imm16)

    def andi_l_dn(self, imm32: int, dn: int) -> None:
        self.emit_u16(0x0280 | (dn & 7))
        self.emit_u32(imm32)

    def ori_l_dn(self, imm32: int, dn: int) -> None:
        self.emit_u16(0x0080 | (dn & 7))
        self.emit_u32(imm32)

    def eori_w_abs(self, imm16: int, addr: int) -> None:
        self.emit_u16(0x0A79, imm16)
        self.emit_u32(addr)

    def cmpi_l_dn(self, imm32: int, dn: int) -> None:
        self.emit_u16(0x0C80 | (dn & 7))
        self.emit_u32(imm32)

    def cmpi_w_dn(self, imm16: int, dn: int) -> None:
        self.emit_u16(0x0C40 | (dn & 7), imm16)

    def cmp_l_dn_dn(self, src: int, dst: int) -> None:
        self.emit_u16(0xB080 | ((dst & 7) << 9) | (src & 7))

    def tst_l_dn(self, dn: int) -> None:
        self.emit_u16(0x4A80 | (dn & 7))

    def tst_w_abs(self, addr: int) -> None:
        self.emit_u16(0x4A79)
        self.emit_u32(addr)

    def btst_imm_abs(self, bit: int, addr: int) -> None:
        self.emit_u16(0x0839, bit & 0xFF)
        self.emit_u32(addr)

    def btst_imm_dn(self, bit: int, dn: int) -> None:
        self.emit_u16(0x0800 | (dn & 7), bit & 0xFF)

    def bset_imm_dn(self, bit: int, dn: int) -> None:
        self.emit_u16(0x08C0 | (dn & 7), bit & 0xFF)

    def lsl_w_imm(self, count: int, dn: int) -> None:
        if not (1 <= count <= 8):
            raise ValueError(f"Shift count must be 1..8: {count}")
        self.emit_u16(0xE148 | ((count & 7) << 9) | (dn & 7))

    def lsr_w_imm(self, count: int, dn: int) -> None:
        if not (1 <= count <= 8):
            raise ValueError(f"Shift count must be 1..8: {count}")
        self.emit_u16(0xE048 | ((count & 7) << 9) | (dn & 7))

    def lsl_l_imm(self, count: int, dn: int) -> None:
        if not (1 <= count <= 8):
            raise ValueError(f"Shift count must be 1..8: {count}")
        self.emit_u16(0xE188 | ((count & 7) << 9) | (dn & 7))

    def lsr_l_imm(self, count: int, dn: int) -> None:
        if not (1 <= count <= 8):
            raise ValueError(f"Shift count must be 1..8: {count}")
        self.emit_u16(0xE088 | ((count & 7) << 9) | (dn & 7))

    def bra_w(self, target: str) -> None:
        self.emit_u16(0x6000)
        self._emit_rel16(target)

    def bsr_w(self, target: str) -> None:
        self.emit_u16(0x6100)
        self._emit_rel16(target)

    def bcc_w(self, cc: int, target: str) -> None:
        self.emit_u16(0x6000 | ((cc & 0xF) << 8))
        self._emit_rel16(target)

    def beq_w(self, target: str) -> None:
        self.bcc_w(self.CC_EQ, target)

    def bne_w(self, target: str) -> None:
        self.bcc_w(self.CC_NE, target)

    def dbra(self, dn: int, target: str) -> None:
        self.emit_u16(0x51C8 | (dn & 7))
        self._emit_rel16(target)

    def movem_l_push(self, mask: int) -> None:
        """MOVEM.L <reglist>, -(SP)."""
        self.emit_u16(0x48E7, mask & 0xFFFF)

    def movem_l_pop(self, mask: int) -> None:
        """MOVEM.L (SP)+, <reglist>."""
        self.emit_u16(0x4CDF, mask & 0xFFFF)

    # ---- MC68020 / MC68030 32-Bit ISA Instructions ----

    def extb_l(self, dn: int) -> None:
        """EXTB.L Dn (68020/68030): sign-extend byte to 32-bit longword (0x49C0 | dn)."""
        self.emit_u16(0x49C0 | (dn & 7))

    def muls_l_32(self, src_dn: int, dl: int) -> None:
        """MULS.L Dm, Dl (32x32 -> 32-bit signed product)."""
        self.emit_u16(0x4C00 | (src_dn & 7), ((dl & 7) << 12) | 0x0800)

    def muls_l_64(self, src_dn: int, dh: int, dl: int) -> None:
        """MULS.L Dm, Dh:Dl (32x32 -> 64-bit signed product)."""
        self.emit_u16(0x4C00 | (src_dn & 7), ((dl & 7) << 12) | 0x0C00 | (dh & 7))

    def divsl_l(self, src_dn: int, dr: int, dq: int) -> None:
        """DIVSL.L Dm, Dr:Dq (32/32 -> 32-bit remainder Dr, 32-bit quotient Dq)."""
        self.emit_u16(0x4C40 | (src_dn & 7), ((dq & 7) << 12) | 0x0800 | (dr & 7))

    def bfextu_dn(self, src_dn: int, offset: int, width: int, dst_dn: int) -> None:
        """BFEXTU Dm{offset:width}, Dn (68020/68030 bitfield unsigned extract)."""
        ext = ((dst_dn & 7) << 12) | ((offset & 31) << 6) | (width & 31)
        self.emit_u16(0xE9C0 | (src_dn & 7), ext)

    def bfins_dn(self, src_dn: int, dst_dn: int, offset: int, width: int) -> None:
        """BFINS Dm, Dn{offset:width} (68020/68030 bitfield insert)."""
        ext = ((src_dn & 7) << 12) | ((offset & 31) << 6) | (width & 31)
        self.emit_u16(0xEFC0 | (dst_dn & 7), ext)

    def cas_l_abs(self, dc: int, du: int, addr: int) -> None:
        """CAS.L Dc, Du, (abs32).L (68020/68030 atomic compare-and-swap)."""
        # Size = 11 (Long) -> 0x0EC0 | 0x39 (abs.L) = 0x0EF9
        self.emit_u16(0x0EF9, ((du & 7) << 6) | (dc & 7))
        self.emit_u32(addr)

    def movec_from(self, ctrl_reg: int, dn: int, is_addr_reg: bool = False) -> None:
        """MOVEC Rc, Rn (0x4E7A)."""
        ext = ((1 if is_addr_reg else 0) << 15) | ((dn & 7) << 12) | (ctrl_reg & 0x0FFF)
        self.emit_u16(0x4E7A, ext)

    def movec_to(self, dn: int, ctrl_reg: int, is_addr_reg: bool = False) -> None:
        """MOVEC Rn, Rc (0x4E7B)."""
        ext = ((1 if is_addr_reg else 0) << 15) | ((dn & 7) << 12) | (ctrl_reg & 0x0FFF)
        self.emit_u16(0x4E7B, ext)

    def move_l_bd32_an_dn(self, bd32: int, an: int, dn: int) -> None:
        """MOVE.L (bd32, An), Dn using 68020/68030 32-bit full-format extension word (0x0170)."""
        # EA mode 6 (110), reg = An -> 0x30 | an; full ext word BS=0, IS=1, BD=32b -> 0x0170
        self.emit_u16(0x2030 | ((dn & 7) << 9) | (an & 7), 0x0170)
        self.emit_u32(bd32)

    # ---- MC68030 On-Chip PMMU Instructions (Cp-ID = 0, 0xF0xx) ----

    def pmove_to_crp_abs(self, addr: int) -> None:
        """PMOVE (abs32).L, CRP (64-bit CPU Root Pointer load)."""
        self.emit_u16(0xF039, 0x4C00)
        self.emit_u32(addr)

    def pmove_to_tc_abs(self, addr: int) -> None:
        """PMOVE (abs32).L, TC (32-bit Translation Control load)."""
        self.emit_u16(0xF039, 0x4000)
        self.emit_u32(addr)

    def pmove_from_tc_abs(self, addr: int) -> None:
        """PMOVE TC, (abs32).L (32-bit Translation Control store)."""
        self.emit_u16(0xF039, 0x4200)
        self.emit_u32(addr)

    def pflusha(self) -> None:
        """PFLUSHA — invalidate all MC68030 PMMU ATC/TLB entries."""
        self.emit_u16(0xF000, 0x2400)

    # ---- MC68881 / MC68882 FPU Line-F Instructions (Cp-ID = 1, 0xF2xx) ----

    def fmove_l_dn_fp(self, dn: int, fpn: int) -> None:
        """FMOVE.L Dn, FPn (integer long -> FP register)."""
        self.emit_u16(0xF200 | (dn & 7), 0x4000 | ((fpn & 7) << 7))

    def fmove_l_fp_dn(self, fpn: int, dn: int) -> None:
        """FMOVE.L FPn, Dn (FP register -> integer long)."""
        self.emit_u16(0xF200 | (dn & 7), 0x6000 | ((fpn & 7) << 7))

    def fmove_d_fp_abs(self, fpn: int, addr: int) -> None:
        """FMOVE.D FPn, (abs32).L (IEEE-754 double store)."""
        self.emit_u16(0xF239, 0x7400 | ((fpn & 7) << 7))
        self.emit_u32(addr)

    def fmove_d_abs_fp(self, addr: int, fpn: int) -> None:
        """FMOVE.D (abs32).L, FPn (IEEE-754 double load)."""
        self.emit_u16(0xF239, 0x5400 | ((fpn & 7) << 7))
        self.emit_u32(addr)

    def fadd_x(self, src_fp: int, dst_fp: int) -> None:
        """FADD.X FPm, FPn."""
        self.emit_u16(0xF200, ((src_fp & 7) << 10) | ((dst_fp & 7) << 7) | 0x22)

    def fmul_x(self, src_fp: int, dst_fp: int) -> None:
        """FMUL.X FPm, FPn."""
        self.emit_u16(0xF200, ((src_fp & 7) << 10) | ((dst_fp & 7) << 7) | 0x23)

    def fsqrt_x(self, src_fp: int, dst_fp: int) -> None:
        """FSQRT.X FPm, FPn."""
        self.emit_u16(0xF200, ((src_fp & 7) << 10) | ((dst_fp & 7) << 7) | 0x04)

    def fcmp_x(self, src_fp: int, dst_fp: int) -> None:
        """FCMP.X FPm, FPn."""
        self.emit_u16(0xF200, ((src_fp & 7) << 10) | ((dst_fp & 7) << 7) | 0x38)

    def fbcc_w(self, fcc: int, target: str) -> None:
        """FBcc.W <disp16> (MC68881 conditional branch)."""
        self.emit_u16(0xF280 | (fcc & 0x3F))
        self._emit_rel16(target)

    # ---- High-Level X68000 Hardware Macros ----

    def emit_init_crtc_512x512(self, r20_mode: int = 0x0015, r09_raster: int = 0x0128) -> None:
        """Program CRTC (`$E80000`) for standard 512x512 31.5 kHz progressive display."""
        regs = [
            0x005B,  # R00 H-Total
            0x0009,  # R01 H-Sync End
            0x0011,  # R02 H-Disp Start
            0x0051,  # R03 H-Disp End (512 px)
            0x0237,  # R04 V-Total
            0x0005,  # R05 V-Sync End
            0x0028,  # R06 V-Disp Start
            0x0228,  # R07 V-Disp End (512 lines)
            0x001B,  # R08 External Sync
            r09_raster,  # R09 Raster IRQ Compare
            0x0000,  # R10 Text Scroll X
            0x0000,  # R11 Text Scroll Y
            0x0000,  # R12 GP0 Scroll X
            0x0000,  # R13 GP0 Scroll Y
            0x0000,  # R14 GP1 Scroll X
            0x0000,  # R15 GP1 Scroll Y
            0x0000,  # R16 GP2 Scroll X
            0x0000,  # R17 GP2 Scroll Y
            0x0000,  # R18 GP3 Scroll X
            0x0000,  # R19 GP3 Scroll Y
            r20_mode,  # R20 Memory / Display Mode
        ]
        self.movea_l_imm(CRTC_BASE, 0)
        for val in regs:
            self.move_w_imm_an_postinc(val, 0)

    def adda_l_dn(self, dn: int, an: int) -> None:
        """ADDA.L Dn, An (0xD1C0 | (an << 9) | dn)."""
        self.emit_u16(0xD1C0 | ((an & 7) << 9) | (dn & 7))

    def emit_draw_bar_routine(self, label: str = "draw_bar") -> None:
        """Subroutine: fill 32 scanlines of GVRAM starting at row `D0.W` with pixel word `D1.W`."""
        self.label(label)
        self.movem_l_push(0xE080)  # D0, D1, D2, A0
        self.andi_l_dn(0x0000FFFF, 0)
        self.lsl_l_imm(8, 0)
        self.lsl_l_imm(2, 0)  # D0 = start_y * 1024 (512 words/line)
        self.movea_l_imm(GVRAM_BASE, 0)
        self.adda_l_dn(0, 0)
        self.move_w_imm_dn((32 * 512) - 1, 2)
        self.label(f"{label}_loop")
        self.move_w_dn_an_postinc(1, 0)
        self.dbra(2, f"{label}_loop")
        self.movem_l_pop(0x0107)  # Restore D0, D1, D2, A0
        self.rts()

    def finalize(self) -> bytes:
        for patch_off, base_pc, name in self._rel16_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined M68k label: {name}")
            delta = self.labels[name] - base_pc
            if delta < -32768 or delta > 32767:
                raise ValueError(f"16-bit relative branch to '{name}' out of range: {delta}")
            struct.pack_into(">h", self.buf, patch_off, delta)

        for patch_off, base_pc, name in self._rel8_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined M68k label: {name}")
            delta = self.labels[name] - base_pc
            if delta == 0 or delta < -128 or delta > 127:
                raise ValueError(f"8-bit relative branch to '{name}' out of range: {delta}")
            self.buf[patch_off] = delta & 0xFF

        for patch_off, name in self._abs32_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined M68k label: {name}")
            struct.pack_into(">I", self.buf, patch_off, self.labels[name])

        return bytes(self.buf)


# =============================================================================
# Clean-Room Disk Image Container Builders (`.xdf`, `.dim`, `.hdf`)
# =============================================================================


class XdfBuilder:
    """Standard Sharp X68000 2HD `.xdf` builder (77 cyls x 2 heads x 8 secs x 1024 B)."""

    def __init__(self) -> None:
        self.data = bytearray(XDF_IMAGE_SIZE)

    def write_sector(self, cyl: int, head: int, sector_r: int, payload: bytes) -> None:
        if not (0 <= cyl < XDF_CYLINDERS):
            raise ValueError(f"Cylinder out of range: {cyl}")
        if not (0 <= head < XDF_HEADS):
            raise ValueError(f"Head out of range: {head}")
        if not (1 <= sector_r <= XDF_SECTORS_PER_TRACK):
            raise ValueError(f"Sector R out of range: {sector_r}")
        if len(payload) > XDF_SECTOR_SIZE:
            raise ValueError(f"Sector payload exceeds {XDF_SECTOR_SIZE} bytes: {len(payload)}")
        track_idx = cyl * XDF_HEADS + head
        offset = track_idx * XDF_TRACK_BYTES + (sector_r - 1) * XDF_SECTOR_SIZE
        self.data[offset : offset + len(payload)] = payload

    def to_bytes(self) -> bytes:
        assert len(self.data) == XDF_IMAGE_SIZE
        return bytes(self.data)


class DimBuilder:
    """Sharp X68000 `.dim` container builder (256-byte `DIFC HEADER  ` + 2HD tracks)."""

    def __init__(self, raw_2hd: bytes, media_byte: int = DIM_MEDIA_2HD) -> None:
        if len(raw_2hd) != XDF_IMAGE_SIZE:
            raise ValueError(f"Expected 2HD payload of {XDF_IMAGE_SIZE} B, got {len(raw_2hd)}")
        self.raw_2hd = raw_2hd
        self.media_byte = media_byte & 0xFF

    def to_bytes(self) -> bytes:
        header = bytearray(DIM_HEADER_SIZE)
        header[0x00] = self.media_byte  # 0x00 = 2HD (77x2x8x1024)
        # Offsets 0x01..0x9A: track presence flags (1 = present for all 154 tracks)
        for tidx in range(XDF_TRACKS):
            header[0x01 + tidx] = 0x01
        # Offsets 0xAB..0xB7: literal 13-byte ASCII signature "DIFC HEADER  "
        header[0xAB : 0xAB + len(DIM_SIGNATURE)] = DIM_SIGNATURE
        # Offsets 0xFE..0xFF: standard DIM header word (0x0016)
        header[0xFE] = 0x00
        header[0xFF] = 0x16
        out = bytes(header) + self.raw_2hd
        assert len(out) == DIM_IMAGE_SIZE_2HD
        return out


class HdfBuilder:
    """Clean-room Sharp X68000 SASI/SCSI `.hdf` image builder (2 MiB, 256 B sectors)."""

    def __init__(self, volume_label: bytes = b"WASMULATOR-X68K-COW-HDD") -> None:
        self.data = bytearray(HDF_IMAGE_SIZE)
        # Record 0 (offset 0x0000): X68000 SASI/SCSI disk header ("X68SCSI1")
        self.data[0x00:0x08] = HDF_MAGIC
        struct.pack_into(">H", self.data, 0x08, HDF_SECTOR_SIZE)  # 256 B/sector
        struct.pack_into(">I", self.data, 0x0A, HDF_TOTAL_SECTORS)  # 8192 sectors = 2 MiB
        label = volume_label[:32].ljust(32, b" ")
        self.data[0x10:0x30] = label

        # Record 2 (offset 0x0800): X68000 "X68K" Partition Table
        self.data[HDF_PART_OFFSET : HDF_PART_OFFSET + 4] = HDF_PART_MAGIC
        struct.pack_into(">I", self.data, HDF_PART_OFFSET + 4, HDF_TOTAL_SECTORS)
        struct.pack_into(">I", self.data, HDF_PART_OFFSET + 8, 0x00000080)  # First partition LBA
        struct.pack_into(">I", self.data, HDF_PART_OFFSET + 12, HDF_TOTAL_SECTORS - 0x80)
        # Partition 0 entry at +0x10: name "Human68k", start = 0x80 (32 KiB), count = remaining
        self.data[HDF_PART_OFFSET + 0x10 : HDF_PART_OFFSET + 0x18] = b"Human68k"
        struct.pack_into(">I", self.data, HDF_PART_OFFSET + 0x18, 0x00000080)
        struct.pack_into(">I", self.data, HDF_PART_OFFSET + 0x1C, HDF_TOTAL_SECTORS - 0x80)

    def write_ipl(self, ipl_code: bytes) -> None:
        if len(ipl_code) > HDF_IPL_MAX_BYTES:
            raise ValueError(f"HD IPL exceeds {HDF_IPL_MAX_BYTES} bytes: {len(ipl_code)}")
        self.data[HDF_IPL_OFFSET : HDF_IPL_OFFSET + len(ipl_code)] = ipl_code

    def write_offset(self, byte_offset: int, payload: bytes) -> None:
        if byte_offset < 0 or byte_offset + len(payload) > HDF_IMAGE_SIZE:
            raise ValueError(f"HDF write out of bounds: {byte_offset:#x} + {len(payload)}")
        self.data[byte_offset : byte_offset + len(payload)] = payload

    def to_bytes(self) -> bytes:
        assert len(self.data) == HDF_IMAGE_SIZE
        return bytes(self.data)


# =============================================================================
# Test 1: X68000 Ace/XVI CRTC + GVRAM (16/256/65536c) + Text + 128 Sprites/BG + Vicon
# =============================================================================


def _build_image1_video_crtc_cynthia_vicon() -> bytes:
    """Build `x68k-video-crtc-cynthia-vicon.xdf`."""
    a = M68kAssembler(FDD_BOOT_ORG)
    a.emit_x68k_boot_header(b"X68K-VID")

    # Supervisor mode, IRQs masked while configuring hardware
    a.move_sr_imm(0x2700)
    a.movea_l_imm(0x0000FE00, 7)
    a.moveq(0, 7)  # D7 = video mode / IRQ verification mask

    # Clear status/counter area in Main RAM ($00010000..$0001001F)
    a.clr_l_abs(0x00010000)  # Frame / pass status
    a.clr_l_abs(0x00010010)  # R09 raster IRQ counter

    # 1) Configure CRTC for 512x512 31 kHz, R09 = scanline 296 (mid-screen raster IRQ)
    a.emit_init_crtc_512x512(r20_mode=0x0015, r09_raster=0x0128)

    # 2) Populate Vicon GVRAM palette ($E82000) & Text/Sprite/BG palette ($E82200)
    gpal = [
        grb555i(1, 2, 6),  # 0: Deep navy backdrop
        grb555i(31, 4, 4),  # 1: Crimson red
        grb555i(4, 31, 6),  # 2: Emerald green
        grb555i(6, 12, 31),  # 3: Cobalt blue
        grb555i(31, 28, 4),  # 4: Warm gold
        grb555i(4, 30, 31),  # 5: Bright cyan
        grb555i(30, 6, 30),  # 6: Magenta
        grb555i(31, 31, 31),  # 7: White
    ]
    a.movea_l_imm(VICON_GPAL, 0)
    for col in gpal:
        a.move_w_imm_an_postinc(col, 0)

    # Text palette 0..7 ($E82200) + Sprite/BG palette block 1 ($E82220..$E8223E)
    a.movea_l_imm(VICON_TPAL, 0)
    for col in gpal:
        a.move_w_imm_an_postinc(col, 0)
    a.movea_l_imm(VICON_TPAL + 0x20, 0)
    for col in gpal:
        a.move_w_imm_an_postinc(col, 0)

    # 3) Exercise GVRAM color modes: 16-color ($0015/$0000), 256-color ($0115/$0001),
    #    then settle into 65536-color direct RGB555I ($0315/$0003) with rainbow test bands!
    # Mode A: 16-color probe write/readback
    a.move_w_imm_abs(0x0015, CRTC_R20)
    a.move_w_imm_abs(0x0000, VICON_R0)
    a.move_w_imm_abs(0x0005, GVRAM_BASE)
    a.move_w_abs_dn(GVRAM_BASE, 0)
    a.andi_w_dn(0x000F, 0)
    a.cmpi_w_dn(0x0005, 0)
    a.bne_w("skip_m16")
    a.bset_imm_dn(0, 7)
    a.label("skip_m16")

    # Mode B: 256-color probe write/readback
    a.move_w_imm_abs(0x0115, CRTC_R20)
    a.move_w_imm_abs(0x0001, VICON_R0)
    a.move_w_imm_abs(0x00A5, GVRAM_BASE + 2)
    a.move_w_abs_dn(GVRAM_BASE + 2, 0)
    a.andi_w_dn(0x00FF, 0)
    a.cmpi_w_dn(0x00A5, 0)
    a.bne_w("skip_m256")
    a.bset_imm_dn(1, 7)
    a.label("skip_m256")

    # Mode C: 65536-color direct RGB555I ($0315 / Vicon R0 = $0003)
    a.move_w_imm_abs(0x0315, CRTC_R20)
    a.move_w_imm_abs(0x0003, VICON_R0)
    a.move_w_imm_abs(0x06E4, VICON_R1)  # SP > TX > GR priority
    a.move_w_imm_abs(0x007F, VICON_R2)  # Enable Sprite/BG + Text + GVRAM

    # Draw 8 colored 32-line horizontal test bands in GVRAM (rows 0..255)
    for idx, col in enumerate(gpal):
        a.move_w_imm_dn(idx * 32, 0)
        a.move_w_imm_dn(col, 1)
        a.bsr_w("draw_bar")

    # Draw complementary lower half bands (rows 256..511)
    for idx, col in enumerate(reversed(gpal)):
        a.move_w_imm_dn(256 + idx * 32, 0)
        a.move_w_imm_dn(col, 1)
        a.bsr_w("draw_bar")

    # 4) Exercise 4-plane Text VRAM ($E00000/$E20000/$E40000/$E60000): crisp diagonal/grid bars
    for p_idx, plane_base in enumerate((TVRAM_P0, TVRAM_P1, TVRAM_P2, TVRAM_P3)):
        a.movea_l_imm(plane_base + (p_idx * 16) * 128, 0)
        a.move_w_imm_dn(127, 2)  # 128 longs = 4 lines of 1024 px
        a.label(f"tv_p{p_idx}")
        a.move_l_imm_an_postinc(0xF0F00F0F if (p_idx & 1) else 0xFF00FF00, 0)
        a.dbra(2, f"tv_p{p_idx}")

    # 5) Populate Cynthia PCG patterns (#1 = solid bordered 16x16 sprite, #2 = checkered BG tile)
    a.movea_l_imm(CYNTHIA_PCG + 128, 0)  # PCG #1 (128 bytes = 32 longs)
    a.move_w_imm_dn(31, 2)
    a.label("pcg1_loop")
    a.move_l_imm_an_postinc(0x44445555, 0)
    a.dbra(2, "pcg1_loop")

    a.movea_l_imm(CYNTHIA_PCG + 256, 0)  # PCG #2 (BG0/BG1 tile)
    a.move_w_imm_dn(31, 2)
    a.label("pcg2_loop")
    a.move_l_imm_an_postinc(0x23233232, 0)
    a.dbra(2, "pcg2_loop")

    # 6) Populate all 128 Cynthia sprites ($EB0000..$EB03FF, 8 rows x 16 sprites)
    a.movea_l_imm(CYNTHIA_SPRITES, 0)
    a.moveq(0, 3)  # D3 = sprite index 0..127
    a.label("spr_loop")
    # X = ((idx & 15) * 32) + 16
    a.move_w_dn_dn(3, 0)
    a.andi_w_dn(0x000F, 0)
    a.lsl_w_imm(5, 0)
    a.addi_w_dn(16, 0)
    a.move_w_dn_an_postinc(0, 0)
    # Y = ((idx >> 4) * 32) + 32
    a.move_w_dn_dn(3, 1)
    a.lsr_w_imm(4, 1)
    a.lsl_w_imm(5, 1)
    a.addi_w_dn(32, 1)
    a.move_w_dn_an_postinc(1, 0)
    # Attr: palette block 1 (0x0100) + PCG #1 (0x0001)
    a.move_w_imm_an_postinc(0x0101, 0)
    # Priority: 3 (front of BG0/BG1)
    a.move_w_imm_an_postinc(0x0003, 0)
    a.addq_w_dn(1, 3)
    a.cmpi_w_dn(128, 3)
    a.bne_w("spr_loop")

    # 7) Populate BG0 ($EBC000) and BG1 ($EBE000) tilemaps + enable Cynthia display
    a.movea_l_imm(CYNTHIA_BG0_MAP, 0)
    a.move_w_imm_dn(255, 2)
    a.label("bg0_loop")
    a.move_w_imm_an_postinc(0x0102, 0)  # Palette 1, PCG #2
    a.dbra(2, "bg0_loop")

    a.movea_l_imm(CYNTHIA_BG1_MAP, 0)
    a.move_w_imm_dn(255, 2)
    a.label("bg1_loop")
    a.move_w_imm_an_postinc(0x4102, 0)  # H-flipped Palette 1, PCG #2
    a.dbra(2, "bg1_loop")

    a.move_w_imm_abs(0x0004, CYNTHIA_BG0_X)
    a.move_w_imm_abs(0x0002, CYNTHIA_BG0_Y)
    a.move_w_imm_abs(0x0008, CYNTHIA_BG1_X)
    a.move_w_imm_abs(0x0004, CYNTHIA_BG1_Y)
    a.move_w_imm_abs(0x0011, CYNTHIA_HTOTAL)
    a.move_w_imm_abs(0x0004, CYNTHIA_HDISP)
    a.move_w_imm_abs(0x0028, CYNTHIA_VDISP)
    a.move_w_imm_abs(0x0015, CYNTHIA_RES)
    a.move_w_imm_abs(0x0219, CYNTHIA_BG_CTRL)  # DISP ON + BG0 ($EBC000) + BG1 ($EBE000)

    # 8) Install CRTC R09 Raster Compare IRQ ISR via MC68901 MFP (GPIP6 -> vector $4E -> $0138)
    a.move_l_imm_abs("isr_r09", 0x00000138)
    a.move_b_imm_abs(0x40, MFP_VR)  # MFP vector base $40, auto EOI
    a.move_b_imm_abs(0x40, MFP_IERA)  # Enable GPIP6 (CRTC R09 raster compare IRQ)
    a.move_b_imm_abs(0x40, MFP_IMRA)  # Unmask GPIP6
    a.bset_imm_dn(2, 7)
    a.move_l_dn_abs(7, 0x00010000)  # Store bitmask (0x07 = 16c/256c/65536c+R09 ready)

    # Enable interrupts and park cleanly (waking on each R09 raster IRQ)
    a.move_sr_imm(0x2000)
    a.label("idle_loop")
    a.stop(0x2000)
    a.bra_w("idle_loop")

    # ---- R09 Raster Compare ISR ----
    a.label("isr_r09")
    a.movem_l_push(0x8000)  # Save D0
    a.addq_l_abs(1, 0x00010010)
    # Deterministic mid-screen visual raster effect: toggle Text Palette 0 low highlight & BG0 X
    a.eori_w_abs(0x0420, VICON_TPAL)
    a.move_w_abs_dn(0x00010012, 0)
    a.andi_w_dn(0x003F, 0)
    a.move_w_dn_abs(0, CYNTHIA_BG0_X)
    a.movem_l_pop(0x0001)  # Restore D0
    a.rte()

    a.emit_draw_bar_routine("draw_bar")

    code = a.finalize()
    if len(code) > XDF_SECTOR_SIZE:
        raise RuntimeError(f"Video test boot sector exceeded 1024 B: {len(code)}")

    xdf = XdfBuilder()
    xdf.write_sector(0, 0, 1, code)
    return xdf.to_bytes()


# =============================================================================
# Test 2: X68030 32-Bit ISA + On-Chip PMMU + MC68881/68882 FPU
# =============================================================================


def _build_image2_x68030_isa_pmmu_fpu() -> bytes:
    """Build `x68030-isa-pmmu-fpu.xdf`."""
    a = M68kAssembler(FDD_BOOT_ORG)
    a.emit_x68k_boot_header(b"X68030  ")

    a.move_sr_imm(0x2700)
    a.movea_l_imm(0x0000FE00, 7)

    # D7 accumulates a 9-bit pass mask (bits 0..8 -> expected 0x000001FF)
    a.moveq(0, 7)

    # ---- Check 0: MULS.L (32x32 -> 64-bit & 32-bit) ----
    # -123456 * 50000 = -6,172,800,000 = 0xFFFF_FFFE_9012_8C00
    a.move_l_imm_dn(0xFFFE1DC0, 0)  # D0 = -123456
    a.move_l_imm_dn(50000, 1)  # D1 = 50000
    a.muls_l_64(1, 2, 0)  # D2:D0 = -6,172,800,000
    a.cmpi_l_dn(0xFFFFFFFE, 2)
    a.bne_w("fail_0")
    a.cmpi_l_dn(0x90128C00, 0)
    a.bne_w("fail_0")
    a.move_l_imm_dn(1000, 3)
    a.muls_l_32(1, 3)  # D3 = 50,000,000 = 0x02FAF080
    a.cmpi_l_dn(0x02FAF080, 3)
    a.bne_w("fail_0")
    a.bset_imm_dn(0, 7)
    a.label("fail_0")

    # ---- Check 1: DIVSL.L (32/32 -> remainder + quotient) ----
    # 100,000,007 / 10,000 = quot 10,000 (0x2710), rem 7
    a.move_l_imm_dn(100_000_007, 0)
    a.move_l_imm_dn(10_000, 1)
    a.divsl_l(1, 2, 0)  # D2 = rem (7), D0 = quot (10000)
    a.cmpi_l_dn(10_000, 0)
    a.bne_w("fail_1")
    a.cmpi_l_dn(7, 2)
    a.bne_w("fail_1")
    a.bset_imm_dn(1, 7)
    a.label("fail_1")

    # ---- Check 2: EXTB.L (sign-extend byte 0x85 -> 0xFFFFFF85) ----
    a.move_l_imm_dn(0x12345685, 0)
    a.extb_l(0)
    a.cmpi_l_dn(0xFFFFFF85, 0)
    a.bne_w("fail_2")
    a.bset_imm_dn(2, 7)
    a.label("fail_2")

    # ---- Check 3: BFEXTU & BFINS ----
    a.move_l_imm_dn(0xA5C3F096, 0)
    a.bfextu_dn(0, 4, 12, 1)  # Extract bits [27:16] = 0x5C3
    a.cmpi_l_dn(0x000005C3, 1)
    a.bne_w("fail_3")
    a.move_l_imm_dn(0x00000BEE, 2)
    a.bfins_dn(2, 0, 8, 12)  # Insert 0xBEE into bits [23:12] -> 0xA5BEE096
    a.cmpi_l_dn(0xA5BEE096, 0)
    a.bne_w("fail_3")
    a.bset_imm_dn(3, 7)
    a.label("fail_3")

    # ---- Check 4: CAS.L (atomic compare-and-swap hit + miss) ----
    cas_addr = 0x00010100
    a.move_l_imm_abs(0x11223344, cas_addr)
    a.move_l_imm_dn(0x11223344, 0)
    a.move_l_imm_dn(0x55667788, 1)
    a.cas_l_abs(0, 1, cas_addr)  # Match -> swaps to 0x55667788, Z=1
    a.bne_w("fail_4")
    a.move_l_imm_dn(0xDEADBEEF, 0)
    a.move_l_imm_dn(0x99AABBCC, 1)
    a.cas_l_abs(0, 1, cas_addr)  # Mismatch -> Z=0, D0 loaded with 0x55667788
    a.beq_w("fail_4")
    a.cmpi_l_dn(0x55667788, 0)
    a.bne_w("fail_4")
    a.bset_imm_dn(4, 7)
    a.label("fail_4")

    # ---- Check 5: MOVEC VBR save / write / readback / restore ----
    a.movec_from(M68kAssembler.CTRL_VBR, 4)  # Save original VBR in D4
    a.move_l_imm_dn(0x00009000, 5)
    a.movec_to(5, M68kAssembler.CTRL_VBR)
    a.movec_from(M68kAssembler.CTRL_VBR, 6)
    a.movec_to(4, M68kAssembler.CTRL_VBR)  # Restore VBR immediately
    a.cmpi_l_dn(0x00009000, 6)
    a.bne_w("fail_5")
    a.bset_imm_dn(5, 7)
    a.label("fail_5")

    # ---- Check 6: 32-bit Base Displacement `(bd32, An)` ----
    a.move_l_imm_abs(0x30688812, 0x00018004)
    a.movea_l_imm(0x00008000, 0)
    a.move_l_bd32_an_dn(0x00010004, 0, 0)  # A0 + 0x00010004 = 0x00018004
    a.cmpi_l_dn(0x30688812, 0)
    a.bne_w("fail_6")
    a.bset_imm_dn(6, 7)
    a.label("fail_6")

    # ---- Check 7: MC68030 On-Chip PMMU (`CRP`, `TC`, `PFLUSHA`) ----
    # Build 2-level short-format page table for 24-bit bus:
    #   IS=8, TIA=4 (16 x 1 MiB at $008000), TIB=8 (256 x 4 KiB at $008100), PS=12 (4 KiB)
    #   TC = 0x80C8_4800 (E=1, PS=12, IS=8, TIA=4, TIB=8)
    a.move_l_imm_abs(0xCAFE6830, 0x00015000)  # Physical page A
    a.move_l_imm_abs(0xBEEF0030, 0x00016000)  # Physical page B

    # Level A table at $008000: entry 0 -> Level B ($008102), entries 1..15 -> 1 MiB early-term
    a.movea_l_imm(0x00008000, 0)
    a.move_l_imm_an_postinc(0x00008102, 0)  # DT=10 (valid 4-byte table at $008100)
    a.move_l_imm_dn(0x00100001, 1)  # Entry 1: $00100000 | DT=01 (page descriptor)
    a.move_w_imm_dn(14, 2)  # Entries 1..15 (15 entries)
    a.label("pmmu_l1")
    a.move_l_dn_an_postinc(1, 0)
    a.addi_l_dn(0x00100000, 1)
    a.dbra(2, "pmmu_l1")

    # Level B table at $008100: 256 identity 4 KiB page descriptors
    a.movea_l_imm(0x00008100, 0)
    a.move_l_imm_dn(0x00000001, 1)
    a.move_w_imm_dn(255, 2)
    a.label("pmmu_l2")
    a.move_l_dn_an_postinc(1, 0)
    a.addi_l_dn(0x00001000, 1)
    a.dbra(2, "pmmu_l2")

    # Map virtual page $00014000 (index 0x14 -> $008100 + 0x50) -> physical $00015000
    a.move_l_imm_abs(0x00015001, 0x00008150)

    # Prepare CRP ($00010140), TC_ON ($00010148), TC_OFF ($0001014C)
    a.move_l_imm_abs(0x7FFF0002, 0x00010140)  # CRP hi: upper limit 0x7FFF, DT=10 (4-byte table)
    a.move_l_imm_abs(0x00008000, 0x00010144)  # CRP lo: $00008000
    a.move_l_imm_abs(0x80C84800, 0x00010148)  # TC enabled
    a.clr_l_abs(0x0001014C)  # TC disabled

    a.pmove_to_crp_abs(0x00010140)
    a.pflusha()
    a.pmove_to_tc_abs(0x00010148)  # Enable PMMU!

    # Read virtual $00014000 -> must translate to physical $00015000 (0xCAFE6830)
    a.move_l_abs_dn(0x00014000, 0)
    # Remap virtual $00014000 -> physical $00016000 and flush ATC with PFLUSHA
    a.move_l_imm_abs(0x00016001, 0x00008150)
    a.pflusha()
    a.move_l_abs_dn(0x00014000, 1)  # Must now read 0xBEEF0030
    a.pmove_from_tc_abs(0x00010150)  # Save active TC readback
    a.pmove_to_tc_abs(0x0001014C)  # Disable PMMU cleanly
    a.pflusha()

    a.cmpi_l_dn(0xCAFE6830, 0)
    a.bne_w("fail_7")
    a.cmpi_l_dn(0xBEEF0030, 1)
    a.bne_w("fail_7")
    a.move_l_abs_dn(0x00010150, 2)
    a.cmpi_l_dn(0x80C84800, 2)
    a.bne_w("fail_7")
    a.bset_imm_dn(7, 7)
    a.label("fail_7")

    # ---- Check 8: MC68881/68882 FPU (`FMOVE`, `FADD`, `FMUL`, `FSQRT`, `FCMP`, `FBcc`) ----
    # Compute sqrt(3^2 + 4^2) = 5.0 and verify double store/load + FBEQ branch!
    a.moveq(3, 0)
    a.fmove_l_dn_fp(0, 0)  # FP0 = 3.0
    a.fmul_x(0, 0)  # FP0 = 9.0
    a.moveq(4, 1)
    a.fmove_l_dn_fp(1, 1)  # FP1 = 4.0
    a.fmul_x(1, 1)  # FP1 = 16.0
    a.fadd_x(1, 0)  # FP0 = 25.0
    a.fsqrt_x(0, 0)  # FP0 = 5.0
    a.fmove_d_fp_abs(0, 0x00010120)  # Store IEEE-754 double 5.0 (0x40140000_00000000)
    a.fmove_d_abs_fp(0x00010120, 2)  # Reload double into FP2
    a.moveq(5, 2)
    a.fmove_l_dn_fp(2, 3)  # FP3 = 5.0
    a.fcmp_x(3, 2)  # Compare FP2 == FP3
    a.fbcc_w(M68kAssembler.FCC_NE, "fail_8")  # Must NOT branch
    a.fcmp_x(3, 0)
    a.fbcc_w(M68kAssembler.FCC_EQ, "fpu_eq_ok")  # Must branch
    a.bra_w("fail_8")
    a.label("fpu_eq_ok")
    a.fmove_l_fp_dn(0, 3)
    a.cmpi_l_dn(5, 3)
    a.bne_w("fail_8")
    a.move_l_abs_dn(0x00010120, 4)
    a.cmpi_l_dn(0x40140000, 4)  # IEEE-754 double 5.0 high word
    a.bne_w("fail_8")
    a.bset_imm_dn(8, 7)
    a.label("fail_8")

    # Store signature + pass bitmask to RAM ($00010000/$00010004)
    a.move_l_imm_abs(0x68030001, 0x00010000)
    a.move_l_dn_abs(7, 0x00010004)

    # Render 9 visual PASS (green) / FAIL (red) bars to 512x512 16-color GVRAM
    a.emit_init_crtc_512x512(r20_mode=0x0015, r09_raster=0x0000)
    a.move_w_imm_abs(0x0000, VICON_R0)
    a.move_w_imm_abs(0x06E4, VICON_R1)
    a.move_w_imm_abs(0x0011, VICON_R2)  # GVRAM Page 0 ON
    a.move_w_imm_abs(grb555i(1, 2, 5), VICON_GPAL + 0)  # 0: Backdrop
    a.move_w_imm_abs(grb555i(31, 4, 4), VICON_GPAL + 2)  # 1: FAIL red
    a.move_w_imm_abs(grb555i(4, 31, 8), VICON_GPAL + 4)  # 2: PASS green

    a.moveq(0, 4)  # bit index 0..8
    a.label("vis_loop")
    a.move_w_dn_dn(4, 0)
    a.lsl_w_imm(5, 0)  # y = idx * 32
    a.addi_w_dn(16, 0)  # y offset = 16
    a.moveq(1, 1)  # default color = 1 (FAIL red)
    a.btst_imm_dn(0, 7)
    a.beq_w("bar_fail")
    a.moveq(2, 1)  # PASS green
    a.label("bar_fail")
    a.bsr_w("draw_bar")
    a.lsr_l_imm(1, 7)
    a.addq_w_dn(1, 4)
    a.cmpi_w_dn(9, 4)
    a.bne_w("vis_loop")

    a.label("done_030")
    a.stop(0x2700)
    a.bra_w("done_030")

    a.emit_draw_bar_routine("draw_bar")

    code = a.finalize()
    if len(code) > XDF_SECTOR_SIZE:
        raise RuntimeError(f"X68030 test boot sector exceeded 1024 B: {len(code)}")

    xdf = XdfBuilder()
    xdf.write_sector(0, 0, 1, code)
    return xdf.to_bytes()


# =============================================================================
# Test 3: YM2151 OPM FM + MC68901 MFP Timer IRQ + HD63450 Ch3 DMAC -> MSM6258 ADPCM
# =============================================================================


def _build_image3_audio_opm_mfp_dmac_adpcm() -> bytes:
    """Build `x68k-audio-opm-mfp-dmac-adpcm.xdf`."""
    a = M68kAssembler(FDD_BOOT_ORG)
    a.emit_x68k_boot_header(b"X68K-AUD")

    a.move_sr_imm(0x2700)
    a.movea_l_imm(0x0000FE00, 7)

    # Clear IRQ counters in RAM
    a.clr_l_abs(0x00010020)  # OPM Timer A/B IRQ counter
    a.clr_l_abs(0x00010024)  # MFP Timer C IRQ counter
    a.clr_l_abs(0x00010028)  # DMAC Ch3 retrigger counter

    # 1) Configure display (512x512 16-color GVRAM) for live visual status bars
    a.emit_init_crtc_512x512(r20_mode=0x0015, r09_raster=0x0000)
    a.move_w_imm_abs(0x0000, VICON_R0)
    a.move_w_imm_abs(0x06E4, VICON_R1)
    a.move_w_imm_abs(0x0011, VICON_R2)
    a.move_w_imm_abs(grb555i(1, 1, 5), VICON_GPAL + 0)
    a.move_w_imm_abs(grb555i(4, 28, 31), VICON_GPAL + 2)  # 1: Cyan (OPM)
    a.move_w_imm_abs(grb555i(6, 31, 8), VICON_GPAL + 4)  # 2: Green (MFP Timer C)
    a.move_w_imm_abs(grb555i(31, 24, 4), VICON_GPAL + 6)  # 3: Gold (ADPCM DMAC Ch3)

    # 2) Synthesize 2,048-byte deterministic 4-bit OKI ADPCM waveform at $00012000
    a.movea_l_imm(0x00012000, 0)
    a.move_w_imm_dn(511, 2)  # 512 longs = 2048 bytes (alternating positive/negative nibbles)
    a.label("adpcm_fill")
    a.move_l_imm_an_postinc(0x2332ABBA, 0)
    a.dbra(2, "adpcm_fill")

    # 3) Program Yamaha YM2151 OPM ($E90001 / $E90003) from compact register/value table
    a.lea_pc("opm_table", 1)
    a.label("opm_init_loop")
    a.move_b_an_postinc_dn(1, 0)  # D0 = reg (0xFF terminator)
    a.andi_w_dn(0x00FF, 0)
    a.cmpi_w_dn(0x00FF, 0)
    a.beq_w("opm_init_done")
    a.move_b_an_postinc_dn(1, 1)  # D1 = val
    a.bsr_w("opm_write")
    a.bra_w("opm_init_loop")
    a.label("opm_init_done")

    # 4) Install ISRs & enable MC68901 MFP for OPM IRQ (GPIP3 -> vector $43 -> $010C)
    #    and MFP Timer C (vector $45 -> $0114)
    a.move_l_imm_abs("isr_opm", 0x0000010C)
    a.move_l_imm_abs("isr_timerc", 0x00000114)
    a.move_b_imm_abs(0x40, MFP_VR)  # Vector base $40, auto EOI
    a.move_b_imm_abs(0x40, MFP_TCDR)  # Timer C reload value = 64
    a.move_b_imm_abs(0x50, MFP_TCDCR)  # Timer C prescaler /64
    a.move_b_imm_abs(0x28, MFP_IERB)  # Enable Timer C (bit 5) + GPIP3 OPM IRQ (bit 3)
    a.move_b_imm_abs(0x28, MFP_IMRB)  # Unmask Timer C + GPIP3

    # 5) Start HD63450 DMAC Ch3 -> OKI MSM6258 ADPCM stereo playback (15.625 kHz)
    a.bsr_w("start_adpcm_dma")

    # Draw 3 static label bars once before enabling IRQs
    a.move_w_imm_dn(48, 0)
    a.moveq(1, 1)  # Cyan: YM2151 OPM
    a.bsr_w("draw_bar")
    a.move_w_imm_dn(112, 0)
    a.moveq(2, 1)  # Green: MC68901 MFP Timer C
    a.bsr_w("draw_bar")
    a.move_w_imm_dn(176, 0)
    a.moveq(3, 1)  # Gold: HD63450 DMAC Ch3 -> MSM6258 ADPCM
    a.bsr_w("draw_bar")

    # Enable IRQs and loop plotting compact live progress pixels + re-triggering ADPCM DMA
    a.move_sr_imm(0x2000)
    a.label("audio_loop")
    # Plot OPM IRQ progress tick at y=88 (Cyan)
    a.move_l_abs_dn(0x00010020, 0)
    a.andi_l_dn(0x000001FF, 0)
    a.add_l_dn_dn(0, 0)
    a.movea_l_imm(GVRAM_BASE + 88 * 1024, 0)
    a.adda_l_dn(0, 0)
    a.move_w_imm_an_postinc(1, 0)

    # Plot MFP Timer C IRQ progress tick at y=152 (Green)
    a.move_l_abs_dn(0x00010024, 0)
    a.andi_l_dn(0x000001FF, 0)
    a.add_l_dn_dn(0, 0)
    a.movea_l_imm(GVRAM_BASE + 152 * 1024, 0)
    a.adda_l_dn(0, 0)
    a.move_w_imm_an_postinc(2, 0)

    # If DMAC Ch3 MTC reached 0, retrigger ADPCM DMA cleanly & plot tick at y=216 (Gold)
    a.tst_w_abs(DMAC_CH3_MTC)
    a.bne_w("audio_wait")
    a.addq_l_abs(1, 0x00010028)
    a.move_l_abs_dn(0x00010028, 0)
    a.andi_l_dn(0x000001FF, 0)
    a.add_l_dn_dn(0, 0)
    a.movea_l_imm(GVRAM_BASE + 216 * 1024, 0)
    a.adda_l_dn(0, 0)
    a.move_w_imm_an_postinc(3, 0)
    a.bsr_w("start_adpcm_dma")
    a.label("audio_wait")
    a.stop(0x2000)
    a.bra_w("audio_loop")

    # ---- Helper: opm_write (D0.B = reg, D1.B = val) ----
    a.label("opm_write")
    a.btst_imm_abs(7, OPM_DATA)
    a.bne_w("opm_write")
    a.move_b_dn_abs(0, OPM_REG)
    a.nop()
    a.move_b_dn_abs(1, OPM_DATA)
    a.rts()

    # ---- Helper: start_adpcm_dma ----
    a.label("start_adpcm_dma")
    a.move_b_imm_abs(0x01, ADPCM_CMD)  # Stop / reset MSM6258 decoder
    a.move_b_imm_abs(0x08, PPI_PORTC)  # 15.625 kHz (bits 3:2 = 10) + Stereo L+R (bits 1:0 = 00)
    a.move_b_imm_abs(0xFF, DMAC_CH3_CSR)  # Clear DMAC Ch3 status flags
    a.move_b_imm_abs(0x80, DMAC_CH3_DCR)  # Cycle steal, 8-bit device
    a.move_b_imm_abs(0x32, DMAC_CH3_OCR)  # Mem->Dev, 8-bit, external request
    a.move_b_imm_abs(0x04, DMAC_CH3_SCR)  # MAR++, DAR fixed
    a.move_w_imm_abs(0x0800, DMAC_CH3_MTC)  # 2,048 bytes
    a.move_l_imm_abs(0x00012000, DMAC_CH3_MAR)  # Source RAM buffer
    a.move_l_imm_abs(ADPCM_DATA, DMAC_CH3_DAR)  # Target MSM6258 data port ($E92003)
    a.move_b_imm_abs(0x05, DMAC_CH3_MFC)
    a.move_b_imm_abs(0x05, DMAC_CH3_DFC)
    a.move_b_imm_abs(0x80, DMAC_CH3_CCR)  # Start DMA channel 3
    a.move_b_imm_abs(0x02, ADPCM_CMD)  # Start MSM6258 ADPCM playback
    a.rts()

    # ---- ISRs ----
    a.label("isr_opm")
    a.movem_l_push(0xC000)  # Save D0, D1
    a.addq_l_abs(1, 0x00010020)
    a.moveq(0x14, 0)
    a.moveq(0x3F, 1)  # Reset Timer A/B flags + keep timers & IRQs enabled
    a.bsr_w("opm_write")
    a.movem_l_pop(0x0003)  # Restore D0, D1
    a.rte()

    a.label("isr_timerc")
    a.addq_l_abs(1, 0x00010024)
    a.rte()

    a.emit_draw_bar_routine("draw_bar")

    # ---- YM2151 OPM Register Initialization Table (reg, val pairs; 0xFF end) ----
    a.label("opm_table")
    opm_pairs = [
        # LFO + Timers A/B
        (0x18, 0xC0),  # LFRQ
        (0x19, 0x18),  # AMD
        (0x19, 0x90),  # PMD (bit 7 = 1)
        (0x1B, 0x02),  # Triangle LFO waveform, CT1/CT2 = 0
        (0x10, 0xE0),  # Timer A high
        (0x11, 0x00),  # Timer A low
        (0x12, 0xC0),  # Timer B
        (0x14, 0x3F),  # Reset flags + IRQ enable A/B + Load A/B
        # Ch0: Stereo L+R (0xC0), FB=5, Alg=4 (2-carrier FM)
        (0x20, 0xEC),
        (0x28, 0x4A),  # KC = A4 (440 Hz)
        (0x30, 0x00),  # KF = 0
        (0x40, 0x01),  # M1 MUL=1
        (0x48, 0x02),  # M2 MUL=2
        (0x50, 0x01),  # C1 MUL=1
        (0x58, 0x01),  # C2 MUL=1
        (0x60, 0x18),  # M1 TL
        (0x68, 0x1A),  # M2 TL
        (0x70, 0x08),  # C1 TL (loud)
        (0x78, 0x08),  # C2 TL (loud)
        (0x80, 0x1F),  # M1 AR=31
        (0x88, 0x1F),  # M2 AR=31
        (0x90, 0x1F),  # C1 AR=31
        (0x98, 0x1F),  # C2 AR=31
        (0xE0, 0x2F),  # M1 D1L/RR
        (0xE8, 0x2F),  # M2 D1L/RR
        (0xF0, 0x2F),  # C1 D1L/RR
        (0xF8, 0x2F),  # C2 D1L/RR
        # Ch1: Stereo L+R, Alg=7 (4 additive carriers), KC = E5
        (0x21, 0xC7),
        (0x29, 0x54),  # KC = E5 (oct 5, note 4 = E)
        (0x31, 0x00),
        (0x41, 0x01),
        (0x51, 0x02),
        (0x61, 0x10),
        (0x71, 0x14),
        (0x81, 0x1F),
        (0x91, 0x1F),
        (0xE1, 0x2F),
        (0xF1, 0x2F),
        # Key-On Ch0 (all 4 ops = 0x78) and Ch1 (M1+C1 = bits 3+4 = 0x19)
        (0x08, 0x78),
        (0x08, 0x19),
    ]
    for reg, val in opm_pairs:
        a.emit_u8(reg)
        a.emit_u8(val)
    a.emit_u8(0xFF)
    a.align_even()

    code = a.finalize()
    if len(code) > XDF_SECTOR_SIZE:
        raise RuntimeError(f"Audio test boot sector exceeded 1024 B: {len(code)}")

    xdf = XdfBuilder()
    xdf.write_sector(0, 0, 1, code)
    return xdf.to_bytes()


# =============================================================================
# Tests 4, 5, 6: Clean-Room HLE IPL/IOCS + Embedded `jis-font` + FDD / CoW HDD
# =============================================================================


def _build_iocs_payload(
    *,
    org: int,
    volume_id: bytes,
    pda_mode: int,
    sector_addr_a: int,
    sector_addr_b: int,
    expected_magic_a: int,
    written_magic_a: int,
    expected_magic_b: int,
    written_magic_b: int,
    io_len: int,
    banner_sjis: bytes,
) -> bytes:
    """Build position-independent HLE IPL/IOCS + JIS Kanji + Disk/CoW HDD R/W boot code."""
    a = M68kAssembler(org)
    a.emit_x68k_boot_header(volume_id)

    a.move_sr_imm(0x2000)
    a.movea_l_imm(0x0000FE00, 7)

    # D7 accumulates a 6-bit IOCS verification pass mask (expected 0x3F)
    a.moveq(0, 7)

    # 1) _CRTMOD ($10): set 512x512 16-color 31 kHz mode (12 = $0C)
    a.moveq(IOCS_CRTMOD, 0)
    a.moveq(0x0C, 1)
    a.trap(15)
    a.bset_imm_dn(0, 7)

    # 2) _TPALET ($13) & _GPALET ($94): program text & graphic palettes via IOCS
    a.moveq(IOCS_TPALET, 0)
    a.moveq(1, 1)
    a.move_l_imm_dn(grb555i(31, 31, 31), 2)
    a.trap(15)

    a.moveq(IOCS_TPALET, 0)
    a.moveq(3, 1)
    a.move_l_imm_dn(grb555i(4, 30, 31), 2)
    a.trap(15)

    a.move_l_imm_dn(IOCS_GPALET, 0)
    a.moveq(1, 1)
    a.move_l_imm_dn(grb555i(31, 4, 4), 2)  # GVRAM 1 = FAIL red
    a.trap(15)

    a.move_l_imm_dn(IOCS_GPALET, 0)
    a.moveq(2, 1)
    a.move_l_imm_dn(grb555i(4, 31, 8), 2)  # GVRAM 2 = PASS green
    a.trap(15)

    a.move_l_imm_dn(IOCS_GPALET, 0)
    a.moveq(3, 1)
    a.move_l_imm_dn(grb555i(31, 26, 4), 2)  # GVRAM 3 = Gold Kanji glyph
    a.trap(15)
    a.bset_imm_dn(1, 7)

    # 3) Console IOCS: _B_COLOR ($22), _B_LOCATE ($23), _B_PUTC ($20), _B_PRINT ($21)
    a.moveq(IOCS_B_COLOR, 0)
    a.moveq(3, 1)
    a.trap(15)

    a.moveq(IOCS_B_LOCATE, 0)
    a.moveq(2, 1)
    a.moveq(2, 2)
    a.trap(15)

    a.moveq(IOCS_B_PUTC, 0)
    a.moveq(ord("["), 1)
    a.trap(15)

    a.moveq(IOCS_B_PRINT, 0)
    a.lea_pc("banner_str", 1)
    a.trap(15)
    a.bset_imm_dn(2, 7)

    # 4) _FNTGET ($19): query 16x16 JIS Kanji glyph (Shift-JIS 0x8ABF = 漢) from CGROM (`jis-font`)
    a.moveq(IOCS_FNTGET, 0)
    a.move_l_imm_dn(0x00088ABF, 1)  # size=8 (16x16), Shift-JIS 0x8ABF ("漢")
    a.movea_l_imm(0x00011000, 1)  # struct _fntbuf { u16 x_dots, u16 y_dots, u8 bitmap[32] }
    a.trap(15)
    # Verify non-zero glyph rows returned by embedded jis-font CGROM & blit 16x16 bitmap to GVRAM
    a.move_l_abs_dn(0x00011008, 0)  # Bitmap bytes (rows 2..3)
    a.tst_l_dn(0)
    a.beq_w("skip_fnt")
    a.bset_imm_dn(3, 7)
    a.movea_l_imm(0x00011004, 2)  # Source 16x16 bitmap (16 x u16 rows)
    a.movea_l_imm(GVRAM_BASE + 32 * 1024 + 32 * 2, 3)  # GVRAM (x=32, y=32)
    a.moveq(15, 4)  # 16 glyph rows
    a.label("fnt_row")
    a.move_w_an_postinc_dn(2, 0)  # D0.W = 16-bit glyph row
    a.moveq(15, 5)  # 16 horizontal pixels
    a.label("fnt_col")
    a.moveq(0, 6)
    a.btst_imm_dn(15, 0)
    a.beq_w("fnt_zero")
    a.moveq(3, 6)  # Gold Kanji foreground pixel
    a.label("fnt_zero")
    a.move_w_dn_an_postinc(6, 3)
    a.lsl_w_imm(1, 0)
    a.dbra(5, "fnt_col")
    a.adda_l_imm(1024 - 32, 3)  # Advance to next GVRAM scanline
    a.dbra(4, "fnt_row")
    a.label("skip_fnt")

    # 5) Input IOCS queries: _JOYGET ($3B) P1/P2 & _MS_GETDT ($74)
    a.moveq(IOCS_JOYGET, 0)
    a.moveq(0, 1)
    a.trap(15)
    a.move_l_dn_abs(0, 0x00010030)

    a.moveq(IOCS_JOYGET, 0)
    a.moveq(1, 1)
    a.trap(15)
    a.move_l_dn_abs(0, 0x00010034)

    a.moveq(IOCS_MS_GETDT, 0)
    a.trap(15)
    a.move_l_dn_abs(0, 0x00010038)
    a.bset_imm_dn(4, 7)

    # 6) Disk / CoW HDD IOCS: _B_READ ($46) -> verify seed -> _B_WRITE ($45) -> clear -> _B_READ
    #    Block A
    a.moveq(IOCS_B_READ, 0)
    a.move_w_imm_dn(pda_mode, 1)
    a.move_l_imm_dn(sector_addr_a, 2)
    a.move_l_imm_dn(io_len, 3)
    a.movea_l_imm(0x00012000, 1)
    a.trap(15)
    a.move_l_abs_dn(0x00012000, 0)
    a.cmpi_l_dn(expected_magic_a, 0)
    a.bne_w("disk_fail")

    # Mutate sector A & write via _B_WRITE ($45)
    a.move_l_imm_abs(written_magic_a, 0x00012000)
    a.moveq(IOCS_B_WRITE, 0)
    a.move_w_imm_dn(pda_mode, 1)
    a.move_l_imm_dn(sector_addr_a, 2)
    a.move_l_imm_dn(io_len, 3)
    a.movea_l_imm(0x00012000, 1)
    a.trap(15)

    # Clear RAM buffer and read back Block A to prove persistence (FDD or CoW overlay!)
    a.clr_l_abs(0x00012000)
    a.moveq(IOCS_B_READ, 0)
    a.move_w_imm_dn(pda_mode, 1)
    a.move_l_imm_dn(sector_addr_a, 2)
    a.move_l_imm_dn(io_len, 3)
    a.movea_l_imm(0x00012000, 1)
    a.trap(15)
    a.move_l_abs_dn(0x00012000, 0)
    a.cmpi_l_dn(written_magic_a, 0)
    a.bne_w("disk_fail")

    # Block B (second track / second 4 KiB CoW block)
    a.moveq(IOCS_B_READ, 0)
    a.move_w_imm_dn(pda_mode, 1)
    a.move_l_imm_dn(sector_addr_b, 2)
    a.move_l_imm_dn(io_len, 3)
    a.movea_l_imm(0x00012800, 1)
    a.trap(15)
    a.move_l_abs_dn(0x00012800, 0)
    a.cmpi_l_dn(expected_magic_b, 0)
    a.bne_w("disk_fail")

    a.move_l_imm_abs(written_magic_b, 0x00012800)
    a.moveq(IOCS_B_WRITE, 0)
    a.move_w_imm_dn(pda_mode, 1)
    a.move_l_imm_dn(sector_addr_b, 2)
    a.move_l_imm_dn(io_len, 3)
    a.movea_l_imm(0x00012800, 1)
    a.trap(15)

    a.clr_l_abs(0x00012800)
    a.moveq(IOCS_B_READ, 0)
    a.move_w_imm_dn(pda_mode, 1)
    a.move_l_imm_dn(sector_addr_b, 2)
    a.move_l_imm_dn(io_len, 3)
    a.movea_l_imm(0x00012800, 1)
    a.trap(15)
    a.move_l_abs_dn(0x00012800, 0)
    a.cmpi_l_dn(written_magic_b, 0)
    a.bne_w("disk_fail")

    a.bset_imm_dn(5, 7)
    a.label("disk_fail")

    # Record signature & pass bitmask in RAM ($00010000 / $00010004)
    a.move_l_imm_abs(0x494F4353, 0x00010000)  # "IOCS"
    a.move_l_dn_abs(7, 0x00010004)

    # Render 6 horizontal PASS (green) / FAIL (red) bars to GVRAM (rows 96..287)
    a.moveq(0, 4)
    a.label("iocs_vis_loop")
    a.move_w_dn_dn(4, 0)
    a.lsl_w_imm(5, 0)
    a.addi_l_dn(96, 0)
    a.moveq(1, 1)  # FAIL red
    a.btst_imm_dn(0, 7)
    a.beq_w("iocs_bar_fail")
    a.moveq(2, 1)  # PASS green
    a.label("iocs_bar_fail")
    a.bsr_w("draw_bar")
    a.lsr_l_imm(1, 7)
    a.addq_w_dn(1, 4)
    a.cmpi_w_dn(6, 4)
    a.bne_w("iocs_vis_loop")

    a.label("iocs_halt")
    a.stop(0x2000)
    a.bra_w("iocs_halt")

    a.emit_draw_bar_routine("draw_bar")

    a.label("banner_str")
    a.emit_cstr(banner_sjis)

    code = a.finalize()
    if len(code) > XDF_SECTOR_SIZE:
        raise RuntimeError(f"IOCS boot code exceeded 1024 B: {len(code)}")
    return code


def _build_image4_hle_iocs_kanji_fdd_xdf() -> bytes:
    """Build `x68k-hle-iocs-kanji-fdd.xdf`."""
    # Shift-JIS banner: "X68K HLE IOCS+漢字 FDD]\r\n" (漢=8ABF, 字=8E9A)
    banner = b"X68K HLE IOCS+\x8a\xbf\x8e\x9a FDD]\r\n"
    code = _build_iocs_payload(
        org=FDD_BOOT_ORG,
        volume_id=b"X68K-FDD",
        pda_mode=0x9070,  # FDD Drive 0, 2HD
        sector_addr_a=0x03010001,  # N=3 (1024 B), Cyl=1, Head=0, Sec=1
        sector_addr_b=0x03020001,  # N=3 (1024 B), Cyl=2, Head=0, Sec=1
        expected_magic_a=0x574D554C,  # "WMUL"
        written_magic_a=0x5836384B,  # "X68K"
        expected_magic_b=0x46444432,  # "FDD2"
        written_magic_b=0x50415353,  # "PASS"
        io_len=XDF_SECTOR_SIZE,
        banner_sjis=banner,
    )
    xdf = XdfBuilder()
    xdf.write_sector(0, 0, 1, code)
    # Pre-seed Cyl 1 Head 0 Sec 1 and Cyl 2 Head 0 Sec 1 for _B_READ/_B_WRITE verification
    xdf.write_sector(1, 0, 1, b"WMUL-X68K-FDD-SECTOR-A-SEED-0001")
    xdf.write_sector(2, 0, 1, b"FDD2-X68K-FDD-SECTOR-B-SEED-0002")
    return xdf.to_bytes()


def _build_image5_hle_iocs_kanji_fdd_dim() -> bytes:
    """Build `x68k-hle-iocs-kanji-fdd.dim` (256 B DIFC HEADER + 2HD payload)."""
    return DimBuilder(_build_image4_hle_iocs_kanji_fdd_xdf(), media_byte=DIM_MEDIA_2HD).to_bytes()


def _build_image6_hle_iocs_cow_hdd_hdf() -> bytes:
    """Build `x68k-hle-iocs-cow-hdd.hdf` (2 MiB SASI/SCSI CoW HDD test image)."""
    # Shift-JIS banner: "X68K HLE IOCS+漢字 HDD]\r\n"
    banner = b"X68K HLE IOCS+\x8a\xbf\x8e\x9a HDD]\r\n"
    code = _build_iocs_payload(
        org=HDD_BOOT_ORG,
        volume_id=b"X68K-HDD",
        pda_mode=0x8000,  # SASI HDD Drive 0
        sector_addr_a=32,  # LBA 32 = byte offset 0x2000 (CoW 4 KiB block #2)
        sector_addr_b=48,  # LBA 48 = byte offset 0x3000 (CoW 4 KiB block #3)
        expected_magic_a=0x434F5748,  # "COWH"
        written_magic_a=0x434F5757,  # "COWW"
        expected_magic_b=0x434F5732,  # "COW2"
        written_magic_b=0x48444F4B,  # "HDOK"
        io_len=1024,  # 4 x 256 B SASI sectors per call
        banner_sjis=banner,
    )
    hdf = HdfBuilder()
    hdf.write_ipl(code)
    hdf.write_offset(HDF_DATA_OFFSET_A, b"COWH-X68K-SASI-COW-BLOCK-A-00001")
    hdf.write_offset(HDF_DATA_OFFSET_B, b"COW2-X68K-SASI-COW-BLOCK-B-00002")
    return hdf.to_bytes()


_BUILDERS = {
    "x68k-video-crtc-cynthia-vicon.xdf": _build_image1_video_crtc_cynthia_vicon,
    "x68030-isa-pmmu-fpu.xdf": _build_image2_x68030_isa_pmmu_fpu,
    "x68k-audio-opm-mfp-dmac-adpcm.xdf": _build_image3_audio_opm_mfp_dmac_adpcm,
    "x68k-hle-iocs-kanji-fdd.xdf": _build_image4_hle_iocs_kanji_fdd_xdf,
    "x68k-hle-iocs-kanji-fdd.dim": _build_image5_hle_iocs_kanji_fdd_dim,
    "x68k-hle-iocs-cow-hdd.hdf": _build_image6_hle_iocs_cow_hdd_hdf,
}


def generate_all_images() -> dict[str, bytes]:
    """Generate all 6 deterministic clean-room X68000 / X68030 test images."""
    return {spec.filename: _BUILDERS[spec.filename]() for spec in IMAGE_SPECS}


def compute_expected_sha256() -> dict[str, str]:
    """Compute exact SHA-256 hex digests for all 6 deterministic test images."""
    return {
        filename: hashlib.sha256(payload).hexdigest()
        for filename, payload in generate_all_images().items()
    }


def default_output_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "local" / "test-suites" / "x68k" / "open"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 6 clean-room deterministic Sharp X68000 / X68030 "
            "(.xdf, .dim, .hdf) hardware test images."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: local/test-suites/x68k/open/)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that all 6 images exist and match their deterministic SHA-256 digests",
    )
    parser.add_argument(
        "--print-sha256",
        action="store_true",
        help="Print deterministic SHA-256 digests and sizes without writing files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    images = generate_all_images()
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in images.items()}
    if EXPECTED_SHA256:
        for name, expected in EXPECTED_SHA256.items():
            if digests.get(name) != expected:
                print(
                    f"[FAIL] Internal determinism mismatch for {name}: "
                    f"expected {expected}, got {digests.get(name)}",
                    file=sys.stderr,
                )
                return 1

    target_dir = args.output_dir if args.output_dir is not None else default_output_dir()

    if args.print_sha256 and not args.verify:
        for spec in IMAGE_SPECS:
            name = spec.filename
            print(f"{name}  bytes={len(images[name])}  sha256={digests[name]}")
        return 0

    if args.verify:
        failures = 0
        for spec in IMAGE_SPECS:
            path = target_dir / spec.filename
            if not path.is_file():
                print(f"[FAIL] Missing X68k test image: {path}", file=sys.stderr)
                failures += 1
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            expected = digests[spec.filename]
            if actual != expected:
                print(
                    f"[FAIL] SHA-256 mismatch for {path}: expected {expected}, got {actual}",
                    file=sys.stderr,
                )
                failures += 1
                continue
            print(f"[ok] Verified {spec.filename} ({len(images[spec.filename])} bytes, sha256={actual})")
        return 1 if failures else 0

    target_dir.mkdir(parents=True, exist_ok=True)
    for spec in IMAGE_SPECS:
        data = images[spec.filename]
        path = target_dir / spec.filename
        path.write_bytes(data)
        print(f"[generated] {path} ({len(data)} bytes, sha256={digests[spec.filename]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
