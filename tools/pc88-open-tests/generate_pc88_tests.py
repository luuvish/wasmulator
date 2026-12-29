#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Clean-room deterministic NEC PC-8801 open hardware test disk (`.d88`) generator.

Synthesizes 5 valid 2D `.d88` IPL-bootable floppy disk images (688-byte header,
40 cylinders x 2 heads x 16 sectors x 256 bytes = 348,848 bytes each) containing
100% original clean-room Z80 machine code exercising real NEC PC-8801 hardware
ports and behaviors implemented by `crates/systems/sys-pc88`:

1. `pc88-ipl-crtc-kanji.d88`:
   HLE Disk IPL boot, uPD3301 CRTC 80x25 text/attributes (`$50/$51`), uPD8257
   DMAC (`$60-$68`), and JIS Kanji ROM Level 1 (`$E8-$EB`) & Level 2 (`$EC-$EF`)
   rendering via embedded `wasmulator-jis-font` into planar GVRAM/TVRAM.
2. `pc88-gvram-alu-palette.d88`:
   V2 640x200 3-plane planar GVRAM (`$5C-$5F`), Hardware ALU (`$32/$34/$35`:
   SET/RESET/XOR/color-compare/3-plane VRAM-to-VRAM latch transfer & plane copy),
   8-of-512 analog RGB333 palette (`$54-$5B`), and live input-reactive status bar.
3. `pc88-opn-opna-sound.d88`:
   YM2203 OPN (`$44/$45`: 3 FM + 3 SSG + Timer A/B IRQ) and YM2608 OPNA
   (`$46/$47`: 6 FM + 6-ch procedural Rhythm + 256 KiB ADPCM-B DRAM write/play)
   with live visual progress pattern and OPN/OPNA hardware auto-detection.
4. `pc88-fdd-subcpu-rw.d88`:
   Main <-> Sub-CPU `i8255` PPI (`$FC-$FF`) command handshake (`0x14`, `0x07`,
   `0x02`, `0x01`, `0x06`, `0x03`) reading/writing sectors on Drive 1 `.d88`
   via uPD765A and drawing visual verification bars from the read-back bytes.
5. `pc88-vrtc-input-timing.d88`:
   VRTC (`$40` bit 5) frame sync high/low edge counters, 600 Hz Timer IM 2 IRQ,
   full 12x8 keyboard matrix scan (`$00-$0B`), and OPN SSG joypad (`$0E/$0F`) +
   Bus Mouse strobe (`$40` bit 6) visualized live in planar GVRAM.

Uses strictly Python 3 standard library modules (zero external dependencies,
100% deterministic across platforms). Generated `.d88` binaries are written on
demand into git-ignored `local/test-suites/pc88/open-tests/` and must NEVER be
committed to Git.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import struct
import sys
from pathlib import Path

# Standard 2D `.d88` container geometry matching `crates/chips/fdc-disk/src/d88.rs`.
D88_HEADER_SIZE = 688
D88_MAX_TRACKS = 164
D88_SECTOR_HEADER_SIZE = 16
D88_MEDIA_2D = 0x00
D88_CYLINDERS_2D = 40
D88_HEADS_2D = 2
D88_TRACKS_2D = D88_CYLINDERS_2D * D88_HEADS_2D  # 80 tracks
D88_SECTORS_PER_TRACK = 16
D88_SECTOR_SIZE = 256
D88_SECTOR_SIZE_CODE = 1  # 128 << 1 = 256
D88_DENSITY_MFM = 0x00
D88_FILLER_BYTE = 0xE5
D88_TRACK_BYTES = D88_SECTORS_PER_TRACK * (D88_SECTOR_HEADER_SIZE + D88_SECTOR_SIZE)  # 4352
D88_IMAGE_SIZE_2D = D88_HEADER_SIZE + D88_TRACKS_2D * D88_TRACK_BYTES  # 348,848 bytes

# Main <-> Sub i8255 PPI Port C handshake masks (`crates/systems/sys-pc88/src/sub_cpu.rs`).
PPI_OUT_DAV = 0x10
PPI_OUT_RFD = 0x20
PPI_OUT_DAC = 0x40
PPI_OUT_ATN = 0x80
PPI_IN_DAV = 0x01
PPI_IN_RFD = 0x02
PPI_IN_DAC = 0x04
PPI_IN_ATN = 0x08

# Canonical Stage 2 execution address and stack pointer (safely below $C000 GVRAM/TVRAM window).
IPL_ORG = 0xC000
STAGE2_ORG = 0x9000
STACK_TOP = 0xBFE0


@dataclasses.dataclass(frozen=True)
class DiskSpec:
    """Metadata for one clean-room generated PC-8801 `.d88` test disk."""

    filename: str
    disk_name: str
    description: str


DISK_SPECS: tuple[DiskSpec, ...] = (
    DiskSpec(
        filename="pc88-ipl-crtc-kanji.d88",
        disk_name="PC88-CRTC-KANJI",
        description="HLE IPL boot, uPD3301 CRTC 80x25 text/attrs & JIS Kanji L1/L2 ($E8-$EF)",
    ),
    DiskSpec(
        filename="pc88-gvram-alu-palette.d88",
        disk_name="PC88-GVRAM-ALU",
        description="V2 640x200 3-plane GVRAM, Hardware ALU ($32-$35) & 512-color palette ($54-$5B)",
    ),
    DiskSpec(
        filename="pc88-opn-opna-sound.d88",
        disk_name="PC88-OPN-OPNA",
        description="YM2203 OPN ($44/$45) & YM2608 OPNA ($46/$47) FM/SSG/Rhythm/ADPCM-B + progress bar",
    ),
    DiskSpec(
        filename="pc88-fdd-subcpu-rw.d88",
        disk_name="PC88-FDD-SUBCPU",
        description="Dual-Z80 i8255 PPI ($FC-$FF) + uPD765A .d88 sector read/write verification",
    ),
    DiskSpec(
        filename="pc88-vrtc-input-timing.d88",
        disk_name="PC88-VRTC-INPUT",
        description="VRTC ($40 bit 5) sync, 600 Hz IRQ, 12x8 keyboard ($00-$0B) & OPN joypad visualizer",
    ),
)

# Deterministic SHA-256 checksums for all 5 generated 2D `.d88` images (verified by `--verify`).
EXPECTED_SHA256: dict[str, str] = {
    "pc88-ipl-crtc-kanji.d88": "c091f2f92bc2a6ab28b54bec0e6fb4319b79bca692144102674681b7d5a86d25",
    "pc88-gvram-alu-palette.d88": "01dc6b8b73b748716362df00f8e9faccb805ca84770227c3c75dcfbb9cce7bbc",
    "pc88-opn-opna-sound.d88": "b64c48428f7cae02678649eda8fb88f54559831385614c81ecd036450486da7a",
    "pc88-fdd-subcpu-rw.d88": "ce5c233a5bed940622da7dc32f23dcaaf68f52e653d81c63c4c328e5d6832f41",
    "pc88-vrtc-input-timing.d88": "c29f876617fe876da33712fd816545ab8519029e7f6b9994d1a28644367d27c8",
}


def pc88_jis_to_rom_addr(jis: int) -> tuple[bool, int]:
    """Map a 16-bit JIS X 0208 code to PC-8801 Kanji ROM `(level2, base_word_addr)`.

    Exact mirror of `crates/chips/jis-font/src/rom_map.rs::pc88_jis_to_rom_addr`.
    """
    hi = (jis >> 8) & 0xFF
    lo = jis & 0xFF
    if hi == 0x00:
        return False, lo << 3
    if hi == 0x01:
        return False, 0x0800 | (lo << 2)
    if lo < 0x20 or lo > 0x7F:
        raise ValueError(f"Invalid JIS low byte: {jis:#06x}")
    lo_hi = (lo >> 5) & 0x03
    lo_lo = (lo & 0x1F) << 4
    if 0x20 <= hi <= 0x27:
        return False, (lo_hi << 12) | ((hi & 0x07) << 9) | lo_lo
    if 0x30 <= hi <= 0x4F:
        return False, (lo_hi << 14) | ((hi & 0x1F) << 9) | lo_lo
    if 0x50 <= hi <= 0x6F:
        h5 = (((hi >> 5) & 0x01) << 4) | (hi & 0x0F)
        return True, (lo_hi << 14) | (h5 << 9) | lo_lo
    if 0x70 <= hi <= 0x77:
        return True, (lo_hi << 12) | ((hi & 0x07) << 9) | lo_lo
    raise ValueError(f"Unsupported JIS code: {jis:#06x}")


class Z80Assembler:
    """Minimal clean-room two-pass Z80 macro assembler for deterministic test payloads."""

    def __init__(self, org: int) -> None:
        self.org = org & 0xFFFF
        self.buf = bytearray()
        self.labels: dict[str, int] = {}
        self._abs16_fixups: list[tuple[int, str, int]] = []
        self._rel8_fixups: list[tuple[int, str]] = []

    @property
    def pc(self) -> int:
        return (self.org + len(self.buf)) & 0xFFFF

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = self.pc

    def emit(self, *vals: int) -> None:
        for v in vals:
            self.buf.append(v & 0xFF)

    def emit_u16(self, val: int) -> None:
        self.buf.append(val & 0xFF)
        self.buf.append((val >> 8) & 0xFF)

    def emit_ref16(self, target: int | str, offset: int = 0) -> None:
        if isinstance(target, int):
            self.emit_u16((target + offset) & 0xFFFF)
        else:
            self._abs16_fixups.append((len(self.buf), target, offset))
            self.emit_u16(0)

    def emit_rel8(self, target: str) -> None:
        self._rel8_fixups.append((len(self.buf), target))
        self.emit(0)

    def emit_bytes(self, data: bytes) -> None:
        self.buf.extend(data)

    def emit_ascii(self, text: str) -> None:
        self.buf.extend(text.encode("ascii"))

    # ---- Z80 Instructions ----

    def nop(self) -> None:
        self.emit(0x00)

    def di(self) -> None:
        self.emit(0xF3)

    def ei(self) -> None:
        self.emit(0xFB)

    def halt(self) -> None:
        self.emit(0x76)

    def ret(self) -> None:
        self.emit(0xC9)

    def reti(self) -> None:
        self.emit(0xED, 0x4D)

    def im2(self) -> None:
        self.emit(0xED, 0x5E)

    def ld_i_a(self) -> None:
        self.emit(0xED, 0x47)

    def ld_a(self, n: int) -> None:
        self.emit(0x3E, n)

    def ld_b(self, n: int) -> None:
        self.emit(0x06, n)

    def ld_c(self, n: int) -> None:
        self.emit(0x0E, n)

    def ld_d(self, n: int) -> None:
        self.emit(0x16, n)

    def ld_e(self, n: int) -> None:
        self.emit(0x1E, n)

    def ld_h(self, n: int) -> None:
        self.emit(0x26, n)

    def ld_l(self, n: int) -> None:
        self.emit(0x2E, n)

    def ld_sp(self, nn: int | str) -> None:
        self.emit(0x31)
        self.emit_ref16(nn)

    def ld_bc(self, nn: int | str) -> None:
        self.emit(0x01)
        self.emit_ref16(nn)

    def ld_de(self, nn: int | str) -> None:
        self.emit(0x11)
        self.emit_ref16(nn)

    def ld_hl(self, nn: int | str, offset: int = 0) -> None:
        self.emit(0x21)
        self.emit_ref16(nn, offset)

    def ld_mem_a(self, nn: int | str) -> None:
        self.emit(0x32)
        self.emit_ref16(nn)

    def ld_a_mem(self, nn: int | str) -> None:
        self.emit(0x3A)
        self.emit_ref16(nn)

    def ld_a_hl_ind(self) -> None:
        self.emit(0x7E)

    def ld_hl_ind_a(self) -> None:
        self.emit(0x77)

    def ld_hl_ind_n(self, n: int) -> None:
        self.emit(0x36, n)

    def ld_a_de_ind(self) -> None:
        self.emit(0x1A)

    def ld_de_ind_a(self) -> None:
        self.emit(0x12)

    def ld_a_b(self) -> None:
        self.emit(0x78)

    def ld_a_c(self) -> None:
        self.emit(0x79)

    def ld_a_d(self) -> None:
        self.emit(0x7A)

    def ld_a_e(self) -> None:
        self.emit(0x7B)

    def ld_a_h(self) -> None:
        self.emit(0x7C)

    def ld_a_l(self) -> None:
        self.emit(0x7D)

    def ld_b_a(self) -> None:
        self.emit(0x47)

    def ld_c_a(self) -> None:
        self.emit(0x4F)

    def ld_d_a(self) -> None:
        self.emit(0x57)

    def ld_e_a(self) -> None:
        self.emit(0x5F)

    def ld_h_a(self) -> None:
        self.emit(0x67)

    def ld_l_a(self) -> None:
        self.emit(0x6F)

    def inc_a(self) -> None:
        self.emit(0x3C)

    def dec_a(self) -> None:
        self.emit(0x3D)

    def inc_b(self) -> None:
        self.emit(0x04)

    def dec_b(self) -> None:
        self.emit(0x05)

    def inc_c(self) -> None:
        self.emit(0x0C)

    def dec_c(self) -> None:
        self.emit(0x0D)

    def inc_d(self) -> None:
        self.emit(0x14)

    def inc_e(self) -> None:
        self.emit(0x1C)

    def inc_hl(self) -> None:
        self.emit(0x23)

    def dec_hl(self) -> None:
        self.emit(0x2B)

    def inc_de(self) -> None:
        self.emit(0x13)

    def inc_bc(self) -> None:
        self.emit(0x03)

    def dec_bc(self) -> None:
        self.emit(0x0B)

    def inc_hl_ind(self) -> None:
        self.emit(0x34)

    def add_a_n(self, n: int) -> None:
        self.emit(0xC6, n)

    def add_a_a(self) -> None:
        self.emit(0x87)

    def add_hl_de(self) -> None:
        self.emit(0x19)

    def add_hl_bc(self) -> None:
        self.emit(0x09)

    def and_n(self, n: int) -> None:
        self.emit(0xE6, n)

    def or_n(self, n: int) -> None:
        self.emit(0xF6, n)

    def or_a(self) -> None:
        self.emit(0xB7)

    def or_b(self) -> None:
        self.emit(0xB0)

    def or_c(self) -> None:
        self.emit(0xB1)

    def xor_a(self) -> None:
        self.emit(0xAF)

    def xor_n(self, n: int) -> None:
        self.emit(0xEE, n)

    def cp_n(self, n: int) -> None:
        self.emit(0xFE, n)

    def cp_hl_ind(self) -> None:
        self.emit(0xBE)

    def cpl(self) -> None:
        self.emit(0x2F)

    def rlca(self) -> None:
        self.emit(0x07)

    def rrca(self) -> None:
        self.emit(0x0F)

    def push_af(self) -> None:
        self.emit(0xF5)

    def pop_af(self) -> None:
        self.emit(0xF1)

    def push_bc(self) -> None:
        self.emit(0xC5)

    def pop_bc(self) -> None:
        self.emit(0xC1)

    def push_de(self) -> None:
        self.emit(0xD5)

    def pop_de(self) -> None:
        self.emit(0xD1)

    def push_hl(self) -> None:
        self.emit(0xE5)

    def pop_hl(self) -> None:
        self.emit(0xE1)

    def ex_de_hl(self) -> None:
        self.emit(0xEB)

    def ldir(self) -> None:
        self.emit(0xED, 0xB0)

    def out_n_a(self, port: int) -> None:
        self.emit(0xD3, port)

    def in_a_n(self, port: int) -> None:
        self.emit(0xDB, port)

    def in_a_c(self) -> None:
        self.emit(0xED, 0x78)

    def jp(self, target: int | str) -> None:
        self.emit(0xC3)
        self.emit_ref16(target)

    def jp_z(self, target: int | str) -> None:
        self.emit(0xCA)
        self.emit_ref16(target)

    def jp_nz(self, target: int | str) -> None:
        self.emit(0xC2)
        self.emit_ref16(target)

    def jp_c(self, target: int | str) -> None:
        self.emit(0xDA)
        self.emit_ref16(target)

    def jp_nc(self, target: int | str) -> None:
        self.emit(0xD2)
        self.emit_ref16(target)

    def call(self, target: int | str) -> None:
        self.emit(0xCD)
        self.emit_ref16(target)

    def djnz(self, target: str) -> None:
        self.emit(0x10)
        self.emit_rel8(target)

    def jr(self, target: str) -> None:
        self.emit(0x18)
        self.emit_rel8(target)

    def jr_nz(self, target: str) -> None:
        self.emit(0x20)
        self.emit_rel8(target)

    def jr_z(self, target: str) -> None:
        self.emit(0x28)
        self.emit_rel8(target)

    # ---- High-level PC-8801 Hardware Macros ----

    def out_const(self, port: int, val: int) -> None:
        self.ld_a(val)
        self.out_n_a(port)

    def set_analog_palette(self, index: int, r: int, g: int, b: int) -> None:
        """Program analog RGB333 palette slot `0..=7` via ports `$54..=$5B`."""
        port = 0x54 + (index & 7)
        self.out_const(port, ((r & 7) << 3) | (b & 7))
        self.out_const(port, 0x40 | (g & 7))

    def opn0(self, reg: int, val: int) -> None:
        """Write YM2203/YM2608 Port 0 register (`$44/$45`)."""
        self.out_const(0x44, reg)
        self.out_const(0x45, val)

    def opn1(self, reg: int, val: int) -> None:
        """Write YM2608 OPNA Port 1 register (`$46/$47`)."""
        self.out_const(0x46, reg)
        self.out_const(0x47, val)

    def emit_ppi_helpers(self, prefix: str = "ppi") -> None:
        """Emit authentic PC-8801 Main <-> Sub-CPU i8255 PPI (`$FC..=$FF`, ctrl=$91) helpers."""
        # send_cmd: A = command byte (ATN $0F -> wait Sub.RFD=1 -> clear ATN $0E -> send via $FD)
        self.label(f"{prefix}_send_cmd")
        self.push_af()
        self.out_const(0xFF, 0x0F)  # ATN = 1
        self.label(f"{prefix}_c_wait_rfd")
        self.in_a_n(0xFE)
        self.and_n(PPI_IN_RFD)
        self.jr_z(f"{prefix}_c_wait_rfd")
        self.out_const(0xFF, 0x0E)  # ATN = 0 (latched across ATN=0 -> DAV=1)
        self.pop_af()
        # Fall through directly into send_data

        # send_data: A = parameter / payload byte (Port B $FD, DAV $09/$08)
        self.label(f"{prefix}_send_data")
        self.push_af()
        self.label(f"{prefix}_d_wait_rfd")
        self.in_a_n(0xFE)
        self.and_n(PPI_IN_RFD)
        self.jr_z(f"{prefix}_d_wait_rfd")
        self.pop_af()
        self.out_n_a(0xFD)  # Port B ($FD)
        self.out_const(0xFF, 0x09)  # DAV = 1
        self.label(f"{prefix}_d_wait_dac1")
        self.in_a_n(0xFE)
        self.and_n(PPI_IN_DAC)
        self.jr_z(f"{prefix}_d_wait_dac1")
        self.out_const(0xFF, 0x08)  # DAV = 0
        self.label(f"{prefix}_d_wait_dac0")
        self.in_a_n(0xFE)
        self.and_n(PPI_IN_DAC)
        self.jr_nz(f"{prefix}_d_wait_dac0")
        self.ret()

        # recv_byte: returns Sub-CPU byte in A (Port A $FC, RFD $0B/$0A, DAC $0D/$0C)
        self.label(f"{prefix}_recv_byte")
        self.out_const(0xFF, 0x0B)  # RFD = 1
        self.label(f"{prefix}_r_wait_dav_hi")
        self.in_a_n(0xFE)
        self.and_n(PPI_IN_DAV)
        self.jr_z(f"{prefix}_r_wait_dav_hi")
        self.out_const(0xFF, 0x0A)  # RFD = 0
        self.in_a_n(0xFC)  # Port A ($FC)
        self.push_af()
        self.out_const(0xFF, 0x0D)  # DAC = 1
        self.label(f"{prefix}_r_wait_dav_lo")
        self.in_a_n(0xFE)
        self.and_n(PPI_IN_DAV)
        self.jr_nz(f"{prefix}_r_wait_dav_lo")
        self.out_const(0xFF, 0x0C)  # DAC = 0
        self.pop_af()
        self.ret()

    def emit_install_im2_vector(self, table_hi: int, vector: int, target_label: str) -> None:
        """Store 16-bit ISR address into IM 2 vector table at `(table_hi << 8) | vector`."""
        vec_addr = ((table_hi & 0xFF) << 8) | (vector & 0xFE)
        self.ld_hl(target_label)
        self.ld_a_l()
        self.ld_mem_a(vec_addr)
        self.ld_a_h()
        self.ld_mem_a(vec_addr + 1)

    def emit_clear_tvram_routine(self, label: str = "clear_tvram") -> None:
        """Emit routine initializing all 25 TVRAM rows (`$F3C8..`) to spaces + white attrs."""
        self.label(label)
        self.ld_hl(0xF3C8)
        self.ld_c(25)
        self.label(f"{label}_row")
        self.ld_b(80)
        self.label(f"{label}_sp")
        self.ld_hl_ind_n(0x20)
        self.inc_hl()
        self.djnz(f"{label}_sp")
        # Pairs 0..19: authentic uPD3301 end-of-line sentinel col 0x80, white (0xE8)
        self.ld_b(20)
        self.label(f"{label}_attr")
        self.ld_hl_ind_n(0x80)
        self.inc_hl()
        self.ld_hl_ind_n(0xE8)
        self.inc_hl()
        self.djnz(f"{label}_attr")
        self.dec_c()
        self.jr_nz(f"{label}_row")
        self.ret()

    def finalize(self) -> bytes:
        for pos, name, offset in self._abs16_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined Z80 label: {name}")
            addr = (self.labels[name] + offset) & 0xFFFF
            self.buf[pos] = addr & 0xFF
            self.buf[pos + 1] = (addr >> 8) & 0xFF

        for pos, name in self._rel8_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined Z80 label: {name}")
            next_pc = (self.org + pos + 1) & 0xFFFF
            delta = self.labels[name] - next_pc
            if delta < -128 or delta > 127:
                raise ValueError(f"Relative branch to '{name}' out of range: {delta}")
            self.buf[pos] = delta & 0xFF

        return bytes(self.buf)


class D88Builder:
    """Clean-room 2D `.d88` container builder matching `crates/chips/fdc-disk/src/d88.rs`."""

    def __init__(self, disk_name: str, write_protected: bool = False) -> None:
        raw_name = disk_name.encode("ascii")[:17]
        self.name = raw_name.ljust(17, b"\x00")
        self.write_protected = write_protected
        # 80 formatted 2D tracks (40 cyls x 2 heads), each with 16 x 256-byte sectors.
        self.tracks: list[list[bytearray]] = [
            [bytearray([D88_FILLER_BYTE] * D88_SECTOR_SIZE) for _ in range(D88_SECTORS_PER_TRACK)]
            for _ in range(D88_TRACKS_2D)
        ]

    def write_sector(self, track: int, sector_r: int, payload: bytes) -> None:
        if not (0 <= track < D88_TRACKS_2D):
            raise ValueError(f"Track index out of range: {track}")
        if not (1 <= sector_r <= D88_SECTORS_PER_TRACK):
            raise ValueError(f"Sector number R out of range: {sector_r}")
        if len(payload) > D88_SECTOR_SIZE:
            raise ValueError(f"Sector payload exceeds 256 bytes: {len(payload)}")
        buf = bytearray(D88_SECTOR_SIZE)
        buf[: len(payload)] = payload
        self.tracks[track][sector_r - 1] = buf

    def write_stage2(self, stage2: bytes) -> int:
        """Write Stage 2 payload onto Track 0, Head 0 starting at Sector 2; return sector count."""
        sector_count = max(1, (len(stage2) + D88_SECTOR_SIZE - 1) // D88_SECTOR_SIZE)
        if 1 + sector_count > D88_SECTORS_PER_TRACK:
            raise ValueError(f"Stage 2 payload exceeds Track 0 capacity: {len(stage2)} bytes")
        for idx in range(sector_count):
            chunk = stage2[idx * D88_SECTOR_SIZE : (idx + 1) * D88_SECTOR_SIZE]
            self.write_sector(0, 2 + idx, chunk)
        return sector_count

    def to_bytes(self) -> bytes:
        out = bytearray()
        # 1. 688-byte `.d88` header
        out.extend(self.name)  # $00..$10 (17 B)
        out.extend(b"\x00" * 9)  # $11..$19 reserved (9 B)
        out.append(0x10 if self.write_protected else 0x00)  # $1A write protect
        out.append(D88_MEDIA_2D)  # $1B media type (2D = 0x00)
        out.extend(struct.pack("<I", D88_IMAGE_SIZE_2D))  # $1C..$1F total size

        cursor = D88_HEADER_SIZE
        for tidx in range(D88_MAX_TRACKS):
            if tidx < D88_TRACKS_2D:
                out.extend(struct.pack("<I", cursor))
                cursor += D88_TRACK_BYTES
            else:
                out.extend(struct.pack("<I", 0))

        assert len(out) == D88_HEADER_SIZE

        # 2. 80 formatted tracks x 16 sectors (16-byte header + 256-byte data each)
        for tidx in range(D88_TRACKS_2D):
            cyl = tidx // 2
            head = tidx & 1
            for s_idx, sec_data in enumerate(self.tracks[tidx]):
                r_num = s_idx + 1
                out.extend(
                    struct.pack(
                        "<BBBBHBBB5sH",
                        cyl,
                        head,
                        r_num,
                        D88_SECTOR_SIZE_CODE,
                        D88_SECTORS_PER_TRACK,
                        D88_DENSITY_MFM,
                        0x00,  # deleted = false
                        0x00,  # status = OK
                        b"\x00\x00\x00\x00\x00",
                        D88_SECTOR_SIZE,
                    )
                )
                out.extend(sec_data)

        assert len(out) == D88_IMAGE_SIZE_2D
        return bytes(out)


def build_ipl_loader(stage2_sectors: int) -> bytes:
    """Build Sector 1 (Track 0, Head 0, Sector 1) clean-room Z80 IPL loaded at `$C000`.

    Uses the real Main <-> Sub-CPU `i8255` PPI (`$FC..=$FF`) handshake (`0x02` Read Data +
    `0x03` Send Data) to stream `stage2_sectors` sectors (starting at Track 0 Sector 2)
    into Main RAM `$9000` and transfer execution there with `SP = $BFE0`.
    """
    a = Z80Assembler(IPL_ORG)
    a.di()
    a.ld_sp(STACK_TOP)
    a.out_const(0xFF, 0x91)  # Authentic PC-8801 Mode 0: A in ($FC), B out ($FD), C_hi out, C_lo in
    a.jp("ipl_main")

    a.emit_ppi_helpers("ipl_ppi")

    a.label("ipl_main")
    # Command 0x02 (Read Data): sectors, drive=0, track=0, sector=2
    a.ld_a(0x02)
    a.call("ipl_ppi_send_cmd")
    a.ld_a(stage2_sectors)
    a.call("ipl_ppi_send_data")
    a.ld_a(0x00)
    a.call("ipl_ppi_send_data")
    a.ld_a(0x00)
    a.call("ipl_ppi_send_data")
    a.ld_a(0x02)
    a.call("ipl_ppi_send_data")

    # Command 0x03 (Send Data): stream stage2_sectors * 256 bytes into $9000
    a.ld_a(0x03)
    a.call("ipl_ppi_send_cmd")
    a.ld_hl(STAGE2_ORG)
    a.ld_bc(stage2_sectors * D88_SECTOR_SIZE)
    a.label("ipl_recv_loop")
    a.call("ipl_ppi_recv_byte")
    a.ld_hl_ind_a()
    a.inc_hl()
    a.dec_bc()
    a.ld_a_c()
    a.or_b()
    a.jr_nz("ipl_recv_loop")

    a.jp(STAGE2_ORG)
    raw = a.finalize()
    if len(raw) > D88_SECTOR_SIZE:
        raise RuntimeError(f"IPL loader exceeded 256 bytes: {len(raw)}")
    return raw


def _build_disk1_ipl_crtc_kanji() -> bytes:
    """Disk 1: HLE IPL boot, uPD3301 CRTC 80x25 text/attrs & JIS Kanji L1/L2 ($E8-$EF)."""
    a = Z80Assembler(STAGE2_ORG)
    a.di()
    a.ld_sp(STACK_TOP)

    # Program uPD8257 DMAC Channel 2 (CRTC text refresh from $F3C8)
    a.out_const(0x68, 0x00)  # Reset high/low flip-flop
    a.out_const(0x64, 0xC8)  # Ch2 addr lo
    a.out_const(0x64, 0xF3)  # Ch2 addr hi ($F3C8)
    a.out_const(0x65, 0xB7)  # Ch2 count lo
    a.out_const(0x65, 0x4B)  # Ch2 count hi
    a.out_const(0x68, 0x84)  # Auto-load + Ch2 enabled

    # Program uPD3301 CRTC: Reset + 5 params (80 cols, 25 rows, 16 lines/row, color attrs)
    a.out_const(0x51, 0x00)
    a.out_const(0x50, 78)  # 78 + 2 = 80 cols
    a.out_const(0x50, 24)  # 24 + 1 = 25 rows
    a.out_const(0x50, 15)  # 15 + 1 = 16 lines/row
    a.out_const(0x50, 0x00)
    a.out_const(0x50, 0x33)  # Color attr mode (bit 5) + 20 attr pairs/row (19 + 1)
    a.out_const(0x51, 0x20)  # Start Display
    a.out_const(0x51, 0x81)  # Load Cursor Position (visible)
    a.out_const(0x50, 2)  # X = 2
    a.out_const(0x50, 12)  # Y = 12

    # Enable 80-col color text + 200-line color GVRAM + V2 analog palette; keep Text + GVRAM visible
    a.out_const(0x30, 0x01)
    a.out_const(0x31, 0x19)
    a.out_const(0x32, 0xA0)  # Analog palette ON (bit 5) + Sound INT4 masked (bit 7), TVRAM at $F000..$FFFF
    a.out_const(0x5F, 0x00)  # Main RAM / TVRAM bank
    a.out_const(0x53, 0x00)  # Enable Text + B/R/G planes

    # Analog RGB333 palette
    a.set_analog_palette(0, 0, 0, 2)  # Deep navy background
    a.set_analog_palette(1, 1, 3, 7)  # Azure
    a.set_analog_palette(4, 1, 6, 2)  # Emerald
    a.set_analog_palette(5, 1, 7, 7)  # Bright Cyan (JIS Level 1)
    a.set_analog_palette(6, 7, 6, 1)  # Warm Gold (JIS Level 2)
    a.set_analog_palette(7, 7, 7, 7)  # Crisp White

    # Initialize TVRAM rows to spaces + default white attributes
    a.call("clear_tvram")

    # Copy Row 0 title text & Cyan attribute (authentic uPD3301: col 0x80 applies across 0..80)
    a.ld_hl("str_title")
    a.ld_de(0xF3C8 + 2)
    a.ld_bc(46)
    a.ldir()
    a.ld_hl(0xF3C8 + 80)
    a.ld_hl_ind_n(0x80)
    a.inc_hl()
    a.ld_hl_ind_n(0xA8)  # Color 5 (Cyan) | color-attr bit 3

    # Copy Row 2 CRTC attribute showcase text
    a.ld_hl("str_attrs")
    a.ld_de(0xF3C8 + 2 * 120 + 2)
    a.ld_bc(52)
    a.ldir()
    # Program authentic uPD3301 "up to col_k" attribute pairs on Row 2 (zero upperline leak!):
    a.ld_hl("row2_attrs")
    a.ld_de(0xF3C8 + 2 * 120 + 80)
    a.ld_bc(22)
    a.ldir()

    # Copy Row 4 Kanji section labels
    a.ld_hl("str_kanji")
    a.ld_de(0xF3C8 + 4 * 120 + 2)
    a.ld_bc(58)
    a.ldir()

    # Blit 4 JIS Level 1 Kanji glyphs ($E8..$EB) into GVRAM using Hardware ALU (Color 5 Cyan)
    a.out_const(0x32, 0xE0)  # Analog palette (bit 5) + ALU mode (bit 6) + Sound INT4 masked (bit 7)
    a.out_const(0x34, 0x05)  # Nibble-split ALU1: B=SET, R=RESET, G=SET -> Color 5 Cyan
    a.out_const(0x35, 0x80)  # GAM=1 (ALU GVRAM mapped), GD=0 CPU write
    a.ld_c(0x00)  # L1 checksum accumulator
    for idx, jis in enumerate((0x467C, 0x4B5C, 0x386C, 0x3441)):  # 日 本 語 漢
        lvl2, base_addr = pc88_jis_to_rom_addr(jis)
        assert not lvl2
        a.ld_de(base_addr)
        a.ld_hl(0xC000 + 64 * 80 + 4 + idx * 4)
        a.call("blit_kanji_l1")
    a.ld_a_c()
    a.ld_mem_a(0xB001)  # KANJI_L1_CHECKSUM

    # Blit 4 JIS Level 2 Kanji glyphs ($EC..$EF) into GVRAM using Hardware ALU (Color 6 Gold)
    a.out_const(0x34, 0x06)  # Nibble-split ALU1: B=RESET, R=SET, G=SET -> Color 6 Gold
    a.ld_c(0x00)  # L2 checksum accumulator
    for idx, jis in enumerate((0x5021, 0x5022, 0x6021, 0x7021)):  # 弌 丐 怺 熙
        lvl2, base_addr = pc88_jis_to_rom_addr(jis)
        assert lvl2
        a.ld_de(base_addr)
        a.ld_hl(0xC000 + 64 * 80 + 36 + idx * 4)
        a.call("blit_kanji_l2")
    a.ld_a_c()
    a.ld_mem_a(0xB002)  # KANJI_L2_CHECKSUM

    # Draw decorative underline rule across GVRAM row 92 (Color 7 White)
    a.out_const(0x34, 0x07)
    a.ld_hl(0xC000 + 92 * 80 + 2)
    a.ld_b(76)
    a.label("rule_loop")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.inc_hl()
    a.djnz("rule_loop")

    # Restore Main RAM + TVRAM at $C000..$FFFF
    a.out_const(0x35, 0x00)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)

    # Mark Disk 1 ready signature ($B000 = 0x81)
    a.ld_a(0x81)
    a.ld_mem_a(0xB000)

    # Setup IM 2 VRTC ISR at $B200 (vector 0x02)
    a.im2()
    a.ld_a(0xB2)
    a.ld_i_a()
    a.emit_install_im2_vector(0xB2, 0x02, "isr_vrtc")
    a.out_const(0xE4, 0x00)
    a.out_const(0xE6, 0x02)  # VRTC IRQ only
    a.ei()

    # Main loop: update TVRAM heartbeat character every VRTC frame
    a.label("main_loop")
    a.halt()
    a.ld_a_mem(0xB003)
    a.and_n(0x07)
    a.add_a_n(ord("0"))
    a.ld_mem_a(0xF3C8 + 12 * 120 + 4)
    a.jp("main_loop")

    # ---- ISRs & Subroutines ----
    a.label("isr_vrtc")
    a.push_af()
    a.push_hl()
    a.ld_hl(0xB003)
    a.inc_hl_ind()
    a.pop_hl()
    a.pop_af()
    a.ei()
    a.reti()

    a.emit_clear_tvram_routine("clear_tvram")

    # blit_kanji_l1: DE = base ROM word addr, HL = GVRAM dst, C = checksum OR accum
    a.label("blit_kanji_l1")
    a.ld_b(16)
    a.label("l1_row")
    a.ld_a_e()
    a.out_n_a(0xE8)
    a.ld_a_d()
    a.out_n_a(0xE9)
    a.out_const(0xEA, 0x00)
    a.in_a_n(0xE9)
    a.ld_hl_ind_a()
    a.or_c()
    a.ld_c_a()
    a.inc_hl()
    a.in_a_n(0xE8)
    a.ld_hl_ind_a()
    a.or_c()
    a.ld_c_a()
    a.inc_de()
    a.push_de()
    a.ld_de(79)
    a.add_hl_de()
    a.pop_de()
    a.djnz("l1_row")
    a.ret()

    # blit_kanji_l2: DE = base ROM word addr, HL = GVRAM dst, C = checksum OR accum
    a.label("blit_kanji_l2")
    a.ld_b(16)
    a.label("l2_row")
    a.ld_a_e()
    a.out_n_a(0xEC)
    a.ld_a_d()
    a.out_n_a(0xED)
    a.out_const(0xEE, 0x00)
    a.in_a_n(0xED)
    a.ld_hl_ind_a()
    a.or_c()
    a.ld_c_a()
    a.inc_hl()
    a.in_a_n(0xEC)
    a.ld_hl_ind_a()
    a.or_c()
    a.ld_c_a()
    a.inc_de()
    a.push_de()
    a.ld_de(79)
    a.add_hl_de()
    a.pop_de()
    a.djnz("l2_row")
    a.ret()

    # ---- String & Attribute Tables ----
    a.label("str_title")
    a.emit_ascii("PC-8801 CRTC 80x25 + JIS KANJI L1/L2 OPEN TEST")
    a.label("str_attrs")
    a.emit_bytes(b"ATTRS: NORMAL   REVERSE  UNDERLINE UPPERLINE \xff\xaa\x55\xff   ")
    a.label("row2_attrs")
    a.emit_bytes(
        bytes(
            [
                18,
                0xC8,  # Cols 0..18: Yellow
                18,
                0x00,  # Cols 0..18: Normal
                25,
                0x04,  # Cols 18..25: Reverse ("REVERSE")
                27,
                0x00,  # Cols 25..27: Normal
                36,
                0x20,  # Cols 27..36: Underline ("UNDERLINE")
                37,
                0x00,  # Col 36: Normal
                46,
                0x10,  # Cols 37..46: Upperline ("UPPERLINE")
                47,
                0x00,  # Col 46: Normal
                51,
                0x98,  # Cols 47..51: Semigraphics Green
                51,
                0x00,  # Cols 47..51: Normal deco
                0x80,
                0xE8,  # Cols 51..80: White (clears semigraphics)
            ]
        )
    )
    a.label("str_kanji")
    a.emit_ascii("KANJI L1 ($E8-$EB): [CYAN]      KANJI L2 ($EC-$EF): [GOLD]")

    stage2 = a.finalize()
    d88 = D88Builder(DISK_SPECS[0].disk_name)
    sectors = d88.write_stage2(stage2)
    d88.write_sector(0, 1, build_ipl_loader(sectors))
    return d88.to_bytes()


def _build_disk2_gvram_alu_palette() -> bytes:
    """Disk 2: V2 640x200 3-plane GVRAM, Hardware ALU ($32-$35) & 512-color palette ($54-$5B)."""
    a = Z80Assembler(STAGE2_ORG)
    a.di()
    a.ld_sp(STACK_TOP)

    # Configure V2 640x200 8-of-512 analog RGB palette; hide text overlay for pure GVRAM test
    a.out_const(0x30, 0x01)
    a.out_const(0x31, 0x19)
    a.out_const(0x32, 0xA0)  # Analog RGB333 palette ON (bit 5) + Sound INT4 masked (bit 7)
    a.out_const(0x53, 0x01)  # Mask text layer so GVRAM/ALU patterns render cleanly

    # Program custom 8-of-512 analog RGB333 palette ($54..=$5B)
    palette = (
        (0, 0, 1),  # 0: Midnight indigo
        (1, 2, 7),  # 1: Cobalt blue
        (7, 1, 2),  # 2: Crimson red
        (6, 2, 7),  # 3: Orchid magenta
        (1, 6, 2),  # 4: Emerald green
        (1, 6, 7),  # 5: Electric cyan
        (7, 6, 1),  # 6: Solar amber
        (7, 7, 6),  # 7: Warm ivory
    )
    for idx, (r, g, b) in enumerate(palette):
        a.set_analog_palette(idx, r, g, b)

    # 1. Direct planar GVRAM ($5C=Blue, $5D=Red, $5E=Green): draw 8 vertical color bars (y = 0..48)
    # Each color bar is 10 bytes (80 px) wide across 80 bytes/row.
    for plane_port, bit_mask in ((0x5C, 0x01), (0x5D, 0x02), (0x5E, 0x04)):
        a.out_const(plane_port, 0x00)
        a.ld_hl(0xC000)
        a.ld_c(48)
        row_lbl = f"p_{plane_port:02x}_row"
        a.label(row_lbl)
        for color_idx in range(8):
            fill_byte = 0xFF if (color_idx & bit_mask) else 0x00
            a.ld_a(fill_byte)
            a.ld_b(10)
            bar_lbl = f"p_{plane_port:02x}_c{color_idx}"
            a.label(bar_lbl)
            a.ld_hl_ind_a()
            a.inc_hl()
            a.djnz(bar_lbl)
        a.dec_c()
        a.jr_nz(row_lbl)

    # 2. Hardware ALU mode ($32 = $E0: Analog palette + ALU expanded GVRAM + Sound INT4 masked)
    a.out_const(0x32, 0xE0)

    # 2a. ALU SET (Color 5 Cyan: nibble-split B=SET(01), R=RESET(00), G=SET(01) -> $34 = 0x05) on y = 56..72
    a.out_const(0x34, 0x05)
    a.out_const(0x35, 0x80)  # GAM=1 (ALU GVRAM mapped), GD=0 CPU write
    a.ld_hl(0xC000 + 56 * 80)
    a.ld_bc(16 * 80)
    a.label("alu_set_loop")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.inc_hl()
    a.dec_bc()
    a.ld_a_c()
    a.or_b()
    a.jr_nz("alu_set_loop")

    # 2b. ALU Color-Compare readback against Color 5 ($35 = 0x85: GAM=1 + color 5) -> latches 3 planes, returns 0xFF
    a.out_const(0x35, 0x85)
    a.ld_a_mem(0xC000 + 56 * 80)
    a.ld_mem_a(0xB001)  # Expected 0xFF

    # 2c. Verify GAM=0 ($35 = 0x00) unmaps ALU GVRAM cleanly back to Main RAM even while $32 bit 6 == 1
    a.out_const(0x35, 0x00)
    a.ld_a(0xFF)
    a.ld_mem_a(0xC000 + 56 * 80)  # writes to Main RAM
    a.ld_a_mem(0xC000 + 56 * 80)
    a.ld_mem_a(0xB002)  # Expected 0xFF from Main RAM (not GVRAM)

    # 2d. ALU 3-Plane VRAM-to-VRAM Latch Copy (GAM=1, GD=1 -> $35 = 0x90) onto y = 80..96
    a.out_const(0x35, 0x85)  # Re-latch Color 5 row
    a.ld_a_mem(0xC000 + 56 * 80)
    a.out_const(0x35, 0x90)
    a.ld_hl(0xC000 + 80 * 80)
    a.ld_bc(16 * 80)
    a.label("alu_copy_loop")
    a.ld_hl_ind_a()
    a.inc_hl()
    a.dec_bc()
    a.ld_a_c()
    a.or_b()
    a.jr_nz("alu_copy_loop")

    # 2e. ALU XOR checkerboard (nibble-split $34 = 0x70: B=XOR, R=XOR, G=XOR) on y = 104..128
    # First paint solid Color 2 (Red: nibble-split $34 = 0x02), then XOR 0xAA / 0x55 -> Red/Cyan alternating!
    a.out_const(0x35, 0x80)
    a.out_const(0x34, 0x02)
    a.ld_hl(0xC000 + 104 * 80)
    a.ld_bc(24 * 80)
    a.label("alu_red_fill")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.inc_hl()
    a.dec_bc()
    a.ld_a_c()
    a.or_b()
    a.jr_nz("alu_red_fill")

    a.out_const(0x34, 0x70)  # Nibble-split XOR all 3 planes
    a.ld_hl(0xC000 + 104 * 80)
    a.ld_c(24)
    a.label("alu_xor_row")
    a.ld_a_c()
    a.and_n(0x01)
    a.jr_z("alu_xor_even")
    a.ld_a(0xAA)
    a.jr("alu_xor_go")
    a.label("alu_xor_even")
    a.ld_a(0x55)
    a.label("alu_xor_go")
    a.ld_b(80)
    a.label("alu_xor_col")
    a.ld_hl_ind_a()
    a.inc_hl()
    a.djnz("alu_xor_col")
    a.dec_c()
    a.jr_nz("alu_xor_row")

    # 2f. ALU RESET cutout ($34 = 0x00) inside y = 84..92 cols 20..60
    a.out_const(0x34, 0x00)
    a.ld_hl(0xC000 + 84 * 80 + 20)
    a.ld_c(8)
    a.label("alu_rst_row")
    a.ld_b(40)
    a.label("alu_rst_col")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.inc_hl()
    a.djnz("alu_rst_col")
    a.ld_de(40)
    a.add_hl_de()
    a.dec_c()
    a.jr_nz("alu_rst_row")

    # 2g. ALU GD=2 cross-plane transfer (Blue latch -> Red plane) on y = 136..152
    a.out_const(0x35, 0x85)  # GAM=1: Latch Color 5 row ($C000 + 56*80) -> Blue=0xFF
    a.ld_a_mem(0xC000 + 56 * 80)
    a.out_const(0x35, 0xA0)  # GAM=1, GD=2: write latch[0] (Blue=0xFF) into Plane 1 (Red)
    a.ld_hl(0xC000 + 136 * 80)
    a.ld_bc(16 * 80)
    a.label("alu_gd2_loop")
    a.ld_hl_ind_a()
    a.inc_hl()
    a.dec_bc()
    a.ld_a_c()
    a.or_b()
    a.jr_nz("alu_gd2_loop")

    # Restore Main RAM at $C000..$FFFF
    a.out_const(0x35, 0x00)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)

    # Mark Disk 2 ready magic ($B000 = 0x82)
    a.ld_a(0x82)
    a.ld_mem_a(0xB000)

    # Setup IM 2 VRTC ISR at $B200 (vector 0x02)
    a.im2()
    a.ld_a(0xB2)
    a.ld_i_a()
    a.emit_install_im2_vector(0xB2, 0x02, "isr_vrtc")
    a.out_const(0xE4, 0x00)
    a.out_const(0xE6, 0x02)
    a.ei()

    # Main per-frame loop: animate analog Palette 6 & 7 and reflect live keyboard/joypad/mouse
    # inputs in a clean 8-row GVRAM indicator bar (y = 168..176).
    a.label("main_loop")
    a.halt()
    a.di()

    # Cycle analog Palette 6 ($5A) smoothly with frame counter
    a.ld_a_mem(0xB003)
    a.and_n(0x07)
    a.or_n(0x38)  # R=7, B = frame & 7
    a.out_n_a(0x5A)
    a.ld_a_mem(0xB003)
    a.rrca()
    a.and_n(0x07)
    a.or_n(0x40)  # G = (frame >> 1) & 7
    a.out_n_a(0x5A)

    # Sample live inputs (Keyboard rows $02, $09 + OPN SSG Port A/B + Bus Mouse strobe)
    a.in_a_n(0x02)
    a.ld_mem_a(0xB004)
    a.in_a_n(0x09)
    a.ld_mem_a(0xB005)
    a.out_const(0x44, 0x0E)
    a.in_a_n(0x45)
    a.ld_mem_a(0xB006)
    a.out_const(0x44, 0x0F)
    a.in_a_n(0x45)
    a.ld_mem_a(0xB007)
    # Toggle Bus Mouse strobe ($40 bit 6) and sample nibble into $B008
    a.out_const(0x40, 0x40)
    a.out_const(0x44, 0x0E)
    a.in_a_n(0x45)
    a.ld_mem_a(0xB008)
    a.out_const(0x40, 0x00)

    # Plot animated + input-reactive indicator row at GVRAM y = 168 (Color 6)
    a.out_const(0x32, 0xE0)
    a.out_const(0x35, 0x80)
    a.out_const(0x34, 0x06)  # Color 6 (nibble-split R=SET, G=SET, B=RESET)
    a.ld_a_mem(0xB003)
    a.and_n(0x3F)  # column 0..63
    a.ld_e_a()
    a.ld_d(0x00)
    a.ld_hl(0xC000 + 168 * 80)
    a.add_hl_de()
    a.ld_a_mem(0xB004)
    a.cpl()  # active-high pressed key bits
    a.or_n(0x81)  # always visible cursor tick + live key bits
    a.ld_hl_ind_a()
    a.inc_hl()
    a.ld_a_mem(0xB006)
    a.cpl()
    a.or_n(0x18)
    a.ld_hl_ind_a()

    a.out_const(0x35, 0x00)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)
    a.ei()
    a.jp("main_loop")

    # VRTC ISR
    a.label("isr_vrtc")
    a.push_af()
    a.push_hl()
    a.ld_hl(0xB003)
    a.inc_hl_ind()
    a.pop_hl()
    a.pop_af()
    a.ei()
    a.reti()

    stage2 = a.finalize()
    d88 = D88Builder(DISK_SPECS[1].disk_name)
    sectors = d88.write_stage2(stage2)
    d88.write_sector(0, 1, build_ipl_loader(sectors))
    return d88.to_bytes()


def _build_disk3_opn_opna_sound() -> bytes:
    """Disk 3: YM2203 OPN ($44/$45) & YM2608 OPNA ($46/$47) FM/SSG/Rhythm/ADPCM-B + progress bar."""
    a = Z80Assembler(STAGE2_ORG)
    a.di()
    a.ld_sp(STACK_TOP)

    # Detect CPU clock ($6E) and YM2608 OPNA Device ID ($44=$FF -> $45 == 0x01)
    a.in_a_n(0x6E)
    a.ld_mem_a(0xB002)
    a.out_const(0x44, 0xFF)
    a.in_a_n(0x45)
    a.ld_mem_a(0xB001)  # 0x01 on YM2608 OPNA (pc8801ma), 0x00 on YM2203 OPN (pc8801mk2sr)

    # Setup clean video display (80x25 text + 640x200 analog GVRAM progress bars)
    a.out_const(0x30, 0x01)
    a.out_const(0x31, 0x19)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)
    a.out_const(0x53, 0x00)
    a.set_analog_palette(0, 0, 1, 1)  # Dark teal bg
    a.set_analog_palette(4, 1, 7, 2)  # Green progress
    a.set_analog_palette(5, 1, 6, 7)  # Cyan OPNA header
    a.set_analog_palette(6, 7, 5, 1)  # Amber OPN header
    a.set_analog_palette(7, 7, 7, 7)  # White
    a.call("clear_tvram")
    a.ld_hl("str_banner")
    a.ld_de(0xF3C8 + 2)
    a.ld_bc(49)
    a.ldir()

    # Draw OPN (Amber Color 6) or OPNA (Cyan Color 5) header stripe in GVRAM y = 32..48
    a.out_const(0x32, 0xE0)
    a.out_const(0x35, 0x80)
    a.ld_a_mem(0xB001)
    a.cp_n(0x01)
    a.jr_z("hdr_opna")
    a.out_const(0x34, 0x06)  # Color 6 Amber
    a.jr("hdr_draw")
    a.label("hdr_opna")
    a.out_const(0x34, 0x05)  # Color 5 Cyan
    a.label("hdr_draw")
    a.ld_hl(0xC000 + 32 * 80)
    a.ld_bc(16 * 80)
    a.label("hdr_loop")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.inc_hl()
    a.dec_bc()
    a.ld_a_c()
    a.or_b()
    a.jr_nz("hdr_loop")
    a.out_const(0x35, 0x00)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)

    # ---- 1. YM2203 OPN Core (Port 0 $44/$45: 3 SSG + 3 FM + Timer A & Timer B) ----
    # SSG 3-channel C-major triad (Ch A = C4, Ch B = E4, Ch C = G4)
    a.opn0(0x00, 0xDE)
    a.opn0(0x01, 0x01)  # Ch A period 0x1DE
    a.opn0(0x02, 0x7C)
    a.opn0(0x03, 0x01)  # Ch B period 0x17C
    a.opn0(0x04, 0x3F)
    a.opn0(0x05, 0x01)  # Ch C period 0x13F
    a.opn0(0x07, 0x38)  # Enable Tone A/B/C; I/O ports A/B input
    a.opn0(0x08, 0x0C)  # Vol A = 12
    a.opn0(0x09, 0x0A)  # Vol B = 10
    a.opn0(0x0A, 0x0A)  # Vol C = 10

    # FM Channels 0, 1, 2 (Algorithm 7 bright 4-op additive organ/bell)
    for ch, f_hi, f_lo in ((0, 0x22, 0x69), (1, 0x22, 0xE6), (2, 0x23, 0x58)):
        a.opn0(0xB0 + ch, 0x07)  # ALG=7
        for op_off, mul, tl in ((0x00, 0x01, 0x18), (0x04, 0x02, 0x1E), (0x08, 0x03, 0x22), (0x0C, 0x01, 0x16)):
            a.opn0(0x30 + ch + op_off, mul)
            a.opn0(0x40 + ch + op_off, tl)
            a.opn0(0x50 + ch + op_off, 0x1F)  # AR max
            a.opn0(0x60 + ch + op_off, 0x04)  # D1R
            a.opn0(0x70 + ch + op_off, 0x01)  # D2R
            a.opn0(0x80 + ch + op_off, 0x27)  # SL=2, RR=7
        a.opn0(0xA4 + ch, f_hi)
        a.opn0(0xA0 + ch, f_lo)
        a.opn0(0x28, 0xF0 | ch)  # Key-On all 4 operators

    # ---- 2. YM2608 OPNA Extended (6 FM + 6-ch Rhythm + 256 KiB ADPCM-B) ----
    a.ld_a_mem(0xB001)
    a.cp_n(0x01)
    a.jp_nz("skip_opna")

    a.opn0(0x29, 0x83)  # Enable 6-ch OPNA mode (SCH=1) + Timer A/B IRQs
    # FM Channels 3, 4, 5 via Port 1 ($46/$47) with stereo L/R panning
    for idx, (f_hi, f_lo, pan) in enumerate(((0x2A, 0x69, 0xC0), (0x2A, 0xE6, 0x80), (0x2B, 0x58, 0x40))):
        a.opn1(0xB0 + idx, 0x04)  # ALG=4
        a.opn1(0xB4 + idx, pan)  # Stereo L/R pan
        for op_off, tl in ((0x00, 0x24), (0x04, 0x18), (0x08, 0x24), (0x0C, 0x18)):
            a.opn1(0x30 + idx + op_off, 0x01)
            a.opn1(0x40 + idx + op_off, tl)
            a.opn1(0x50 + idx + op_off, 0x1F)
            a.opn1(0x80 + idx + op_off, 0x16)
        a.opn1(0xA4 + idx, f_hi)
        a.opn1(0xA0 + idx, f_lo)
        a.opn0(0x28, 0xF4 | idx)  # Key-On Ch 3..5 (slot codes 4..6)

    # 6-channel Procedural Rhythm Synth ($10/$11/$18..$1D)
    a.opn0(0x11, 0x3F)  # Rhythm total level max
    for r_reg in range(0x18, 0x1E):
        a.opn0(r_reg, 0xDF)  # L+R pan, level 31
    a.opn0(0x10, 0x3F)  # Key-On all 6 rhythm channels (BD, SD, TOP, HH, TOM, RIM)

    # 256 KiB ADPCM-B DRAM write + looping Delta-T playback ($46/$47 regs $00..$0D)
    a.opn1(0x00, 0x01)  # Reset ADPCM-B
    a.opn1(0x10, 0x80)  # Clear status flags
    a.opn1(0x01, 0xC1)  # L+R pan, x8-bit DRAM organization
    a.opn1(0x02, 0x00)  # Start addr lo = 0
    a.opn1(0x03, 0x00)  # Start addr hi = 0
    a.opn1(0x04, 0x01)  # Stop addr lo = 1 (64 bytes)
    a.opn1(0x05, 0x00)  # Stop addr hi = 0
    a.opn1(0x0C, 0xFF)  # Limit lo
    a.opn1(0x0D, 0xFF)  # Limit hi
    a.opn1(0x00, 0x60)  # External DRAM write mode (REC=1, MEM_DATA=1)
    # Write 64 deterministic oscillating Delta-T nibbles into ADPCM DRAM
    a.ld_b(32)
    a.label("adpcm_wr")
    a.opn1(0x08, 0x35)
    a.opn1(0x08, 0xBD)
    a.djnz("adpcm_wr")
    a.opn1(0x00, 0x01)  # Reset before playback
    a.opn1(0x09, 0x00)  # Delta-N lo
    a.opn1(0x0A, 0x40)  # Delta-N hi (0x4000 -> ~13.8 kHz)
    a.opn1(0x0B, 0xB0)  # Level 176
    a.opn1(0x00, 0xB0)  # START + MEM_DATA + REPEAT

    a.label("skip_opna")

    # Configure OPN Timer A + Timer B overflow & unmask Sound IRQ via $32 bit 7 = 0!
    a.opn0(0x24, 0xFC)  # Timer A high
    a.opn0(0x25, 0x00)  # Timer A low
    a.opn0(0x26, 0xF8)  # Timer B
    a.opn0(0x27, 0x3F)  # Reset + Enable + Load Timer A & Timer B
    a.out_const(0x32, 0x20)  # Analog palette (bit 5) + Unmask primary OPN/OPNA INT4 (bit 7 = 0)

    # Mark Disk 3 ready magic ($B000 = 0x83)
    a.ld_a(0x83)
    a.ld_mem_a(0xB000)

    # Setup IM 2 Vector Table at $B200 (0x02 = VRTC, 0x08 = OPN/OPNA Timer)
    a.im2()
    a.ld_a(0xB2)
    a.ld_i_a()
    a.emit_install_im2_vector(0xB2, 0x02, "isr_vrtc")
    a.emit_install_im2_vector(0xB2, 0x08, "isr_opn")
    a.out_const(0xE4, 0x00)
    a.out_const(0xE6, 0x02)  # VRTC IRQ enabled
    a.ei()

    # Main loop: update visible GVRAM progress bar & step clean 4-note SSG/FM arpeggio
    a.label("main_loop")
    a.halt()
    a.di()

    # Draw VRTC frame progress column (y = 80..96, col = frame & 0x3F, Green Color 4)
    a.out_const(0x32, 0x60)  # Analog palette (bit 5) + ALU (bit 6) + INT4 unmasked (bit 7 = 0)
    a.out_const(0x35, 0x80)
    a.out_const(0x34, 0x04)  # G=SET -> Color 4 Green
    a.ld_a_mem(0xB003)
    a.and_n(0x3F)
    a.ld_e_a()
    a.ld_d(0x00)
    a.ld_hl(0xC000 + 80 * 80 + 8)
    a.add_hl_de()
    a.ld_b(16)
    a.label("prog_vrtc_col")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.ld_de(80)
    a.add_hl_de()
    a.djnz("prog_vrtc_col")

    # Draw OPN Timer IRQ progress column (y = 112..128, col = opn_irq & 0x3F, White Color 7)
    a.out_const(0x34, 0x07)  # Color 7 White
    a.ld_a_mem(0xB004)
    a.and_n(0x3F)
    a.ld_e_a()
    a.ld_d(0x00)
    a.ld_hl(0xC000 + 112 * 80 + 8)
    a.add_hl_de()
    a.ld_b(16)
    a.label("prog_opn_col")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.ld_de(80)
    a.add_hl_de()
    a.djnz("prog_opn_col")

    a.out_const(0x35, 0x00)
    a.out_const(0x32, 0x20)
    a.out_const(0x5F, 0x00)

    # Every 16 frames, cycle SSG Ch A pitch through a 4-note arpeggio & retrigger OPNA BD
    a.ld_a_mem(0xB003)
    a.and_n(0x0F)
    a.jr_nz("no_arp")
    a.ld_a_mem(0xB005)
    a.inc_a()
    a.and_n(0x03)
    a.ld_mem_a(0xB005)
    a.ld_e_a()
    a.ld_d(0x00)
    a.ld_hl("arp_table")
    a.add_hl_de()
    a.ld_a_hl_ind()
    a.out_const(0x44, 0x00)
    a.out_n_a(0x45)
    a.ld_a_mem(0xB001)
    a.cp_n(0x01)
    a.jr_nz("no_arp")
    a.opn0(0x10, 0x03)  # Re-trigger BD + SD on OPNA
    a.label("no_arp")

    a.ei()
    a.jp("main_loop")

    # ---- ISRs & Subroutines ----
    a.label("isr_vrtc")
    a.push_af()
    a.push_hl()
    a.ld_hl(0xB003)
    a.inc_hl_ind()
    a.pop_hl()
    a.pop_af()
    a.ei()
    a.reti()

    a.label("isr_opn")
    a.push_af()
    a.push_hl()
    a.ld_hl(0xB004)
    a.inc_hl_ind()
    a.opn0(0x27, 0x3F)  # Reset Timer A/B flags and keep running
    a.pop_hl()
    a.pop_af()
    a.ei()
    a.reti()

    a.emit_clear_tvram_routine("clear_tvram")

    a.label("arp_table")
    a.emit_bytes(bytes([0xDE, 0xB0, 0x8E, 0x70]))
    a.label("str_banner")
    a.emit_ascii("PC-8801 YM2203 OPN / YM2608 OPNA SOUND OPEN TEST!")

    stage2 = a.finalize()
    d88 = D88Builder(DISK_SPECS[2].disk_name)
    sectors = d88.write_stage2(stage2)
    d88.write_sector(0, 1, build_ipl_loader(sectors))
    return d88.to_bytes()


def _build_disk4_fdd_subcpu_rw() -> bytes:
    """Disk 4: Dual-Z80 i8255 PPI ($FC-$FF) + uPD765A .d88 Drive 1 read/write verification."""
    a = Z80Assembler(STAGE2_ORG)
    a.di()
    a.ld_sp(STACK_TOP)
    a.out_const(0xFF, 0x91)  # Ensure Main i8255 PPI configured ($91)

    # 1. Command 0x14 (Device Status) -> store in $B001
    a.ld_a(0x14)
    a.call("ppi_send_cmd")
    a.call("ppi_recv_byte")
    a.ld_mem_a(0xB001)

    # 2. Command 0x07 (Drive Status, 0 params) -> store drive bitmask in $B002
    a.ld_a(0x07)
    a.call("ppi_send_cmd")
    a.call("ppi_recv_byte")
    a.ld_mem_a(0xB002)

    # 3. Command 0x02 (Read Data): 1 sector, Drive 0, Track 2 (Cyl 1 Head 0), Sector 1 -> $A000
    a.ld_a(0x02)
    a.call("ppi_send_cmd")
    a.ld_a(1)
    a.call("ppi_send_data")
    a.ld_a(0)
    a.call("ppi_send_data")
    a.ld_a(2)
    a.call("ppi_send_data")
    a.ld_a(1)
    a.call("ppi_send_data")

    a.ld_a(0x06)  # Send Result Status (bit 0 = error; 0xC0 = Read OK)
    a.call("ppi_send_cmd")
    a.call("ppi_recv_byte")
    a.and_n(0x01)
    a.ld_mem_a(0xB003)

    a.ld_a(0x03)  # Send Data -> $A000..$A0FF
    a.call("ppi_send_cmd")
    a.ld_hl(0xA000)
    a.ld_b(0)  # 256 bytes
    a.label("rd_ref_loop")
    a.call("ppi_recv_byte")
    a.ld_hl_ind_a()
    a.inc_hl()
    a.djnz("rd_ref_loop")

    # 4. Transform 256 bytes ($A000 -> $A100, XOR 0x5A)
    a.ld_hl(0xA000)
    a.ld_de(0xA100)
    a.ld_b(0)
    a.label("xform_loop")
    a.ld_a_hl_ind()
    a.xor_n(0x5A)
    a.ld_de_ind_a()
    a.inc_hl()
    a.inc_de()
    a.djnz("xform_loop")

    # 5. Command 0x01 (Write Data): 1 sector, Drive 0, Track 3 (Cyl 1 Head 1), Sector 5 <- $A100
    a.ld_a(0x01)
    a.call("ppi_send_cmd")
    a.ld_a(1)
    a.call("ppi_send_data")
    a.ld_a(0)
    a.call("ppi_send_data")
    a.ld_a(3)
    a.call("ppi_send_data")
    a.ld_a(5)
    a.call("ppi_send_data")

    a.ld_hl(0xA100)
    a.ld_b(0)
    a.label("wr_sec_loop")
    a.ld_a_hl_ind()
    a.call("ppi_send_data")
    a.inc_hl()
    a.djnz("wr_sec_loop")

    a.ld_a(0x06)  # Result Status bit 0 OR into $B003
    a.call("ppi_send_cmd")
    a.call("ppi_recv_byte")
    a.and_n(0x01)
    a.ld_hl(0xB003)
    a.or_a()
    a.jr_z("wr_ok")
    a.ld_hl_ind_a()
    a.label("wr_ok")

    # 6. Command 0x02 (Read Data): read back Drive 0, Track 3, Sector 5 -> $A200..$A2FF
    a.ld_a(0x02)
    a.call("ppi_send_cmd")
    a.ld_a(1)
    a.call("ppi_send_data")
    a.ld_a(0)
    a.call("ppi_send_data")
    a.ld_a(3)
    a.call("ppi_send_data")
    a.ld_a(5)
    a.call("ppi_send_data")

    a.ld_a(0x06)
    a.call("ppi_send_cmd")
    a.call("ppi_recv_byte")
    a.and_n(0x01)
    a.or_a()
    a.jr_z("rd2_ok")
    a.ld_mem_a(0xB003)
    a.label("rd2_ok")

    a.ld_a(0x03)
    a.call("ppi_send_cmd")
    a.ld_hl(0xA200)
    a.ld_b(0)
    a.label("rd_back_loop")
    a.call("ppi_recv_byte")
    a.ld_hl_ind_a()
    a.inc_hl()
    a.djnz("rd_back_loop")

    # 7. Compare $A100..$A1FF vs $A200..$A2FF -> mismatch count in $B004 (expected 0)
    a.ld_hl(0xA100)
    a.ld_de(0xA200)
    a.ld_c(0x00)
    a.ld_b(0)
    a.label("cmp_loop")
    a.ld_a_de_ind()
    a.cp_hl_ind()
    a.jr_z("cmp_match")
    a.inc_c()
    a.label("cmp_match")
    a.inc_hl()
    a.inc_de()
    a.djnz("cmp_loop")
    a.ld_a_c()
    a.ld_mem_a(0xB004)

    # 8. Configure Display & draw verification bars from the actual read-back sector bytes!
    a.out_const(0x30, 0x01)
    a.out_const(0x31, 0x19)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)
    a.out_const(0x53, 0x00)
    a.set_analog_palette(0, 0, 0, 1)  # Deep navy bg
    a.set_analog_palette(2, 7, 1, 1)  # Red fail
    a.set_analog_palette(4, 1, 7, 2)  # Green pass
    a.set_analog_palette(5, 1, 6, 7)  # Cyan reference sector pattern
    a.set_analog_palette(6, 7, 6, 1)  # Gold read-back sector pattern
    a.call("clear_tvram")
    a.ld_hl("str_title")
    a.ld_de(0xF3C8 + 2)
    a.ld_bc(49)
    a.ldir()

    # Pass/Fail status bar at GVRAM y = 32..48 (Green if $B003==0 and $B004==0, else Red)
    a.out_const(0x32, 0xE0)
    a.out_const(0x35, 0x80)
    a.ld_a_mem(0xB003)
    a.ld_c_a()
    a.ld_a_mem(0xB004)
    a.or_c()
    a.jr_z("fdd_pass_color")
    a.out_const(0x34, 0x02)  # Color 2 Red
    a.jr("fdd_bar_draw")
    a.label("fdd_pass_color")
    a.out_const(0x34, 0x04)  # Color 4 Green
    a.label("fdd_bar_draw")
    a.ld_hl(0xC000 + 32 * 80)
    a.ld_bc(16 * 80)
    a.label("fdd_status_loop")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.inc_hl()
    a.dec_bc()
    a.ld_a_c()
    a.or_b()
    a.jr_nz("fdd_status_loop")

    # Visualize 256 reference bytes ($A000..$A0FF) across GVRAM y = 64..96 (Cyan Color 5)
    a.out_const(0x34, 0x05)  # Color 5 Cyan
    a.ld_de(0xA000)
    a.ld_hl(0xC000 + 64 * 80 + 8)
    a.ld_c(4)  # 4 bands x 64 bytes = 256 bytes
    a.label("vis_ref_band")
    a.ld_b(64)
    a.label("vis_ref_col")
    a.ld_a_de_ind()
    a.ld_hl_ind_a()
    a.inc_de()
    a.inc_hl()
    a.djnz("vis_ref_col")
    a.push_de()
    a.ld_de(80 * 4 - 64)
    a.add_hl_de()
    a.pop_de()
    a.dec_c()
    a.jr_nz("vis_ref_band")

    # Visualize 256 read-back written bytes ($A200..$A2FF) across GVRAM y = 112..144 (Gold Color 6)
    a.out_const(0x34, 0x06)  # Color 6 Gold
    a.ld_de(0xA200)
    a.ld_hl(0xC000 + 112 * 80 + 8)
    a.ld_c(4)
    a.label("vis_rb_band")
    a.ld_b(64)
    a.label("vis_rb_col")
    a.ld_a_de_ind()
    a.ld_hl_ind_a()
    a.inc_de()
    a.inc_hl()
    a.djnz("vis_rb_col")
    a.push_de()
    a.ld_de(80 * 4 - 64)
    a.add_hl_de()
    a.pop_de()
    a.dec_c()
    a.jr_nz("vis_rb_band")

    # Restore Main RAM
    a.out_const(0x35, 0x00)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)

    # Mark Disk 4 ready magic ($B000 = 0x84)
    a.ld_a(0x84)
    a.ld_mem_a(0xB000)

    # Setup IM 2 VRTC heartbeat
    a.im2()
    a.ld_a(0xB2)
    a.ld_i_a()
    a.emit_install_im2_vector(0xB2, 0x02, "isr_vrtc")
    a.out_const(0xE4, 0x00)
    a.out_const(0xE6, 0x02)
    a.ei()

    a.label("main_loop")
    a.halt()
    a.jp("main_loop")

    # ---- ISRs & Subroutines ----
    a.label("isr_vrtc")
    a.push_af()
    a.push_hl()
    a.ld_hl(0xB005)
    a.inc_hl_ind()
    a.pop_hl()
    a.pop_af()
    a.ei()
    a.reti()

    a.emit_ppi_helpers("ppi")
    a.emit_clear_tvram_routine("clear_tvram")

    a.label("str_title")
    a.emit_ascii("PC-8801 SUB-CPU i8255 PPI + uPD765A R/W VERIFIED!")

    stage2 = a.finalize()
    d88 = D88Builder(DISK_SPECS[3].disk_name)
    sectors = d88.write_stage2(stage2)
    d88.write_sector(0, 1, build_ipl_loader(sectors))

    # Populate Track 2 (Cyl 1, Head 0), Sector 1 with a 256-byte deterministic verification pattern.
    ref_sector = bytearray(D88_SECTOR_SIZE)
    sig = b"PC88-FDC-SUBCPU!"
    ref_sector[: len(sig)] = sig
    for i in range(len(sig), D88_SECTOR_SIZE):
        ref_sector[i] = ((i * 5) ^ 0xA5) & 0xFF
    d88.write_sector(2, 1, bytes(ref_sector))
    return d88.to_bytes()


def _build_disk5_vrtc_input_timing() -> bytes:
    """Disk 5: VRTC ($40 bit 5) sync, 600 Hz IRQ, 12x8 keyboard ($00-$0B) & OPN joypad visualizer."""
    a = Z80Assembler(STAGE2_ORG)
    a.di()
    a.ld_sp(STACK_TOP)

    # Capture CRT timing flag ($40 bit 1) and CPU clock flag ($6E bit 7)
    a.in_a_n(0x40)
    a.ld_mem_a(0xB001)
    a.in_a_n(0x6E)
    a.ld_mem_a(0xB002)

    # Setup display (80x25 text + 640x200 analog GVRAM visualizer)
    a.out_const(0x30, 0x01)
    a.out_const(0x31, 0x19)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)
    a.out_const(0x53, 0x00)
    a.set_analog_palette(0, 0, 0, 2)  # Deep blue bg
    a.set_analog_palette(1, 1, 2, 5)  # Muted key box outline
    a.set_analog_palette(4, 1, 7, 2)  # Green VRTC sync bar
    a.set_analog_palette(5, 1, 6, 7)  # Cyan joypad indicator
    a.set_analog_palette(6, 7, 6, 1)  # Bright gold pressed key
    a.set_analog_palette(7, 7, 7, 7)  # White
    a.call("clear_tvram")
    a.ld_hl("str_title")
    a.ld_de(0xF3C8 + 2)
    a.ld_bc(52)
    a.ldir()

    # Ensure OPN SSG I/O ports A/B ($0E/$0F) configured as inputs ($07 = 0x3F)
    a.opn0(0x07, 0x3F)

    # Mark Disk 5 ready magic ($B000 = 0x85)
    a.ld_a(0x85)
    a.ld_mem_a(0xB000)

    # Setup IM 2 Vector Table at $B200 (0x02 = VRTC, 0x04 = 600 Hz Timer)
    a.im2()
    a.ld_a(0xB2)
    a.ld_i_a()
    a.emit_install_im2_vector(0xB2, 0x02, "isr_vrtc")
    a.emit_install_im2_vector(0xB2, 0x04, "isr_600hz")
    a.out_const(0xE4, 0x00)
    a.out_const(0xE6, 0x06)  # Enable VRTC (bit 1) + 600 Hz Timer (bit 2)
    a.ei()

    # Main loop: wake on VRTC / 600 Hz Timer, inspect real `$40` bit 5 VRTC state,
    # scan all 12 keyboard rows ($00..=$0B) + OPN joypad ($0E/$0F), and draw live GVRAM grid!
    a.label("main_loop")
    a.halt()
    a.di()

    # Poll port $40 bit 5 (VRTC): count both HIGH (VBlank) and LOW (active display) samples
    a.in_a_n(0x40)
    a.and_n(0x20)
    a.jr_z("vrtc_is_low")
    a.ld_hl(0xB003)  # VRTC_HIGH_COUNT
    a.inc_hl_ind()
    a.jr("do_scan")
    a.label("vrtc_is_low")
    a.ld_hl(0xB004)  # VRTC_LOW_COUNT
    a.inc_hl_ind()
    a.ei()
    a.jp("main_loop")

    # On VRTC HIGH: scan full 12x8 keyboard matrix ($00..=$0B -> $B100..=$B10B)
    a.label("do_scan")
    a.ld_hl(0xB100)
    a.ld_c(0x00)
    a.ld_b(12)
    a.label("kbd_scan_loop")
    a.in_a_c()
    a.ld_hl_ind_a()
    a.inc_hl()
    a.inc_c()
    a.djnz("kbd_scan_loop")

    # Sample OPN SSG Port A ($0E) & Port B ($0F)
    a.out_const(0x44, 0x0E)
    a.in_a_n(0x45)
    a.ld_mem_a(0xB006)
    a.out_const(0x44, 0x0F)
    a.in_a_n(0x45)
    a.ld_mem_a(0xB007)

    # Visualize 12 keyboard rows + OPN joypad + VRTC progress bar in planar GVRAM
    a.out_const(0x32, 0xE0)  # Analog + ALU mode + Sound INT4 masked
    a.out_const(0x35, 0x80)  # GAM=1 (ALU GVRAM mapped)

    # 1) VRTC frame sync progress stripe (y = 32..40, Green Color 4)
    a.out_const(0x34, 0x04)  # Color 4 Green
    a.ld_a_mem(0xB003)
    a.and_n(0x3F)
    a.ld_e_a()
    a.ld_d(0x00)
    a.ld_hl(0xC000 + 32 * 80 + 8)
    a.add_hl_de()
    a.ld_b(8)
    a.label("vrtc_bar_col")
    a.ld_a(0xFF)
    a.ld_hl_ind_a()
    a.ld_de(80)
    a.add_hl_de()
    a.djnz("vrtc_bar_col")

    # 2) 12x8 Keyboard Matrix visualizer (y = 56..152, 12 rows x 8 px height)
    # Write inverted active-low byte (~row) to Gold (Color 6) + outline (0x81) to Blue (Color 1)
    a.ld_de(0xB100)
    a.ld_hl(0xC000 + 56 * 80 + 8)
    a.ld_c(12)
    a.label("vis_kbd_row")
    a.out_const(0x34, 0x01)  # Color 1 Blue base frame
    a.ld_a(0x81)
    a.ld_hl_ind_a()
    a.inc_hl()
    a.out_const(0x34, 0x06)  # Color 6 Gold live pressed key bitmask
    a.ld_a_de_ind()
    a.cpl()
    a.ld_hl_ind_a()
    a.inc_hl()
    a.ld_hl_ind_a()  # Double-wide for visibility
    a.inc_de()
    a.push_de()
    a.ld_de(80 * 8 - 2)
    a.add_hl_de()
    a.pop_de()
    a.dec_c()
    a.jr_nz("vis_kbd_row")

    # 3) OPN Joypad Port A ($B006) & Port B ($B007) live indicators (y = 160..168, Cyan Color 5)
    a.out_const(0x34, 0x05)  # Color 5 Cyan
    a.ld_hl(0xC000 + 160 * 80 + 8)
    a.ld_a_mem(0xB006)
    a.cpl()
    a.or_n(0x80)
    a.ld_hl_ind_a()
    a.inc_hl()
    a.ld_a_mem(0xB007)
    a.cpl()
    a.or_n(0x80)
    a.ld_hl_ind_a()

    a.out_const(0x35, 0x00)
    a.out_const(0x32, 0xA0)
    a.out_const(0x5F, 0x00)
    a.ei()
    a.jp("main_loop")

    # ---- ISRs & Subroutines ----
    a.label("isr_vrtc")
    a.push_af()
    a.push_hl()
    a.ld_hl(0xB008)
    a.inc_hl_ind()
    a.pop_hl()
    a.pop_af()
    a.ei()
    a.reti()

    a.label("isr_600hz")
    a.push_af()
    a.push_hl()
    a.ld_hl(0xB005)
    a.inc_hl_ind()
    a.pop_hl()
    a.pop_af()
    a.ei()
    a.reti()

    a.emit_clear_tvram_routine("clear_tvram")

    a.label("str_title")
    a.emit_ascii("PC-8801 VRTC ($40) + 12x8 KEYBOARD + OPN JOYPAD TEST")

    stage2 = a.finalize()
    d88 = D88Builder(DISK_SPECS[4].disk_name)
    sectors = d88.write_stage2(stage2)
    d88.write_sector(0, 1, build_ipl_loader(sectors))
    return d88.to_bytes()


_BUILDERS = {
    "pc88-ipl-crtc-kanji.d88": _build_disk1_ipl_crtc_kanji,
    "pc88-gvram-alu-palette.d88": _build_disk2_gvram_alu_palette,
    "pc88-opn-opna-sound.d88": _build_disk3_opn_opna_sound,
    "pc88-fdd-subcpu-rw.d88": _build_disk4_fdd_subcpu_rw,
    "pc88-vrtc-input-timing.d88": _build_disk5_vrtc_input_timing,
}


def generate_all_disks() -> dict[str, bytes]:
    """Generate all 5 deterministic clean-room PC-8801 `.d88` test disks."""
    return {spec.filename: _BUILDERS[spec.filename]() for spec in DISK_SPECS}


def compute_expected_sha256() -> dict[str, str]:
    """Compute exact SHA-256 hex digests for all 5 deterministic `.d88` test disks."""
    return {
        filename: hashlib.sha256(payload).hexdigest()
        for filename, payload in generate_all_disks().items()
    }


def default_output_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "local" / "test-suites" / "pc88" / "open-tests"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 5 clean-room deterministic NEC PC-8801 2D .d88 hardware test disks."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: local/test-suites/pc88/open-tests/)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that all 5 .d88 files exist and match their deterministic SHA-256 digests",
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

    disks = generate_all_disks()
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in disks.items()}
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
        for spec in DISK_SPECS:
            name = spec.filename
            print(f"{name}  bytes={len(disks[name])}  sha256={digests[name]}")
        return 0

    if args.verify:
        failures = 0
        for spec in DISK_SPECS:
            path = target_dir / spec.filename
            if not path.is_file():
                print(f"[FAIL] Missing PC-88 test disk: {path}", file=sys.stderr)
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
            print(f"[ok] Verified {spec.filename} ({len(disks[spec.filename])} bytes, sha256={actual})")
        return 1 if failures else 0

    target_dir.mkdir(parents=True, exist_ok=True)
    for spec in DISK_SPECS:
        data = disks[spec.filename]
        path = target_dir / spec.filename
        path.write_bytes(data)
        print(f"[generated] {path} ({len(data)} bytes, sha256={digests[spec.filename]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
