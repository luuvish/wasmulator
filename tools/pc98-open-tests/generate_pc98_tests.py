#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Clean-room deterministic NEC PC-9801 / PC-9821 open hardware test image generator.

Synthesizes 6 valid IPL-bootable NEC PC-98 disk images (5 Anex86 1.25 MB 2HD `.fdi`
floppies of 1,265,664 bytes each + 1 Anex86 compact `.hdi` hard disk of 1,052,672 bytes)
containing 100% original clean-room x86 (8086/V30/286/386) and x87 FPU machine code
exercising real NEC PC-9801 / PC-9821 hardware ports and BIOS services implemented by
`crates/systems/sys-pc98`:

1. `pc98-ipl-gdc-kanji.fdi`:
   HLE/BIOS `INT 18h` + Master uPD7220 Text GDC (`$60/$62`, 80x25 `$A0000`/`$A2000`
   colors/reverse/underline/vline/blink/secret) + CG port (`$A1/$A3/$A5/$A9`) ANK &
   JIS Level 1 / Level 2 Kanji verification tiles blitted to `$A8000` GVRAM.
2. `pc98-grcg-egc-16col.fdi`:
   Slave uPD7220 640x400 4-plane planar GVRAM (`$A8000/$B0000/$B8000/$E0000`) +
   16-color GRB444 analog palette (`$6A=0x01`, `$A8/$AA/$AC/$AE`) + GRCG (`$7C/$7E`
   TDW/RMW/TCR self-check) + EGC (`$6A=0x07/0x06`, `$4A0..$4AE` 16-bit ROP/bit-shift) +
   live 16x8 keyboard, Bus Mouse (`$7FD9..$7FDF`), and 2P OPN joypad input strip for
   `tests/movies/pc98-smoke.wmov.jsonl`.
3. `pc98-pegc-386-pm-fpu.fdi`:
   A20 gate (`$F2`/`$F6`), PC-9821 PEGC 256-color 640x480 (`$6A=0x21`, `$9A8=1`,
   `$E0100=1`, `$E0102=1` linear `$F00000` + banked `$A8000`/`$B0000`, 24-bit GRB palette),
   32-bit flat GDT/IDT + 4 KiB 2-level Paging (`0x00400000 -> 0x00030000` remapped page
   check), `CR0.PE|PG` 32-bit Protected Mode + x87 FPU (`FNINIT`/`FLD`/`FMUL`/`FDIV`/
   `FSQRT`/`FSINCOS`/`FISTP`) rendering a 256-color dual waveform & PASS tiles.
4. `pc98-opn-86-cs4231.fdi`:
   Sound ID probe (`$A460`), OPN/OPNA (`$188/$18A/$18C/$18E` FM/SSG/Rhythm/ADPCM-B/Timer),
   PC-9801-86 16-bit Stereo PCM FIFO (`$A466..$A46C`), CS4231 WSS (`$F44..$F47`), PIT
   (`$71/$73/$77` + PPI `$37` buzzer), and Dual i8259A (`$00/$02`, `$08/$0A`) IRQ0/IRQ2/
   IRQ12 live telemetry bars.
5. `pc98-fdd-hdd-cow.fdi`:
   `INT 1Bh` writable FDD sector write/readback (`DA/UA=0x90`, C=1/H=0/R=1), optional
   co-mounted HDD0 CoW write/readback (`DA/UA=0x80`, LBA 64), and `INT 1Ch` (`AH=00`)
   6-byte BCD Calendar RTC readout & validation.
6. `pc98-hdd-boot.hdi`:
   Standalone CoW HDD IPL boot (`1FC0:0000`/`1FE0:0000` position-independent), authentic
   PC-98 partition table at LBA 1, Stage 2 at LBA 32, persistent CoW generation counter
   sector write/readback at LBA 64 via `INT 1Bh`, and `INT 1Ch` RTC readout.

Uses strictly Python 3 standard library modules (zero external dependencies, 100%
deterministic across platforms). Generated `.fdi`/`.hdi` binaries are written on demand
into git-ignored `local/test-suites/pc98/open-tests/` and must NEVER be committed to Git.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import struct
import sys
from pathlib import Path

# Anex86 `.fdi` 1.25 MB 2HD floppy geometry (matches `fdc-disk::GEOM_XDF_2HD_1250K`).
ANEX86_HEADER_SIZE = 4096
FDI_FDDTYPE_2HD = 0x90
FDI_SECTOR_SIZE = 1024
FDI_SECTOR_SIZE_CODE = 3  # 128 << 3 = 1024
FDI_SECTORS_PER_TRACK = 8
FDI_SURFACES = 2
FDI_CYLINDERS = 77
FDI_DATA_SIZE = FDI_CYLINDERS * FDI_SURFACES * FDI_SECTORS_PER_TRACK * FDI_SECTOR_SIZE  # 1,261,568
FDI_IMAGE_SIZE = ANEX86_HEADER_SIZE + FDI_DATA_SIZE  # 1,265,664

# Anex86 `.hdi` compact CI HDD geometry (1 MiB payload, 2048 x 512 B sectors).
HDI_HDDTYPE_DEFAULT = 0
HDI_SECTOR_SIZE = 512
HDI_SECTORS_PER_TRACK = 32
HDI_SURFACES = 4
HDI_CYLINDERS = 16
HDI_TOTAL_SECTORS = HDI_CYLINDERS * HDI_SURFACES * HDI_SECTORS_PER_TRACK  # 2048
HDI_DATA_SIZE = HDI_TOTAL_SECTORS * HDI_SECTOR_SIZE  # 1,048,576
HDI_IMAGE_SIZE = ANEX86_HEADER_SIZE + HDI_DATA_SIZE  # 1,052,672
HDI_PART_TABLE_LBA = 1
HDI_STAGE2_LBA = 32  # C=0, H=1, S=0
HDI_COW_TEST_LBA = 64  # C=0, H=2, S=0

# Canonical NEC PC-98 memory map constants for clean-room Stage 2 payloads.
IPL_SEGMENT = 0x1FC0
STAGE2_SEGMENT = 0x0800
STAGE2_LINEAR_BASE = STAGE2_SEGMENT << 4  # 0x00008000
STAGE2_STACK_TOP = 0x9FF0  # 0800:9FF0 -> phys 0x11FF0 (below 0x1FC00 IPL)
STAGE2_STACK_LINEAR = STAGE2_LINEAR_BASE + STAGE2_STACK_TOP
TELEMETRY_OFF = 0x7000  # 0800:7000 -> phys 0x0F000
TELEMETRY_LINEAR = STAGE2_LINEAR_BASE + TELEMETRY_OFF

# Disk 3 386 Paging & PEGC physical addresses.
PAGE_DIR_PHYS = 0x00020000
PAGE_TBL0_PHYS = 0x00021000  # Identity 0x00000000..0x003FFFFF
PAGE_TBL1_PHYS = 0x00022000  # Remap    0x00400000 -> 0x00030000
PAGE_TBL3_PHYS = 0x00023000  # Identity 0x00C00000..0x00FFFFFF (PEGC $F00000)
REMAP_VIRT_ADDR = 0x00400000
REMAP_PHYS_ADDR = 0x00030000
REMAP_SENTINEL = 0x5A386F98
PEGC_LINEAR_FB = 0x00F00000

# x86 register indices.
AL, CL, DL, BL, AH, CH, DH, BH = range(8)
AX, CX, DX, BX, SP, BP, SI, DI = range(8)
EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI = range(8)
ES, CS, SS, DS, FS, GS = range(6)

# Segment override prefixes.
SEG_PREFIX: dict[int, int] = {
    ES: 0x26,
    CS: 0x2E,
    SS: 0x36,
    DS: 0x3E,
    FS: 0x64,
    GS: 0x65,
}

# Condition codes for Jcc / SETcc.
CC_O, CC_NO, CC_B, CC_AE, CC_E, CC_NE, CC_BE, CC_A = range(8)
CC_S, CC_NS, CC_P, CC_NP, CC_L, CC_GE, CC_LE, CC_G = range(8, 16)
CC_C = CC_B
CC_NC = CC_AE
CC_Z = CC_E
CC_NZ = CC_NE

# ALU group sub-opcodes.
ALU_ADD, ALU_OR, ALU_ADC, ALU_SBB, ALU_AND, ALU_SUB, ALU_XOR, ALU_CMP = range(8)

# Shift/rotate group sub-opcodes.
SHIFT_ROL, SHIFT_ROR, SHIFT_RCL, SHIFT_RCR, SHIFT_SHL, SHIFT_SHR = 0, 1, 2, 3, 4, 5
SHIFT_SAR = 7


@dataclasses.dataclass(frozen=True)
class DiskSpec:
    """Metadata for one clean-room generated NEC PC-98 open test image."""

    filename: str
    kind: str  # "fdi" or "hdi"
    expected_size: int
    description: str


DISK_SPECS: tuple[DiskSpec, ...] = (
    DiskSpec(
        filename="pc98-ipl-gdc-kanji.fdi",
        kind="fdi",
        expected_size=FDI_IMAGE_SIZE,
        description="INT 18h, Master uPD7220 80x25 TVRAM/Attrs ($A0000/$A2000) & CG port ($A1/$A3/$A5/$A9) ANK/JIS L1+L2",
    ),
    DiskSpec(
        filename="pc98-grcg-egc-16col.fdi",
        kind="fdi",
        expected_size=FDI_IMAGE_SIZE,
        description="Slave uPD7220 640x400 4-plane, 16-col GRB444 palette, GRCG TDW/RMW/TCR, EGC ROP/shift & live input strip",
    ),
    DiskSpec(
        filename="pc98-pegc-386-pm-fpu.fdi",
        kind="fdi",
        expected_size=FDI_IMAGE_SIZE,
        description="A20, PC-9821 256-col PEGC 640x480 linear+banked, 386 32-bit PM + 4 KiB paging + x87 FPU waveform",
    ),
    DiskSpec(
        filename="pc98-opn-86-cs4231.fdi",
        kind="fdi",
        expected_size=FDI_IMAGE_SIZE,
        description="Sound ID ($A460), OPN/OPNA FM/SSG/Rhythm/ADPCM-B, 86 PCM FIFO, CS4231 WSS, PIT buzzer & i8259A IRQs",
    ),
    DiskSpec(
        filename="pc98-fdd-hdd-cow.fdi",
        kind="fdi",
        expected_size=FDI_IMAGE_SIZE,
        description="INT 1Bh writable FDD sector R/W (DA/UA=0x90), optional HDD0 CoW R/W (0x80) & INT 1Ch BCD RTC",
    ),
    DiskSpec(
        filename="pc98-hdd-boot.hdi",
        kind="hdi",
        expected_size=HDI_IMAGE_SIZE,
        description="Standalone CoW HDD IPL boot (1FC0:0000/1FE0:0000), PC-98 partition table, CoW R/W & INT 1Ch RTC",
    ),
)

# Deterministic SHA-256 checksums for all 6 generated PC-98 open test images (verified by `--verify`).
EXPECTED_SHA256: dict[str, str] = {
    "pc98-ipl-gdc-kanji.fdi": "194b368c5eb9d6ec3fca28751d71c52be477a788371b4c0779fd3957e18ebdce",
    "pc98-grcg-egc-16col.fdi": "4e0cdeaca3a6b9b14ed10e263bdebc725dbbe17104d6391488e4eb66cd561508",
    "pc98-pegc-386-pm-fpu.fdi": "3ebb96e142c03288ba35e670e0929dea742fc8b4db5e93c06a2602a62f027721",
    "pc98-opn-86-cs4231.fdi": "7228e0aec95780ab6d80bd3227fc304d77819367eb6362b40872571d28e8d28f",
    "pc98-fdd-hdd-cow.fdi": "9ab725ea933f877db17075d84584a0f35fd4a3e3f403c56fd263033ea118c6b3",
    "pc98-hdd-boot.hdi": "1b500b59443355b0b6e74e0e0f4e73c4502eea0cf842305fcdff7d0252c456f8",
}


def modrm(mod: int, reg: int, rm: int) -> int:
    """Encode an x86 ModR/M byte."""
    return ((mod & 0x03) << 6) | ((reg & 0x07) << 3) | (rm & 0x07)


def sib(scale: int, index: int, base: int) -> int:
    """Encode an x86 32-bit SIB byte (`scale` is shift 0..3 for x1/x2/x4/x8)."""
    return ((scale & 0x03) << 6) | ((index & 0x07) << 3) | (base & 0x07)


def make_gdt_entry(base: int, limit: int, access: int, flags: int) -> bytes:
    """Build an 8-byte x86 GDT segment descriptor.

    Args:
        base: 32-bit linear base address.
        limit: 20-bit segment limit.
        access: 8-bit access byte (e.g., 0x9A flat 32-bit code, 0x92 flat 32-bit data).
        flags: 4-bit granularity/size nibble (e.g., 0xC for G=1, D/B=1).
    """
    limit_lo = limit & 0xFFFF
    base_lo = base & 0xFFFF
    base_mid = (base >> 16) & 0xFF
    gran = ((flags & 0x0F) << 4) | ((limit >> 16) & 0x0F)
    base_hi = (base >> 24) & 0xFF
    return struct.pack("<HHBBBB", limit_lo, base_lo, base_mid, access, gran, base_hi)


def make_idt_gate32(selector: int, offset: int, type_attr: int = 0x8E) -> bytes:
    """Build an 8-byte 386 32-bit interrupt/trap gate descriptor (`0x8E` = 32-bit Int Gate, DPL0)."""
    return struct.pack(
        "<HHBBH",
        offset & 0xFFFF,
        selector & 0xFFFF,
        0,
        type_attr & 0xFF,
        (offset >> 16) & 0xFFFF,
    )


def make_gdtr_idtr(limit: int, base: int) -> bytes:
    """Build a 6-byte 386 GDTR/IDTR pseudo-descriptor (`u16 limit` + `u32 base`)."""
    return struct.pack("<HI", limit & 0xFFFF, base & 0xFFFFFFFF)


def make_pte(phys_addr: int, flags: int = 0x03) -> int:
    """Build a 32-bit 4 KiB x86 Page Directory / Page Table entry."""
    return (phys_addr & 0xFFFFF000) | (flags & 0x0FFF)


def pc98_tvram_kanji_words(jis: int) -> tuple[int, int]:
    """Convert a 7-bit JIS X 0208 code into PC-98 TVRAM `(left_u16, right_u16)` cell words.

    On authentic NEC PC-9801 TVRAM (`$A0000`), full-width Kanji occupy two consecutive
    16-bit LE words where word bit 15 (`ch_hi |= 0x80`) selects the right half:
    - Left cell:  `lo = (jis_hi - 0x20) & 0x7F`, `hi = jis_lo & 0x7F`
    - Right cell: `lo = (jis_hi - 0x20) & 0x7F`, `hi = (jis_lo & 0x7F) | 0x80`
    """
    jis_hi = (jis >> 8) & 0x7F
    jis_lo = jis & 0x7F
    if jis_hi < 0x21 or jis_lo < 0x21:
        raise ValueError(f"Invalid JIS X 0208 code: {jis:#06x}")
    lo_code = (jis_hi - 0x20) & 0x7F
    w_left = (jis_lo << 8) | lo_code
    w_right = ((jis_lo | 0x80) << 8) | lo_code
    return (w_left, w_right)


def pc98_cg_ports_for_jis(jis: int) -> tuple[int, int]:
    """Convert an ANK (`0x00..0xFF`) or JIS X 0208 code to authentic PC-98 CG ports `($A1, $A3)`.

    Matches real NEC PC-9801 hardware and `crates/chips/jis-font/src/rom_map.rs::pc98_cg_port_to_jis`:
    - ANK:   `$A1 = 0x00`, `$A3 = ank_code` (`0x00..0xFF`)
    - Kanji: `$A1 = jis_lo` (`0x21..0x7E`), `$A3 = jis_hi - 0x20` (`0x01..0x5F`)
    """
    if 0 <= jis <= 0xFF:
        return (0x00, jis & 0xFF)
    jis_hi = (jis >> 8) & 0x7F
    jis_lo = jis & 0x7F
    if jis_hi < 0x21 or jis_lo < 0x21:
        raise ValueError(f"Invalid JIS X 0208 code: {jis:#06x}")
    return (jis_lo, (jis_hi - 0x20) & 0x7F)


class X86Assembler:
    """Clean-room two-pass 16-bit & 32-bit x86 + x87 FPU macro assembler."""

    def __init__(self, org: int = 0x0000, linear_base: int = 0x00000000, bits: int = 16) -> None:
        if bits not in (16, 32):
            raise ValueError(f"Unsupported mode bits: {bits}")
        self.org = org
        self.linear_base = linear_base
        self.bits = bits
        self.buf = bytearray()
        self.labels: dict[str, int] = {}  # label -> byte offset within self.buf
        self._rel8_fixups: list[tuple[int, str]] = []
        self._rel16_fixups: list[tuple[int, str]] = []
        self._rel32_fixups: list[tuple[int, str]] = []
        self._abs16_fixups: list[tuple[int, str, int]] = []
        self._abs32_fixups: list[tuple[int, str, int]] = []
        self._idt32_fixups: list[tuple[int, str]] = []

    @property
    def pos(self) -> int:
        return len(self.buf)

    @property
    def pc(self) -> int:
        return self.org + len(self.buf)

    @property
    def linear_pc(self) -> int:
        return self.linear_base + len(self.buf)

    def use16(self) -> None:
        self.bits = 16

    def use32(self) -> None:
        self.bits = 32

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate x86 label: {name}")
        self.labels[name] = len(self.buf)

    def align(self, boundary: int, fill: int = 0x00) -> None:
        if boundary <= 0 or (boundary & (boundary - 1)) != 0:
            raise ValueError(f"Alignment must be power of two: {boundary}")
        rem = len(self.buf) % boundary
        if rem:
            self.buf.extend(bytes([fill & 0xFF]) * (boundary - rem))

    def emit(self, *vals: int) -> None:
        for v in vals:
            self.buf.append(v & 0xFF)

    def emit_bytes(self, data: bytes) -> None:
        self.buf.extend(data)

    def emit_ascii(self, text: str, nul_terminate: bool = False) -> None:
        self.buf.extend(text.encode("ascii"))
        if nul_terminate:
            self.buf.append(0x00)

    def emit_u16(self, val: int) -> None:
        self.buf.extend(struct.pack("<H", val & 0xFFFF))

    def emit_u32(self, val: int) -> None:
        self.buf.extend(struct.pack("<I", val & 0xFFFFFFFF))

    def emit_f32(self, val: float) -> None:
        self.buf.extend(struct.pack("<f", val))

    def emit_f64(self, val: float) -> None:
        self.buf.extend(struct.pack("<d", val))

    def emit_ref16(self, target: int | str, offset: int = 0) -> None:
        if isinstance(target, int):
            self.emit_u16(target + offset)
        else:
            self._abs16_fixups.append((len(self.buf), target, offset))
            self.emit_u16(0)

    def emit_ref32(self, target: int | str, offset: int = 0) -> None:
        if isinstance(target, int):
            self.emit_u32(target + offset)
        else:
            self._abs32_fixups.append((len(self.buf), target, offset))
            self.emit_u32(0)

    def emit_rel8(self, target: str) -> None:
        self._rel8_fixups.append((len(self.buf), target))
        self.emit(0)

    def emit_rel16(self, target: str) -> None:
        self._rel16_fixups.append((len(self.buf), target))
        self.emit_u16(0)

    def emit_rel32(self, target: str) -> None:
        self._rel32_fixups.append((len(self.buf), target))
        self.emit_u32(0)

    def emit_gdt_entry(self, base: int, limit: int, access: int, flags: int) -> None:
        self.emit_bytes(make_gdt_entry(base, limit, access, flags))

    def emit_idt_gate32(self, selector: int, target: int | str, type_attr: int = 0x8E) -> None:
        if isinstance(target, int):
            self.emit_bytes(make_idt_gate32(selector, target, type_attr))
        else:
            pos = len(self.buf)
            self._idt32_fixups.append((pos, target))
            self.emit_bytes(make_idt_gate32(selector, 0, type_attr))

    def emit_gdtr_desc(self, limit: int, base_target: int | str) -> None:
        self.emit_u16(limit)
        self.emit_ref32(base_target)

    def emit_idtr_desc(self, limit: int, base_target: int | str) -> None:
        self.emit_u16(limit)
        self.emit_ref32(base_target)

    # ---- Prefixes ----

    def o32(self) -> None:
        """Emit 0x66 operand-size override prefix."""
        self.emit(0x66)

    def a32(self) -> None:
        """Emit 0x67 address-size override prefix."""
        self.emit(0x67)

    def seg(self, sreg: int | None) -> None:
        if sreg is not None:
            self.emit(SEG_PREFIX[sreg])

    # ---- Basic Zero-Operand Instructions ----

    def nop(self) -> None:
        self.emit(0x90)

    def cli(self) -> None:
        self.emit(0xFA)

    def sti(self) -> None:
        self.emit(0xFB)

    def cld(self) -> None:
        self.emit(0xFC)

    def std(self) -> None:
        self.emit(0xFD)

    def clc(self) -> None:
        self.emit(0xF8)

    def stc(self) -> None:
        self.emit(0xF9)

    def hlt(self) -> None:
        self.emit(0xF4)

    def ret(self) -> None:
        self.emit(0xC3)

    def retf(self) -> None:
        self.emit(0xCB)

    def iret(self) -> None:
        self.emit(0xCF)

    def pusha(self) -> None:
        self.emit(0x60)

    def popa(self) -> None:
        self.emit(0x61)

    def pushad(self) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0x60)

    def popad(self) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0x61)

    def pushf(self) -> None:
        self.emit(0x9C)

    def popf(self) -> None:
        self.emit(0x9D)

    def cwde(self) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0x98)

    def cdq(self) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0x99)

    def rep(self) -> None:
        self.emit(0xF3)

    def repe(self) -> None:
        self.emit(0xF3)

    def repne(self) -> None:
        self.emit(0xF2)

    def movsb(self) -> None:
        self.emit(0xA4)

    def movsw(self) -> None:
        if self.bits == 32:
            self.o32()
        self.emit(0xA5)

    def movsd(self) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0xA5)

    def stosb(self) -> None:
        self.emit(0xAA)

    def stosw(self) -> None:
        if self.bits == 32:
            self.o32()
        self.emit(0xAB)

    def stosd(self) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0xAB)

    def lodsb(self) -> None:
        self.emit(0xAC)

    def lodsw(self) -> None:
        if self.bits == 32:
            self.o32()
        self.emit(0xAD)

    def cmpsb(self) -> None:
        self.emit(0xA6)

    # ---- Stack & Single-Reg Instructions ----

    def push_r(self, r: int) -> None:
        self.emit(0x50 + (r & 7))

    def pop_r(self, r: int) -> None:
        self.emit(0x58 + (r & 7))

    def push_sreg(self, sreg: int) -> None:
        table = {ES: (0x06,), CS: (0x0E,), SS: (0x16,), DS: (0x1E,), FS: (0x0F, 0xA0), GS: (0x0F, 0xA8)}
        self.emit(*table[sreg])

    def pop_sreg(self, sreg: int) -> None:
        table = {ES: (0x07,), SS: (0x17,), DS: (0x1F,), FS: (0x0F, 0xA1), GS: (0x0F, 0xA9)}
        self.emit(*table[sreg])

    def inc_r(self, r: int) -> None:
        self.emit(0x40 + (r & 7))

    def dec_r(self, r: int) -> None:
        self.emit(0x48 + (r & 7))

    def inc_r8(self, r8: int) -> None:
        self.emit(0xFE, modrm(3, 0, r8))

    def dec_r8(self, r8: int) -> None:
        self.emit(0xFE, modrm(3, 1, r8))

    def inc_m16(self, addr: int | str, sreg: int | None = None) -> None:
        self.seg(sreg)
        if self.bits == 32:
            self.o32()
        self.emit(0xFF, modrm(0, 0, 6))
        self.emit_ref16(addr)

    def inc_m32(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xFF, modrm(0, 0, 5))
        self.emit_ref32(addr)

    def inc_m8_16(self, addr: int | str, sreg: int | None = None) -> None:
        self.seg(sreg)
        self.emit(0xFE, modrm(0, 0, 6))
        self.emit_ref16(addr)

    # ---- MOV Instructions ----

    def mov_r8_imm8(self, r8: int, imm: int) -> None:
        self.emit(0xB0 + (r8 & 7), imm & 0xFF)

    def mov_r16_imm16(self, r16: int, imm: int | str, offset: int = 0) -> None:
        if self.bits == 32:
            self.o32()
        self.emit(0xB8 + (r16 & 7))
        self.emit_ref16(imm, offset)

    def mov_r32_imm32(self, r32: int, imm: int | str, offset: int = 0) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0xB8 + (r32 & 7))
        self.emit_ref32(imm, offset)

    def mov_r8_r8(self, dst: int, src: int) -> None:
        self.emit(0x88, modrm(3, src, dst))

    def mov_r_r(self, dst: int, src: int) -> None:
        self.emit(0x89, modrm(3, src, dst))

    def mov_sreg_r16(self, sreg: int, r16: int) -> None:
        self.emit(0x8E, modrm(3, sreg, r16))

    def mov_r16_sreg(self, r16: int, sreg: int) -> None:
        self.emit(0x8C, modrm(3, sreg, r16))

    def mov_al_m16(self, addr: int | str, sreg: int | None = None) -> None:
        self.seg(sreg)
        self.emit(0xA0)
        self.emit_ref16(addr)

    def mov_ax_m16(self, addr: int | str, sreg: int | None = None) -> None:
        self.seg(sreg)
        self.emit(0xA1)
        self.emit_ref16(addr)

    def mov_m16_al(self, addr: int | str, sreg: int | None = None) -> None:
        self.seg(sreg)
        self.emit(0xA2)
        self.emit_ref16(addr)

    def mov_m16_ax(self, addr: int | str, sreg: int | None = None) -> None:
        self.seg(sreg)
        self.emit(0xA3)
        self.emit_ref16(addr)

    def mov_m16_imm8(self, addr: int | str, imm: int, sreg: int | None = None) -> None:
        self.seg(sreg)
        self.emit(0xC6, modrm(0, 0, 6))
        self.emit_ref16(addr)
        self.emit(imm & 0xFF)

    def mov_m16_imm16(self, addr: int | str, imm: int, sreg: int | None = None) -> None:
        self.seg(sreg)
        self.emit(0xC7, modrm(0, 0, 6))
        self.emit_ref16(addr)
        self.emit_u16(imm)

    # 16-bit indexed memory helpers ([BX]=7, [SI]=4, [DI]=5, [BX+SI]=0, [BX+DI]=1)
    def mov_r8_mem16_rm(self, r8: int, rm: int, disp8: int | None = None, sreg: int | None = None) -> None:
        self.seg(sreg)
        if disp8 is None:
            self.emit(0x8A, modrm(0, r8, rm))
        else:
            self.emit(0x8A, modrm(1, r8, rm), disp8 & 0xFF)

    def mov_mem16_rm_r8(self, rm: int, r8: int, disp8: int | None = None, sreg: int | None = None) -> None:
        self.seg(sreg)
        if disp8 is None:
            self.emit(0x88, modrm(0, r8, rm))
        else:
            self.emit(0x88, modrm(1, r8, rm), disp8 & 0xFF)

    def mov_r16_mem16_rm(self, r16: int, rm: int, disp8: int | None = None, sreg: int | None = None) -> None:
        self.seg(sreg)
        if disp8 is None:
            self.emit(0x8B, modrm(0, r16, rm))
        else:
            self.emit(0x8B, modrm(1, r16, rm), disp8 & 0xFF)

    def mov_mem16_rm_r16(self, rm: int, r16: int, disp8: int | None = None, sreg: int | None = None) -> None:
        self.seg(sreg)
        if disp8 is None:
            self.emit(0x89, modrm(0, r16, rm))
        else:
            self.emit(0x89, modrm(1, r16, rm), disp8 & 0xFF)

    def mov_mem16_rm_imm8(self, rm: int, imm: int, disp8: int | None = None, sreg: int | None = None) -> None:
        self.seg(sreg)
        if disp8 is None:
            self.emit(0xC6, modrm(0, 0, rm), imm & 0xFF)
        else:
            self.emit(0xC6, modrm(1, 0, rm), disp8 & 0xFF, imm & 0xFF)

    def mov_mem16_rm_imm16(self, rm: int, imm: int, disp8: int | None = None, sreg: int | None = None) -> None:
        self.seg(sreg)
        if disp8 is None:
            self.emit(0xC7, modrm(0, 0, rm))
        else:
            self.emit(0xC7, modrm(1, 0, rm), disp8 & 0xFF)
        self.emit_u16(imm)

    # 32-bit flat memory helpers (use32 mode)
    def mov_al_m32(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xA0)
        self.emit_ref32(addr)

    def mov_m32_al(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xA2)
        self.emit_ref32(addr)

    def mov_eax_m32(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xA1)
        self.emit_ref32(addr)

    def mov_m32_eax(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xA3)
        self.emit_ref32(addr)

    def mov_r32_m32(self, r32: int, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0x8B, modrm(0, r32, 5))
        self.emit_ref32(addr)

    def mov_m32_r32(self, addr: int | str, r32: int) -> None:
        assert self.bits == 32
        self.emit(0x89, modrm(0, r32, 5))
        self.emit_ref32(addr)

    def mov_m32_imm32(self, addr: int | str, imm: int) -> None:
        assert self.bits == 32
        self.emit(0xC7, modrm(0, 0, 5))
        self.emit_ref32(addr)
        self.emit_u32(imm)

    def mov_reg32_ind_r8(self, base_r32: int, src_r8: int, disp8: int | None = None) -> None:
        """Emit `MOV [base_r32 (+ disp8)], src_r8` (base_r32 != ESP, EBP when disp8 is None)."""
        assert self.bits == 32
        if disp8 is None:
            assert base_r32 not in (ESP, EBP)
            self.emit(0x88, modrm(0, src_r8, base_r32))
        else:
            assert base_r32 != ESP
            self.emit(0x88, modrm(1, src_r8, base_r32), disp8 & 0xFF)

    def mov_reg32_ind_imm8(self, base_r32: int, imm: int) -> None:
        assert self.bits == 32 and base_r32 not in (ESP, EBP)
        self.emit(0xC6, modrm(0, 0, base_r32), imm & 0xFF)

    def mov_reg32_ind_r32(self, base_r32: int, src_r32: int) -> None:
        assert self.bits == 32 and base_r32 not in (ESP, EBP)
        self.emit(0x89, modrm(0, src_r32, base_r32))

    def mov_r32_reg32_ind(self, dst_r32: int, base_r32: int) -> None:
        assert self.bits == 32 and base_r32 not in (ESP, EBP)
        self.emit(0x8B, modrm(0, dst_r32, base_r32))

    # ---- ALU Instructions ----

    def alu_r8_imm8(self, op: int, r8: int, imm: int) -> None:
        if r8 == AL:
            self.emit((op << 3) | 0x04, imm & 0xFF)
        else:
            self.emit(0x80, modrm(3, op, r8), imm & 0xFF)

    def alu_r8_r8(self, op: int, dst: int, src: int) -> None:
        self.emit((op << 3) | 0x00, modrm(3, src, dst))

    def alu_r_r(self, op: int, dst: int, src: int) -> None:
        self.emit((op << 3) | 0x01, modrm(3, src, dst))

    def alu_r_imm8(self, op: int, r: int, imm: int) -> None:
        if imm < -128 or imm > 127:
            raise ValueError(f"alu_r_imm8 signed immediate out of range: {imm}")
        self.emit(0x83, modrm(3, op, r), imm & 0xFF)

    def alu_r16_imm16(self, op: int, r16: int, imm: int) -> None:
        if self.bits == 32:
            self.o32()
        if r16 == AX:
            self.emit((op << 3) | 0x05)
        else:
            self.emit(0x81, modrm(3, op, r16))
        self.emit_u16(imm)

    def alu_r32_imm32(self, op: int, r32: int, imm: int) -> None:
        if self.bits == 16:
            self.o32()
        if r32 == EAX:
            self.emit((op << 3) | 0x05)
        else:
            self.emit(0x81, modrm(3, op, r32))
        self.emit_u32(imm)

    def cmp_m16_imm8(self, addr: int | str, imm: int, sreg: int | None = None) -> None:
        self.seg(sreg)
        self.emit(0x80, modrm(0, ALU_CMP, 6))
        self.emit_ref16(addr)
        self.emit(imm & 0xFF)

    def cmp_m32_imm32(self, addr: int | str, imm: int) -> None:
        assert self.bits == 32
        self.emit(0x81, modrm(0, ALU_CMP, 5))
        self.emit_ref32(addr)
        self.emit_u32(imm)

    def test_al_imm8(self, imm: int) -> None:
        self.emit(0xA8, imm & 0xFF)

    def test_r8_r8(self, a: int, b: int) -> None:
        self.emit(0x84, modrm(3, b, a))

    def test_r_r(self, a: int, b: int) -> None:
        self.emit(0x85, modrm(3, b, a))

    def not_r8(self, r8: int) -> None:
        self.emit(0xF6, modrm(3, 2, r8))

    def neg_r8(self, r8: int) -> None:
        self.emit(0xF6, modrm(3, 3, r8))

    def not_r(self, r: int) -> None:
        self.emit(0xF7, modrm(3, 2, r))

    def mul_r8(self, r8: int) -> None:
        self.emit(0xF6, modrm(3, 4, r8))

    def mul_r(self, r: int) -> None:
        self.emit(0xF7, modrm(3, 4, r))

    def imul_r32_r32(self, dst: int, src: int) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0x0F, 0xAF, modrm(3, dst, src))

    def imul_r32_imm32(self, dst: int, src: int, imm: int) -> None:
        if self.bits == 16:
            self.o32()
        self.emit(0x69, modrm(3, dst, src))
        self.emit_u32(imm)

    def shift_r8_1(self, op: int, r8: int) -> None:
        self.emit(0xD0, modrm(3, op, r8))

    def shift_r8_cl(self, op: int, r8: int) -> None:
        self.emit(0xD2, modrm(3, op, r8))

    def shift_r_1(self, op: int, r: int) -> None:
        self.emit(0xD1, modrm(3, op, r))

    def shift_r_cl(self, op: int, r: int) -> None:
        self.emit(0xD3, modrm(3, op, r))

    def shift_r_imm8(self, op: int, r: int, count: int) -> None:
        self.emit(0xC1, modrm(3, op, r), count & 0xFF)

    # ---- I/O Instructions ----

    def in_al_imm8(self, port: int) -> None:
        self.emit(0xE4, port & 0xFF)

    def out_imm8_al(self, port: int) -> None:
        self.emit(0xE6, port & 0xFF)

    def in_al_dx(self) -> None:
        self.emit(0xEC)

    def in_ax_dx(self) -> None:
        if self.bits == 32:
            self.o32()
        self.emit(0xED)

    def out_dx_al(self) -> None:
        self.emit(0xEE)

    def out_dx_ax(self) -> None:
        if self.bits == 32:
            self.o32()
        self.emit(0xEF)

    def out8(self, port: int, val: int) -> None:
        """Emit 8-bit constant port output (`port` may be 8-bit or 16-bit)."""
        if 0 <= port <= 0xFF:
            self.mov_r8_imm8(AL, val)
            self.out_imm8_al(port)
        else:
            self.mov_r16_imm16(DX, port)
            self.mov_r8_imm8(AL, val)
            self.out_dx_al()

    def out16(self, port: int, val: int) -> None:
        """Emit 16-bit constant port output (`DX = port, AX = val, OUT DX, AX`)."""
        self.mov_r16_imm16(DX, port)
        self.mov_r16_imm16(AX, val)
        self.out_dx_ax()

    def in8(self, port: int) -> None:
        """Emit 8-bit port input into `AL`."""
        if 0 <= port <= 0xFF:
            self.in_al_imm8(port)
        else:
            self.mov_r16_imm16(DX, port)
            self.in_al_dx()

    # ---- Control Flow & System / 386 Instructions ----

    def int_n(self, vec: int) -> None:
        self.emit(0xCD, vec & 0xFF)

    def jmp_short(self, target: str) -> None:
        self.emit(0xEB)
        self.emit_rel8(target)

    def jcc_short(self, cc: int, target: str) -> None:
        self.emit(0x70 + (cc & 0x0F))
        self.emit_rel8(target)

    def jcc_long(self, cc: int, target: str) -> None:
        """8086-compatible long conditional jump (inverted short skip + near jump)."""
        skip_lbl = f"__jcc_skip_{len(self.buf)}"
        self.jcc_short(cc ^ 1, skip_lbl)
        self.jmp_near(target)
        self.label(skip_lbl)

    def loop_short(self, target: str) -> None:
        self.emit(0xE2)
        self.emit_rel8(target)

    def jmp_near(self, target: str) -> None:
        self.emit(0xE9)
        if self.bits == 16:
            self.emit_rel16(target)
        else:
            self.emit_rel32(target)

    def call_near(self, target: str) -> None:
        self.emit(0xE8)
        if self.bits == 16:
            self.emit_rel16(target)
        else:
            self.emit_rel32(target)

    def jcc_near32(self, cc: int, target: str) -> None:
        assert self.bits == 32
        self.emit(0x0F, 0x80 + (cc & 0x0F))
        self.emit_rel32(target)

    def jmp_far16(self, seg: int, off: int | str) -> None:
        self.emit(0xEA)
        self.emit_ref16(off)
        self.emit_u16(seg)

    def jmp_far16_to_32(self, seg: int, target_label: str) -> None:
        """Emit `o32 JMP FAR seg:abs32(target_label)` for 16-bit RM -> 32-bit PM switch."""
        assert self.bits == 16
        self.o32()
        self.emit(0xEA)
        self.emit_ref32(target_label)
        self.emit_u16(seg)

    def lgdt_m16_o32(self, addr: int | str, sreg: int | None = None) -> None:
        """Emit `o32 LGDT [addr16]` loading full 32-bit linear GDT base from 16-bit mode."""
        self.seg(sreg)
        self.o32()
        self.emit(0x0F, 0x01, modrm(0, 2, 6))
        self.emit_ref16(addr)

    def lidt_m16_o32(self, addr: int | str, sreg: int | None = None) -> None:
        """Emit `o32 LIDT [addr16]` loading full 32-bit linear IDT base from 16-bit mode."""
        self.seg(sreg)
        self.o32()
        self.emit(0x0F, 0x01, modrm(0, 3, 6))
        self.emit_ref16(addr)

    def mov_r32_cr(self, r32: int, cr: int) -> None:
        """Emit `MOV r32, CRn` (`0F 20 /r`). Always 32-bit on 386+."""
        self.emit(0x0F, 0x20, modrm(3, cr, r32))

    def mov_cr_r32(self, cr: int, r32: int) -> None:
        """Emit `MOV CRn, r32` (`0F 22 /r`). Always 32-bit on 386+."""
        self.emit(0x0F, 0x22, modrm(3, cr, r32))

    # ---- x87 FPU Instructions (D8..DF) ----

    def fninit(self) -> None:
        self.emit(0xDB, 0xE3)

    def fld1(self) -> None:
        self.emit(0xD9, 0xE8)

    def fldpi(self) -> None:
        self.emit(0xD9, 0xEB)

    def fldz(self) -> None:
        self.emit(0xD9, 0xEE)

    def fld_st(self, idx: int) -> None:
        self.emit(0xD9, 0xC0 + (idx & 7))

    def fxch_st(self, idx: int = 1) -> None:
        self.emit(0xD9, 0xC8 + (idx & 7))

    def fstp_st(self, idx: int = 0) -> None:
        self.emit(0xDD, 0xD8 + (idx & 7))

    def fld_m32fp(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xD9, modrm(0, 0, 5))
        self.emit_ref32(addr)

    def fld_m64fp(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xDD, modrm(0, 0, 5))
        self.emit_ref32(addr)

    def fild_m32int(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xDB, modrm(0, 0, 5))
        self.emit_ref32(addr)

    def fstp_m32fp(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xD9, modrm(0, 3, 5))
        self.emit_ref32(addr)

    def fistp_m32int(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xDB, modrm(0, 3, 5))
        self.emit_ref32(addr)

    def fadd_m32fp(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xD8, modrm(0, 0, 5))
        self.emit_ref32(addr)

    def fmul_m32fp(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xD8, modrm(0, 1, 5))
        self.emit_ref32(addr)

    def fdiv_m32fp(self, addr: int | str) -> None:
        assert self.bits == 32
        self.emit(0xD8, modrm(0, 6, 5))
        self.emit_ref32(addr)

    def faddp(self, idx: int = 1) -> None:
        self.emit(0xDE, 0xC0 + (idx & 7))

    def fsubp(self, idx: int = 1) -> None:
        self.emit(0xDE, 0xE8 + (idx & 7))

    def fmulp(self, idx: int = 1) -> None:
        self.emit(0xDE, 0xC8 + (idx & 7))

    def fdivp(self, idx: int = 1) -> None:
        self.emit(0xDE, 0xF8 + (idx & 7))

    def fsqrt(self) -> None:
        self.emit(0xD9, 0xFA)

    def fsincos(self) -> None:
        self.emit(0xD9, 0xFB)

    def fsin(self) -> None:
        self.emit(0xD9, 0xFE)

    def fcos(self) -> None:
        self.emit(0xD9, 0xFF)

    def fnstsw_ax(self) -> None:
        self.emit(0xDF, 0xE0)

    def fcompp(self) -> None:
        self.emit(0xDE, 0xD9)

    # ---- High-Level NEC PC-9801 / PC-9821 Hardware Macros ----

    def set_palette16(self, index: int, g: int, r: int, b: int) -> None:
        """Program PC-98 16-color GRB444 analog palette (`$A8/$AA/$AC/$AE`)."""
        self.out8(0xA8, index & 0x0F)
        self.out8(0xAA, g & 0x0F)
        self.out8(0xAC, r & 0x0F)
        self.out8(0xAE, b & 0x0F)

    def set_grcg_color(self, color: int, rmw: bool = False) -> None:
        """Enable GRCG (`$7C`) in TDW (`0x80`) or RMW (`0xC0`) mode and load 4 color tiles (`$7E`)."""
        self.out8(0x7C, 0xC0 if rmw else 0x80)
        for bit in range(4):
            self.out8(0x7E, 0xFF if ((color >> bit) & 1) else 0x00)

    def opn0(self, reg: int, val: int) -> None:
        """Write YM2203/YM2608 Port 0 register (`$188/$18A`)."""
        self.out8(0x188, reg)
        self.out8(0x18A, val)

    def opn1(self, reg: int, val: int) -> None:
        """Write YM2608 OPNA Port 1 register (`$18C/$18E`)."""
        self.out8(0x18C, reg)
        self.out8(0x18E, val)

    def cs4231_write(self, idx_byte: int, val: int) -> None:
        """Write CS4231 WSS indirect register (`$F44/$F45`)."""
        self.out8(0x0F44, idx_byte)
        self.out8(0x0F45, val)

    def emit_install_ivt_vector(self, vector: int, target_label: str, seg: int = STAGE2_SEGMENT) -> None:
        """Install real-mode IVT vector `vector` (`0000:(vector*4)`) -> `seg:target_label`."""
        self.push_sreg(ES)
        self.alu_r_r(ALU_XOR, AX, AX)
        self.mov_sreg_r16(ES, AX)
        self.mov_r16_imm16(AX, target_label)
        self.mov_m16_ax(vector * 4, ES)
        self.mov_r16_imm16(AX, seg)
        self.mov_m16_ax(vector * 4 + 2, ES)
        self.pop_sreg(ES)

    def emit_stage2_prologue(self) -> None:
        """Standard 16-bit Real Mode Stage 2 segment/stack initialization at `0800:0000`."""
        self.cli()
        self.cld()
        self.mov_r16_imm16(AX, STAGE2_SEGMENT)
        self.mov_sreg_r16(DS, AX)
        self.mov_sreg_r16(ES, AX)
        self.mov_sreg_r16(SS, AX)
        self.mov_r16_imm16(SP, STAGE2_STACK_TOP)

    def emit_tvram_helpers(self, prefix: str = "tv") -> None:
        """Emit clean-room PC-98 TVRAM (`$A0000`/`$A2000`) ASCII string & hex helpers.

        - `{prefix}_puts`: `SI` = NUL-terminated ASCII in DS, `DI` = TVRAM byte offset `(r*80+c)*2`,
          `BL` = PC-98 attribute byte (`0xE1` = visible white).
        - `{prefix}_hex8`: `AL` = byte, `DI` = TVRAM byte offset, `BL` = attr -> writes 2 hex chars,
          advances `DI` by 4.
        """
        # puts(DS:SI -> A000:DI, attr BL)
        self.label(f"{prefix}_puts")
        self.push_r(AX)
        self.push_r(DX)
        self.push_sreg(ES)
        self.label(f"{prefix}_puts_loop")
        self.lodsb()
        self.test_r8_r8(AL, AL)
        self.jcc_short(CC_Z, f"{prefix}_puts_done")
        self.mov_r8_imm8(AH, 0x00)
        self.mov_r16_imm16(DX, 0xA000)
        self.mov_sreg_r16(ES, DX)
        self.mov_mem16_rm_r16(5, AX, None, ES)  # [ES:DI] = AX
        self.mov_r16_imm16(DX, 0xA200)
        self.mov_sreg_r16(ES, DX)
        self.mov_r8_r8(AL, BL)
        self.mov_r8_imm8(AH, 0x00)
        self.mov_mem16_rm_r16(5, AX, None, ES)  # [ES:DI] = attr
        self.alu_r_imm8(ALU_ADD, DI, 2)
        self.jmp_short(f"{prefix}_puts_loop")
        self.label(f"{prefix}_puts_done")
        self.pop_sreg(ES)
        self.pop_r(DX)
        self.pop_r(AX)
        self.ret()

        # hex8(AL -> 2 ASCII hex chars at A000:DI, attr BL; advances DI by 4)
        self.label(f"{prefix}_hex8")
        self.push_r(AX)
        self.push_r(CX)
        self.push_r(DX)
        self.push_sreg(ES)
        self.mov_r8_r8(DL, AL)
        # High nibble
        self.mov_r8_imm8(CL, 4)
        self.shift_r8_cl(SHIFT_SHR, AL)
        self.call_near(f"{prefix}_nib_put")
        # Low nibble
        self.mov_r8_r8(AL, DL)
        self.alu_r8_imm8(ALU_AND, AL, 0x0F)
        self.call_near(f"{prefix}_nib_put")
        self.pop_sreg(ES)
        self.pop_r(DX)
        self.pop_r(CX)
        self.pop_r(AX)
        self.ret()

        self.label(f"{prefix}_nib_put")
        self.alu_r8_imm8(ALU_CMP, AL, 10)
        self.jcc_short(CC_B, f"{prefix}_nib_dig")
        self.alu_r8_imm8(ALU_ADD, AL, ord("A") - 10)
        self.jmp_short(f"{prefix}_nib_wr")
        self.label(f"{prefix}_nib_dig")
        self.alu_r8_imm8(ALU_ADD, AL, ord("0"))
        self.label(f"{prefix}_nib_wr")
        self.mov_r8_imm8(AH, 0x00)
        self.mov_r16_imm16(CX, 0xA000)
        self.mov_sreg_r16(ES, CX)
        self.mov_mem16_rm_r16(5, AX, None, ES)
        self.mov_r16_imm16(CX, 0xA200)
        self.mov_sreg_r16(ES, CX)
        self.mov_r8_r8(AL, BL)
        self.mov_r8_imm8(AH, 0x00)
        self.mov_mem16_rm_r16(5, AX, None, ES)
        self.alu_r_imm8(ALU_ADD, DI, 2)
        self.ret()

    def emit_gvram4_helpers(self, prefix: str = "gv") -> None:
        """Emit clean-room 4-plane GVRAM clear and GRCG TDW rectangle fill helpers.

        - `{prefix}_clear4`: Zeroes all 4 planar GVRAM banks (`$A8000/$B0000/$B8000/$E0000`).
        - `{prefix}_fill_bar`: `DI` = start byte offset (`y*80 + x_byte`), `CX` = byte width,
          `DX` = pixel height, `AL` = 4-bit color (`0..15`) -> fills rectangle via GRCG TDW.
        """
        self.label(f"{prefix}_clear4")
        self.push_r(AX)
        self.push_r(CX)
        self.push_r(DI)
        self.push_sreg(ES)
        self.out8(0x7C, 0x00)  # Ensure GRCG off
        for seg in (0xA800, 0xB000, 0xB800, 0xE000):
            self.mov_r16_imm16(AX, seg)
            self.mov_sreg_r16(ES, AX)
            self.alu_r_r(ALU_XOR, DI, DI)
            self.alu_r_r(ALU_XOR, AX, AX)
            self.mov_r16_imm16(CX, 16000)  # 32,000 bytes / 2
            self.rep()
            self.stosw()
        self.pop_sreg(ES)
        self.pop_r(DI)
        self.pop_r(CX)
        self.pop_r(AX)
        self.ret()

        # fill_bar(DI=off, CX=w_bytes, DX=h_rows, AL=color)
        self.label(f"{prefix}_fill_bar")
        self.push_r(AX)
        self.push_r(BX)
        self.push_r(CX)
        self.push_r(DX)
        self.push_r(DI)
        self.push_sreg(ES)
        self.mov_r8_r8(BL, AL)
        self.out8(0x7C, 0x80)  # GRCG TDW enable
        # Emit 4 plane tile bytes from BL bits 0..3
        self.push_r(CX)
        self.mov_r16_imm16(CX, 4)
        self.label(f"{prefix}_tile_loop")
        self.mov_r8_r8(AL, BL)
        self.alu_r8_imm8(ALU_AND, AL, 0x01)
        self.jcc_short(CC_Z, f"{prefix}_tile_zero")
        self.mov_r8_imm8(AL, 0xFF)
        self.jmp_short(f"{prefix}_tile_out")
        self.label(f"{prefix}_tile_zero")
        self.mov_r8_imm8(AL, 0x00)
        self.label(f"{prefix}_tile_out")
        self.out_imm8_al(0x7E)
        self.shift_r8_1(SHIFT_SHR, BL)
        self.loop_short(f"{prefix}_tile_loop")
        self.pop_r(CX)

        self.mov_r16_imm16(AX, 0xA800)
        self.mov_sreg_r16(ES, AX)
        self.mov_r8_imm8(AL, 0xFF)
        self.mov_r_r(BX, CX)  # BX = width in bytes
        self.label(f"{prefix}_row_loop")
        self.test_r_r(DX, DX)
        self.jcc_short(CC_Z, f"{prefix}_bar_done")
        self.push_r(DI)
        self.mov_r_r(CX, BX)
        self.rep()
        self.stosb()
        self.pop_r(DI)
        self.alu_r_imm8(ALU_ADD, DI, 80)
        self.dec_r(DX)
        self.jmp_short(f"{prefix}_row_loop")
        self.label(f"{prefix}_bar_done")
        self.out8(0x7C, 0x00)
        self.pop_sreg(ES)
        self.pop_r(DI)
        self.pop_r(DX)
        self.pop_r(CX)
        self.pop_r(BX)
        self.pop_r(AX)
        self.ret()

    def finalize(self) -> bytes:
        """Resolve all two-pass relative and absolute fixups and return raw machine code."""
        for pos, name in self._rel8_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined x86 label (rel8): {name}")
            delta = self.labels[name] - (pos + 1)
            if delta < -128 or delta > 127:
                raise ValueError(f"Short jump to '{name}' out of range: {delta}")
            self.buf[pos] = delta & 0xFF

        for pos, name in self._rel16_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined x86 label (rel16): {name}")
            delta = self.labels[name] - (pos + 2)
            if delta < -32768 or delta > 32767:
                raise ValueError(f"Near16 jump to '{name}' out of range: {delta}")
            struct.pack_into("<h", self.buf, pos, delta)

        for pos, name in self._rel32_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined x86 label (rel32): {name}")
            delta = self.labels[name] - (pos + 4)
            struct.pack_into("<i", self.buf, pos, delta)

        for pos, name, offset in self._abs16_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined x86 label (abs16): {name}")
            val = (self.org + self.labels[name] + offset) & 0xFFFF
            struct.pack_into("<H", self.buf, pos, val)

        for pos, name, offset in self._abs32_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined x86 label (abs32): {name}")
            val = (self.linear_base + self.labels[name] + offset) & 0xFFFFFFFF
            struct.pack_into("<I", self.buf, pos, val)

        for pos, name in self._idt32_fixups:
            if name not in self.labels:
                raise ValueError(f"Undefined x86 label (idt32): {name}")
            addr = (self.linear_base + self.labels[name]) & 0xFFFFFFFF
            struct.pack_into("<H", self.buf, pos, addr & 0xFFFF)
            struct.pack_into("<H", self.buf, pos + 6, (addr >> 16) & 0xFFFF)

        return bytes(self.buf)


class FdiBuilder:
    """Anex86 4096-byte header `.fdi` 1.25 MB 2HD builder (`1,265,664` bytes)."""

    def __init__(self) -> None:
        self.data = bytearray(FDI_DATA_SIZE)

    def _chs_offset(self, cyl: int, head: int, sector_r: int) -> int:
        if not (0 <= cyl < FDI_CYLINDERS):
            raise ValueError(f"FDI cylinder out of range: {cyl}")
        if not (0 <= head < FDI_SURFACES):
            raise ValueError(f"FDI head out of range: {head}")
        if not (1 <= sector_r <= FDI_SECTORS_PER_TRACK):
            raise ValueError(f"FDI sector R out of range: {sector_r}")
        return ((cyl * FDI_SURFACES + head) * FDI_SECTORS_PER_TRACK + (sector_r - 1)) * FDI_SECTOR_SIZE

    def write_sector(self, cyl: int, head: int, sector_r: int, payload: bytes) -> None:
        if len(payload) > FDI_SECTOR_SIZE:
            raise ValueError(f"FDI sector payload exceeds {FDI_SECTOR_SIZE} bytes: {len(payload)}")
        off = self._chs_offset(cyl, head, sector_r)
        self.data[off : off + FDI_SECTOR_SIZE] = payload.ljust(FDI_SECTOR_SIZE, b"\x00")

    def write_stage2(self, stage2: bytes) -> int:
        """Write Stage 2 payload onto C=0/H=0 starting at R=2; return sector count."""
        sectors = max(1, (len(stage2) + FDI_SECTOR_SIZE - 1) // FDI_SECTOR_SIZE)
        if 1 + sectors > FDI_SECTORS_PER_TRACK:
            raise ValueError(f"Stage 2 exceeds Track 0 Head 0 capacity (7 KiB): {len(stage2)} bytes")
        for idx in range(sectors):
            chunk = stage2[idx * FDI_SECTOR_SIZE : (idx + 1) * FDI_SECTOR_SIZE]
            self.write_sector(0, 0, 2 + idx, chunk)
        return sectors

    def to_bytes(self) -> bytes:
        header = bytearray(ANEX86_HEADER_SIZE)
        struct.pack_into(
            "<8I",
            header,
            0,
            0,  # dummy
            FDI_FDDTYPE_2HD,  # fddtype (0x90 = 1.25 MB 2HD)
            ANEX86_HEADER_SIZE,  # headersize (4096)
            FDI_DATA_SIZE,  # fddsize (1,261,568)
            FDI_SECTOR_SIZE,  # sectorsize (1024)
            FDI_SECTORS_PER_TRACK,  # sectors (8)
            FDI_SURFACES,  # surfaces (2)
            FDI_CYLINDERS,  # cylinders (77)
        )
        out = bytes(header) + bytes(self.data)
        assert len(out) == FDI_IMAGE_SIZE
        return out


class HdiBuilder:
    """Anex86 4096-byte header `.hdi` compact HDD builder (`1,052,672` bytes)."""

    def __init__(self) -> None:
        self.data = bytearray(HDI_DATA_SIZE)

    def write_lba(self, lba: int, payload: bytes) -> None:
        if not (0 <= lba < HDI_TOTAL_SECTORS):
            raise ValueError(f"HDI LBA out of range: {lba}")
        if len(payload) > HDI_SECTOR_SIZE:
            raise ValueError(f"HDI sector payload exceeds {HDI_SECTOR_SIZE} bytes: {len(payload)}")
        off = lba * HDI_SECTOR_SIZE
        self.data[off : off + HDI_SECTOR_SIZE] = payload.ljust(HDI_SECTOR_SIZE, b"\x00")

    def write_pc98_partition_table(self, label: str = "PC98-OPEN-HDD") -> None:
        """Write an authentic 1-entry active NEC PC-98 partition table at LBA 1."""
        table = bytearray(HDI_SECTOR_SIZE)
        name_bytes = label.encode("ascii")[:16].ljust(16, b" ")
        # Partition 0: bootable+active (mid=0x81, sid=0x81), IPL & Start at C=0/H=1/S=0 (LBA 32),
        # End at C=15/H=3/S=31 (LBA 2047).
        struct.pack_into(
            "<BBHBBHBBHBBH16s",
            table,
            0,
            0x81,  # mid: bootable PC-98 DOS/open partition
            0x81,  # sid: active
            0x0000,  # reserved
            0,  # ipl_sect (0-based)
            1,  # ipl_head (Head 1 => LBA 32)
            0,  # ipl_cyl
            0,  # start_sect
            1,  # start_head
            0,  # start_cyl
            HDI_SECTORS_PER_TRACK - 1,  # end_sect (31)
            HDI_SURFACES - 1,  # end_head (3)
            HDI_CYLINDERS - 1,  # end_cyl (15)
            name_bytes,
        )
        self.write_lba(HDI_PART_TABLE_LBA, bytes(table))

    def write_stage2(self, stage2: bytes) -> int:
        """Write Stage 2 payload starting at LBA 32 (C=0/H=1/S=0); return 512 B sector count."""
        sectors = max(1, (len(stage2) + HDI_SECTOR_SIZE - 1) // HDI_SECTOR_SIZE)
        if sectors > HDI_SECTORS_PER_TRACK:
            raise ValueError(f"HDD Stage 2 exceeds Head 1 capacity (16 KiB): {len(stage2)} bytes")
        for idx in range(sectors):
            chunk = stage2[idx * HDI_SECTOR_SIZE : (idx + 1) * HDI_SECTOR_SIZE]
            self.write_lba(HDI_STAGE2_LBA + idx, chunk)
        return sectors

    def to_bytes(self) -> bytes:
        header = bytearray(ANEX86_HEADER_SIZE)
        struct.pack_into(
            "<8I",
            header,
            0,
            0,  # dummy
            HDI_HDDTYPE_DEFAULT,  # hddtype (0)
            ANEX86_HEADER_SIZE,  # headersize (4096)
            HDI_DATA_SIZE,  # hddsize (1,048,576)
            HDI_SECTOR_SIZE,  # sectorsize (512)
            HDI_SECTORS_PER_TRACK,  # sectors (32)
            HDI_SURFACES,  # surfaces (4)
            HDI_CYLINDERS,  # cylinders (16)
        )
        out = bytes(header) + bytes(self.data)
        assert len(out) == HDI_IMAGE_SIZE
        return out


def build_fdd_ipl(stage2_sectors: int) -> bytes:
    """Build position-independent 1024-byte PC-98 FDD IPL at C=0/H=0/R=1 (`1FC0:0000`).

    Starts with `JMP SHORT` + `NOP` + `"IPL1"` at offset `+4`, reads boot `DA/UA` from
    `[0000:0584]` (falling back to `0x90`), loads `stage2_sectors` x 1024 B starting at
    C=0/H=0/R=2 into `0800:0000` via `INT 1Bh` `AH=0x06`, and jumps to `0800:0000`.
    """
    a = X86Assembler(org=0x0000, bits=16)
    a.jmp_short("ipl_entry")
    a.nop()
    a.nop()
    a.emit_ascii("IPL1")
    assert a.pos == 8

    a.label("ipl_entry")
    a.cli()
    a.cld()
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(SS, AX)
    a.mov_r16_imm16(SP, STAGE2_STACK_TOP)

    # Read boot DA/UA from PC-98 BIOS Data Area [0000:0584]
    a.alu_r_r(ALU_XOR, AX, AX)
    a.mov_sreg_r16(DS, AX)
    a.mov_al_m16(0x0584)
    a.test_r8_r8(AL, AL)
    a.jcc_short(CC_NZ, "have_daua")
    a.mov_r8_imm8(AL, 0x90)
    a.label("have_daua")

    # INT 1Bh AH=0x56 (MFM+Seek Read Data): BX=bytes, CH=3 (1024 B), CL=0, DH=0, DL=2, ES:BP=0800:0000
    a.mov_r8_imm8(AH, 0x56)
    a.mov_r16_imm16(BX, stage2_sectors * FDI_SECTOR_SIZE)
    a.mov_r8_imm8(CH, FDI_SECTOR_SIZE_CODE)
    a.mov_r8_imm8(CL, 0x00)
    a.mov_r8_imm8(DH, 0x00)
    a.mov_r8_imm8(DL, 0x02)
    a.mov_r16_imm16(BP, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, BP)
    a.alu_r_r(ALU_XOR, BP, BP)
    a.sti()
    a.int_n(0x1B)

    a.jmp_far16(STAGE2_SEGMENT, 0x0000)
    raw = a.finalize()
    if len(raw) > FDI_SECTOR_SIZE:
        raise RuntimeError(f"FDD IPL exceeded {FDI_SECTOR_SIZE} bytes: {len(raw)}")
    return raw.ljust(FDI_SECTOR_SIZE, b"\x00")


def build_hdd_ipl(stage2_sectors: int) -> bytes:
    """Build position-independent 512-byte PC-98 HDD IPL at LBA 0 (`1FC0:0000`/`1FE0:0000`).

    Starts with `JMP SHORT` + `NOP` + `"IPL1"` at offset `+4`, ends with `0x55 0xAA` at
    `+510..+511`, reads boot `DA/UA` from `[0000:0584]` (falling back to `0x80`), loads
    Stage 2 from LBA 32 (`C=0/H=1/S=0`) via `INT 1Bh` `AH=0x06` into `0800:0000`, and jumps
    to `0800:0000`.
    """
    a = X86Assembler(org=0x0000, bits=16)
    a.jmp_short("ipl_entry")
    a.nop()
    a.nop()
    a.emit_ascii("IPL1")
    assert a.pos == 8

    a.label("ipl_entry")
    a.cli()
    a.cld()
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(SS, AX)
    a.mov_r16_imm16(SP, STAGE2_STACK_TOP)

    a.alu_r_r(ALU_XOR, AX, AX)
    a.mov_sreg_r16(DS, AX)
    a.mov_al_m16(0x0584)
    a.test_r8_r8(AL, AL)
    a.jcc_short(CC_NZ, "have_daua")
    a.mov_r8_imm8(AL, 0x80)
    a.label("have_daua")

    # INT 1Bh AH=0x06 (Read Data, HDD CHS): CX=0 (cyl 0), DH=1 (head 1 -> LBA 32), DL=0 (sect 0)
    a.mov_r8_imm8(AH, 0x06)
    a.mov_r16_imm16(BX, stage2_sectors * HDI_SECTOR_SIZE)
    a.alu_r_r(ALU_XOR, CX, CX)
    a.mov_r8_imm8(DH, 0x01)
    a.mov_r8_imm8(DL, 0x00)
    a.mov_r16_imm16(BP, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, BP)
    a.alu_r_r(ALU_XOR, BP, BP)
    a.sti()
    a.int_n(0x1B)

    a.jmp_far16(STAGE2_SEGMENT, 0x0000)
    raw = a.finalize()
    if len(raw) > HDI_SECTOR_SIZE - 2:
        raise RuntimeError(f"HDD IPL exceeded {HDI_SECTOR_SIZE - 2} bytes: {len(raw)}")
    return raw.ljust(HDI_SECTOR_SIZE - 2, b"\x00") + b"\x55\xAA"


def _emit_standard_vsync_loop(a: X86Assembler, heartbeat_tvram_off: int | None = None) -> None:
    """Install IRQ2 VSync handler, mask PIC to IRQ2 only, and enter HLT heartbeat loop."""
    a.emit_install_ivt_vector(0x0A, "isr_vsync")
    a.out8(0x02, 0xFB)  # Master PIC IMR: unmask IRQ2 (VSync) only
    a.out8(0x0A, 0xFF)  # Slave PIC IMR: mask all
    a.out8(0x64, 0x00)  # Re-arm CRTC VSync IRQ
    a.sti()

    a.label("main_loop")
    a.hlt()
    if heartbeat_tvram_off is not None:
        a.mov_al_m16(TELEMETRY_OFF + 0x0E)
        a.alu_r8_imm8(ALU_AND, AL, 0x07)
        a.alu_r8_imm8(ALU_ADD, AL, ord("0"))
        a.mov_r8_imm8(AH, 0x00)
        a.mov_r16_imm16(DX, 0xA000)
        a.mov_sreg_r16(ES, DX)
        a.mov_m16_ax(heartbeat_tvram_off, ES)
    a.jmp_short("main_loop")

    a.label("isr_vsync")
    a.push_r(AX)
    a.push_sreg(DS)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.inc_m16(TELEMETRY_OFF + 0x0E)
    a.out8(0x64, 0x00)  # Re-arm VSync IRQ
    a.out8(0x00, 0x20)  # Master PIC EOI
    a.pop_sreg(DS)
    a.pop_r(AX)
    a.iret()


# =============================================================================
# Disk 1: `pc98-ipl-gdc-kanji.fdi`
# =============================================================================

def _build_disk1_ipl_gdc_kanji() -> bytes:
    """Disk 1: INT 18h + Master uPD7220 Text GDC (80x25 attrs) + CG port ANK & JIS L1/L2."""
    a = X86Assembler(org=0x0000, linear_base=STAGE2_LINEAR_BASE, bits=16)
    a.emit_stage2_prologue()

    # 1. Exercise INT 18h CRT / Keyboard / GDC services
    a.mov_r16_imm16(AX, 0x0A00)  # AH=0Ah Set CRT mode (80x25 normal)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x16)  # AH=16h Init TVRAM (DH=' ', DL=0xE1 visible white)
    a.mov_r16_imm16(DX, 0x20E1)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x0C)  # AH=0Ch Start text display
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x11)  # AH=11h Show hardware cursor
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x13)  # AH=13h Set cursor position (row 12, col 2)
    a.mov_r16_imm16(DX, (12 * 80 + 2) * 2)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x01)  # AH=01h Sense keyboard buffer status
    a.int_n(0x18)
    a.mov_m16_ax(TELEMETRY_OFF + 0x04)
    a.mov_r8_imm8(AH, 0x02)  # AH=02h Sense shift key status
    a.int_n(0x18)
    a.mov_m16_al(TELEMETRY_OFF + 0x06)

    # Start Slave GDC 640x400 16-color graphics overlay for CG glyph verification tiles
    a.mov_r8_imm8(AH, 0x42)  # AH=42h Set graphics display area
    a.mov_r8_imm8(CH, 0xC0)  # 640x400 color
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x40)  # AH=40h Start graphics display
    a.int_n(0x18)

    # Direct Master uPD7220 ($60/$62) + Mode F/F ($68) + Slave GDC ($A2/$A4/$A6) + 16-col palette
    a.in8(0x60)
    a.mov_m16_al(TELEMETRY_OFF + 0x02)
    a.out8(0x68, 0x0F)  # Display ON
    a.out8(0x68, 0x0A)  # KAC=0 (CG code access mode)
    a.out8(0x68, 0x00)  # ATR-SEL=0 (VL vertical-line attribute mode for Row 4 VLINE sample)
    a.out8(0x62, 0x0D)  # Master GDC START
    a.out8(0xA4, 0x00)  # Display page 0
    a.out8(0xA6, 0x00)  # Draw page 0
    a.out8(0xA2, 0x0D)  # Slave GDC START
    a.out8(0x6A, 0x01)  # 16-color analog palette mode
    a.set_palette16(0, 1, 1, 4)  # Deep navy backdrop
    a.set_palette16(2, 2, 15, 3)  # Crimson FAIL
    a.set_palette16(4, 14, 2, 5)  # Emerald PASS
    a.set_palette16(5, 14, 2, 15)  # Bright Cyan (ANK & JIS L1)
    a.set_palette16(6, 13, 15, 2)  # Warm Gold (JIS L2)
    a.set_palette16(7, 15, 15, 15)  # Crisp White

    a.call_near("gv_clear4")

    # 2. Populate 80x25 TVRAM ($A0000) & Attribute VRAM ($A2000)
    # Row 0: Title (Cyan 0xA1)
    a.mov_r16_imm16(SI, "str_title")
    a.mov_r16_imm16(DI, (0 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xA1)
    a.call_near("tv_puts")

    # Row 2: All 8 PC-98 text colors
    color_samples = (
        ("BLK ", 0x05),  # Black reversed so visible
        ("BLU ", 0x21),
        ("RED ", 0x41),
        ("MAG ", 0x61),
        ("GRN ", 0x81),
        ("CYN ", 0xA1),
        ("YEL ", 0xC1),
        ("WHT ", 0xE1),
    )
    for idx, (_lbl_txt, attr) in enumerate(color_samples):
        a.mov_r16_imm16(SI, f"str_col_{idx}")
        a.mov_r16_imm16(DI, (2 * 80 + 2 + idx * 5) * 2)
        a.mov_r8_imm8(BL, attr)
        a.call_near("tv_puts")

    # Row 4: PC-98 attribute flags (Normal, Reverse, Underline, VLine, Blink, Secret)
    attr_samples = (
        ("NORMAL", 0xE1, 2),
        ("REVERSE", 0xE5, 10),
        ("UNDERLINE", 0xE9, 19),
        ("VLINE", 0xF1, 30),
        ("BLINK", 0xE3, 37),
        ("SECRET", 0xE0, 44),
    )
    for idx, (_txt, attr, col) in enumerate(attr_samples):
        a.mov_r16_imm16(SI, f"str_attr_{idx}")
        a.mov_r16_imm16(DI, (4 * 80 + col) * 2)
        a.mov_r8_imm8(BL, attr)
        a.call_near("tv_puts")

    # Row 6: Native TVRAM JIS Level 1 & Level 2 Kanji cells
    a.mov_r16_imm16(SI, "str_tv_kanji")
    a.mov_r16_imm16(DI, (6 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xE1)
    a.call_near("tv_puts")

    l1_kanji = (0x467C, 0x4B5C, 0x386C, 0x3441)  # 日 本 語 漢
    l2_kanji = (0x5021, 0x5022, 0x6021, 0x7021)  # 弌 丐 怺 熙

    for idx, jis in enumerate(l1_kanji):
        w_left, w_right = pc98_tvram_kanji_words(jis)
        off = (6 * 80 + 18 + idx * 3) * 2
        a.mov_r16_imm16(DX, 0xA000)
        a.mov_sreg_r16(ES, DX)
        a.mov_m16_imm16(off, w_left, ES)
        a.mov_m16_imm16(off + 2, w_right, ES)
        a.mov_r16_imm16(DX, 0xA200)
        a.mov_sreg_r16(ES, DX)
        a.mov_m16_imm16(off, 0x00A1, ES)
        a.mov_m16_imm16(off + 2, 0x00A1, ES)

    for idx, jis in enumerate(l2_kanji):
        w_left, w_right = pc98_tvram_kanji_words(jis)
        off = (6 * 80 + 36 + idx * 3) * 2
        a.mov_r16_imm16(DX, 0xA000)
        a.mov_sreg_r16(ES, DX)
        a.mov_m16_imm16(off, w_left, ES)
        a.mov_m16_imm16(off + 2, w_right, ES)
        a.mov_r16_imm16(DX, 0xA200)
        a.mov_sreg_r16(ES, DX)
        a.mov_m16_imm16(off, 0x00C1, ES)
        a.mov_m16_imm16(off + 2, 0x00C1, ES)

    # Row 8: CG Port verification heading
    a.mov_r16_imm16(SI, "str_cg_hdr")
    a.mov_r16_imm16(DI, (8 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xE1)
    a.call_near("tv_puts")

    # 3. CG Port ($A1/$A3/$A5/$A9) verification: ANK + JIS L1 + JIS L2 -> GVRAM $A8000/$B8000/$B0000
    # 3a. ANK glyphs ('P', 'C', '9', '8') -> Cyan (Plane 0 $A8000 + Plane 2 $B8000), y = 176..191
    a.mov_r8_imm8(BL, 0x00)  # OR checksum accumulator
    for idx, ch in enumerate(b"PC98"):
        p_a1, p_a3 = pc98_cg_ports_for_jis(ch)
        a.mov_r8_imm8(AH, p_a1)
        a.mov_r8_imm8(AL, p_a3)
        a.mov_r16_imm16(DI, 176 * 80 + 4 + idx * 2)
        a.call_near("cg_blit_ank_cyan")
    a.mov_r8_r8(AL, BL)
    a.mov_m16_al(TELEMETRY_OFF + 0x08)  # ANK checksum

    # 3b. JIS Level 1 Kanji -> Cyan ($A8000 + $B8000), y = 208..223
    a.mov_r8_imm8(BL, 0x00)
    for idx, jis in enumerate(l1_kanji):
        p_a1, p_a3 = pc98_cg_ports_for_jis(jis)
        a.mov_r8_imm8(AH, p_a1)
        a.mov_r8_imm8(AL, p_a3)
        a.mov_r16_imm16(DI, 208 * 80 + 4 + idx * 4)
        a.call_near("cg_blit_kanji_cyan")
    a.mov_r8_r8(AL, BL)
    a.mov_m16_al(TELEMETRY_OFF + 0x09)  # L1 checksum

    # 3c. JIS Level 2 Kanji -> Gold ($B0000 + $B8000), y = 240..255
    a.mov_r8_imm8(BL, 0x00)
    for idx, jis in enumerate(l2_kanji):
        p_a1, p_a3 = pc98_cg_ports_for_jis(jis)
        a.mov_r8_imm8(AH, p_a1)
        a.mov_r8_imm8(AL, p_a3)
        a.mov_r16_imm16(DI, 240 * 80 + 4 + idx * 4)
        a.call_near("cg_blit_kanji_gold")
    a.mov_r8_r8(AL, BL)
    a.mov_m16_al(TELEMETRY_OFF + 0x0A)  # L2 checksum

    # Self-check: all three CG OR-checksums must be non-zero!
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x08, 0)
    a.jcc_short(CC_Z, "cg_fail")
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x09, 0)
    a.jcc_short(CC_Z, "cg_fail")
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x0A, 0)
    a.jcc_short(CC_Z, "cg_fail")

    # PASS banner + Emerald GVRAM bar
    a.mov_r16_imm16(SI, "str_cg_pass")
    a.mov_r16_imm16(DI, (10 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0x81)
    a.call_near("tv_puts")
    a.mov_r16_imm16(DI, 280 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 12)
    a.mov_r8_imm8(AL, 4)  # Emerald
    a.call_near("gv_fill_bar")
    a.jmp_short("cg_done")

    a.label("cg_fail")
    a.mov_r16_imm16(SI, "str_cg_fail")
    a.mov_r16_imm16(DI, (10 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0x41)
    a.call_near("tv_puts")
    a.mov_r16_imm16(DI, 280 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 12)
    a.mov_r8_imm8(AL, 2)  # Crimson
    a.call_near("gv_fill_bar")

    a.label("cg_done")
    # Decorative white horizontal rule at y = 308
    a.mov_r16_imm16(DI, 308 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 4)
    a.mov_r8_imm8(AL, 7)
    a.call_near("gv_fill_bar")

    # Ready signature & VSync heartbeat loop
    a.mov_m16_imm8(TELEMETRY_OFF + 0x00, 0x91)
    _emit_standard_vsync_loop(a, heartbeat_tvram_off=(12 * 80 + 4) * 2)

    # ---- Disk 1 Subroutines ----
    # cg_blit_ank_cyan: AH=$A1(0), AL=$A3(code), DI=gvram off, BL|=bytes
    a.label("cg_blit_ank_cyan")
    a.push_r(CX)
    a.push_r(DX)
    a.push_r(DI)
    a.push_sreg(ES)
    a.push_r(AX)
    a.mov_r8_r8(AL, AH)
    a.out_imm8_al(0xA1)
    a.pop_r(AX)
    a.out_imm8_al(0xA3)
    a.mov_r16_imm16(CX, 0)
    a.label("ank_row")
    a.mov_r8_r8(AL, CL)
    a.alu_r8_imm8(ALU_OR, AL, 0x20)  # bit 5 = 1 (left/ANK)
    a.out_imm8_al(0xA5)
    a.in_al_imm8(0xA9)
    a.alu_r8_r8(ALU_OR, BL, AL)
    a.mov_r16_imm16(DX, 0xA800)
    a.mov_sreg_r16(ES, DX)
    a.mov_mem16_rm_r8(5, AL, None, ES)
    a.mov_r16_imm16(DX, 0xB800)
    a.mov_sreg_r16(ES, DX)
    a.mov_mem16_rm_r8(5, AL, None, ES)
    a.alu_r_imm8(ALU_ADD, DI, 80)
    a.inc_r(CX)
    a.alu_r_imm8(ALU_CMP, CX, 16)
    a.jcc_short(CC_B, "ank_row")
    a.pop_sreg(ES)
    a.pop_r(DI)
    a.pop_r(DX)
    a.pop_r(CX)
    a.ret()

    # cg_blit_kanji_cyan: AH=$A1, AL=$A3, DI=gvram off -> Plane 0 ($A8000) + Plane 2 ($B8000)
    a.label("cg_blit_kanji_cyan")
    a.mov_r16_imm16(DX, 0xA800)
    a.jmp_short("cg_blit_kanji_common")

    # cg_blit_kanji_gold: AH=$A1, AL=$A3, DI=gvram off -> Plane 1 ($B0000) + Plane 2 ($B8000)
    a.label("cg_blit_kanji_gold")
    a.mov_r16_imm16(DX, 0xB000)

    a.label("cg_blit_kanji_common")
    a.push_r(CX)
    a.push_r(SI)
    a.push_r(DI)
    a.push_sreg(ES)
    a.mov_r_r(SI, DX)  # SI = first plane segment ($A800 or $B000)
    a.push_r(AX)
    a.mov_r8_r8(AL, AH)
    a.out_imm8_al(0xA1)
    a.pop_r(AX)
    a.out_imm8_al(0xA3)
    a.mov_r16_imm16(CX, 0)
    a.label("kj_row")
    # Left half: $A5 = 0x20 | row
    a.mov_r8_r8(AL, CL)
    a.alu_r8_imm8(ALU_OR, AL, 0x20)
    a.out_imm8_al(0xA5)
    a.in_al_imm8(0xA9)
    a.alu_r8_r8(ALU_OR, BL, AL)
    a.mov_sreg_r16(ES, SI)
    a.mov_mem16_rm_r8(5, AL, None, ES)
    a.mov_r16_imm16(DX, 0xB800)
    a.mov_sreg_r16(ES, DX)
    a.mov_mem16_rm_r8(5, AL, None, ES)
    # Right half: $A5 = row (bit 5 = 0)
    a.mov_r8_r8(AL, CL)
    a.out_imm8_al(0xA5)
    a.in_al_imm8(0xA9)
    a.alu_r8_r8(ALU_OR, BL, AL)
    a.mov_sreg_r16(ES, SI)
    a.mov_mem16_rm_r8(5, AL, 1, ES)
    a.mov_r16_imm16(DX, 0xB800)
    a.mov_sreg_r16(ES, DX)
    a.mov_mem16_rm_r8(5, AL, 1, ES)
    a.alu_r_imm8(ALU_ADD, DI, 80)
    a.inc_r(CX)
    a.alu_r_imm8(ALU_CMP, CX, 16)
    a.jcc_short(CC_B, "kj_row")
    a.pop_sreg(ES)
    a.pop_r(DI)
    a.pop_r(SI)
    a.pop_r(CX)
    a.ret()

    a.emit_tvram_helpers("tv")
    a.emit_gvram4_helpers("gv")

    # ---- String Constants ----
    a.label("str_title")
    a.emit_ascii("NEC PC-9801 / PC-9821 GDC 80x25 + JIS KANJI OPEN TEST", True)
    for idx, (txt, _attr) in enumerate(color_samples):
        a.label(f"str_col_{idx}")
        a.emit_ascii(txt, True)
    for idx, (txt, _attr, _col) in enumerate(attr_samples):
        a.label(f"str_attr_{idx}")
        a.emit_ascii(txt, True)
    a.label("str_tv_kanji")
    a.emit_ascii("TVRAM JIS L1/L2:", True)
    a.label("str_cg_hdr")
    a.emit_ascii("CG PORT ($A1/$A3/$A5/$A9) ANK + L1 (CYAN) + L2 (GOLD):", True)
    a.label("str_cg_pass")
    a.emit_ascii("CG PORT VERIFICATION: PASS (ANK + JIS L1 + JIS L2 NON-ZERO)", True)
    a.label("str_cg_fail")
    a.emit_ascii("CG PORT VERIFICATION: FAIL (ZERO GLYPH READBACK)", True)

    stage2 = a.finalize()
    fdi = FdiBuilder()
    sectors = fdi.write_stage2(stage2)
    fdi.write_sector(0, 0, 1, build_fdd_ipl(sectors))
    return fdi.to_bytes()


# =============================================================================
# Disk 2: `pc98-grcg-egc-16col.fdi`
# =============================================================================

def _build_disk2_grcg_egc_16col() -> bytes:
    """Disk 2: 640x400 4-plane 16-col palette, GRCG TDW/RMW/TCR, EGC ROP/shift & live input strip."""
    a = X86Assembler(org=0x0000, linear_base=STAGE2_LINEAR_BASE, bits=16)
    a.emit_stage2_prologue()

    # Clear TVRAM with concise row-0 banner; enable Slave GDC 640x400 16-color
    a.mov_r16_imm16(AX, 0x0A00)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x16)
    a.mov_r16_imm16(DX, 0x20E1)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x0C)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x12)  # Hide cursor
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x42)
    a.mov_r8_imm8(CH, 0xC0)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x40)
    a.int_n(0x18)

    a.out8(0xA4, 0x00)
    a.out8(0xA6, 0x00)
    a.out8(0xA2, 0x0D)
    a.out8(0x6A, 0x01)  # 16-color GRB444 analog palette

    # Vivid 16-color GRB444 palette ($A8/$AA/$AC/$AE)
    palette16 = (
        (1, 1, 3),  # 0: Midnight indigo backdrop
        (2, 2, 14),  # 1: Cobalt blue
        (2, 14, 3),  # 2: Crimson red
        (3, 13, 14),  # 3: Orchid magenta
        (13, 2, 4),  # 4: Forest emerald
        (14, 2, 15),  # 5: Electric cyan
        (12, 15, 2),  # 6: Solar gold
        (13, 13, 13),  # 7: Silver
        (5, 5, 8),  # 8: Slate gray
        (6, 5, 15),  # 9: Sky blue
        (15, 4, 7),  # 10: Bright emerald PASS
        (5, 15, 11),  # 11: Neon rose
        (15, 9, 2),  # 12: Lime chartreuse
        (15, 6, 15),  # 13: Aqua ice
        (14, 15, 6),  # 14: Warm amber
        (15, 15, 14),  # 15: Dynamic white (animated)
    )
    for idx, (g, r, b) in enumerate(palette16):
        a.set_palette16(idx, g, r, b)

    a.call_near("gv_clear4")
    a.mov_r16_imm16(SI, "str_title")
    a.mov_r16_imm16(DI, 2 * 2)
    a.mov_r8_imm8(BL, 0xE1)
    a.call_near("tv_puts")

    # Section A (y = 24..71): Direct 4-plane planar GVRAM ($A8000/$B0000/$B8000/$E0000)
    # 16 vertical color bars (each 5 bytes = 40 px wide across 80 bytes = 640 px)
    a.out8(0x7C, 0x00)
    for plane_bit, seg in enumerate((0xA800, 0xB000, 0xB800, 0xE000)):
        a.mov_r16_imm16(AX, seg)
        a.mov_sreg_r16(ES, AX)
        a.mov_r16_imm16(DI, 24 * 80)
        a.mov_r16_imm16(DX, 48)
        a.label(f"p{plane_bit}_row")
        for color in range(16):
            fill = 0xFF if ((color >> plane_bit) & 1) else 0x00
            a.mov_r8_imm8(AL, fill)
            a.mov_r16_imm16(CX, 5)
            a.rep()
            a.stosb()
        a.dec_r(DX)
        a.jcc_short(CC_NZ, f"p{plane_bit}_row")

    # Section B (y = 80..151): GRCG ($7C/$7E) TDW, TCR self-check & RMW checkerboard
    # B1. TDW ($7C=0x80) fill y = 80..103 with Color 11 (B=1, R=1, G=0, E=1)
    a.set_grcg_color(11, rmw=False)
    a.mov_r16_imm16(AX, 0xA800)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(DI, 80 * 80)
    a.mov_r16_imm16(CX, 24 * 80)
    a.mov_r8_imm8(AL, 0x00)  # CPU byte ignored in TDW
    a.rep()
    a.stosb()

    # B2. TCR ($7C=0x80 readback): matching tiles -> 0xFF, mismatching tiles -> 0x00
    a.mov_al_m16(80 * 80, ES)
    a.mov_m16_al(TELEMETRY_OFF + 0x01)  # Expect 0xFF
    a.set_grcg_color(10, rmw=False)  # Mismatch Color 10 vs stored Color 11
    a.mov_al_m16(80 * 80, ES)
    a.mov_m16_al(TELEMETRY_OFF + 0x02)  # Expect 0x00

    # B3. RMW ($7C=0xC0): Base Color 3 via TDW on y=112..143, then RMW Color 14 with 0xAA/0x55
    a.set_grcg_color(3, rmw=False)
    a.mov_r16_imm16(DI, 112 * 80)
    a.mov_r16_imm16(CX, 32 * 80)
    a.mov_r8_imm8(AL, 0xFF)
    a.rep()
    a.stosb()

    a.set_grcg_color(14, rmw=True)  # RMW Color 14
    a.mov_r16_imm16(DI, 112 * 80)
    a.mov_r16_imm16(DX, 32)
    a.label("rmw_row")
    a.mov_r8_r8(AL, DL)
    a.alu_r8_imm8(ALU_AND, AL, 0x01)
    a.jcc_short(CC_Z, "rmw_even")
    a.mov_r8_imm8(AL, 0xAA)
    a.jmp_short("rmw_go")
    a.label("rmw_even")
    a.mov_r8_imm8(AL, 0x55)
    a.label("rmw_go")
    a.mov_r16_imm16(CX, 80)
    a.rep()
    a.stosb()
    a.dec_r(DX)
    a.jcc_short(CC_NZ, "rmw_row")
    a.out8(0x7C, 0x00)

    # Section C (y = 160..263): EGC ($6A=0x05, 0x07; $4A0..$4AE) 16-bit ROP & bit-shift blitter
    a.out8(0x6A, 0x05)  # Unlock extended mode F/F2
    a.out8(0x6A, 0x07)  # Enable EGC
    a.out8(0x7C, 0x80)  # Enable GRCG/EGC gate

    # C1. EGC 16-bit FGC Solid Fill (y = 160..191, Color 9 Sky Blue)
    a.out16(0x04A0, 0xFFF0)  # All 4 planes active
    a.out16(0x04A2, 0x40FF)  # Pattern source = FGC ($4A6)
    a.out16(0x04A4, 0x0CF0)  # ROP=0xF0 (Pattern copy), CPU write
    a.out16(0x04A6, 0x0009)  # FGC = Color 9
    a.out16(0x04A8, 0xFFFF)  # Full 16-bit mask
    a.out16(0x04AC, 0x0000)  # 0-bit shift, forward
    a.mov_r16_imm16(AX, 0xA800)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(DI, 160 * 80)
    a.mov_r16_imm16(BX, 32)
    a.label("egc_fill_row")
    a.out16(0x04AE, 639)  # 640 bits (40 words)
    a.mov_r16_imm16(AX, 0xFFFF)
    a.mov_r16_imm16(CX, 40)
    a.rep()
    a.stosw()
    a.dec_r(BX)
    a.jcc_short(CC_NZ, "egc_fill_row")

    # C2. EGC Bit-Shifted 4-px VRAM-to-VRAM Copy (y=24..55 -> y=200..231, ROP=0xCC)
    a.out16(0x04A0, 0xFFF0)
    a.out16(0x04A2, 0x00FF)
    a.out16(0x04A4, 0x08CC)  # ROP=0xCC (Source copy), VRAM read -> shifter -> VRAM write
    a.out16(0x04A8, 0xFFFF)
    a.push_sreg(DS)
    a.mov_r16_imm16(AX, 0xA800)
    a.mov_sreg_r16(DS, AX)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, 24 * 80)
    a.mov_r16_imm16(DI, 200 * 80)
    a.mov_r16_imm16(BX, 32)
    a.label("egc_copy_row")
    a.out16(0x04AC, 0x0040)  # dst bit offset = 4 (4-pixel right shift!)
    a.out16(0x04AE, 607)  # 608 bits (38 words)
    a.push_r(SI)
    a.push_r(DI)
    a.mov_r16_imm16(CX, 38)
    a.rep()
    a.movsw()
    a.pop_r(DI)
    a.pop_r(SI)
    a.alu_r_imm8(ALU_ADD, SI, 80)
    a.alu_r_imm8(ALU_ADD, DI, 80)
    a.dec_r(BX)
    a.jcc_short(CC_NZ, "egc_copy_row")
    a.pop_sreg(DS)

    # C3. EGC ROP XOR (0x5A = P ^ D) across y = 236..255 with Color 6
    a.out16(0x04A0, 0xFFF0)
    a.out16(0x04A2, 0x40FF)
    a.out16(0x04A4, 0x0C5A)  # ROP=0x5A (Pattern XOR Dest), CPU write
    a.out16(0x04A6, 0x0006)
    a.out16(0x04A8, 0xFFFF)
    a.out16(0x04AC, 0x0000)
    a.mov_r16_imm16(DI, 236 * 80)
    a.mov_r16_imm16(BX, 20)
    a.label("egc_xor_row")
    a.out16(0x04AE, 639)
    a.mov_r16_imm16(AX, 0xAAAA)
    a.mov_r16_imm16(CX, 40)
    a.rep()
    a.stosw()
    a.dec_r(BX)
    a.jcc_short(CC_NZ, "egc_xor_row")

    # Disable EGC cleanly
    a.out8(0x7C, 0x00)
    a.out8(0x6A, 0x06)
    a.out8(0x6A, 0x04)

    # TCR Self-Check PASS/FAIL badge at y = 264..279
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x01, 0xFF)
    a.jcc_short(CC_NE, "tcr_fail")
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x02, 0x00)
    a.jcc_short(CC_NE, "tcr_fail")
    a.mov_r8_imm8(AL, 10)  # Emerald PASS
    a.jmp_short("tcr_draw")
    a.label("tcr_fail")
    a.mov_r8_imm8(AL, 2)  # Crimson FAIL
    a.label("tcr_draw")
    a.mov_r16_imm16(DI, 264 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 14)
    a.call_near("gv_fill_bar")

    # Section D (y = 288..395): Live Keyboard (16x8) + Bus Mouse + 2P OPN Joypad Input Strip
    # Initialize Bus Mouse i8255 ($7FDF = 0x93, $7FDD = 0x00) & OPN SSG Port A=in/Port B=out
    a.out8(0x7FDF, 0x93)
    a.out8(0x7FDD, 0x00)
    a.opn0(0x07, 0xBF)  # SSG Reg 7: Port A input (bit 6=0), Port B output (bit 7=1)

    # Initialize Bus Mouse accumulated cursor at center (32, 8)
    a.mov_m16_imm8(TELEMETRY_OFF + 0x10, 32)  # mouse_x (0..63)
    a.mov_m16_imm8(TELEMETRY_OFF + 0x11, 8)  # mouse_y (0..15)
    a.mov_m16_imm8(TELEMETRY_OFF + 0x00, 0x92)

    # Install VSync IRQ2 ISR and enter interactive per-frame loop
    a.emit_install_ivt_vector(0x0A, "isr_vsync")
    a.out8(0x02, 0xFB)
    a.out8(0x0A, 0xFF)
    a.out8(0x64, 0x00)
    a.sti()

    a.label("main_loop")
    a.hlt()

    # 1) Animate Palette 15 smoothly with frame counter
    a.mov_al_m16(TELEMETRY_OFF + 0x0E)
    a.alu_r8_imm8(ALU_AND, AL, 0x0F)
    a.mov_r8_r8(BL, AL)
    a.out8(0xA8, 15)
    a.mov_r8_imm8(AL, 15)
    a.out_imm8_al(0xAA)  # G = 15
    a.mov_r8_r8(AL, BL)
    a.out_imm8_al(0xAC)  # R = frame & 15
    a.mov_r8_imm8(AL, 15)
    a.alu_r8_r8(ALU_SUB, AL, BL)
    a.out_imm8_al(0xAE)  # B = 15 - (frame & 15)

    # 2) Sample all 16 rows of 16x8 PC-98 Keyboard Matrix via INT 18h AH=0x04
    a.mov_r16_imm16(DI, TELEMETRY_OFF + 0x100)
    a.mov_r16_imm16(CX, 0)
    a.label("kbd_scan")
    a.mov_r8_imm8(AH, 0x04)
    a.mov_r8_r8(AL, CL)
    a.int_n(0x18)
    a.mov_mem16_rm_r8(5, AH, None, DS)  # [DS:DI] = AH (8-bit row bitmap)
    a.inc_r(DI)
    a.inc_r(CX)
    a.alu_r_imm8(ALU_CMP, CX, 16)
    a.jcc_short(CC_B, "kbd_scan")

    # 3) Sample PC-98 Bus Mouse ($7FD9/$7FDD): 4 nibbles + L/R buttons (preserve DX across out8/in8!)
    a.out8(0x7FDD, 0x80)  # Latch + X low + buttons (bits 7=L, 5=R active-low)
    a.in8(0x7FD9)
    a.mov_r8_r8(BH, AL)  # Save buttons in BH
    a.alu_r8_imm8(ALU_AND, AL, 0x0F)
    a.mov_r8_r8(BL, AL)  # BL = dx_lo
    a.out8(0x7FDD, 0xA0)  # X high
    a.in8(0x7FD9)
    a.mov_r8_imm8(CL, 4)
    a.shift_r8_cl(SHIFT_SHL, AL)
    a.alu_r8_r8(ALU_OR, BL, AL)  # BL = signed dx
    a.out8(0x7FDD, 0xC0)  # Y low
    a.in8(0x7FD9)
    a.alu_r8_imm8(ALU_AND, AL, 0x0F)
    a.mov_r8_r8(CH, AL)  # CH = dy_lo (not clobbered by 16-bit I/O DX)
    a.out8(0x7FDD, 0xE0)  # Y high
    a.in8(0x7FD9)
    a.shift_r8_cl(SHIFT_SHL, AL)
    a.alu_r8_r8(ALU_OR, CH, AL)  # CH = signed dy
    a.out8(0x7FDD, 0x00)  # Release & clear mouse counters

    # Accumulate (dx, dy) into telemetry mouse_x / mouse_y (wrap 0..63 / 0..15)
    a.mov_al_m16(TELEMETRY_OFF + 0x10)
    a.alu_r8_r8(ALU_ADD, AL, BL)
    a.alu_r8_imm8(ALU_AND, AL, 0x3F)
    a.mov_m16_al(TELEMETRY_OFF + 0x10)
    a.mov_al_m16(TELEMETRY_OFF + 0x11)
    a.alu_r8_r8(ALU_ADD, AL, CH)
    a.alu_r8_imm8(ALU_AND, AL, 0x0F)
    a.mov_m16_al(TELEMETRY_OFF + 0x11)
    # Invert active-low button bits (bit 7=L, bit 5=R) -> [TELEMETRY+0x12]
    a.mov_r8_r8(AL, BH)
    a.not_r8(AL)
    a.alu_r8_imm8(ALU_AND, AL, 0xA0)
    a.mov_m16_al(TELEMETRY_OFF + 0x12)

    # 4) Sample 2P OPN/Atari Joypads ($188/$18A reg $0E/$0F, bit 6 selects P1=0/P2=1)
    a.opn0(0x0F, 0x80)  # Select P1 (bit 6 = 0)
    a.out8(0x188, 0x0E)
    a.in8(0x18A)
    a.not_r8(AL)
    a.alu_r8_imm8(ALU_AND, AL, 0x3F)
    a.mov_m16_al(TELEMETRY_OFF + 0x14)  # P1 buttons
    a.opn0(0x0F, 0xC0)  # Select P2 (bit 6 = 1)
    a.out8(0x188, 0x0E)
    a.in8(0x18A)
    a.not_r8(AL)
    a.alu_r8_imm8(ALU_AND, AL, 0x3F)
    a.mov_m16_al(TELEMETRY_OFF + 0x15)  # P2 buttons

    # 5) Render live Input Strip in GVRAM (y = 288..395) via GRCG
    # 5a. Clear input strip backdrop (y = 288..395 -> Color 0)
    a.mov_r16_imm16(DI, 288 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 108)
    a.mov_r8_imm8(AL, 0)
    a.call_near("gv_fill_bar")

    # 5b. Frame progress marker (y = 292..299, Color 15 dynamic)
    a.mov_al_m16(TELEMETRY_OFF + 0x0E)
    a.alu_r8_imm8(ALU_AND, AL, 0x3F)
    a.mov_r8_imm8(AH, 0x00)
    a.alu_r16_imm16(ALU_ADD, AX, 292 * 80 + 8)
    a.mov_r_r(DI, AX)
    a.mov_r16_imm16(CX, 2)
    a.mov_r16_imm16(DX, 8)
    a.mov_r8_imm8(AL, 15)
    a.call_near("gv_fill_bar")

    # 5c. 16x8 Keyboard Matrix visualizer (y = 308..327: 16 groups side by side, 4 bytes each!)
    # Draw slate base track then overlay RMW Gold bits for pressed keys
    a.mov_r16_imm16(DI, 308 * 80 + 8)
    a.mov_r16_imm16(CX, 64)
    a.mov_r16_imm16(DX, 12)
    a.mov_r8_imm8(AL, 8)
    a.call_near("gv_fill_bar")

    a.mov_r16_imm16(AX, 0xA800)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, TELEMETRY_OFF + 0x100)
    a.mov_r16_imm16(DI, 308 * 80 + 8)
    a.set_grcg_color(14, rmw=True)  # RMW Gold for pressed key bits
    a.mov_r16_imm16(CX, 16)
    a.label("vis_kbd")
    a.lodsb()  # AL = pressed bitmap for row 0..15
    a.push_r(DI)
    a.mov_r16_imm16(DX, 12)
    a.label("vis_kbd_h")
    a.mov_mem16_rm_r8(5, AL, None, ES)
    a.mov_mem16_rm_r8(5, AL, 1, ES)
    a.alu_r_imm8(ALU_ADD, DI, 80)
    a.dec_r(DX)
    a.jcc_short(CC_NZ, "vis_kbd_h")
    a.pop_r(DI)
    a.alu_r_imm8(ALU_ADD, DI, 4)
    a.loop_short("vis_kbd")
    a.out8(0x7C, 0x00)

    # 5d. Bus Mouse X & Y markers + independent Left/Right click indicators (y = 328..365)
    # Mouse X cursor bar (y = 328..339, x = 8 + mouse_x, Color 5 Cyan)
    a.mov_al_m16(TELEMETRY_OFF + 0x10)
    a.mov_r8_imm8(AH, 0x00)
    a.alu_r16_imm16(ALU_ADD, AX, 328 * 80 + 8)
    a.mov_r_r(DI, AX)
    a.mov_r16_imm16(CX, 2)
    a.mov_r16_imm16(DX, 12)
    a.mov_r8_imm8(AL, 5)
    a.call_near("gv_fill_bar")

    # Mouse Y marker bar (y = 342..349, x = 8 + mouse_y * 4, Color 13 Aqua)
    a.mov_al_m16(TELEMETRY_OFF + 0x11)
    a.mov_r8_imm8(AH, 0x00)
    a.shift_r_1(SHIFT_SHL, AX)
    a.shift_r_1(SHIFT_SHL, AX)
    a.alu_r16_imm16(ALU_ADD, AX, 342 * 80 + 8)
    a.mov_r_r(DI, AX)
    a.mov_r16_imm16(CX, 4)
    a.mov_r16_imm16(DX, 8)
    a.mov_r8_imm8(AL, 13)
    a.call_near("gv_fill_bar")

    # Independent Left (bit 7) & Right (bit 5) mouse button indicators (y = 354..363)
    a.mov_al_m16(TELEMETRY_OFF + 0x12)
    a.test_al_imm8(0x80)
    a.jcc_short(CC_Z, "vis_mouse_nol")
    a.mov_r16_imm16(DI, 354 * 80 + 8)
    a.mov_r16_imm16(CX, 12)
    a.mov_r16_imm16(DX, 10)
    a.mov_r8_imm8(AL, 11)  # Bright rose for Left click
    a.call_near("gv_fill_bar")
    a.label("vis_mouse_nol")
    a.mov_al_m16(TELEMETRY_OFF + 0x12)
    a.test_al_imm8(0x20)
    a.jcc_short(CC_Z, "vis_mouse_nor")
    a.mov_r16_imm16(DI, 354 * 80 + 24)
    a.mov_r16_imm16(CX, 12)
    a.mov_r16_imm16(DX, 10)
    a.mov_r8_imm8(AL, 12)  # Bright lime for Right click
    a.call_near("gv_fill_bar")
    a.label("vis_mouse_nor")

    # 5e. 2P OPN Joypad indicators (y = 372..387: P1 Color 10 Emerald, P2 Color 6 Gold)
    a.set_grcg_color(10, rmw=True)
    a.mov_r16_imm16(AX, 0xA800)
    a.mov_sreg_r16(ES, AX)
    a.mov_al_m16(TELEMETRY_OFF + 0x14)
    a.alu_r8_imm8(ALU_OR, AL, 0x80)  # Anchor bit + 6 buttons
    a.mov_r16_imm16(DI, 372 * 80 + 8)
    a.mov_r16_imm16(DX, 12)
    a.label("vis_p1")
    a.mov_mem16_rm_r8(5, AL, None, ES)
    a.mov_mem16_rm_r8(5, AL, 1, ES)
    a.alu_r_imm8(ALU_ADD, DI, 80)
    a.dec_r(DX)
    a.jcc_short(CC_NZ, "vis_p1")

    a.set_grcg_color(6, rmw=True)
    a.mov_al_m16(TELEMETRY_OFF + 0x15)
    a.alu_r8_imm8(ALU_OR, AL, 0x80)
    a.mov_r16_imm16(DI, 372 * 80 + 24)
    a.mov_r16_imm16(DX, 12)
    a.label("vis_p2")
    a.mov_mem16_rm_r8(5, AL, None, ES)
    a.mov_mem16_rm_r8(5, AL, 1, ES)
    a.alu_r_imm8(ALU_ADD, DI, 80)
    a.dec_r(DX)
    a.jcc_short(CC_NZ, "vis_p2")
    a.out8(0x7C, 0x00)

    a.jmp_near("main_loop")

    # VSync ISR
    a.label("isr_vsync")
    a.push_r(AX)
    a.push_sreg(DS)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.inc_m16(TELEMETRY_OFF + 0x0E)
    a.out8(0x64, 0x00)
    a.out8(0x00, 0x20)
    a.pop_sreg(DS)
    a.pop_r(AX)
    a.iret()

    a.emit_tvram_helpers("tv")
    a.emit_gvram4_helpers("gv")

    a.label("str_title")
    a.emit_ascii("PC-98 16-COL GDC + GRCG (TDW/RMW/TCR) + EGC ROP/SHIFT + LIVE INPUT", True)

    stage2 = a.finalize()
    fdi = FdiBuilder()
    sectors = fdi.write_stage2(stage2)
    fdi.write_sector(0, 0, 1, build_fdd_ipl(sectors))
    return fdi.to_bytes()


# =============================================================================
# Disk 3: `pc98-pegc-386-pm-fpu.fdi`
# =============================================================================

def _build_disk3_pegc_386_pm_fpu() -> bytes:
    """Disk 3: A20, PEGC 256-col 640x480 linear+banked, 386 32-bit PM + Paging + x87 FPU."""
    a = X86Assembler(org=0x0000, linear_base=STAGE2_LINEAR_BASE, bits=16)
    a.emit_stage2_prologue()

    # 1. Enable A20 gate ($F2 / $F6)
    a.out8(0xF2, 0x00)
    a.out8(0xF6, 0x02)
    a.in8(0xF2)
    a.mov_m16_al(TELEMETRY_OFF + 0x01)

    # 2. Configure PC-9821 PEGC 256-color 640x480 mode (31.4 kHz 60 Hz)
    a.mov_r8_imm8(AH, 0x0D)  # Stop text display for crisp full 640x480 PEGC canvas
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x40)  # Start Slave GDC
    a.int_n(0x18)
    a.out8(0xA4, 0x00)
    a.out8(0xA6, 0x00)
    a.out8(0xA2, 0x0D)
    a.out8(0x6A, 0x05)  # Unlock extended mode F/F2
    a.out8(0x6A, 0x01)  # Analog palette
    a.out8(0x6A, 0x07)  # Extended mode
    a.out8(0x6A, 0x21)  # PEGC 256-color mode
    a.out8(0x09A8, 0x01)  # 31.4 kHz 640x480 60 Hz display mode

    # Enable PEGC packed-pixel ($E0100=1) and linear framebuffer $F00000 ($E0102=1)
    a.mov_r16_imm16(AX, 0xE000)
    a.mov_sreg_r16(ES, AX)
    a.mov_m16_imm16(0x0100, 0x0001, ES)
    a.mov_m16_imm16(0x0102, 0x0001, ES)

    # Program 256-color 24-bit GRB palette ($A8=idx, $AA=G, $AC=R, $AE=B) from lookup table
    a.mov_r16_imm16(SI, "pegc_palette")
    a.mov_r16_imm16(CX, 0)
    a.label("pal_loop")
    a.mov_r8_r8(AL, CL)
    a.out_imm8_al(0xA8)
    a.lodsb()
    a.out_imm8_al(0xAA)  # Green
    a.lodsb()
    a.out_imm8_al(0xAC)  # Red
    a.lodsb()
    a.out_imm8_al(0xAE)  # Blue
    a.inc_r(CX)
    a.alu_r16_imm16(ALU_CMP, CX, 256)
    a.jcc_short(CC_B, "pal_loop")

    # 3. Verify Banked PEGC windows ($E0004/$E0006 -> $A8000/$B0000) in Real Mode
    a.mov_r16_imm16(AX, 0xE000)
    a.mov_sreg_r16(ES, AX)
    a.mov_m16_imm16(0x0004, 0x0000, ES)  # Bank 0 = 32 KiB page 0 ($F00000)
    a.mov_m16_imm16(0x0006, 0x0001, ES)  # Bank 1 = 32 KiB page 1 ($F08000)
    a.mov_r16_imm16(AX, 0xA800)
    a.mov_sreg_r16(ES, AX)
    a.mov_m16_imm8(0x0000, 0xA5, ES)
    a.mov_r16_imm16(AX, 0xB000)
    a.mov_sreg_r16(ES, AX)
    a.mov_m16_imm8(0x0000, 0x5A, ES)

    # 4. Build 4 KiB 2-level Page Directory (0x20000) & Page Tables (0x21000..0x23FFF)
    # Zero 0x20000..0x23FFF (4 x 4 KiB = 8192 words)
    for seg in (0x2000, 0x2100, 0x2200, 0x2300):
        a.mov_r16_imm16(AX, seg)
        a.mov_sreg_r16(ES, AX)
        a.alu_r_r(ALU_XOR, DI, DI)
        a.alu_r_r(ALU_XOR, AX, AX)
        a.mov_r16_imm16(CX, 2048)
        a.rep()
        a.stosw()

    # Zero remapped physical target page 0x30000 first 64 bytes
    a.mov_r16_imm16(AX, 0x3000)
    a.mov_sreg_r16(ES, AX)
    a.alu_r_r(ALU_XOR, DI, DI)
    a.alu_r_r(ALU_XOR, AX, AX)
    a.mov_r16_imm16(CX, 32)
    a.rep()
    a.stosw()

    # Populate Page Directory at 0x20000: PDE[0]=PT0, PDE[1]=PT1, PDE[3]=PT3
    a.mov_r16_imm16(AX, 0x2000)
    a.mov_sreg_r16(ES, AX)
    pde0 = make_pte(PAGE_TBL0_PHYS, 0x03)
    pde1 = make_pte(PAGE_TBL1_PHYS, 0x03)
    pde3 = make_pte(PAGE_TBL3_PHYS, 0x03)
    for pde_idx, entry in ((0, pde0), (1, pde1), (3, pde3)):
        a.mov_m16_imm16(pde_idx * 4, entry & 0xFFFF, ES)
        a.mov_m16_imm16(pde_idx * 4 + 2, (entry >> 16) & 0xFFFF, ES)

    # Populate PT0 (0x21000): 1024 identity entries (0x00000000..0x003FFFFF)
    a.mov_r16_imm16(AX, 0x2100)
    a.mov_sreg_r16(ES, AX)
    a.alu_r_r(ALU_XOR, DI, DI)
    a.mov_r32_imm32(EAX, 0x00000003)
    a.mov_r16_imm16(CX, 1024)
    a.label("pt0_loop")
    a.stosd()
    a.alu_r32_imm32(ALU_ADD, EAX, 0x00001000)
    a.loop_short("pt0_loop")

    # Populate PT1 (0x22000): Entry 0 remaps linear 0x00400000 -> physical 0x00030000!
    a.mov_r16_imm16(AX, 0x2200)
    a.mov_sreg_r16(ES, AX)
    remap_pte = make_pte(REMAP_PHYS_ADDR, 0x03)
    a.mov_m16_imm16(0, remap_pte & 0xFFFF, ES)
    a.mov_m16_imm16(2, (remap_pte >> 16) & 0xFFFF, ES)

    # Populate PT3 (0x23000): 1024 identity entries (0x00C00000..0x00FFFFFF, covers PEGC $F00000)
    a.mov_r16_imm16(AX, 0x2300)
    a.mov_sreg_r16(ES, AX)
    a.alu_r_r(ALU_XOR, DI, DI)
    a.mov_r32_imm32(EAX, 0x00C00003)
    a.mov_r16_imm16(CX, 1024)
    a.label("pt3_loop")
    a.stosd()
    a.alu_r32_imm32(ALU_ADD, EAX, 0x00001000)
    a.loop_short("pt3_loop")

    # 5. Load 32-bit GDT/IDT, CR3, enable CR0.PE|PG (clear EM/TS, set MP), and far jump to PM32
    a.lgdt_m16_o32("gdtr_desc")
    a.lidt_m16_o32("idtr_desc")
    a.mov_r32_imm32(EAX, PAGE_DIR_PHYS)
    a.mov_cr_r32(3, EAX)
    a.mov_r32_cr(EAX, 0)
    a.alu_r32_imm32(ALU_AND, EAX, 0xFFFFFFF3)  # Clear EM (bit 2) & TS (bit 3) for x87 FPU
    a.alu_r32_imm32(ALU_OR, EAX, 0x80000003)  # Set PG (bit 31) | MP (bit 1) | PE (bit 0)
    a.mov_cr_r32(0, EAX)
    a.jmp_far16_to_32(0x0008, "pm32_entry")

    # =========================================================================
    # 32-bit Protected Mode + 4 KiB Paging + x87 FPU (`use32`)
    # =========================================================================
    a.align(4, 0x90)
    a.use32()
    a.label("pm32_entry")
    a.mov_r16_imm16(AX, 0x0010)
    a.mov_sreg_r16(DS, AX)
    a.mov_sreg_r16(ES, AX)
    a.mov_sreg_r16(FS, AX)
    a.mov_sreg_r16(GS, AX)
    a.mov_sreg_r16(SS, AX)
    a.mov_r32_imm32(ESP, STAGE2_STACK_LINEAR)
    a.cld()

    # Check A: Banked ($A8000/$B0000) <-> Linear ($F00000/$F08000) PEGC coherence
    a.mov_m32_imm32(TELEMETRY_LINEAR + 0x04, 0)
    a.mov_al_m32(PEGC_LINEAR_FB)
    a.alu_r8_imm8(ALU_CMP, AL, 0xA5)
    a.jcc_short(CC_NE, "bank_check_done")
    a.mov_al_m32(PEGC_LINEAR_FB + 0x8000)
    a.alu_r8_imm8(ALU_CMP, AL, 0x5A)
    a.jcc_short(CC_NE, "bank_check_done")
    a.mov_m32_imm32(TELEMETRY_LINEAR + 0x04, 1)
    a.label("bank_check_done")

    # Check B: 4 KiB Paging remapped translation (0x00400000 -> 0x00030000)
    a.mov_m32_imm32(TELEMETRY_LINEAR + 0x08, 0)
    a.mov_m32_imm32(REMAP_VIRT_ADDR, REMAP_SENTINEL)
    a.mov_eax_m32(REMAP_PHYS_ADDR)
    a.alu_r32_imm32(ALU_CMP, EAX, REMAP_SENTINEL)
    a.jcc_short(CC_NE, "paging_check_done")
    a.mov_m32_imm32(TELEMETRY_LINEAR + 0x08, 1)
    a.label("paging_check_done")

    # Check C: x87 FPU (FNINIT / FLD / FMUL / FDIV / FSQRT / FSINCOS / FISTP)
    a.mov_m32_imm32(TELEMETRY_LINEAR + 0x0C, 0)
    a.fninit()
    # C1: sqrt((18.0 * 16.0) / 2.0) == sqrt(144.0) == 12
    a.fld_m32fp("f_18")
    a.fmul_m32fp("f_16")
    a.fdiv_m32fp("f_2")
    a.fsqrt()
    a.fistp_m32int("fpu_res1")
    a.mov_eax_m32("fpu_res1")
    a.alu_r32_imm32(ALU_CMP, EAX, 12)
    a.jcc_short(CC_NE, "fpu_check_done")

    # C2: (sin(pi/3)^2 + cos(pi/3)^2) * 1000.0 == 1000 (within 998..1002)
    a.fldpi()
    a.fdiv_m32fp("f_3")
    a.fsincos()  # ST(0)=cos, ST(1)=sin
    a.fld_st(0)
    a.fmulp(1)  # ST(0)=cos^2, ST(1)=sin
    a.fxch_st(1)  # ST(0)=sin, ST(1)=cos^2
    a.fld_st(0)
    a.fmulp(1)  # ST(0)=sin^2, ST(1)=cos^2
    a.faddp(1)  # ST(0)=sin^2+cos^2
    a.fmul_m32fp("f_1000")
    a.fistp_m32int("fpu_res2")
    a.mov_eax_m32("fpu_res2")
    a.alu_r32_imm32(ALU_CMP, EAX, 998)
    a.jcc_short(CC_L, "fpu_check_done")
    a.alu_r32_imm32(ALU_CMP, EAX, 1002)
    a.jcc_short(CC_G, "fpu_check_done")
    a.mov_m32_imm32(TELEMETRY_LINEAR + 0x0C, 1)
    a.label("fpu_check_done")

    # 6. Render 640x480 256-Color Scene Directly into Linear PEGC Framebuffer ($F00000)
    # 6a. Clear entire 640x480 (307,200 B = 76,800 dwords) to deep navy (palette index 253)
    a.mov_r32_imm32(EDI, PEGC_LINEAR_FB)
    a.mov_r32_imm32(EAX, 0xFDFDFDFD)
    a.mov_r32_imm32(ECX, 76800)
    a.rep()
    a.stosd()

    # 6b. Top 256-color palette showcase strip (y = 12..67, x = 64..575: 256 cols x 2 px)
    a.mov_r32_imm32(EBX, 12)
    a.label("pal_bar_y")
    a.imul_r32_imm32(EDI, EBX, 640)
    a.alu_r32_imm32(ALU_ADD, EDI, PEGC_LINEAR_FB + 64)
    a.alu_r_r(ALU_XOR, ECX, ECX)
    a.label("pal_bar_x")
    a.mov_r8_r8(AL, CL)
    a.stosb()
    a.stosb()
    a.inc_r(ECX)
    a.alu_r32_imm32(ALU_CMP, ECX, 256)
    a.jcc_short(CC_B, "pal_bar_x")
    a.inc_r(EBX)
    a.alu_r32_imm32(ALU_CMP, EBX, 68)
    a.jcc_short(CC_B, "pal_bar_y")

    # 6c. Draw subtle waveform grid lines (palette 254) at y = 124, 220, 316
    for gy in (124, 220, 316):
        a.mov_r32_imm32(EDI, PEGC_LINEAR_FB + gy * 640)
        a.mov_r32_imm32(EAX, 0xFEFEFEFE)
        a.mov_r32_imm32(ECX, 160)
        a.rep()
        a.stosd()

    # 6d. Compute & plot 640-point x87 FSINCOS dual waveform (Cyan=sin 251, Gold=cos 252)
    a.alu_r_r(ALU_XOR, ECX, ECX)
    a.label("wave_x_loop")
    a.mov_m32_r32("fpu_x", ECX)
    a.fild_m32int("fpu_x")
    a.fmul_m32fp("f_step")
    a.fsincos()  # ST(0)=cos, ST(1)=sin
    a.fmul_m32fp("f_amp")
    a.fadd_m32fp("f_mid")
    a.fistp_m32int("fpu_ycos")
    a.fmul_m32fp("f_amp")
    a.fadd_m32fp("f_mid")
    a.fistp_m32int("fpu_ysin")

    # Plot 3-pixel tall Cyan dot at (ECX, fpu_ysin)
    a.mov_eax_m32("fpu_ysin")
    a.imul_r32_imm32(EDI, EAX, 640)
    a.alu_r_r(ALU_ADD, EDI, ECX)
    a.alu_r32_imm32(ALU_ADD, EDI, PEGC_LINEAR_FB)
    a.mov_reg32_ind_imm8(EDI, 251)
    a.alu_r32_imm32(ALU_ADD, EDI, 640)
    a.mov_reg32_ind_imm8(EDI, 251)
    a.alu_r32_imm32(ALU_ADD, EDI, 640)
    a.mov_reg32_ind_imm8(EDI, 251)

    # Plot 3-pixel tall Gold dot at (ECX, fpu_ycos)
    a.mov_eax_m32("fpu_ycos")
    a.imul_r32_imm32(EDI, EAX, 640)
    a.alu_r_r(ALU_ADD, EDI, ECX)
    a.alu_r32_imm32(ALU_ADD, EDI, PEGC_LINEAR_FB)
    a.mov_reg32_ind_imm8(EDI, 252)
    a.alu_r32_imm32(ALU_ADD, EDI, 640)
    a.mov_reg32_ind_imm8(EDI, 252)
    a.alu_r32_imm32(ALU_ADD, EDI, 640)
    a.mov_reg32_ind_imm8(EDI, 252)

    a.inc_r(ECX)
    a.alu_r32_imm32(ALU_CMP, ECX, 640)
    a.jcc_near32(CC_B, "wave_x_loop")

    # 6e. Draw 4 PASS/FAIL verification tiles (y = 376..435, w=120, h=60)
    # Tile 0 (PM32): always PASS (Emerald 248); Tiles 1..3 check Paging, x87 FPU, PEGC Bank+Lin
    tiles = (
        (40, None),  # PM32 reached -> PASS
        (180, TELEMETRY_LINEAR + 0x08),  # Paging 0x00400000 -> 0x00030000
        (320, TELEMETRY_LINEAR + 0x0C),  # x87 FPU
        (460, TELEMETRY_LINEAR + 0x04),  # PEGC Banked == Linear
    )
    for idx, (tx, flag_addr) in enumerate(tiles):
        if flag_addr is None:
            a.mov_r8_imm8(DL, 248)  # Emerald PASS
        else:
            a.cmp_m32_imm32(flag_addr, 1)
            a.jcc_short(CC_E, f"tile_pass_{idx}")
            a.mov_r8_imm8(DL, 249)  # Crimson FAIL
            a.jmp_short(f"tile_go_{idx}")
            a.label(f"tile_pass_{idx}")
            a.mov_r8_imm8(DL, 248)  # Emerald PASS
            a.label(f"tile_go_{idx}")
        # White outer border (120x60) at (tx, 376)
        a.mov_r32_imm32(ESI, PEGC_LINEAR_FB + 376 * 640 + tx)
        a.mov_r32_imm32(EBX, 60)
        a.mov_r8_imm8(AL, 250)  # White
        a.mov_r32_imm32(ECX, 120)
        a.call_near("pm32_fill_rect")
        # Inner colored fill (112x52) at (tx + 4, 380)
        a.mov_r32_imm32(ESI, PEGC_LINEAR_FB + 380 * 640 + tx + 4)
        a.mov_r32_imm32(EBX, 52)
        a.mov_r8_r8(AL, DL)
        a.mov_r32_imm32(ECX, 112)
        a.call_near("pm32_fill_rect")

    # Ready signature & 32-bit IDT VSync IRQ2 heartbeat loop
    a.mov_m32_imm32(TELEMETRY_LINEAR + 0x00, 0x93)
    a.out8(0x02, 0xFB)  # Unmask IRQ2 VSync
    a.out8(0x0A, 0xFF)
    a.out8(0x64, 0x00)
    a.sti()

    a.label("pm32_main_loop")
    a.hlt()
    # Plot animated 256-color progress bar across y = 454..465
    a.mov_eax_m32(TELEMETRY_LINEAR + 0x10)
    a.alu_r32_imm32(ALU_AND, EAX, 0x000000FF)
    a.mov_r8_r8(DL, AL)
    a.shift_r_imm8(SHIFT_SHL, EAX, 1)  # x = 64 + (frame & 0xFF) * 2
    a.alu_r32_imm32(ALU_ADD, EAX, PEGC_LINEAR_FB + 454 * 640 + 64)
    a.mov_r_r(ESI, EAX)
    a.mov_r32_imm32(EBX, 12)
    a.mov_r8_r8(AL, DL)
    a.mov_r32_imm32(ECX, 2)
    a.call_near("pm32_fill_rect")
    a.jmp_short("pm32_main_loop")

    # pm32_fill_rect: ESI=dst, ECX=width, EBX=height, AL=color
    a.label("pm32_fill_rect")
    a.push_r(EBX)
    a.push_r(ECX)
    a.push_r(ESI)
    a.push_r(EDI)
    a.mov_r_r(EDI, ESI)
    a.label("pm32_fr_row")
    a.push_r(ECX)
    a.push_r(EDI)
    a.rep()
    a.stosb()
    a.pop_r(EDI)
    a.pop_r(ECX)
    a.alu_r32_imm32(ALU_ADD, EDI, 640)
    a.dec_r(EBX)
    a.jcc_short(CC_NZ, "pm32_fr_row")
    a.pop_r(EDI)
    a.pop_r(ESI)
    a.pop_r(ECX)
    a.pop_r(EBX)
    a.ret()

    # 32-bit Protected Mode VSync ISR (IDT vector 0x0A)
    a.label("pm32_vsync_isr")
    a.push_r(EAX)
    a.inc_m32(TELEMETRY_LINEAR + 0x10)
    a.out8(0x64, 0x00)
    a.out8(0x00, 0x20)
    a.pop_r(EAX)
    a.iret()

    # Default 32-bit safe ISR for all other IDT vectors
    a.label("pm32_default_isr")
    a.push_r(EAX)
    a.out8(0x08, 0x20)
    a.out8(0x00, 0x20)
    a.pop_r(EAX)
    a.iret()

    # ---- Data Tables: GDT, IDT, IEEE 754 FPU Constants & 256-Color GRB Palette ----
    a.align(8, 0x00)
    a.label("gdt_table")
    a.emit_gdt_entry(0x00000000, 0x00000, 0x00, 0x0)  # 0x00: Null
    a.emit_gdt_entry(0x00000000, 0xFFFFF, 0x9A, 0xC)  # 0x08: Flat 32-bit Code
    a.emit_gdt_entry(0x00000000, 0xFFFFF, 0x92, 0xC)  # 0x10: Flat 32-bit Data

    a.label("gdtr_desc")
    a.emit_gdtr_desc(3 * 8 - 1, "gdt_table")

    a.align(8, 0x00)
    a.label("idt_table")
    for vec in range(48):
        target = "pm32_vsync_isr" if vec == 0x0A else "pm32_default_isr"
        a.emit_idt_gate32(0x0008, target, 0x8E)

    a.label("idtr_desc")
    a.emit_idtr_desc(48 * 8 - 1, "idt_table")

    a.align(4, 0x00)
    a.label("f_18")
    a.emit_f32(18.0)
    a.label("f_16")
    a.emit_f32(16.0)
    a.label("f_2")
    a.emit_f32(2.0)
    a.label("f_3")
    a.emit_f32(3.0)
    a.label("f_1000")
    a.emit_f32(1000.0)
    a.label("f_step")
    a.emit_f32((2.0 * math.pi) / 160.0)
    a.label("f_amp")
    a.emit_f32(96.0)
    a.label("f_mid")
    a.emit_f32(220.0)
    a.label("fpu_res1")
    a.emit_u32(0)
    a.label("fpu_res2")
    a.emit_u32(0)
    a.label("fpu_x")
    a.emit_u32(0)
    a.label("fpu_ysin")
    a.emit_u32(0)
    a.label("fpu_ycos")
    a.emit_u32(0)

    # 256-entry 24-bit GRB palette (G, R, B per entry)
    a.label("pegc_palette")
    pal = bytearray()
    for i in range(256):
        if i < 64:
            g, r, b = i * 4, 8, 40 + i * 3
        elif i < 128:
            t = i - 64
            g, r, b = 252 - t * 2, t * 4, 24
        elif i < 192:
            t = i - 128
            g, r, b = t * 2, 240, 240 - t * 3
        elif i < 248:
            v = (i - 192) * 4 + 28
            g, r, b = v, v, v
        else:
            specials = {
                248: (240, 24, 96),  # Emerald PASS
                249: (24, 240, 48),  # Crimson FAIL
                250: (255, 255, 255),  # Pure White
                251: (240, 32, 255),  # Bright Cyan (sin)
                252: (216, 255, 32),  # Bright Gold (cos)
                253: (12, 8, 36),  # Deep Navy BG
                254: (64, 128, 220),  # Grid Violet
                255: (96, 255, 128),  # Coral
            }
            g, r, b = specials[i]
        pal.extend((g & 0xFF, r & 0xFF, b & 0xFF))
    a.emit_bytes(bytes(pal))

    stage2 = a.finalize()
    fdi = FdiBuilder()
    sectors = fdi.write_stage2(stage2)
    fdi.write_sector(0, 0, 1, build_fdd_ipl(sectors))
    return fdi.to_bytes()


# =============================================================================
# Disk 4: `pc98-opn-86-cs4231.fdi`
# =============================================================================

def _build_disk4_opn_86_cs4231() -> bytes:
    """Disk 4: Sound ID ($A460), OPN/OPNA, 86 PCM FIFO, CS4231 WSS, PIT buzzer & i8259A IRQs."""
    a = X86Assembler(org=0x0000, linear_base=STAGE2_LINEAR_BASE, bits=16)
    a.emit_stage2_prologue()

    # Setup TVRAM & Slave GDC 16-color
    a.mov_r16_imm16(AX, 0x0A00)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x16)
    a.mov_r16_imm16(DX, 0x20E1)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x0C)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x12)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x42)
    a.mov_r8_imm8(CH, 0xC0)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x40)
    a.int_n(0x18)
    a.out8(0xA4, 0x00)
    a.out8(0xA6, 0x00)
    a.out8(0xA2, 0x0D)
    a.out8(0x6A, 0x01)
    a.set_palette16(0, 1, 1, 3)  # Navy BG
    a.set_palette16(3, 4, 14, 14)  # Magenta (HW detect)
    a.set_palette16(4, 14, 2, 5)  # Emerald (IRQ2 VSync)
    a.set_palette16(5, 14, 2, 15)  # Cyan (IRQ0 PIT)
    a.set_palette16(6, 13, 15, 2)  # Gold (IRQ12 Sound)
    a.set_palette16(7, 15, 15, 15)  # White
    a.call_near("gv_clear4")

    a.mov_r16_imm16(SI, "str_title")
    a.mov_r16_imm16(DI, (0 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xA1)
    a.call_near("tv_puts")

    # 1. Sound Hardware Auto-Detection: $A460 Sound ID, YM2608 $FF, CS4231 $F44/$F45
    a.mov_m16_imm8(TELEMETRY_OFF + 0x02, 0)  # opna_present
    a.mov_m16_imm8(TELEMETRY_OFF + 0x03, 0)  # pcm86_present
    a.mov_m16_imm8(TELEMETRY_OFF + 0x04, 0)  # cs4231_present
    a.mov_m16_imm16(TELEMETRY_OFF + 0x10, 0)  # irq0_count
    a.mov_m16_imm16(TELEMETRY_OFF + 0x12, 0)  # irq2_count
    a.mov_m16_imm16(TELEMETRY_OFF + 0x14, 0)  # irq12_count

    a.in8(0xA460)
    a.mov_m16_al(TELEMETRY_OFF + 0x01)
    a.mov_r8_r8(BL, AL)
    a.alu_r8_imm8(ALU_AND, AL, 0xF0)
    a.alu_r8_imm8(ALU_CMP, AL, 0x40)
    a.jcc_short(CC_NE, "no_86_id")
    # Enable OPNA extended mode via $A460 bit 0
    a.mov_r8_r8(AL, BL)
    a.alu_r8_imm8(ALU_OR, AL, 0x01)
    a.mov_r16_imm16(DX, 0xA460)
    a.out_dx_al()
    a.mov_m16_imm8(TELEMETRY_OFF + 0x03, 1)
    a.label("no_86_id")

    # Probe YM2608 OPNA ID register $FF -> returns 0x01
    a.out8(0x188, 0xFF)
    a.in8(0x18A)
    a.alu_r8_imm8(ALU_CMP, AL, 0x01)
    a.jcc_short(CC_NE, "no_opna")
    a.mov_m16_imm8(TELEMETRY_OFF + 0x02, 1)
    a.label("no_opna")

    # Probe CS4231 WSS ($F44/$F45 index 0x0C MODE_ID != 0xFF)
    a.out8(0x0F44, 0x0C)
    a.in8(0x0F45)
    a.alu_r8_imm8(ALU_CMP, AL, 0xFF)
    a.jcc_short(CC_E, "no_cs4231")
    a.mov_m16_imm8(TELEMETRY_OFF + 0x04, 1)
    a.label("no_cs4231")

    # 2. Program OPN Port 0 ($188/$18A): SSG 3-ch chord + FM Ch 1-3 + Timers A & B
    # SSG C-major chord
    ssg_regs = (
        (0x00, 0xDE), (0x01, 0x01),  # Ch A
        (0x02, 0x7B), (0x03, 0x01),  # Ch B
        (0x04, 0x3F), (0x05, 0x01),  # Ch C
        (0x07, 0xB8),  # Tone A/B/C ON, Port A in / Port B out
        (0x08, 0x0B), (0x09, 0x0B), (0x0A, 0x0B),
    )
    for reg, val in ssg_regs:
        a.opn0(reg, val)

    # FM Ch 1..3 clean electric-piano patches (Algorithm 4) + Key-On
    fm_notes = ((0x22, 0x69), (0x22, 0xD2), (0x23, 0x57))  # C4, E4, G4
    for ch, (f_hi, f_lo) in enumerate(fm_notes):
        a.opn0(0x30 + ch, 0x01)  # Op1 MUL=1
        a.opn0(0x34 + ch, 0x02)  # Op3 MUL=2
        a.opn0(0x38 + ch, 0x01)  # Op2 MUL=1
        a.opn0(0x3C + ch, 0x01)  # Op4 MUL=1
        a.opn0(0x40 + ch, 0x20)  # Op1 TL
        a.opn0(0x44 + ch, 0x24)  # Op3 TL
        a.opn0(0x48 + ch, 0x10)  # Op2 TL (carrier)
        a.opn0(0x4C + ch, 0x10)  # Op4 TL (carrier)
        for slot in (0x50, 0x54, 0x58, 0x5C):
            a.opn0(slot + ch, 0x1F)  # Fast AR
        for slot in (0x60, 0x64, 0x68, 0x6C):
            a.opn0(slot + ch, 0x04)  # Gentle DR
        for slot in (0x80, 0x84, 0x88, 0x8C):
            a.opn0(slot + ch, 0x27)  # SL/RR
        a.opn0(0xB0 + ch, 0x24)  # Feedback=4, Alg=4
        a.opn0(0xB4 + ch, 0xC0)  # Stereo L+R (ignored safely on YM2203)
        a.opn0(0xA4 + ch, f_hi)
        a.opn0(0xA0 + ch, f_lo)
        a.opn0(0x28, 0xF0 | ch)  # Key-On all 4 operators

    # OPN Timer A + Timer B with IRQ enabled (drives IRQ12!)
    a.opn0(0x24, 0xC0)
    a.opn0(0x25, 0x00)
    a.opn0(0x26, 0xC8)
    a.opn0(0x27, 0x3F)  # Reset + Enable + Load Timers A & B

    # 3. If OPNA ($18C/$18E) detected: Ch 4 FM + Rhythm + ADPCM-B DRAM write/play
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x02, 1)
    a.jcc_short(CC_E, "init_opna")
    a.jmp_near("skip_opna")
    a.label("init_opna")
    a.opn0(0x29, 0x80)  # Enable OPNA 6-ch + IRQ mode
    # FM Ch 4 on Port 1 ($18C/$18E)
    a.opn1(0x30, 0x01)
    a.opn1(0x38, 0x01)
    a.opn1(0x40, 0x22)
    a.opn1(0x48, 0x12)
    for slot in (0x50, 0x54, 0x58, 0x5C):
        a.opn1(slot, 0x1F)
    for slot in (0x80, 0x84, 0x88, 0x8C):
        a.opn1(slot, 0x27)
    a.opn1(0xB0, 0x24)
    a.opn1(0xB4, 0xC0)
    a.opn1(0xA4, 0x2A)
    a.opn1(0xA0, 0x69)
    a.opn0(0x28, 0xF4)  # Key-On Ch 4

    # OPNA Rhythm (Port 0 regs $10..$1D)
    a.opn0(0x11, 0x2C)
    for rreg in range(0x18, 0x1E):
        a.opn0(rreg, 0xDF)
    a.opn0(0x10, 0x3F)

    # OPNA ADPCM-B DRAM write (64 bytes) & loop playback on Port 1 ($18C/$18E)
    a.opn1(0x00, 0x01)  # Reset
    a.opn1(0x00, 0x60)  # Memory write mode
    a.opn1(0x01, 0x02)  # 8-bit DRAM bus
    a.opn1(0x02, 0x00)  # Start lo
    a.opn1(0x03, 0x00)  # Start hi
    a.opn1(0x04, 0x08)  # Stop lo
    a.opn1(0x05, 0x00)  # Stop hi
    a.opn1(0x0C, 0xFF)  # Limit lo
    a.opn1(0x0D, 0xFF)  # Limit hi
    a.mov_r16_imm16(CX, 64)
    a.label("adpcm_wr")
    a.opn1(0x08, 0x3A)
    a.loop_short("adpcm_wr")
    a.opn1(0x00, 0x01)
    a.opn1(0x01, 0xC0)  # Stereo L+R
    a.opn1(0x02, 0x00)
    a.opn1(0x03, 0x00)
    a.opn1(0x04, 0x08)
    a.opn1(0x05, 0x00)
    a.opn1(0x09, 0x00)  # Delta-N lo
    a.opn1(0x0A, 0x40)  # Delta-N hi
    a.opn1(0x0B, 0x60)  # Volume
    a.opn1(0x00, 0xB0)  # Start + Repeat + External DRAM
    a.label("skip_opna")

    # 4. If PC-9801-86 PCM FIFO ($A466..$A46C) detected: init 16-bit Stereo FIFO + prefill
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x03, 1)
    a.jcc_short(CC_NE, "skip_pcm86")
    a.out8(0xA466, 0xA0)  # PCM volume unmuted
    a.out8(0xA468, 0x08)  # Reset FIFO
    a.out8(0xA468, 0x00)  # Format select (bit 5 = 0)
    a.out8(0xA46A, 0x30)  # 16-bit Stereo L+R
    a.out8(0xA468, 0x22)  # Watermark select (bit 5 = 1), 22.05 kHz
    a.out8(0xA46A, 0x04)  # 640-byte IRQ threshold
    a.call_near("feed_pcm86")
    a.out8(0xA468, 0xA2)  # Start + IRQ enable + 22.05 kHz
    a.label("skip_pcm86")

    # 5. If CS4231 WSS ($F44..$F47) detected: init 16-bit Stereo PIO + prefill
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x04, 1)
    a.jcc_short(CC_NE, "skip_cs4231")
    a.cs4231_write(0x48, 0x5B)  # MCE + R8: 16-bit signed LE stereo 22.05 kHz
    a.cs4231_write(0x49, 0xC1)  # MCE + R9: Playback enable + PIO mode
    a.cs4231_write(0x06, 0x0C)  # Clear MCE + R6 Left DAC unmute
    a.cs4231_write(0x07, 0x0C)  # R7 Right DAC unmute
    a.cs4231_write(0x0E, 0x00)  # R14 Base count hi
    a.cs4231_write(0x0F, 0x80)  # R15 Base count lo
    a.cs4231_write(0x0A, 0x02)  # R10 IEN IRQ enable
    a.call_near("feed_cs4231")
    a.label("skip_cs4231")

    # 6. Program PIT ($71 Ch0 IRQ0, $73 Ch1 buzzer, $77 mode) + PPI ($37 buzzer ON)
    a.out8(0x77, 0x36)  # Ch0 mode 3 square wave
    a.out8(0x71, 0x00)
    a.out8(0x71, 0x4E)  # 0x4E00 = 19,968 (~100 Hz)
    a.out8(0x77, 0x76)  # Ch1 mode 3 square wave (buzzer)
    a.out8(0x73, 0xDD)
    a.out8(0x73, 0x08)  # 2269 (~880 Hz)
    a.out8(0x37, 0x06)  # PC-98 PPI Port C bit 3 = 0 -> Buzzer ON

    # Print detected hardware status banner in TVRAM
    a.mov_r16_imm16(SI, "str_hw_hdr")
    a.mov_r16_imm16(DI, (2 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xE1)
    a.call_near("tv_puts")
    a.mov_al_m16(TELEMETRY_OFF + 0x01)
    a.mov_r16_imm16(DI, (2 * 80 + 13) * 2)
    a.mov_r8_imm8(BL, 0xC1)
    a.call_near("tv_hex8")

    # Draw static detected hardware badges in GVRAM (y = 264..283)
    # Slot 0: OPN (always present)
    a.mov_r16_imm16(DI, 264 * 80 + 4)
    a.mov_r16_imm16(CX, 14)
    a.mov_r16_imm16(DX, 18)
    a.mov_r8_imm8(AL, 5)
    a.call_near("gv_fill_bar")
    # Slot 1: OPNA
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x02, 1)
    a.jcc_short(CC_NE, "badge_no_opna")
    a.mov_r16_imm16(DI, 264 * 80 + 22)
    a.mov_r16_imm16(CX, 14)
    a.mov_r16_imm16(DX, 18)
    a.mov_r8_imm8(AL, 4)
    a.call_near("gv_fill_bar")
    a.label("badge_no_opna")
    # Slot 2: 86 PCM FIFO
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x03, 1)
    a.jcc_short(CC_NE, "badge_no_86")
    a.mov_r16_imm16(DI, 264 * 80 + 40)
    a.mov_r16_imm16(CX, 14)
    a.mov_r16_imm16(DX, 18)
    a.mov_r8_imm8(AL, 6)
    a.call_near("gv_fill_bar")
    a.label("badge_no_86")
    # Slot 3: CS4231 WSS
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x04, 1)
    a.jcc_short(CC_NE, "badge_no_cs")
    a.mov_r16_imm16(DI, 264 * 80 + 58)
    a.mov_r16_imm16(CX, 14)
    a.mov_r16_imm16(DX, 18)
    a.mov_r8_imm8(AL, 3)
    a.call_near("gv_fill_bar")
    a.label("badge_no_cs")

    a.mov_r16_imm16(SI, "str_bars")
    a.mov_r16_imm16(DI, (7 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xE1)
    a.call_near("tv_puts")

    # 7. Install Dual i8259A PIC ISRs (IRQ0=0x08, IRQ2=0x0A, IRQ12=0x14)
    a.emit_install_ivt_vector(0x08, "isr_pit")
    a.emit_install_ivt_vector(0x0A, "isr_vsync")
    a.emit_install_ivt_vector(0x14, "isr_sound")
    a.out8(0x02, 0x7A)  # Master PIC: unmask IRQ0 (PIT), IRQ2 (VSync), IRQ7 (Slave cascade)
    a.out8(0x0A, 0xEF)  # Slave PIC: unmask IRQ12 (bit 4 = Sound)
    a.out8(0x64, 0x00)
    a.mov_m16_imm8(TELEMETRY_OFF + 0x00, 0x94)
    a.sti()

    # 8. Main loop: redraw bars & top up PCM FIFOs once per VSync frame (IRQ2 edge)
    a.mov_m16_imm16(TELEMETRY_OFF + 0x16, 0xFFFF)  # last_irq2
    a.label("main_loop")
    a.hlt()
    a.mov_ax_m16(TELEMETRY_OFF + 0x12)
    a.mov_r_r(BX, AX)
    a.mov_ax_m16(TELEMETRY_OFF + 0x16)
    a.alu_r_r(ALU_CMP, AX, BX)
    a.jcc_short(CC_E, "main_loop")
    a.mov_r_r(AX, BX)
    a.mov_m16_ax(TELEMETRY_OFF + 0x16)

    a.cmp_m16_imm8(TELEMETRY_OFF + 0x03, 1)
    a.jcc_short(CC_NE, "loop_no_86")
    a.call_near("feed_pcm86")
    a.label("loop_no_86")

    a.cmp_m16_imm8(TELEMETRY_OFF + 0x04, 1)
    a.jcc_short(CC_NE, "loop_no_cs")
    a.call_near("feed_cs4231")
    a.label("loop_no_cs")

    # Turn off PIT buzzer once VSync counter >= 16
    a.mov_ax_m16(TELEMETRY_OFF + 0x12)
    a.alu_r16_imm16(ALU_CMP, AX, 16)
    a.jcc_short(CC_B, "keep_buzzer")
    a.out8(0x37, 0x07)  # PPI Port C bit 3 = 1 -> Buzzer OFF
    a.label("keep_buzzer")

    # Clear bar track (y = 144..247 -> Color 0) then draw 3 live IRQ telemetry bars
    a.mov_r16_imm16(DI, 144 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 104)
    a.mov_r8_imm8(AL, 0)
    a.call_near("gv_fill_bar")

    for row_y, cnt_off, color in (
        (144, TELEMETRY_OFF + 0x10, 5),  # IRQ0 PIT (Cyan)
        (184, TELEMETRY_OFF + 0x12, 4),  # IRQ2 VSync (Emerald)
        (224, TELEMETRY_OFF + 0x14, 6),  # IRQ12 Sound (Gold)
    ):
        a.mov_ax_m16(cnt_off)
        a.alu_r16_imm16(ALU_AND, AX, 0x003F)
        a.inc_r(AX)
        a.mov_r_r(CX, AX)
        a.mov_r16_imm16(DI, row_y * 80 + 4)
        a.mov_r16_imm16(DX, 20)
        a.mov_r8_imm8(AL, color)
        a.call_near("gv_fill_bar")

    a.jmp_near("main_loop")

    # ---- Disk 4 Subroutines & ISRs ----
    # feed_pcm86: push 64 stereo 16-bit big-endian triangle samples to $A46C
    a.label("feed_pcm86")
    a.push_r(AX)
    a.push_r(CX)
    a.push_r(DX)
    a.mov_r16_imm16(DX, 0xA46C)
    a.mov_r16_imm16(CX, 32)
    a.label("pcm86_loop")
    a.mov_r8_r8(AL, CL)
    a.alu_r8_imm8(ALU_SUB, AL, 16)
    a.shift_r8_1(SHIFT_SHL, AL)
    a.shift_r8_1(SHIFT_SHL, AL)
    a.out_dx_al()  # L hi
    a.mov_r8_imm8(AL, 0x00)
    a.out_dx_al()  # L lo
    a.mov_r8_r8(AL, CL)
    a.alu_r8_imm8(ALU_SUB, AL, 16)
    a.shift_r8_1(SHIFT_SHL, AL)
    a.shift_r8_1(SHIFT_SHL, AL)
    a.out_dx_al()  # R hi
    a.mov_r8_imm8(AL, 0x00)
    a.out_dx_al()  # R lo
    a.loop_short("pcm86_loop")
    a.pop_r(DX)
    a.pop_r(CX)
    a.pop_r(AX)
    a.ret()

    # feed_cs4231: push 32 stereo 16-bit LE samples to $F47
    a.label("feed_cs4231")
    a.push_r(AX)
    a.push_r(CX)
    a.push_r(DX)
    a.mov_r16_imm16(DX, 0x0F47)
    a.mov_r16_imm16(CX, 32)
    a.label("cs4231_loop")
    a.mov_r8_imm8(AL, 0x00)
    a.out_dx_al()  # L lo
    a.mov_r8_r8(AL, CL)
    a.alu_r8_imm8(ALU_SUB, AL, 16)
    a.shift_r8_1(SHIFT_SHL, AL)
    a.out_dx_al()  # L hi
    a.mov_r8_imm8(AL, 0x00)
    a.out_dx_al()  # R lo
    a.mov_r8_r8(AL, CL)
    a.alu_r8_imm8(ALU_SUB, AL, 16)
    a.shift_r8_1(SHIFT_SHL, AL)
    a.out_dx_al()  # R hi
    a.loop_short("cs4231_loop")
    a.pop_r(DX)
    a.pop_r(CX)
    a.pop_r(AX)
    a.ret()

    a.label("isr_pit")
    a.push_r(AX)
    a.push_sreg(DS)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.inc_m16(TELEMETRY_OFF + 0x10)
    a.out8(0x00, 0x20)
    a.pop_sreg(DS)
    a.pop_r(AX)
    a.iret()

    a.label("isr_vsync")
    a.push_r(AX)
    a.push_sreg(DS)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.inc_m16(TELEMETRY_OFF + 0x12)
    a.out8(0x64, 0x00)
    a.out8(0x00, 0x20)
    a.pop_sreg(DS)
    a.pop_r(AX)
    a.iret()

    a.label("isr_sound")
    a.push_r(AX)
    a.push_r(DX)
    a.push_sreg(DS)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.inc_m16(TELEMETRY_OFF + 0x14)
    a.opn0(0x27, 0x3F)  # Reset OPN Timer A/B IRQ flags
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x03, 1)
    a.jcc_short(CC_NE, "isr_snd_no86")
    a.out8(0xA468, 0xA2)  # Clear 86 FIFO IRQ flag (bit 4 = 0)
    a.label("isr_snd_no86")
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x04, 1)
    a.jcc_short(CC_NE, "isr_snd_nocs")
    a.out8(0x0F46, 0x00)  # Clear CS4231 IRQ status
    a.label("isr_snd_nocs")
    a.out8(0x08, 0x20)  # Slave PIC EOI
    a.out8(0x00, 0x20)  # Master PIC EOI
    a.pop_sreg(DS)
    a.pop_r(DX)
    a.pop_r(AX)
    a.iret()

    a.emit_tvram_helpers("tv")
    a.emit_gvram4_helpers("gv")

    a.label("str_title")
    a.emit_ascii("PC-98 SOUND (OPN/OPNA/86-FIFO/CS4231) + PIT + i8259A IRQ TEST", True)
    a.label("str_hw_hdr")
    a.emit_ascii("SOUND ID: $   | BADGES: [OPN] [OPNA] [86-PCM] [CS4231]", True)
    a.label("str_bars")
    a.emit_ascii("IRQ TELEMETRY BARS: CYAN=IRQ0(PIT)  EMERALD=IRQ2(VSYNC)  GOLD=IRQ12(SND)", True)

    stage2 = a.finalize()
    fdi = FdiBuilder()
    sectors = fdi.write_stage2(stage2)
    fdi.write_sector(0, 0, 1, build_fdd_ipl(sectors))
    return fdi.to_bytes()


# =============================================================================
# Shared Helper: INT 1Ch BCD RTC Read & TVRAM Formatter (Disks 5 & 6)
# =============================================================================

def _emit_rtc_read_and_display(a: X86Assembler, tvram_row: int) -> None:
    """Emit INT 1Ch AH=00 6-byte BCD RTC read, validation (`[TELEMETRY+0x03]`), and TVRAM display."""
    # Zero 6-byte RTC buffer at TELEMETRY_OFF + 0x20
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, AX)
    for i in range(6):
        a.mov_m16_imm8(TELEMETRY_OFF + 0x20 + i, 0x00)

    a.mov_r8_imm8(AH, 0x00)
    a.mov_r16_imm16(BX, TELEMETRY_OFF + 0x20)
    a.int_n(0x1C)

    # Validate BCD RTC: day != 0, month nibble (byte1 >> 4) in 1..12, hour <= 0x23, min <= 0x59, sec <= 0x59
    a.mov_m16_imm8(TELEMETRY_OFF + 0x03, 0)
    a.mov_al_m16(TELEMETRY_OFF + 0x22)  # Day
    a.test_r8_r8(AL, AL)
    a.jcc_short(CC_Z, "rtc_val_done")
    a.alu_r8_imm8(ALU_CMP, AL, 0x31)
    a.jcc_short(CC_A, "rtc_val_done")
    a.mov_al_m16(TELEMETRY_OFF + 0x21)  # (Month << 4) | DOW
    a.mov_r8_imm8(CL, 4)
    a.shift_r8_cl(SHIFT_SHR, AL)
    a.test_r8_r8(AL, AL)
    a.jcc_short(CC_Z, "rtc_val_done")
    a.alu_r8_imm8(ALU_CMP, AL, 12)
    a.jcc_short(CC_A, "rtc_val_done")
    a.mov_al_m16(TELEMETRY_OFF + 0x23)  # Hour
    a.alu_r8_imm8(ALU_CMP, AL, 0x23)
    a.jcc_short(CC_A, "rtc_val_done")
    a.mov_al_m16(TELEMETRY_OFF + 0x24)  # Minute
    a.alu_r8_imm8(ALU_CMP, AL, 0x59)
    a.jcc_short(CC_A, "rtc_val_done")
    a.mov_al_m16(TELEMETRY_OFF + 0x25)  # Second
    a.alu_r8_imm8(ALU_CMP, AL, 0x59)
    a.jcc_short(CC_A, "rtc_val_done")
    a.mov_m16_imm8(TELEMETRY_OFF + 0x03, 1)
    a.label("rtc_val_done")

    # Format "INT 1Ch RTC (YY/M /DD HH:MM:SS):" onto TVRAM row
    a.mov_r16_imm16(SI, "str_rtc_lbl")
    a.mov_r16_imm16(DI, (tvram_row * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xE1)
    a.call_near("tv_puts")

    a.mov_r16_imm16(DI, (tvram_row * 80 + 16) * 2)
    a.mov_r8_imm8(BL, 0xC1)
    for byte_idx in range(6):
        a.mov_al_m16(TELEMETRY_OFF + 0x20 + byte_idx)
        a.call_near("tv_hex8")
        a.alu_r_imm8(ALU_ADD, DI, 2)  # 1-char separator gap


# =============================================================================
# Disk 5: `pc98-fdd-hdd-cow.fdi`
# =============================================================================

def _build_disk5_fdd_hdd_cow() -> bytes:
    """Disk 5: INT 1Bh FDD R/W (0x90), optional HDD0 CoW R/W (0x80), and INT 1Ch BCD RTC."""
    a = X86Assembler(org=0x0000, linear_base=STAGE2_LINEAR_BASE, bits=16)
    a.emit_stage2_prologue()

    # Setup TVRAM + Slave GDC 16-color
    a.mov_r16_imm16(AX, 0x0A00)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x16)
    a.mov_r16_imm16(DX, 0x20E1)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x0C)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x12)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x42)
    a.mov_r8_imm8(CH, 0xC0)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x40)
    a.int_n(0x18)
    a.out8(0xA4, 0x00)
    a.out8(0xA6, 0x00)
    a.out8(0xA2, 0x0D)
    a.out8(0x6A, 0x01)
    a.set_palette16(0, 1, 1, 3)  # Navy BG
    a.set_palette16(2, 2, 15, 3)  # Crimson FAIL
    a.set_palette16(4, 14, 2, 5)  # Emerald PASS
    a.set_palette16(5, 14, 2, 15)  # Cyan ABSENT/SKIP
    a.set_palette16(6, 13, 15, 2)  # Gold pattern
    a.call_near("gv_clear4")

    a.mov_r16_imm16(SI, "str_title")
    a.mov_r16_imm16(DI, (0 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xA1)
    a.call_near("tv_puts")

    # Test 1: Writable FDD0 sector write & readback (INT 1Bh DA/UA=0x90, C=1/H=0/R=1, 1024 B)
    # Build deterministic 1024-byte write payload at 0800:7400
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, "fdd_magic")
    a.mov_r16_imm16(DI, 0x7400)
    a.mov_r16_imm16(CX, 16)
    a.rep()
    a.movsb()
    a.mov_r16_imm16(CX, 1008)
    a.mov_r8_imm8(AL, 0x5A)
    a.label("fdd_fill")
    a.stosb()
    a.alu_r8_imm8(ALU_ADD, AL, 29)
    a.loop_short("fdd_fill")

    # INT 1Bh AH=0x55 (MFM+Seek Write) 1024 B to FDD0 (0x90) C=1/H=0/R=1
    a.mov_m16_imm8(TELEMETRY_OFF + 0x01, 0)
    a.mov_r16_imm16(AX, 0x5590)
    a.mov_r16_imm16(BX, FDI_SECTOR_SIZE)
    a.mov_r8_imm8(CH, FDI_SECTOR_SIZE_CODE)
    a.mov_r8_imm8(CL, 1)  # Cylinder 1
    a.mov_r8_imm8(DH, 0)  # Head 0
    a.mov_r8_imm8(DL, 1)  # Sector 1
    a.mov_r16_imm16(BP, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, BP)
    a.mov_r16_imm16(BP, 0x7400)
    a.sti()
    a.int_n(0x1B)
    a.jcc_long(CC_C, "fdd_test_done")

    # Zero readback buffer 0800:7800 (1024 B)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(DI, 0x7800)
    a.alu_r_r(ALU_XOR, AX, AX)
    a.mov_r16_imm16(CX, 512)
    a.rep()
    a.stosw()

    # INT 1Bh AH=0x56 (MFM+Seek Read) 1024 B back from FDD0 C=1/H=0/R=1 into 0800:7800
    a.mov_r16_imm16(AX, 0x5690)
    a.mov_r16_imm16(BX, FDI_SECTOR_SIZE)
    a.mov_r8_imm8(CH, FDI_SECTOR_SIZE_CODE)
    a.mov_r8_imm8(CL, 1)
    a.mov_r8_imm8(DH, 0)
    a.mov_r8_imm8(DL, 1)
    a.mov_r16_imm16(BP, 0x7800)
    a.int_n(0x1B)
    a.jcc_short(CC_C, "fdd_test_done")

    # Compare 1024 bytes (0800:7400 vs 0800:7800)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, 0x7400)
    a.mov_r16_imm16(DI, 0x7800)
    a.mov_r16_imm16(CX, FDI_SECTOR_SIZE)
    a.repe()
    a.cmpsb()
    a.jcc_short(CC_NE, "fdd_test_done")
    a.mov_m16_imm8(TELEMETRY_OFF + 0x01, 1)
    a.label("fdd_test_done")

    # Test 2: Optional Co-Mounted HDD0 CoW Write & Readback (DA/UA=0x80, LBA 64 = C=0/H=2/S=0)
    a.mov_m16_imm8(TELEMETRY_OFF + 0x02, 2)  # 2 = ABSENT/SKIP, 1 = PASS, 0 = FAIL
    a.mov_r16_imm16(AX, 0x8480)  # AH=84h Sense HDD geometry
    a.alu_r_r(ALU_XOR, BX, BX)
    a.int_n(0x1B)
    a.jcc_long(CC_C, "hdd_test_done")
    a.test_r_r(BX, BX)
    a.jcc_long(CC_Z, "hdd_test_done")

    # HDD0 is mounted! Run 512 B CoW write + readback at LBA 64 (C=0/H=2/S=0)
    a.mov_m16_imm8(TELEMETRY_OFF + 0x02, 0)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, "hdd_magic")
    a.mov_r16_imm16(DI, 0x7C00)
    a.mov_r16_imm16(CX, 16)
    a.rep()
    a.movsb()
    a.mov_r16_imm16(CX, 496)
    a.mov_r8_imm8(AL, 0xA3)
    a.label("hdd_fill")
    a.stosb()
    a.alu_r8_imm8(ALU_ADD, AL, 17)
    a.loop_short("hdd_fill")

    a.mov_r16_imm16(AX, 0x0580)  # Write HDD0
    a.mov_r16_imm16(BX, HDI_SECTOR_SIZE)
    a.alu_r_r(ALU_XOR, CX, CX)  # Cyl 0
    a.mov_r8_imm8(DH, 2)  # Head 2 -> LBA 64
    a.mov_r8_imm8(DL, 0)  # Sector 0
    a.mov_r16_imm16(BP, 0x7C00)
    a.int_n(0x1B)
    a.jcc_short(CC_C, "hdd_test_done")

    # Zero readback buffer 0800:7E00 (512 B)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(DI, 0x7E00)
    a.alu_r_r(ALU_XOR, AX, AX)
    a.mov_r16_imm16(CX, 256)
    a.rep()
    a.stosw()

    a.mov_r16_imm16(AX, 0x0680)  # Read HDD0
    a.mov_r16_imm16(BX, HDI_SECTOR_SIZE)
    a.alu_r_r(ALU_XOR, CX, CX)
    a.mov_r8_imm8(DH, 2)
    a.mov_r8_imm8(DL, 0)
    a.mov_r16_imm16(BP, 0x7E00)
    a.int_n(0x1B)
    a.jcc_short(CC_C, "hdd_test_done")

    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, 0x7C00)
    a.mov_r16_imm16(DI, 0x7E00)
    a.mov_r16_imm16(CX, HDI_SECTOR_SIZE)
    a.repe()
    a.cmpsb()
    a.jcc_short(CC_NE, "hdd_test_done")
    a.mov_m16_imm8(TELEMETRY_OFF + 0x02, 1)
    a.label("hdd_test_done")

    # Test 3: INT 1Ch AH=00 6-byte BCD Calendar RTC Read
    _emit_rtc_read_and_display(a, tvram_row=6)

    # Display TVRAM + GVRAM Visual Status Bars
    # Bar 1 (y = 176..199): FDD0 R/W status
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x01, 1)
    a.jcc_short(CC_E, "fdd_ok_ui")
    a.mov_r16_imm16(SI, "str_fdd_fail")
    a.mov_r8_imm8(BL, 0x41)
    a.mov_r8_imm8(AL, 2)
    a.jmp_short("fdd_ui_draw")
    a.label("fdd_ok_ui")
    a.mov_r16_imm16(SI, "str_fdd_pass")
    a.mov_r8_imm8(BL, 0x81)
    a.mov_r8_imm8(AL, 4)
    a.label("fdd_ui_draw")
    a.mov_r16_imm16(DI, (2 * 80 + 2) * 2)
    a.call_near("tv_puts")
    a.mov_r16_imm16(DI, 176 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 22)
    a.call_near("gv_fill_bar")

    # Bar 2 (y = 212..235): Optional HDD0 CoW status
    a.mov_al_m16(TELEMETRY_OFF + 0x02)
    a.alu_r8_imm8(ALU_CMP, AL, 1)
    a.jcc_short(CC_E, "hdd_ok_ui")
    a.alu_r8_imm8(ALU_CMP, AL, 2)
    a.jcc_short(CC_E, "hdd_skip_ui")
    a.mov_r16_imm16(SI, "str_hdd_fail")
    a.mov_r8_imm8(BL, 0x41)
    a.mov_r8_imm8(AL, 2)
    a.jmp_short("hdd_ui_draw")
    a.label("hdd_skip_ui")
    a.mov_r16_imm16(SI, "str_hdd_skip")
    a.mov_r8_imm8(BL, 0xA1)
    a.mov_r8_imm8(AL, 5)
    a.jmp_short("hdd_ui_draw")
    a.label("hdd_ok_ui")
    a.mov_r16_imm16(SI, "str_hdd_pass")
    a.mov_r8_imm8(BL, 0x81)
    a.mov_r8_imm8(AL, 4)
    a.label("hdd_ui_draw")
    a.mov_r16_imm16(DI, (4 * 80 + 2) * 2)
    a.call_near("tv_puts")
    a.mov_r16_imm16(DI, 212 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 22)
    a.call_near("gv_fill_bar")

    # Bar 3 (y = 248..271): RTC status
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x03, 1)
    a.jcc_short(CC_E, "rtc_ok_ui")
    a.mov_r8_imm8(AL, 2)
    a.jmp_short("rtc_ui_draw")
    a.label("rtc_ok_ui")
    a.mov_r8_imm8(AL, 4)
    a.label("rtc_ui_draw")
    a.mov_r16_imm16(DI, 248 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 22)
    a.call_near("gv_fill_bar")

    # Visualize first 64 read-back bytes from FDD0 at y = 288..303 in Gold (GRCG RMW)
    a.set_grcg_color(6, rmw=True)
    a.mov_r16_imm16(AX, 0xA800)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, 0x7800)
    a.mov_r16_imm16(DI, 288 * 80 + 8)
    a.mov_r16_imm16(DX, 16)
    a.label("vis_rb_row")
    a.push_r(SI)
    a.push_r(DI)
    a.mov_r16_imm16(CX, 64)
    a.rep()
    a.movsb()
    a.pop_r(DI)
    a.pop_r(SI)
    a.alu_r_imm8(ALU_ADD, DI, 80)
    a.dec_r(DX)
    a.jcc_short(CC_NZ, "vis_rb_row")
    a.out8(0x7C, 0x00)

    a.mov_m16_imm8(TELEMETRY_OFF + 0x00, 0x95)
    _emit_standard_vsync_loop(a, heartbeat_tvram_off=(8 * 80 + 2) * 2)

    a.emit_tvram_helpers("tv")
    a.emit_gvram4_helpers("gv")

    a.label("fdd_magic")
    a.emit_ascii("PC98-FDD-WRIT-OK")
    a.label("hdd_magic")
    a.emit_ascii("PC98-HDD-COW!-OK")
    a.label("str_title")
    a.emit_ascii("PC-98 INT 1Bh FDD/HDD COW R/W + INT 1Ch BCD RTC OPEN TEST", True)
    a.label("str_fdd_pass")
    a.emit_ascii("FDD0 (DA=0x90, C1/H0/R1 1024B) WRITE+READBACK: PASS", True)
    a.label("str_fdd_fail")
    a.emit_ascii("FDD0 (DA=0x90, C1/H0/R1 1024B) WRITE+READBACK: FAIL", True)
    a.label("str_hdd_pass")
    a.emit_ascii("HDD0 (DA=0x80, LBA 64 512B) COW WRITE+READBACK: PASS", True)
    a.label("str_hdd_skip")
    a.emit_ascii("HDD0 (DA=0x80): NOT MOUNTED (OPTIONAL - SKIPPED)", True)
    a.label("str_hdd_fail")
    a.emit_ascii("HDD0 (DA=0x80, LBA 64 512B) COW WRITE+READBACK: FAIL", True)
    a.label("str_rtc_lbl")
    a.emit_ascii("INT 1Ch RTC:", True)

    stage2 = a.finalize()
    fdi = FdiBuilder()
    sectors = fdi.write_stage2(stage2)
    fdi.write_sector(0, 0, 1, build_fdd_ipl(sectors))
    # Pre-populate FDD C=1/H=0/R=1 base scratch sector
    base_sec = bytearray(b"PC98-FDD-BASE-01")
    base_sec.extend(((i * 13 + 7) & 0xFF) for i in range(16, FDI_SECTOR_SIZE))
    fdi.write_sector(1, 0, 1, bytes(base_sec))
    return fdi.to_bytes()


# =============================================================================
# Disk 6: `pc98-hdd-boot.hdi`
# =============================================================================

def _build_disk6_hdd_boot() -> bytes:
    """Disk 6: Standalone CoW HDD IPL boot, PC-98 partition table, CoW gen R/W & INT 1Ch RTC."""
    a = X86Assembler(org=0x0000, linear_base=STAGE2_LINEAR_BASE, bits=16)
    a.emit_stage2_prologue()

    # Setup TVRAM + Slave GDC 16-color
    a.mov_r16_imm16(AX, 0x0A00)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x16)
    a.mov_r16_imm16(DX, 0x20E1)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x0C)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x12)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x42)
    a.mov_r8_imm8(CH, 0xC0)
    a.int_n(0x18)
    a.mov_r8_imm8(AH, 0x40)
    a.int_n(0x18)
    a.out8(0xA4, 0x00)
    a.out8(0xA6, 0x00)
    a.out8(0xA2, 0x0D)
    a.out8(0x6A, 0x01)
    a.set_palette16(0, 1, 2, 3)  # Deep teal-navy BG
    a.set_palette16(2, 2, 15, 3)  # Crimson FAIL
    a.set_palette16(4, 14, 2, 5)  # Emerald PASS
    a.set_palette16(6, 13, 15, 2)  # Gold generation stripe
    a.call_near("gv_clear4")

    a.mov_r16_imm16(SI, "str_title")
    a.mov_r16_imm16(DI, (0 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xA1)
    a.call_near("tv_puts")

    # 1. Sense HDD0 geometry via INT 1Bh AH=0x84 AL=0x80
    a.mov_r16_imm16(AX, 0x8480)
    a.alu_r_r(ALU_XOR, BX, BX)
    a.sti()
    a.int_n(0x1B)
    a.mov_m16_ax(TELEMETRY_OFF + 0x04)
    a.mov_r_r(AX, BX)
    a.mov_m16_ax(TELEMETRY_OFF + 0x06)  # sector_size (expect 512)
    a.mov_r_r(AX, CX)
    a.mov_m16_ax(TELEMETRY_OFF + 0x08)  # cylinders (expect 16)
    a.mov_r_r(AX, DX)
    a.mov_m16_ax(TELEMETRY_OFF + 0x0A)  # DH=heads (4), DL=sectors (32)

    # 2. Persistent CoW Sector Read -> Increment Generation -> Write -> Readback (LBA 64 = C=0/H=2/S=0)
    a.mov_m16_imm8(TELEMETRY_OFF + 0x01, 0)  # cow_ok
    a.mov_m16_imm8(TELEMETRY_OFF + 0x02, 0)  # generation

    # Read current LBA 64 into 0800:7400
    a.mov_r16_imm16(AX, 0x0680)
    a.mov_r16_imm16(BX, HDI_SECTOR_SIZE)
    a.alu_r_r(ALU_XOR, CX, CX)
    a.mov_r8_imm8(DH, 2)
    a.mov_r8_imm8(DL, 0)
    a.mov_r16_imm16(BP, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, BP)
    a.mov_r16_imm16(BP, 0x7400)
    a.int_n(0x1B)
    a.jcc_long(CC_C, "cow_done")

    # Check if LBA 64 already carries persistent CoW header "PC98-HDD-COW!-G"
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, "cow_prefix")
    a.mov_r16_imm16(DI, 0x7400)
    a.mov_r16_imm16(CX, 15)
    a.repe()
    a.cmpsb()
    a.jcc_short(CC_NE, "cow_first_boot")
    a.mov_al_m16(0x740F)  # Previous generation byte
    a.inc_r8(AL)
    a.jmp_short("cow_have_gen")
    a.label("cow_first_boot")
    a.mov_r8_imm8(AL, 1)
    a.label("cow_have_gen")
    a.mov_m16_al(TELEMETRY_OFF + 0x02)
    a.mov_r8_r8(BL, AL)  # BL = new generation

    # Construct 512-byte persistent CoW payload at 0800:7400
    a.mov_r16_imm16(SI, "cow_prefix")
    a.mov_r16_imm16(DI, 0x7400)
    a.mov_r16_imm16(CX, 15)
    a.rep()
    a.movsb()
    a.mov_r8_r8(AL, BL)
    a.stosb()  # offset 15 = generation
    a.mov_r16_imm16(CX, HDI_SECTOR_SIZE - 16)
    a.mov_r8_r8(AL, BL)
    a.alu_r8_imm8(ALU_XOR, AL, 0xC5)
    a.label("cow_fill")
    a.stosb()
    a.alu_r8_imm8(ALU_ADD, AL, 19)
    a.loop_short("cow_fill")

    # Write updated sector to LBA 64 via INT 1Bh AH=0x05 AL=0x80
    a.mov_r16_imm16(AX, 0x0580)
    a.mov_r16_imm16(BX, HDI_SECTOR_SIZE)
    a.alu_r_r(ALU_XOR, CX, CX)
    a.mov_r8_imm8(DH, 2)
    a.mov_r8_imm8(DL, 0)
    a.mov_r16_imm16(BP, 0x7400)
    a.int_n(0x1B)
    a.jcc_long(CC_C, "cow_done")

    # Zero readback buffer 0800:7800 (512 B)
    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(DI, 0x7800)
    a.alu_r_r(ALU_XOR, AX, AX)
    a.mov_r16_imm16(CX, 256)
    a.rep()
    a.stosw()

    # Read LBA 64 back into 0800:7800 and verify all 512 bytes match 0800:7400
    a.mov_r16_imm16(AX, 0x0680)
    a.mov_r16_imm16(BX, HDI_SECTOR_SIZE)
    a.alu_r_r(ALU_XOR, CX, CX)
    a.mov_r8_imm8(DH, 2)
    a.mov_r8_imm8(DL, 0)
    a.mov_r16_imm16(BP, 0x7800)
    a.int_n(0x1B)
    a.jcc_short(CC_C, "cow_done")

    a.mov_r16_imm16(AX, STAGE2_SEGMENT)
    a.mov_sreg_r16(DS, AX)
    a.mov_sreg_r16(ES, AX)
    a.mov_r16_imm16(SI, 0x7400)
    a.mov_r16_imm16(DI, 0x7800)
    a.mov_r16_imm16(CX, HDI_SECTOR_SIZE)
    a.repe()
    a.cmpsb()
    a.jcc_short(CC_NE, "cow_done")
    a.mov_m16_imm8(TELEMETRY_OFF + 0x01, 1)
    a.label("cow_done")

    # 3. Read & display INT 1Ch 6-byte BCD Calendar RTC
    _emit_rtc_read_and_display(a, tvram_row=6)

    # 4. Display TVRAM status + Generation Hex + GVRAM verification bars
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x01, 1)
    a.jcc_short(CC_E, "cow_ok_ui")
    a.mov_r16_imm16(SI, "str_cow_fail")
    a.mov_r8_imm8(BL, 0x41)
    a.mov_r8_imm8(AL, 2)
    a.jmp_short("cow_ui_draw")
    a.label("cow_ok_ui")
    a.mov_r16_imm16(SI, "str_cow_pass")
    a.mov_r8_imm8(BL, 0x81)
    a.mov_r8_imm8(AL, 4)
    a.label("cow_ui_draw")
    a.mov_r16_imm16(DI, (2 * 80 + 2) * 2)
    a.call_near("tv_puts")
    a.mov_r16_imm16(DI, 176 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 24)
    a.call_near("gv_fill_bar")

    # Row 4: CoW Generation hex display ("COW OVERLAY GEN: $xx")
    a.mov_r16_imm16(SI, "str_gen_lbl")
    a.mov_r16_imm16(DI, (4 * 80 + 2) * 2)
    a.mov_r8_imm8(BL, 0xE1)
    a.call_near("tv_puts")
    a.mov_al_m16(TELEMETRY_OFF + 0x02)
    a.mov_r16_imm16(DI, (4 * 80 + 20) * 2)
    a.mov_r8_imm8(BL, 0xC1)
    a.call_near("tv_hex8")

    # Bar 2 (y = 216..239): RTC status
    a.cmp_m16_imm8(TELEMETRY_OFF + 0x03, 1)
    a.jcc_short(CC_E, "h_rtc_ok")
    a.mov_r8_imm8(AL, 2)
    a.jmp_short("h_rtc_draw")
    a.label("h_rtc_ok")
    a.mov_r8_imm8(AL, 4)
    a.label("h_rtc_draw")
    a.mov_r16_imm16(DI, 216 * 80 + 4)
    a.mov_r16_imm16(CX, 72)
    a.mov_r16_imm16(DX, 24)
    a.call_near("gv_fill_bar")

    # Bar 3 (y = 256..275): Gold visual width proportional to CoW generation (1..16)
    a.mov_al_m16(TELEMETRY_OFF + 0x02)
    a.alu_r8_imm8(ALU_AND, AL, 0x0F)
    a.alu_r8_imm8(ALU_ADD, AL, 1)
    a.mov_r8_imm8(AH, 0)
    a.shift_r_1(SHIFT_SHL, AX)
    a.shift_r_1(SHIFT_SHL, AX)
    a.mov_r_r(CX, AX)
    a.mov_r16_imm16(DI, 256 * 80 + 4)
    a.mov_r16_imm16(DX, 20)
    a.mov_r8_imm8(AL, 6)
    a.call_near("gv_fill_bar")

    a.mov_m16_imm8(TELEMETRY_OFF + 0x00, 0x96)
    _emit_standard_vsync_loop(a, heartbeat_tvram_off=(8 * 80 + 2) * 2)

    a.emit_tvram_helpers("tv")
    a.emit_gvram4_helpers("gv")

    a.label("cow_prefix")
    a.emit_ascii("PC98-HDD-COW!-G")
    a.label("str_title")
    a.emit_ascii("PC-98 STANDALONE HDD IPL BOOT + PERSISTENT COW + RTC TEST", True)
    a.label("str_cow_pass")
    a.emit_ascii("HDD0 IPL BOOT + LBA 64 COW WRITE+READBACK: PASS", True)
    a.label("str_cow_fail")
    a.emit_ascii("HDD0 IPL BOOT + LBA 64 COW WRITE+READBACK: FAIL", True)
    a.label("str_gen_lbl")
    a.emit_ascii("COW OVERLAY GEN: $", True)
    a.label("str_rtc_lbl")
    a.emit_ascii("INT 1Ch RTC:", True)

    stage2 = a.finalize()
    hdi = HdiBuilder()
    hdi.write_pc98_partition_table("PC98-OPEN-HDD")
    sectors = hdi.write_stage2(stage2)
    hdi.write_lba(0, build_hdd_ipl(sectors))
    # Pre-populate base CoW scratch sector at LBA 64
    base_sec = bytearray(b"PC98-HDD-BASE-S0")
    base_sec.extend(((i * 11 + 5) & 0xFF) for i in range(16, HDI_SECTOR_SIZE))
    hdi.write_lba(HDI_COW_TEST_LBA, bytes(base_sec))
    return hdi.to_bytes()


_BUILDERS = {
    "pc98-ipl-gdc-kanji.fdi": _build_disk1_ipl_gdc_kanji,
    "pc98-grcg-egc-16col.fdi": _build_disk2_grcg_egc_16col,
    "pc98-pegc-386-pm-fpu.fdi": _build_disk3_pegc_386_pm_fpu,
    "pc98-opn-86-cs4231.fdi": _build_disk4_opn_86_cs4231,
    "pc98-fdd-hdd-cow.fdi": _build_disk5_fdd_hdd_cow,
    "pc98-hdd-boot.hdi": _build_disk6_hdd_boot,
}


def generate_all_disks() -> dict[str, bytes]:
    """Generate all 6 deterministic clean-room NEC PC-98 open test images."""
    return {spec.filename: _BUILDERS[spec.filename]() for spec in DISK_SPECS}


def compute_expected_sha256() -> dict[str, str]:
    """Compute exact SHA-256 hex digests for all 6 deterministic PC-98 test images."""
    return {
        filename: hashlib.sha256(payload).hexdigest()
        for filename, payload in generate_all_disks().items()
    }


def default_output_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "local" / "test-suites" / "pc98" / "open-tests"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 6 clean-room deterministic NEC PC-9801 / PC-9821 hardware test images."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: local/test-suites/pc98/open-tests/)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that all 6 .fdi/.hdi images exist and match their deterministic SHA-256 digests",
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
                print(f"[FAIL] Missing PC-98 test image: {path}", file=sys.stderr)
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
