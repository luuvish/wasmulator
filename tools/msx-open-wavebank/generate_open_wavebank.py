#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Clean-room procedural GM-compatible Yamaha YMF278B (OPL4) open wavebank generator.

Synthesizes a compact, 100% deterministic, zero-copyrighted-sample YMF278B ROM wavebank
using pure integer fixed-point additive harmonics and deterministic Galois LFSR noise
(strictly Python 3 standard library, zero external dependencies, cross-platform bit-exact).

Header and PCM layouts match `crates/chips/sound-opl4/src/wave.rs`:
- 512 12-byte Wave Table Headers at byte offsets `0x000000..0x001800` (`wave_num * 12`)
- Sample formats:
  - `0` (`Pcm8`):  signed 8-bit linear PCM (1 byte/sample)
  - `1` (`Pcm12`): signed 12-bit linear PCM (2 samples packed across 3 bytes)
  - `2` (`Pcm16`): signed 16-bit big-endian linear PCM (2 bytes/sample)
- `end_addr` stored bitwise-inverted (`~end_addr & 0xFFFF`) per YMF278B hardware layout.

Generated binaries are written on demand into git-ignored
`local/test-suites/msx/open-wavebank/open-opl4-gm.bin` (or a caller-specified `--out` path)
and must NEVER be committed to Git.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import struct
import sys
from pathlib import Path

WAVE_SLOT_COUNT = 512
HEADER_BYTES = 12
HEADER_TABLE_BYTES = WAVE_SLOT_COUNT * HEADER_BYTES  # 0x1800 = 6,144 bytes
WAVE_ROM_WINDOW = 0x20_0000  # 2 MiB maximum YMF278B ROM window
SAMPLE_RATE_HZ = 44_100

FORMAT_PCM8 = 0
FORMAT_PCM12 = 1
FORMAT_PCM16 = 2

# Melodic loop length: 4 cycles over 674 samples @ 44,100 Hz = 261.72 Hz (~C4, +0.6 cents).
# Even length ensures exact 2-sample pair alignment for 12-bit PCM packing.
MELODIC_LEN = 674
MELODIC_CYCLES_C4 = 4
MELODIC_CYCLES_C3 = 2

# Fixed-point Q30 constant for pi/2 = round(1.5707963267948966 * 2^30).
_PI_HALF_Q30 = 1_686_629_713
_Q30 = 1 << 30
_PHASE_FULL = 65_536
_PHASE_HALF = 32_768
_PHASE_QUARTER = 16_384


@dataclasses.dataclass(frozen=True)
class WaveHeader:
    """12-byte Yamaha YMF278B Wave Table Header matching `crates/chips/sound-opl4/src/wave.rs`."""

    fmt: int
    start_addr: int
    loop_addr: int
    end_addr: int
    lfo_freq: int = 0
    vib_depth: int = 0
    ar: int = 15
    d1r: int = 0
    dl: int = 0
    d2r: int = 0
    rc: int = 15
    rr: int = 10
    am_depth: int = 0

    def encode(self) -> bytes:
        """Encode to the exact 12-byte YMF278B hardware header layout."""
        if self.fmt not in (FORMAT_PCM8, FORMAT_PCM12, FORMAT_PCM16):
            raise ValueError(f"Invalid YMF278B sample format: {self.fmt}")
        if not (0 <= self.start_addr < WAVE_ROM_WINDOW):
            raise ValueError(f"start_addr out of 2 MiB ROM window: {self.start_addr:#x}")
        if not (0 <= self.loop_addr <= 0xFFFF and 0 <= self.end_addr <= 0xFFFF):
            raise ValueError("loop_addr and end_addr must fit in u16")
        raw_end = (~self.end_addr) & 0xFFFF
        return bytes(
            [
                ((self.fmt & 0x03) << 6) | ((self.start_addr >> 16) & 0x3F),
                (self.start_addr >> 8) & 0xFF,
                self.start_addr & 0xFF,
                (self.loop_addr >> 8) & 0xFF,
                self.loop_addr & 0xFF,
                (raw_end >> 8) & 0xFF,
                raw_end & 0xFF,
                ((self.lfo_freq & 0x07) << 3) | (self.vib_depth & 0x07),
                ((self.ar & 0x0F) << 4) | (self.d1r & 0x0F),
                ((self.dl & 0x0F) << 4) | (self.d2r & 0x0F),
                ((self.rc & 0x0F) << 4) | (self.rr & 0x0F),
                self.am_depth & 0x07,
            ]
        )

    @classmethod
    def parse(cls, raw: bytes) -> WaveHeader:
        """Decode a 12-byte YMF278B hardware header."""
        if len(raw) != HEADER_BYTES:
            raise ValueError(f"Expected {HEADER_BYTES} header bytes, got {len(raw)}")
        fmt_bits = (raw[0] >> 6) & 0x03
        fmt = fmt_bits if fmt_bits in (FORMAT_PCM8, FORMAT_PCM12, FORMAT_PCM16) else FORMAT_PCM8
        start_addr = ((raw[0] & 0x3F) << 16) | (raw[1] << 8) | raw[2]
        loop_addr = (raw[3] << 8) | raw[4]
        raw_end = (raw[5] << 8) | raw[6]
        end_addr = (~raw_end) & 0xFFFF
        return cls(
            fmt=fmt,
            start_addr=start_addr,
            loop_addr=loop_addr,
            end_addr=end_addr,
            lfo_freq=(raw[7] >> 3) & 0x07,
            vib_depth=raw[7] & 0x07,
            ar=(raw[8] >> 4) & 0x0F,
            d1r=raw[8] & 0x0F,
            dl=(raw[9] >> 4) & 0x0F,
            d2r=raw[9] & 0x0F,
            rc=(raw[10] >> 4) & 0x0F,
            rr=raw[10] & 0x0F,
            am_depth=raw[11] & 0x07,
        )


def sin_q15(phase_u16: int) -> int:
    """Pure-integer sine approximation returning signed Q15 in [-32767, +32767].

    Uses an 11th-order Taylor polynomial over [0, pi/2] in Q30 exact integer arithmetic,
    yielding < 0.01 LSB error and 100% platform-independent bit-exact output.
    """
    p = phase_u16 & 0xFFFF
    neg = p >= _PHASE_HALF
    if neg:
        p -= _PHASE_HALF
    if p > _PHASE_QUARTER:
        p = _PHASE_HALF - p

    x = (p * _PI_HALF_Q30) // _PHASE_QUARTER
    x2 = (x * x) >> 30
    x3 = (x2 * x) >> 30
    x5 = (x3 * x2) >> 30
    x7 = (x5 * x2) >> 30
    x9 = (x7 * x2) >> 30
    x11 = (x9 * x2) >> 30

    sin_q30 = x - (x3 // 6) + (x5 // 120) - (x7 // 5_040) + (x9 // 362_880) - (x11 // 39_916_800)
    val = (sin_q30 * 32_767 + (_Q30 >> 1)) >> 30
    if val > 32_767:
        val = 32_767
    return -val if neg else val


def _clamp(value: int, lo: int, hi: int) -> int:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _normalize_samples(raw: list[int], peak_target: int) -> list[int]:
    """Remove DC bias and normalize signed waveform samples to `peak_target`."""
    if not raw:
        return []
    mean = sum(raw) // len(raw)
    centered = [v - mean for v in raw]
    max_abs = max((abs(v) for v in centered), default=0)
    if max_abs == 0:
        return [0] * len(centered)
    return [_clamp((v * peak_target) // max_abs, -peak_target, peak_target) for v in centered]


def _synth_harmonics(
    length: int,
    cycles: int,
    harmonics: tuple[tuple[int, int], ...],
    peak_target: int,
) -> list[int]:
    """Synthesize a seamlessly looping additive harmonic waveform via integer math."""
    raw: list[int] = []
    for i in range(length):
        acc = 0
        for h_num, weight in harmonics:
            phase = ((i * cycles * h_num * _PHASE_FULL) // length) & 0xFFFF
            acc += sin_q15(phase) * weight
        raw.append(acc >> 8)
    return _normalize_samples(raw, peak_target)


def _synth_bell(length: int, cycles: int, peak_target: int) -> list[int]:
    """Synthesize a bright, loopable bell/mallet harmonic waveform."""
    # Integer harmonic ratios approximating classic chime/mallet overtone spacing.
    return _synth_harmonics(
        length,
        cycles,
        ((1, 1000), (2, 420), (3, 520), (5, 360), (7, 260), (11, 180), (14, 110)),
        peak_target,
    )


def _lfsr_step(state: int) -> int:
    """32-bit deterministic Galois LFSR step (polynomial x^32 + x^22 + x^2 + x + 1)."""
    lsb = state & 1
    state >>= 1
    if lsb:
        state ^= 0x8020_0003
    return state


def _synth_kick(length: int, peak_target: int) -> list[int]:
    """Synthesize a clean-room pitched sine-drop bass drum transient with quiet tail."""
    raw: list[int] = []
    phase = 0
    env_q12 = 4096
    for i in range(length):
        # Smooth pitch sweep from ~190 Hz down to ~54 Hz over the first quarter.
        sweep_hz = 54 + (136 * max(0, (length // 4) - i)) // max(1, length // 4)
        phase = (phase + (sweep_hz * _PHASE_FULL) // SAMPLE_RATE_HZ) & 0xFFFF
        sample = (sin_q15(phase) * env_q12) >> 12
        raw.append(sample)
        env_q12 = (env_q12 * 4084) >> 12
    # Force last 2 samples silent for clean one-shot loop park at end.
    raw[-2] = 0
    raw[-1] = 0
    return _normalize_samples(raw, peak_target)


def _synth_tom(length: int, start_hz: int, end_hz: int, peak_target: int) -> list[int]:
    """Synthesize a clean-room pitched tom drum transient."""
    raw: list[int] = []
    phase = 0
    env_q12 = 4096
    for i in range(length):
        hz = end_hz + ((start_hz - end_hz) * (length - i)) // length
        phase = (phase + (hz * _PHASE_FULL) // SAMPLE_RATE_HZ) & 0xFFFF
        body = sin_q15(phase) + (sin_q15((phase * 2) & 0xFFFF) >> 2)
        raw.append((body * env_q12) >> 12)
        env_q12 = (env_q12 * 4086) >> 12
    raw[-2] = 0
    raw[-1] = 0
    return _normalize_samples(raw, peak_target)


def _synth_snare(length: int, seed: int, peak_target: int) -> list[int]:
    """Synthesize a clean-room snare drum (pitched shell + LFSR snare wires)."""
    raw: list[int] = []
    phase = 0
    lfsr = seed & 0xFFFF_FFFF
    tone_env = 4096
    noise_env = 4096
    prev_noise = 0
    for _ in range(length):
        phase = (phase + (195 * _PHASE_FULL) // SAMPLE_RATE_HZ) & 0xFFFF
        lfsr = _lfsr_step(lfsr)
        noise = ((lfsr & 0xFFFF) - 32_768)
        hp_noise = (noise - prev_noise) >> 1
        prev_noise = noise
        val = ((sin_q15(phase) * tone_env) >> 13) + ((hp_noise * noise_env) >> 12)
        raw.append(val)
        tone_env = (tone_env * 4072) >> 12
        noise_env = (noise_env * 4082) >> 12
    raw[-2] = 0
    raw[-1] = 0
    return _normalize_samples(raw, peak_target)


def _synth_hihat(length: int, seed: int, decay_mul: int, peak_target: int) -> list[int]:
    """Synthesize a clean-room metallic hi-hat / cymbal via high-passed LFSR + harmonic cluster."""
    raw: list[int] = []
    lfsr = seed & 0xFFFF_FFFF
    env_q12 = 4096
    prev = 0
    p1 = p2 = p3 = 0
    inc1 = (3_110 * _PHASE_FULL) // SAMPLE_RATE_HZ
    inc2 = (4_570 * _PHASE_FULL) // SAMPLE_RATE_HZ
    inc3 = (6_830 * _PHASE_FULL) // SAMPLE_RATE_HZ
    for _ in range(length):
        lfsr = _lfsr_step(lfsr)
        noise = (lfsr & 0xFFFF) - 32_768
        hp = (noise - prev) >> 1
        prev = noise
        p1 = (p1 + inc1) & 0xFFFF
        p2 = (p2 + inc2) & 0xFFFF
        p3 = (p3 + inc3) & 0xFFFF
        metal = (sin_q15(p1) + sin_q15(p2) + sin_q15(p3)) // 3
        mixed = ((hp * 3) + metal) >> 2
        raw.append((mixed * env_q12) >> 12)
        env_q12 = (env_q12 * decay_mul) >> 12
    raw[-2] = 0
    raw[-1] = 0
    return _normalize_samples(raw, peak_target)


def _synth_clap(length: int, seed: int, peak_target: int) -> list[int]:
    """Synthesize a crisp multi-tap handclap / rimshot percussion burst."""
    raw: list[int] = []
    lfsr = seed & 0xFFFF_FFFF
    prev = 0
    for i in range(length):
        lfsr = _lfsr_step(lfsr)
        noise = (lfsr & 0xFFFF) - 32_768
        bp = (noise - prev) >> 1
        prev = noise
        # Three crisp 10 ms clap bursts followed by exponential room tail.
        if i < 420:
            env = 4096 if (i % 140) < 90 else 1024
        else:
            step = (i - 420) // 12
            env = max(0, 3600 - step * 48)
        raw.append((bp * env) >> 12)
    raw[-2] = 0
    raw[-1] = 0
    return _normalize_samples(raw, peak_target)


def _synth_cowbell(length: int, peak_target: int) -> list[int]:
    """Synthesize a clean-room dual-tone metallic cowbell / woodblock percussion hit."""
    raw: list[int] = []
    p1 = p2 = 0
    inc1 = (545 * _PHASE_FULL) // SAMPLE_RATE_HZ
    inc2 = (815 * _PHASE_FULL) // SAMPLE_RATE_HZ
    env_q12 = 4096
    for _ in range(length):
        p1 = (p1 + inc1) & 0xFFFF
        p2 = (p2 + inc2) & 0xFFFF
        s1 = 24_000 if sin_q15(p1) >= 0 else -24_000
        s2 = 24_000 if sin_q15(p2) >= 0 else -24_000
        raw.append((((s1 + s2) >> 1) * env_q12) >> 12)
        env_q12 = (env_q12 * 4082) >> 12
    raw[-2] = 0
    raw[-1] = 0
    return _normalize_samples(raw, peak_target)


def _synth_sfx_texture(length: int, seed: int, peak_target: int) -> list[int]:
    """Synthesize a seamlessly looping filtered noise + sub-harmonic SFX texture."""
    raw: list[int] = []
    lfsr = seed & 0xFFFF_FFFF
    smooth = 0
    for i in range(length):
        lfsr = _lfsr_step(lfsr)
        noise = (lfsr & 0xFFFF) - 32_768
        smooth = (smooth * 3 + noise) >> 2
        phase = ((i * 2 * _PHASE_FULL) // length) & 0xFFFF
        raw.append((smooth >> 1) + (sin_q15(phase) >> 1))
    return _normalize_samples(raw, peak_target)


def encode_pcm8(samples: list[int]) -> bytes:
    """Encode signed 8-bit linear PCM samples (`-128..=127`)."""
    out = bytearray(len(samples))
    for i, s in enumerate(samples):
        out[i] = _clamp(s, -128, 127) & 0xFF
    return bytes(out)


def encode_pcm12(samples: list[int]) -> bytes:
    """Encode signed 12-bit linear PCM samples (`-2048..=2047`) into YMF278B 3-byte pairs."""
    padded = list(samples)
    if len(padded) & 1:
        padded.append(0)
    out = bytearray((len(padded) // 2) * 3)
    for pair in range(len(padded) // 2):
        u_even = _clamp(padded[pair * 2], -2048, 2047) & 0x0FFF
        u_odd = _clamp(padded[pair * 2 + 1], -2048, 2047) & 0x0FFF
        base = pair * 3
        out[base] = (u_even >> 4) & 0xFF
        out[base + 1] = ((u_even & 0x0F) << 4) | (u_odd & 0x0F)
        out[base + 2] = (u_odd >> 4) & 0xFF
    return bytes(out)


def encode_pcm16(samples: list[int]) -> bytes:
    """Encode signed 16-bit big-endian linear PCM samples (`-32768..=32767`)."""
    clamped = [_clamp(s, -32_768, 32_767) for s in samples]
    return struct.pack(f">{len(clamped)}h", *clamped)


def sample_byte_length(fmt: int, sample_count: int) -> int:
    """Return byte length occupied by `sample_count` samples in YMF278B format `fmt`."""
    if fmt == FORMAT_PCM8:
        return sample_count
    if fmt == FORMAT_PCM12:
        return ((sample_count + 1) // 2) * 3
    if fmt == FORMAT_PCM16:
        return sample_count * 2
    raise ValueError(f"Unsupported sample format: {fmt}")


def decode_pcm_samples(rom: bytes, header: WaveHeader) -> list[int]:
    """Decode all samples (`0..=header.end_addr`) as 16-bit signed values matching `wave.rs`."""
    count = header.end_addr + 1
    out: list[int] = []
    start = header.start_addr
    if header.fmt == FORMAT_PCM8:
        for idx in range(count):
            b = rom[start + idx]
            signed = b - 256 if b >= 128 else b
            out.append(signed << 8)
    elif header.fmt == FORMAT_PCM12:
        for idx in range(count):
            pair_base = start + (idx >> 1) * 3
            mid = rom[pair_base + 1]
            if (idx & 1) == 0:
                hi = rom[pair_base]
                lo_nib = (mid >> 4) & 0x0F
            else:
                hi = rom[pair_base + 2]
                lo_nib = mid & 0x0F
            packed = (hi << 8) | (lo_nib << 4)
            out.append(packed - 65_536 if packed >= 32_768 else packed)
    elif header.fmt == FORMAT_PCM16:
        for idx in range(count):
            off = start + idx * 2
            out.append(struct.unpack_from(">h", rom, off)[0])
    else:
        raise ValueError(f"Unsupported sample format: {header.fmt}")
    return out


@dataclasses.dataclass(frozen=True)
class _WaveBlob:
    name: str
    fmt: int
    sample_count: int
    loop_addr: int
    end_addr: int
    start_addr: int


def _build_waveform_pool() -> tuple[dict[str, _WaveBlob], bytes]:
    """Synthesize and pack all procedural clean-room waveforms starting at 0x001800."""
    specs: list[tuple[str, int, list[int], int]] = [
        # --- Melodic waveforms covering Pcm16, Pcm12, and Pcm8 ---
        (
            "sine",
            FORMAT_PCM16,
            _synth_harmonics(MELODIC_LEN, MELODIC_CYCLES_C4, ((1, 1024),), 28_000),
            0,
        ),
        (
            "piano",
            FORMAT_PCM16,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 1024), (2, 540), (3, 310), (4, 190), (5, 110), (6, 64)),
                28_000,
            ),
            0,
        ),
        (
            "epiano",
            FORMAT_PCM16,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 1024), (2, 220), (3, 380), (7, 140), (9, 70)),
                27_000,
            ),
            0,
        ),
        (
            "bell",
            FORMAT_PCM16,
            _synth_bell(MELODIC_LEN, MELODIC_CYCLES_C4, 27_000),
            0,
        ),
        (
            "organ",
            FORMAT_PCM12,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 900), (2, 820), (3, 560), (4, 480), (6, 300), (8, 220)),
                1_800,
            ),
            0,
        ),
        (
            "guitar",
            FORMAT_PCM12,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 1024), (2, 680), (3, 460), (4, 340), (5, 220), (6, 150), (7, 90)),
                1_800,
            ),
            0,
        ),
        (
            "bass",
            FORMAT_PCM16,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C3,
                ((1, 1024), (2, 420), (3, 180), (4, 90)),
                29_000,
            ),
            0,
        ),
        (
            "strings",
            FORMAT_PCM16,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                tuple((h, 1024 // h) for h in range(1, 13)),
                26_000,
            ),
            0,
        ),
        (
            "choir",
            FORMAT_PCM12,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 1000), (2, 620), (3, 420), (4, 260), (5, 110)),
                1_750,
            ),
            0,
        ),
        (
            "brass",
            FORMAT_PCM12,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 920), (2, 780), (3, 640), (4, 480), (5, 360), (6, 260), (7, 170), (8, 110)),
                1_850,
            ),
            0,
        ),
        (
            "reed",
            FORMAT_PCM12,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 1024), (3, 520), (5, 310), (7, 180), (9, 100)),
                1_800,
            ),
            0,
        ),
        (
            "flute",
            FORMAT_PCM16,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 1024), (2, 180), (3, 80)),
                27_000,
            ),
            0,
        ),
        (
            "square",
            FORMAT_PCM8,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                tuple((h, 1024 // h) for h in range(1, 16, 2)),
                112,
            ),
            0,
        ),
        (
            "saw",
            FORMAT_PCM8,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                tuple((h, 1024 // h) for h in range(1, 15)),
                112,
            ),
            0,
        ),
        (
            "triangle",
            FORMAT_PCM12,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 1024), (3, -114), (5, 41), (7, -21), (9, 13)),
                1_850,
            ),
            0,
        ),
        (
            "pad",
            FORMAT_PCM12,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 960), (2, 480), (3, 240), (4, 200), (6, 120)),
                1_700,
            ),
            0,
        ),
        (
            "ethnic",
            FORMAT_PCM8,
            _synth_harmonics(
                MELODIC_LEN,
                MELODIC_CYCLES_C4,
                ((1, 780), (2, 620), (3, 720), (4, 480), (5, 520), (7, 320), (9, 200)),
                110,
            ),
            0,
        ),
        (
            "sfx_noise",
            FORMAT_PCM8,
            _synth_sfx_texture(MELODIC_LEN, 0x5A17_C0DE, 108),
            0,
        ),
        # --- Percussion / Drum waveforms (one-shot loop parked at silent tail) ---
        ("drum_kick", FORMAT_PCM16, _synth_kick(1024, 30_000), 1022),
        ("drum_snare", FORMAT_PCM8, _synth_snare(1024, 0x1357_9BDF, 118), 1022),
        ("drum_hihat_closed", FORMAT_PCM8, _synth_hihat(640, 0x2468_ACE1, 4050, 114), 638),
        ("drum_hihat_open", FORMAT_PCM8, _synth_hihat(1536, 0x369C_F123, 4088, 114), 1534),
        ("drum_tom_low", FORMAT_PCM12, _synth_tom(1024, 150, 72, 1_900), 1022),
        ("drum_tom_mid", FORMAT_PCM12, _synth_tom(1024, 220, 110, 1_900), 1022),
        ("drum_tom_high", FORMAT_PCM12, _synth_tom(896, 320, 165, 1_900), 894),
        ("drum_cymbal", FORMAT_PCM8, _synth_hihat(2048, 0x7E57_BEEF, 4092, 112), 2046),
        ("drum_clap", FORMAT_PCM8, _synth_clap(1024, 0xCAFE_BABE, 116), 1022),
        ("drum_cowbell", FORMAT_PCM8, _synth_cowbell(768, 112), 766),
    ]

    pool = bytearray()
    blobs: dict[str, _WaveBlob] = {}
    for name, fmt, samples, loop_addr in specs:
        # Align each sample block to a 16-byte boundary for clean hardware DMA/bus layout.
        rem = len(pool) & 0x0F
        if rem:
            pool.extend(b"\x00" * (16 - rem))
        start_addr = HEADER_TABLE_BYTES + len(pool)
        if fmt == FORMAT_PCM8:
            encoded = encode_pcm8(samples)
        elif fmt == FORMAT_PCM12:
            encoded = encode_pcm12(samples)
        elif fmt == FORMAT_PCM16:
            encoded = encode_pcm16(samples)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        pool.extend(encoded)
        blobs[name] = _WaveBlob(
            name=name,
            fmt=fmt,
            sample_count=len(samples),
            loop_addr=loop_addr,
            end_addr=len(samples) - 1,
            start_addr=start_addr,
        )

    # Pad final image size to a 16-byte boundary.
    rem = len(pool) & 0x0F
    if rem:
        pool.extend(b"\x00" * (16 - rem))
    return blobs, bytes(pool)


# GM1 16 melodic families (8 programs each = programs 0..=127):
# (blob_name, lfo_freq, vib_depth, ar, d1r, dl, d2r, rc, rr, am_depth)
_GM_FAMILY_PRESETS: tuple[tuple[str, int, int, int, int, int, int, int, int, int], ...] = (
    ("piano", 2, 0, 15, 5, 6, 2, 15, 9, 0),  # 0..7   Piano
    ("bell", 2, 0, 15, 7, 9, 3, 15, 10, 0),  # 8..15  Chromatic Percussion
    ("organ", 3, 1, 15, 0, 0, 0, 15, 11, 0),  # 16..23 Organ
    ("guitar", 2, 0, 15, 6, 7, 3, 15, 10, 0),  # 24..31 Guitar
    ("bass", 1, 0, 15, 5, 5, 2, 15, 10, 0),  # 32..39 Bass
    ("strings", 3, 2, 9, 1, 2, 0, 15, 7, 0),  # 40..47 Strings
    ("choir", 3, 1, 8, 1, 1, 0, 15, 7, 1),  # 48..55 Ensemble / Choir
    ("brass", 3, 1, 12, 2, 2, 0, 15, 9, 0),  # 56..63 Brass
    ("reed", 3, 1, 13, 2, 2, 0, 15, 9, 0),  # 64..71 Reed
    ("flute", 4, 2, 11, 1, 1, 0, 15, 8, 0),  # 72..79 Pipe / Flute
    ("square", 3, 1, 15, 2, 2, 0, 15, 10, 0),  # 80..87 Synth Lead
    ("pad", 2, 1, 8, 1, 2, 0, 15, 6, 2),  # 88..95 Synth Pad
    ("bell", 4, 2, 12, 4, 5, 1, 15, 7, 1),  # 96..103 Synth Effects
    ("ethnic", 2, 0, 15, 7, 8, 3, 15, 10, 0),  # 104..111 Ethnic
    ("drum_tom_mid", 1, 0, 15, 8, 10, 4, 15, 11, 0),  # 112..119 Percussive Melodic
    ("sfx_noise", 2, 0, 14, 5, 6, 2, 15, 8, 0),  # 120..127 Sound Effects
)

# Specific sub-program waveform refinements inside GM families.
_GM_PROGRAM_OVERRIDES: dict[int, str] = {
    4: "epiano",  # Electric Piano 1
    5: "epiano",  # Electric Piano 2
    6: "guitar",  # Harpsichord
    7: "guitar",  # Clavi
    14: "bell",  # Tubular Bells
    46: "guitar",  # Orchestral Harp
    47: "drum_tom_low",  # Timpani
    73: "flute",  # Flute
    74: "sine",  # Recorder
    80: "square",  # Lead 1 (square)
    81: "saw",  # Lead 2 (sawtooth)
    82: "triangle",  # Lead 3 (calliope)
    83: "flute",  # Lead 4 (chiff)
    84: "guitar",  # Lead 5 (charang)
    85: "choir",  # Lead 6 (voice)
    86: "saw",  # Lead 7 (fifths)
    87: "bass",  # Lead 8 (bass + lead)
    88: "pad",  # Pad 1 (new age)
    89: "sine",  # Pad 2 (warm)
    90: "strings",  # Pad 3 (polysynth)
    91: "choir",  # Pad 4 (choir)
    92: "strings",  # Pad 5 (bowed)
    93: "bell",  # Pad 6 (metallic)
    94: "triangle",  # Pad 7 (halo)
    95: "pad",  # Pad 8 (sweep)
    112: "bell",  # Tinkle Bell
    113: "drum_cowbell",  # Agogo
    114: "bell",  # Steel Drums
    115: "drum_cowbell",  # Woodblock
    116: "drum_kick",  # Taiko Drum
    117: "drum_tom_high",  # Melodic Tom
    118: "drum_tom_low",  # Synth Drum
    119: "drum_cymbal",  # Reverse Cymbal
}

# GM Percussion mapping across OPL4 percussion slots `384..=511` (offset 0..127).
_DRUM_RING: tuple[str, ...] = (
    "drum_kick",
    "drum_kick",
    "drum_clap",
    "drum_snare",
    "drum_clap",
    "drum_snare",
    "drum_tom_low",
    "drum_hihat_closed",
    "drum_tom_low",
    "drum_hihat_closed",
    "drum_tom_mid",
    "drum_hihat_open",
    "drum_tom_mid",
    "drum_tom_high",
    "drum_cymbal",
    "drum_tom_high",
    "drum_cymbal",
    "drum_cymbal",
    "drum_cowbell",
    "drum_clap",
    "drum_cowbell",
)


def _header_for_slot(slot: int, blobs: dict[str, _WaveBlob]) -> WaveHeader:
    """Build the YMF278B WaveHeader for 9-bit `wave_num` slot (`0..=511`)."""
    if slot < 384:
        gm_prog = slot % 128
        bank_layer = slot // 128  # 0 = primary GM, 1 = bright/alt layer, 2 = soft/sustained layer
        family_idx = gm_prog // 8
        blob_name, lfo_freq, vib, ar, d1r, dl, d2r, rc, rr, am = _GM_FAMILY_PRESETS[family_idx]
        blob_name = _GM_PROGRAM_OVERRIDES.get(gm_prog, blob_name)
        if bank_layer == 1:
            # Slightly crisper attack / faster decay variation for multi-sample upper layer.
            ar = min(15, ar + 1)
            d1r = min(15, d1r + 1)
        elif bank_layer == 2:
            # Softer pad/sustain variation for lower/alt layer.
            ar = max(6, ar - 1)
            rr = max(5, rr - 1)
        blob = blobs[blob_name]
        return WaveHeader(
            fmt=blob.fmt,
            start_addr=blob.start_addr,
            loop_addr=blob.loop_addr,
            end_addr=blob.end_addr,
            lfo_freq=lfo_freq,
            vib_depth=vib,
            ar=ar,
            d1r=d1r,
            dl=dl,
            d2r=d2r,
            rc=rc,
            rr=rr,
            am_depth=am,
        )

    # Slots 384..=511: GM Percussion / Drum voices
    drum_idx = slot - 384
    blob_name = _DRUM_RING[drum_idx % len(_DRUM_RING)]
    blob = blobs[blob_name]
    is_long_cymbal = blob_name in ("drum_cymbal", "drum_hihat_open")
    return WaveHeader(
        fmt=blob.fmt,
        start_addr=blob.start_addr,
        loop_addr=blob.loop_addr,
        end_addr=blob.end_addr,
        lfo_freq=0,
        vib_depth=0,
        ar=15,
        d1r=7 if is_long_cymbal else 10,
        dl=15,
        d2r=6 if is_long_cymbal else 10,
        rc=15,
        rr=12,
        am_depth=0,
    )


def generate_wavebank() -> bytes:
    """Synthesize the complete deterministic clean-room YMF278B open wavebank image."""
    blobs, sample_pool = _build_waveform_pool()
    header_table = bytearray(HEADER_TABLE_BYTES)
    for slot in range(WAVE_SLOT_COUNT):
        hdr = _header_for_slot(slot, blobs)
        off = slot * HEADER_BYTES
        header_table[off : off + HEADER_BYTES] = hdr.encode()
    rom = bytes(header_table) + sample_pool
    if len(rom) > WAVE_ROM_WINDOW:
        raise RuntimeError(f"Generated wavebank exceeds 2 MiB YMF278B ROM window: {len(rom)} bytes")
    return rom


def default_output_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "local" / "test-suites" / "msx" / "open-wavebank" / "open-opl4-gm.bin"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate clean-room MIT procedural YMF278B (OPL4) GM-compatible open wavebank."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination path (default: local/test-suites/msx/open-wavebank/open-opl4-gm.bin)",
    )
    parser.add_argument(
        "--print-sha256",
        action="store_true",
        help="Print deterministic SHA-256 and byte length without writing unless --out is also passed",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify that the target file exists and matches the deterministic wavebank SHA-256",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    rom = generate_wavebank()
    digest = hashlib.sha256(rom).hexdigest()
    target = args.out if args.out is not None else default_output_path()

    if args.verify:
        if not target.is_file():
            print(f"[FAIL] Wavebank not found: {target}", file=sys.stderr)
            return 1
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != digest:
            print(
                f"[FAIL] Wavebank SHA-256 mismatch for {target}: expected {digest}, got {actual}",
                file=sys.stderr,
            )
            return 1
        print(f"[ok] Verified clean-room OPL4 open wavebank: {target} ({len(rom)} bytes, sha256={digest})")
        return 0

    if args.print_sha256 and args.out is None:
        print(f"sha256={digest} bytes={len(rom)} slots={WAVE_SLOT_COUNT}")
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(rom)
    print(f"[generated] {target} ({len(rom)} bytes, {WAVE_SLOT_COUNT} wave slots, sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
