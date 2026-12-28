// SPDX-License-Identifier: MIT
//! Clean-room MSX / MSX2 / MSX2+ system engine subsystems (`wasmulator-msx`).
//!
//! Wave 1 core subsystems:
//! - [`profile`]: Machine profiles (`Msx1`, `Msx2`, `Msx2Plus`, `KoreanMsx2`, `KoreanMsx2Plus`),
//!   timing regions, configuration, and static [`profile::MSX_DESCRIPTOR`].
//! - [`vdp`]: Unified scanline/catch-up **TMS9918A / V9938 / V9958** VDP (Screens 0..=12 incl.
//!   YJK/YAE SIMD, Sprite Mode 1 & 2, H/V scroll, interlace, full 12-command engine, IRQs).
//! - [`scc`]: Konami SCC (K051649) and SCC+ (K052539) 5-channel wavetable synthesizer.
//! - [`megarom`]: MegaROM mappers, auto-detection heuristic, SHA-256 fingerprint, GM2 SRAM.
//! - [`cassette`]: Standard MSX `.cas` loader, block index, BIOS fast-load, realtime FSK motor.
//! - [`ppi`]: Intel 8255A PPI (`$A8..=$AB`) & 11×8 Keyboard Matrix (Intl / JIS / Korean 2-bulsik).
//! - [`rtc`]: Deterministic Ricoh RP5C01 RTC (`$B4/$B5`, 4 register blocks, SRAM blocks 2/3).
//! - [`slots`]: 4×4 expanded slot router, 256 KiB..4 MiB Memory Mapper (`$FC..=$FF`), Kanji I/O
//!   (`$D8..=$DB`), Korean Hangul ROM slot, and 4 KiB Fastmem + Dirty-Page bitset integration.

pub mod cassette;
pub mod megarom;
pub mod ppi;
pub mod profile;
pub mod rtc;
pub mod scc;
pub mod slots;
pub mod vdp;
