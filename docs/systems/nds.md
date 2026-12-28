# System Specification: NDS (`crates/systems/sys-nds`)

- **Target Phase**: Phase 4 (Dual-Screen, Touch/Mic, Hardware 3D GPU & Large-ROM OPFS Streaming)
- **WASM Artifact**: `wasmulator-nds.wasm`
- **Web Frame Budget**: **≤ 10.0 ms** (hard ceiling 14.0 ms; CLI native ≥ 5× realtime)
- **Native Frame Rate**: `33513982 / 560190 ≈ 59.8261 Hz`
- **Display**: **Dual screen** — Display 0 (Top, `256 × 192`, `4:3`) and Display 1 (Bottom, `256 × 192`, `4:3`, `touch_capable: true`), selectable layouts in Web UI (Stacked, Side-by-Side, Hybrid)
- **BIOS / Firmware**: **Clean-Room HLE BIOS default** (ARM9 + ARM7 SWI routines & boot setup) + optional **BYO-BIOS / BYO-Firmware** local slots

---

## 1. Dual-CPU Architecture & Performance Strategy (`crates/chips/cpu-arm`)

- **Shared `cpu-arm` Crate** supporting both:
  - **ARM946E-S @ 67.03 MHz** (ARMv5TE: ARM + Thumb, CP15 system control, 32 KiB ITCM, 16 KiB DTCM, instruction/data cache modeling via Fastmem page table).
  - **ARM7TDMI @ 33.51 MHz** (ARMv4T: ARM + Thumb, handles audio, touch/SPI, RTC, power/IPC).
- **Performance Optimizations (WASM-First)**:
  - **Decoded IR Block Cache**: Basic blocks decoded once into compact micro-op arrays (with write-watch page invalidation for self-modifying code / ITCM/RAM overwrites).
  - **Coarse Event Synchronization**: Run ARM9 and ARM7 in quantum slices (~32–128 cycles) and synchronize tightly only on IPC FIFO (`IPCSYNC`/`IPCFIFO`), shared WRAM remap, DMA, and HBlank/VBlank events.
  - **Idle-Loop & HLE Halt Skipping**: Detect `SWI Halt` / `IntrWait` and spin-wait loops to jump straight to the next scheduled event.

---

## 2. Video: Dual 2D Engines + WebGPU/WebGL2 Hardware 3D

- **2D Engine A (Main) & Engine B (Sub)**:
  - Scanline-based 2D rendering for Text, Affine, Extended Affine/Bitmap, and Large Bitmap backgrounds, 2D sprites, alpha blending, brightness fade, and capture unit (`DISPCAPCNT`).
  - Outputs RGBA8888 layers (or GPU textures) composited with 3D output.
- **GX 3D Geometry Engine → `GpuCommandBuffer`**:
  - Rust core processes the GX command FIFO (`MTX_*`, `VTX_*`, `COLOR`, `NORMAL`, `TEXCOORD`, `POLYGON_ATTR`, `TEXIMAGE_PARAM`, `PLTT_BASE`, `LIGHT_*`, `MATERIAL_*`, viewport, swap buffers).
  - Performs matrix stack operations, lighting/texgen calculations, and emits compact vertex/draw batches to the shared **`GpuCommandBuffer`** (`apps/web/src/renderer/`).
  - Host **WebGPU (primary) / WebGL2 (fallback)** renderer handles rasterization, depth/w-buffering, alpha blending, fog, toon/highlight shading, wireframe/edge marking, and 2D+3D screen composition (with optional 1× / 2× / 4× internal resolution scaling!).
  - Texture cache deduplicates decoded VRAM+palette textures via 64-bit content hashes to minimize GPU uploads.

---

## 3. Audio, Storage & Clean-Room BIOS

- **Sound (ARM7)**: 16 channels (PCM8, PCM16, IMA-ADPCM, PSG pulses on ch 8–13, Noise on ch 14–15), 2 sound capture channels → 48 kHz `DrcResampler`.
- **Storage (`BlockStorage` Chunk Streaming)**:
  - ROMs ≤ 64 MiB load into RAM; ROMs > 64 MiB (up to 512 MiB) stream synchronously via Worker `FileReaderSync`/OPFS + 64 KiB Rust LRU block cache.
  - Automatic SPI save-type detection (EEPROM 512B/8K/64K, Flash 256K/512K/1M/8M, FRAM) persisted to OPFS.
- **Clean-Room HLE BIOS**:
  - Direct-boot loader initializes RAM, header copies, stack pointers, CP15 defaults, and virtual firmware user settings (neutral defaults: nickname `"Player"`, language, calibration) without requiring dumped BIOS/firmware.
  - Implements documented SWI calls (`SoftReset`, `WaitByLoop`, `IntrWait`, `VBlankIntrWait`, `Halt`, `Div`, `Sqrt`, `CpuSet`, `CpuFastSet`, `LZ77UnComp`, `HuffUnComp`, `RLUnComp`, `CRC16`, `BitUnPack`, `GetSineTable`, etc.) cleanly from public mathematical/ABI specifications.
  - Optional BYO-BIOS (`bios7.bin`, `bios9.bin`, `firmware.bin` via user-selected OPFS files) supported for users who supply their own dumps.

---

## 4. Input Descriptors & Scope Boundaries

- **v1 Inputs**:
  - `Gamepad` (`D-Pad`, `A`, `B`, `X`, `Y`, `L`, `R`, `Start`, `Select`, `Lid Close`).
  - `Pointer` (Touch screen mapped to Display 1 `256 × 192` absolute coordinates + press state).
  - `Microphone` (Web Audio mic capture + push-button synthetic noise fallback for blow puzzles).
- **Explicit v2 Deferrals**: Local/online Wi-Fi multiplayer, Slot-2 GBA cartridge linkage, DSi extended mode.

---

## 5. Verification & Exit Criteria

1. **Tier 1 (CPU)**: ARMv4T & ARMv5TE instruction test suites pass on `cpu-arm` (both ARM and Thumb states).
2. **Tier 2 (Open Test ROMs & Homebrew)**: Open-source NDS homebrew & hardware test suites (2D, GX 3D, DMA, IPC, timers, HLE SWI, audio) pass in headless CLI CI.
3. **Tier 3 (Black-Box Oracle & Cross-Backend Parity)**: `wasmulator compare` passes perceptual frame/PSNR and audio comparisons; WebGPU and WebGL2 3D outputs match within tolerance.
4. **Performance**: Web Worker ≤ 10.0 ms; large ROM (>128 MiB) boots instantaneously via Worker chunk streaming without exceeding memory budget.
