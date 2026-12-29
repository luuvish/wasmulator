# System Specification: NDS (`crates/systems/sys-nds`)

- **Target Phase**: Phase 4 (Strict Single Phase Gate — Dual-Screen, `1×–4×` Hardware 3D, OPFS Streaming)
- **WASM Artifact**: `wasmulator-nds.wasm` (`wasm32-unknown-unknown + simd128`)
- **Web Frame Budget**: **≤ 10.0 ms** (hard ceiling 14.0 ms; CLI native ≥ 5× realtime)
- **Determinism Class**: 3D Dual Determinism (guest CPU/RAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across CLI & WASM; 3D rendered pixels verified via PSNR / perceptual tolerance)
- **Native Frame Rate**: `33513982 / 560190 ≈ 59.8261 Hz`
- **Display & Calibration**: **Dual screen** — Display 0 (Top, `256 × 192`, `4:3`) and Display 1 (Bottom, `256 × 192`, `4:3`, `touch_capable: true`); Web UI layouts (Stacked, Side-by-Side, Hybrid), **physical hinge gap (px) toggle**, **LCD color/gamma correction toggle**
- **BIOS / Firmware / Keys**: **Clean-Room HLE BIOS default** + optional local **BYO-BIOS / BYO-Firmware** slots (**zero proprietary Blowfish keytables in Git**; encrypted Secure Area ROMs require BYO-BIOS)

---

## 1. Dual-CPU Architecture (`crates/chips/cpu-arm`)

- **Shared `cpu-arm` Crate** supporting:
  - **ARM946E-S @ 67.03 MHz** (ARMv5TE: ARM + Thumb, CP15, 32 KiB ITCM, 16 KiB DTCM, 4 KiB Fastmem page table with Dirty-Page write-watch bits).
  - **ARM7TDMI @ 33.51 MHz** (ARMv4T: ARM + Thumb, audio, touch/SPI, RTC, power/IPC).
- **WASM-First Optimizations**:
  - **Decoded IR Block Cache**: Basic blocks decoded once into compact micro-op arrays behind `BlockExecutor` (invalidated cleanly via Fastmem write-watch / CP15 cache ops).
  - **Coarse Quantum Event Sync**: Execute ARM9 and ARM7 in quantum slices (~32–128 cycles), synchronizing tightly on IPC FIFO (`IPCSYNC`/`IPCFIFO`), shared WRAM remap, DMA, and HBlank/VBlank events.
  - **Idle/Halt Skipping**: Jump cleanly to next scheduled event on `SWI Halt` / `IntrWait` and detected spin loops.

---

## 2. Dual 2D Engines + `SHADER_NDS_3D` Hardware 3D (`1×–4×`) & Virtual RTT

- **2D Engine A (Main) & Engine B (Sub)**:
  - Scanline 2D rendering for Text, Affine, Extended Affine/Bitmap, Large Bitmap BGs, 2D sprites, alpha blending, brightness fade.
  - Composites on GPU with 3D output (2D layers cleanly integer-upscaled when 3D runs at `2×–4×`).
- **GX 3D Geometry Engine → `GpuCommandBuffer` (`SHADER_NDS_3D`)**:
  - Rust core processes the GX FIFO (`MTX_*`, `VTX_*`, `COLOR`, `NORMAL`, `TEXCOORD`, `POLYGON_ATTR`, `TEXIMAGE_PARAM`, `PLTT_BASE`, `LIGHT_*`, `MATERIAL_*`, viewport, swap buffers), executes fixed-point matrix stacks/lighting/texgen, and emits deterministic binary draw batches targeting **`SHADER_NDS_3D`**.
  - Host **WebGPU (primary) / WebGL2 (fallback)** renderer executes dedicated `SHADER_NDS_3D` pipelines supporting **W-buffering**, 1-bit/5-bit alpha, toon/highlight tables, edge marking, fog, shadow volumes, 64-bit hash texture deduplication, and official **`1×–4×` internal 3D resolution scaling**.
- **`DISPCAPCNT` GPU→GPU Virtual Render-Target Tracking & Async Readback**:
  - Display captures used for dual-screen 3D or frame-to-frame texture effects are tracked as **virtual GPU render targets** at matching internal scale (zero CPU readback stalls!).
  - Rare direct guest CPU reads from captured VRAM banks are served by an **async 1-frame-delayed readback cache** (downsampled to `1×` as needed) or lightweight fallback without blocking synchronous `run_frame()`.

---

## 3. Audio, Large-ROM Storage, Clean-Room BIOS & Local Loopback Wi-Fi

- **Audio (ARM7)**: 16 channels (PCM8, PCM16, IMA-ADPCM, PSG ch 8–13, Noise ch 14–15) + 2 sound capture channels → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Chunked `BlockStorage` (>64 MiB ROMs)**:
  - ROMs ≤ 64 MiB load into RAM; ROMs > 64 MiB (up to 512 MiB) stream synchronously via Worker **`FileReaderSync`** (default 0s instant play) or user-pinned OPFS `SyncAccessHandle` + **64 KiB Rust LRU Cache**.
  - Auto-detected SPI save storage (EEPROM 512B/8K/64K, Flash 256K–8M, FRAM) persisted to OPFS with 2s debounced auto-flush + `BroadcastChannel` multi-tab lock guard.
- **Clean-Room HLE BIOS & Zero Crypto Keys**:
  - Direct-boot loader initializes RAM, header structures, CP15 defaults, and neutral virtual firmware profile (`"Player"`).
  - Implements documented SWI calls (`SoftReset`, `WaitByLoop`, `IntrWait`, `VBlankIntrWait`, `Halt`, `Div`, `Sqrt`, `CpuSet`, `CpuFastSet`, `LZ77UnComp`, `HuffUnComp`, `RLUnComp`, `CRC16`, `BitUnPack`, `GetSineTable`) purely from public mathematical/ABI specs.
  - **Zero proprietary Blowfish keytables committed**: encrypted Secure Area ROMs require local user BYO-BIOS (`bios7`/`bios9`/`firmware` stored strictly in local OPFS/CLI).
- **Local Loopback Wi-Fi Stub (v1)**:
  - Implements clean-room hardware register & local loopback dummy responses for Wi-Fi initialization/scan checks so games checking Wi-Fi presence proceed cleanly without hanging. *(Real networked multiplayer, Slot-2 GBA linkage, and DSi mode are v2.)*

---

## 4. Inputs, Adaptive Rewind, Cheats & TUI

- **Inputs**: `Gamepad` (`D-Pad`, `A`, `B`, `X`, `Y`, `L`, `R`, `Start`, `Select`, `Lid Close`), `Pointer` (Touch on Display 1 `256 × 192` absolute coordinates), `Microphone` (Web Audio mic + push-to-noise fallback), plus responsive neutral SVG virtual touch overlay.
- **Adaptive Dirty-Page Rewind (v1)**: 4–10 frame keyframe stride using ARM9/ARM7 Fastmem Dirty-Page bitset + XOR delta + `lz4` + headless micro-replay within 64 MiB ring buffer cap.
- **Cheats & Movie (v1)**: Raw RAM & Action Replay DS (ARDS) codes executed once per frame (zero hot-loop cost); full `.wmov` support including touch/mic deltas.
- **TUI / `DebugInspector`**: Dual-CPU ARM9/ARM7 register & ARM/Thumb disassembly panels, dual-screen terminal output, VRAM bank/palette/3D command stats, breakpoints & GDB-stub.

---

## 5. Strict Phase 4 Verification & Exit Criteria

1. **Tier 1 (CPUs)**: 100% pass on ARMv4T & ARMv5TE instruction test suites (ARM & Thumb).
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open NDS homebrew & hardware test suites (2D, GX 3D, `DISPCAPCNT`, DMA, IPC, timers, HLE SWI, audio, loopback Wi-Fi init) pass in CLI CI.
3. **Tier 3 (Dual Determinism & Black-Box Oracle)**: `GpuCommandBuffer` + audio + SaveState bit-exact across CLI & WASM; WebGPU vs WebGL2 PSNR parity verified at `1×` and `2×/4×`; `wasmulator compare` passes local oracle checks.
4. **Performance**: Web Worker **≤ 10.0 ms**, CLI **≥ 5× realtime**, >128 MiB ROM instant `FileReaderSync` boot without OOM, SaveState ≤ 50 ms, Dirty-Page Rewind + `.wmov` + Cheats + TUI + compliance gates green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **2D+3D Alpha Occlusion & Priority**: Mixed 2D UI menus / translucent scanline overlays composited over 3D BG0 (both empty-3D and active-3D frames) with stable audio pacing and Rewind enabled.
   - **Large-ROM (>64 MiB) 3D RPG Streaming**: Instant `FileReaderSync` boot, FMV/intro-to-gameplay progression, GXFIFO DMA/IRQ stability, and SPI save round-trip.
   - **Touchscreen, Mic & Scanline Text Adventure**: Display 1 absolute touch precision, microphone trigger, and continuous 8-bit 2D-over-3D blend correctness.
   - **Dual-Screen 3D & `DISPCAPCNT` Capture**: GPU→GPU Mode 2 2D+3D capture across both screens at `1×` and `2×/4×` without stall or stale frames.
