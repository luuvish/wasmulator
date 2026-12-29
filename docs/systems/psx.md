# System Specification: PS1 / PSX (`crates/systems/sys-psx`)

- **Target Phase**: Phase 8 (Post-v1 Expansion — Strict Single Phase Gate; Shared Optical CD-ROM/CHD Layer & 32-Bit Hardware 3D)
- **Reserved `SystemId`**: `8` (`"psx"`)
- **WASM Artifact**: `wasmulator-psx.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 1.2 MiB**)
- **Web Frame Budget**: **≤ 10.0 ms** (hard ceiling 14.0 ms; CLI native ≥ 5× realtime / ≥ 300 FPS)
- **Determinism Class**: 3D Dual Determinism (guest CPU/RAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across CLI & WASM; 3D rendered pixels verified via PSNR across **both WebGPU and WebGL2 with full parity**)
- **Native Frame Rate**: NTSC `59.94 Hz` / PAL `50.00 Hz` (auto-detected from disc region header or user profile)
- **Display**: Dynamic `256×240` up to `640×480` (progressive or interlaced), `4:3` DAR, **`1×–4×` internal 3D resolution scaling**, optional **PGXP** sub-pixel perspective correction, Bob/Weave deinterlacing
- **BIOS / Firmware**: **Clean-Room HLE BIOS default** + optional local **BYO BIOS (`psx-bios`, 512 KiB)** (**zero proprietary BIOS bytes or keys in Git**)

---

## 1. CPU & Geometry Engine (`crates/chips/cpu-mips-r3000a`)

- **Shared MIPS Lineage (`crates/chips/cpu-mips-r3000a`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, 32-bit MIPS I R3000A @ `33.8688 MHz` with branch delay slots, load delay slots, COP0 exception/cache-isolation control, `4 KiB` instruction cache, `1 KiB` Scratchpad, and `BlockExecutor` Decoded IR block cache (Stage 1 IR+SIMD exceeds budget comfortably without requiring WASM-JIT).
- **COP2 Geometry Transformation Engine (GTE)**:
  - Clean-room bit-exact fixed-point matrix/vector transform, perspective projection (`RTPS`/`RTPT`), lighting (`NCS`/`NCDS`/`NCT`/`NCDT`), depth cueing, clipping (`NCLIP`), and flag saturation (`FLAG`), accelerated with `wasm32 simd128` where bit-identical.
- **Bus, DMA & MDEC**:
  - `2 MiB` Main RAM with 4 KiB Fastmem page table + Dirty-Page write-watch bits, 7 DMA channels (MDECin/out, GPU linked-list/block, CD-ROM, SPU, PIO, OTC), 3 root timers, and clean-room **MDEC** macroblock YCbCr→RGB decoder for FMV playback.

---

## 2. Shared Optical CD-ROM / CHD Layer (`crates/chips/cdrom-drive`)

Introduced in Phase 8 and directly reused by **Phase 9 (PC Engine CD-ROM²)** and **Phase 15 (Dreamcast GD-ROM)**:

- **100% MIT / Apache-2.0 Pure-Rust Container & Audio Stack**:
  - Supports **`.cue`/`.bin`**, **`.iso`**, and **`.chd`** (compressed hunk streaming using `deny.toml`-approved pure-Rust LZMA/Zlib/Zstd/FLAC/Huffman decoders) backed by synchronous chunked `BlockStorage` (`FileReaderSync` instant 0-copy drop-in or optional OPFS Pin + 64 KiB LRU cache).
  - Multi-disc swap support (`.m3u` playlist or hot-swap via `mount_media` with lid-open/close CD-ROM controller state transitions).
- **PSX CD-ROM Controller**:
  - Exact command/response/INT1–INT5 state machine, 1×/2× read speeds, Mode 2 Form 1/2 sectors, XA-ADPCM audio filtering & streaming, and Red Book CD-DA audio mixing.

---

## 3. Hardware 3D GPU → `SHADER_PSX_3D` (`1×–4×` + Optional PGXP)

- **Unified `WGP1` Pipeline (`ShaderPipelineId = 3`, Full WebGPU + WebGL2 Parity)**:
  - Processes GP0/GP1 command packets (flat/Gouraud shaded & textured triangles/quads, lines, sprites, 4/8/15-bit CLUT/direct textures, semi-transparency 4 blend modes, mask bit, optional 24-bit color / dithering toggle).
  - Official **`1×–4×` internal resolution scaling** with optional **PGXP** (high-precision floating-point vertex coordinates side-tracked from GTE transforms to eliminate affine texture warping and polygon jitter).
  - **`1 MiB` VRAM GPU→GPU Virtual RTT**: Tracks VRAM draw/display areas and CPU↔VRAM/VRAM↔VRAM blits as GPU-resident virtual textures with async 1-frame readback cache for rare guest CPU VRAM reads.

---

## 4. Audio (24-Ch SPU), Memory Cards, Inputs & Clean-Room HLE BIOS

- **24-Channel SPU**: Sony 4-bit ADPCM voice decoding (shared heritage with Phase 5 PSP `sceSas`), pitch modulation, noise, ADSR envelopes, hardware reverb delay line, and CD-DA/XA mixer → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Dual Memory Cards**: Two `128 KiB` virtual memory card slots (`mc0`, `mc1`) persisted automatically to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).
- **Inputs (128B `InputFrame`, Up to 4P)**: Digital Pad, DualShock (dual analog sticks `LX/LY/RX/RY`, `L1/L2/L3`, `R1/R2/R3`, and **Rumble haptic feedback** via `FrameStats`), Multitap 4P support, and responsive neutral MIT SVG touch controls.
- **Clean-Room HLE BIOS**: Implements standard `A0`/`B0`/`C0` kernel syscall vectors, filesystem (`cdrom:`), memory card, controller, and executable loader (`PS-X EXE` & `SYSTEM.CNF` boot) cleanly from public ABI specs, with optional local **BYO BIOS (`psx-bios`)** for maximum commercial compatibility.
- **Rewind, Movie, Cheats & TUI**: Adaptive Dirty-Page Rewind (stride 4–6, 64 MiB cap), `WMOV` v2 (incl. 4P + dual analog), Raw RAM & GameShark/Action Replay cheats, R3000A/GTE/VRAM/CD-ROM TUI inspector & MIPS GDB-stub.

---

## 5. Strict Phase 8 Verification & Exit Criteria

1. **Tier 1 (CPU / GTE / CD-ROM)**: MIPS I R3000A instruction/delay-slot/COP0 tests, GTE bit-exact vector tests, and `.cue/.bin`/`.chd` `cdrom-drive` streaming tests 100% pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open PSX CPU, GTE, GPU, SPU, CD-ROM, MDEC, and HLE BIOS homebrew suites pass in CLI CI.
3. **Tier 3 (Dual Determinism & Parity)**: `GpuCommandBuffer`, audio, SaveState split-run, and Rewind round-trip bit-exact across CLI & WASM; **WebGPU vs WebGL2 PSNR parity** verified at `1×` and `2×/4×`.
4. **Performance**: 700 MiB `.chd`/`.bin` boots instantaneously via `FileReaderSync` without OOM; Web Worker **≤ 10.0 ms**, CLI **≥ 5× realtime**, gzipped `wasmulator-psx.wasm` **≤ 1.2 MiB**, SaveState ≤ 50 ms, compliance/SBOM green.
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **3D Action/Platformer with PGXP & `4×` Scaling**: Stable 60fps within ≤ 10.0 ms, clean depth/semi-transparency sorting across both WebGPU and WebGL2.
   - **Multi-Disc RPG with MDEC FMV & XA/CD-DA Audio**: Smooth FMV playback, synchronized XA/SPU audio, multi-disc hot-swap, and Memory Card OPFS save/reload.
   - **DualShock Dual-Analog + Rumble**: Responsive analog sticks and haptic motor feedback via Web Gamepad API.
   - **Clean-Room HLE BIOS vs BYO BIOS**: Boot and gameplay progression verified under both HLE BIOS and optional local BYO BIOS.
