# System Specification: PlayStation 2 (`crates/systems/sys-ps2`)

- **Target Phase**: Phase 24 (Post-v1 Wave 3 Next-Gen 3D — Strict Dual Exit Gate; New Tier 1 `crates/chips/cpu-mips-ee`, Reused Phase 8 `cpu-mips-r3000a` IOP, Graphics Synthesizer `SHADER_PS2_GS`, & [Local Native Server](../architecture/06-local-native-server.md) First-Class Target)
- **Reserved `SystemId`**: `34` (`"ps2"`)
- **WASM Artifact**: `wasmulator-ps2.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 2.4 MiB**)
- **Frame Budget (Wave 3 Dual Exit Gate)**: **Local Native Server (Strict Gate): ≤ 14.0 ms** (60fps via `crates/core/jit-native` Cranelift + host `wgpu` Metal/Vulkan/DX12 — see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)); **In-Browser `wasm32`: Best-Effort + Deterministic Boot** (Stage 2 `core/jit-wasm` + WebGPU; Rewind opt-in)
- **Determinism Class**: 3D Dual Determinism (guest EE/VU/IOP/RAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across Local Native Server CLI & `wasm32`; **Host `wgpu` First-Class** on Local Native Server [compute / framebuffer feedback / Virtual RTT] + **Approximate WebGPU/WebGL2 Path** in browser)
- **Native Frame Rate**: NTSC `59.94 Hz` (480i interlaced / 480p progressive) / PAL `50.00 Hz` (576i / 576p)
- **Display & Calibration**: Dynamic GS/CRTC output (`256×224` up to `640×480` / `640×512` progressive or interlaced, Bob/Weave/Motion-Adaptive deinterlacing, `4:3` / `16:9` DAR), **`1×–4×` internal GS 3D resolution scaling**
- **BIOS / Firmware**: **Clean-Room HLE Boot Stub** (unencrypted homebrew `.elf` out of the box) + **optional local BYO PS2 BIOS (`ps2-bios`, 4 MiB — recommended for full retail IOP compatibility; zero proprietary BIOS bytes or keys in Git)**

---

## 1. New Tier 1 Emotion Engine (`crates/chips/cpu-mips-ee`), VU0/VU1 & Reused IOP (`cpu-mips-r3000a`)

- **New Tier 1 CPU Crate (`crates/chips/cpu-mips-ee`)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - **Emotion Engine (EE) MIPS64 R5900 @ `294.912 MHz`**: Full R5900 ISA (64-bit MIPS III + MIPS IV subset + **128-bit MMI** [Multimedia Instructions] packed 8/16/32/64-bit SIMD accelerated via `simd128` / host SIMD), **COP0** (48-entry dual-page **TLB** integrated with 4 KiB Fastmem + Dirty-Page write-watch bits over `32 MiB` Main RAM, `16 KiB` I-cache, `8 KiB` D-cache, `16 KiB` Scratchpad), and **COP1 FPU** (PS2 single-precision clamping semantics + `MADD.S`/`MSUB.S` accumulator).
  - **VU0 & VU1 128-Bit Vector Units**: Dual-issue VLIW 4×`f32` vector coprocessors — **VU0** (`4 KiB` micro + `4 KiB` data, supporting both **Macro Mode** COP2 instructions and **Micro Mode**) and **VU1** (`16 KiB` micro + `16 KiB` data, `XGKICK` direct GIF submission, `EFU` elementary functions, `CLIP`/`MAC`/`STATUS` flags, double-buffered `TOP`/`ITOP` via VIF1), accelerated with 128-bit SIMD and JIT compilation.
  - **10-Channel DMAC, VIF0/VIF1, GIF & IPU**: Cycle-paced 10-channel DMAC (VIF0, VIF1, GIF, fromIPU/toIPU, SIF0/SIF1/SIF2, fromSPR/toSPR with chain/interleave modes), VIF0/VIF1 packet decompression (`UNPACK`, `STCYCL`, `MASK`, `MSCAL`), 3-path **GIF** arbiter (`PATH1` VU1, `PATH2` VIF1, `PATH3` DMA), and clean-room **IPU** (MPEG-2 bitstream/IDCT hardware macroblock decoder).
- **2-Backend CPU Execution Behind `BlockExecutor`** (see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)):
  - **Stage 1**: Decoded IR Superblock interpreter + SIMD (deterministic verification & headless CLI suites).
  - **Stage 2 (Local Native Server — Strict 60fps Path)**: Phase 5.5 **`crates/core/jit-native`** powered by **Cranelift** (`Apache-2.0 WITH LLVM-exception`) compiles hot EE R5900 + MMI + VU0/VU1 microcode blocks into native ARM64 / x86-64 code to sustain `294.912 MHz` + dual VU geometry within **≤ 14.0 ms**.
  - **Stage 2 (In-Browser `wasm32` — Best-Effort Path)**: Shared ISA-agnostic **`crates/core/jit-wasm`** dynamic WASM-JIT inside the Web Worker.
- **Reused IOP (`crates/chips/cpu-mips-r3000a`, Phase 8 [`sys-psx`](psx.md)) & SIF IPC**:
  - **I/O Processor (IOP) @ `36.864 MHz`** reuses Phase 8 **`crates/chips/cpu-mips-r3000a`** (`2 MiB` IOP RAM, 13-ch IOP DMA, SIO2 controllers/Memory Cards, CDVD controller) coupled to the EE over **SIF** (`SIF0`/`SIF1`/`SIF2` DMA channels + `MSCOM`/`SMCOM`/`MSFLG`/`SMFLG` IPC registers).

---

## 2. Graphics Synthesizer (GS) → `SHADER_PS2_GS` (`1×–4×`) & `4 MiB` eDRAM Feedback

- **Graphics Synthesizer (`ShaderPipelineId = 9`, `SHADER_PS2_GS`)**:
  - Decodes GIF `PACKED`, `REGLIST`, and `IMAGE` primitive streams (points, lines, flat/Gouraud triangles, sprites, STQ/UV texturing, fog, scissoring, `ATE` alpha test, `DATE` destination alpha test, 16/24/32-bit `ZTE` depth buffer, custom GS alpha blending `(A - B) * C + D`, and channel frame masking).
  - **`4 MiB` eDRAM Framebuffer / Texture-Cache Feedback & CLUT Reinterpretation**: Tracks GS swizzled page/block layouts (`PSMCT32`/`24`/`16`/`16S`, `PSMT8`/`4`, `PSMZ32`/`24`/`16`), **dynamic CLUT reinterpretation**, and **render-to-texture / framebuffer feedback loops** (depth-as-texture, color-as-CLUT, multi-pass blur/bloom) as GPU-resident Virtual RTT targets, with an async 1-frame readback cache for `LOCAL→HOST` transfers.
- **Host `wgpu` First-Class + Approximate Browser WebGPU / WebGL2 Path**:
  - **Local Native Server (`crates/host/renderer-wgpu` + `crates/host/server`)**: **Host `wgpu` first-class** (Metal/Vulkan/DX12) leverages native compute shaders, framebuffer feedback, dual-source blending, and Virtual RTT at **`1×–4×` internal scaling**, streaming frames to `apps/web` over adaptive Raw/LZ4 (`1×`) or low-latency hardware H.264/AV1 → `WebCodecs` (`2×–4×`).
  - **In-Browser `wasm32`**: Runs an approximate WebGPU/WebGL2 `SHADER_PS2_GS` rendering path cleanly within browser GPU constraints.

---

## 3. SPU2 48-Channel Audio, Multi-GiB DVD/CD Streaming, Memory Cards & BIOS Policy

- **SPU2 Audio (Extends Phase 8 PS1 SPU Lineage)**:
  - Dual-core **48-channel** (`2 × 24` voices) Sony 4-bit ADPCM synthesizer with `2 MiB` Sound RAM, pitch modulation, noise, ADSR envelopes, dual hardware reverb engines, and `ADMA` streaming → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler**.
- **Multi-GiB Optical DVD/CD Streaming & Dual Media Source** (see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)):
  - Streams **`.iso`** (CD-ROM & DVD5/DVD9 up to 8.5 GiB), **`.chd`** (pure-Rust MIT/Apache-2.0 DVD/CD compressed hunks extending Phase 8 `cdrom-drive`), and **`.cso`**, plus unencrypted homebrew **`.elf`** binaries.
  - **Local Native Server**: **0-copy `std::fs::File`** I/O (`crates/host/engine`) handles multi-GiB DVD images instantaneously with zero copies or browser storage quota pressure.
  - **In-Browser `wasm32`**: Synchronous `BlockStorage` (`FileReaderSync` 0-copy drop-in + 64 KiB Rust LRU Cache) avoids browser tab OOM on multi-GiB images.
- **Dual `8 MiB` Memory Cards & Clean-Room BIOS Policy**:
  - Two **`8 MiB` virtual Memory Card** slots (`mc0`, `mc1`) persisted automatically to OPFS (Web, 2s debounced flush + `BroadcastChannel` multi-tab lock guard) or native save directory (Local Native Server / CLI).
  - **Clean-Room HLE Boot Stub + Optional Local BYO BIOS (`ps2-bios`)**: Clean-room HLE EE kernel & ELF loader boots open PS2SDK homebrew `.elf` executables out of the box; **optional local BYO PS2 BIOS (`ps2-bios`, 4 MiB)** is recommended for full retail IOP / `IRX` compatibility (**zero proprietary BIOS bytes or decryption keys in Git**).

---

## 4. DualShock 2 Inputs, Rewind Policy, Cheats & TUI

- **Inputs (128B `InputFrame` — 2P / 4P Multitap DualShock 2 + Rumble)**:
  - Up to **4 local DualShock 2 controllers** (2P native + 4P Multitap): `D-Pad`, neutral face buttons (`N/S/E/W`), `L1/L2/L3`, `R1/R2/R3`, `Start/Select`, **Dual Analog Sticks (`LX/LY`, `RX/RY`)**, analog `L2`/`R2` (`LT/RT`), and **Dual-Motor Rumble** haptic feedback via `FrameStats` → Web Gamepad `vibrationActuator`, plus neutral MIT SVG virtual touch overlay.
- **Rewind, Movie & Cheats**:
  - Adaptive Dirty-Page XOR+`lz4` Rewind (stride 6–10 over `32 MiB` EE RAM + `2 MiB` IOP RAM + `4 MiB` GS eDRAM + `2 MiB` SPU2 RAM; configurable **256–512 MiB** cap on 64-bit Local Native Server; **opt-in** with 64 MiB cap in `wasm32`), `WMOV` v2 movies (full 4P dual-analog + triggers), zero-overhead Raw RAM & PNACH/Action Replay memory cheats.
- **TUI / `DebugInspector`**: EE R5900 (128-bit GPR/MMI/FPU/TLB), VU0/VU1 microcode disassembler & vector register views, IOP R3000A inspector, DMAC/VIF/GIF/SIF packet monitor, GS eDRAM/CLUT/Virtual RTT viewer, SPU2 48-ch scope, breakpoints & MIPS64/R3000A GDB-stub.

---

## 5. Strict Phase 24 Verification & Dual Exit Criteria (`sys-ps2`)

1. **Tier 1 (EE / VU0 / VU1 / IOP / SPU2 / Optical)**: New Tier 1 **`crates/chips/cpu-mips-ee`** R5900 ISA, 128-bit MMI, COP0 TLB, COP1 FPU, VU0/VU1 macro/micro, DMAC/VIF/GIF/IPU unit suites 100% pass (bit-identical across Stage 1 IR, Stage 2 `core/jit-wasm`, and Stage 2 Cranelift `core/jit-native`); reused `cpu-mips-r3000a` IOP, SPU2 48-ch ADPCM, and DVD `.iso`/`.chd`/`.cso` streaming suites pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open `ps2sdk` / `ps2autotests` suites exercising EE R5900/MMI/FPU, VU0/VU1 `XGKICK`, DMAC/VIF/GIF chains, GS primitives/CLUT/alpha/feedback, IOP SIF IPC, SPU2 ADMA, and SIO2 controllers/Memory Cards pass in CLI CI.
3. **Tier 3 (Dual Determinism & Parity)**: Guest EE/VU/IOP RAM, audio, SaveState, and `GpuCommandBuffer` (`SHADER_PS2_GS`) bit-exact across Local Native Server CLI & `wasm32`; host `wgpu` first-class rendering & browser approximate WebGPU/WebGL2 path verified; `wasmulator compare` passes local oracle checks.
4. **Performance (Wave 3 Dual Exit Gate)**:
   - **Local Native Server (Strict Gate)**: **≤ 14.0 ms** (60fps via Cranelift `core/jit-native` + host `wgpu`, instant 0-copy `std::fs::File` boot on multi-GiB DVD `.iso`/`.chd`).
   - **In-Browser `wasm32` Gate**: Deterministic boot and clean execution without tab OOM, gzipped `wasmulator-ps2.wasm` **≤ 2.4 MiB**, compliance/SBOM green (**zero proprietary BIOS bytes in Git**).
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **60fps VU1-Heavy 3D Action / Racing on Local Native Server (`1×–4×`)**: Sustained ≤ 14.0 ms exercising EE + VU1 microcode geometry pipelines, VIF `UNPACK` chains, and DualShock 2 analog input + Rumble.
   - **GS `4 MiB` eDRAM Framebuffer Feedback & CLUT Reinterpretation**: Multi-pass blur/bloom, depth-as-texture, and dynamic CLUT reinterpretation rendered accurately via host `wgpu` Virtual RTT without synchronous CPU readback stalls.
   - **Multi-GiB DVD Streaming + IPU FMV + 48-Ch SPU2 Audio**: Instant 0-copy `std::fs::File` (Local Native Server) / `FileReaderSync` (Web) boot of a multi-GiB `.iso`/`.chd`, smooth MPEG-2 IPU playback, and synchronized 48-ch SPU2 ADMA + reverb audio.
   - **Dual `8 MiB` Memory Cards & HLE `.elf` / BYO `ps2-bios` Parity**: Verified `mc0`/`mc1` save/reload across restarts, out-of-the-box homebrew `.elf` boot via HLE stub, and full retail IOP module compatibility when local BYO `ps2-bios` is mounted.
