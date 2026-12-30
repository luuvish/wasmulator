# System Specification: PlayStation Vita (`crates/systems/sys-vita`)

- **Target Phase**: Phase 25 (Post-v1 Wave 3 Next-Gen 3D Finale — Strict Dual Exit Gate; Extends `cpu-arm` to ARMv7-A Cortex-A9 + NEON, PowerVR `SHADER_VITA_GXM`, Clean-Room `Sce*` OS HLE, & [Local Native Server](../architecture/06-local-native-server.md) First-Class Target)
- **Reserved `SystemId`**: `35` (`"vita"`)
- **WASM Artifact**: `wasmulator-vita.wasm` (`wasm32-unknown-unknown + simd128`, gzipped budget **≤ 2.6 MiB**)
- **Frame Budget (Wave 3 Dual Exit Gate)**: **Local Native Server (Strict Gate): ≤ 14.0 ms** (60fps via `crates/core/jit-native` Cranelift + host OS multi-threading + host `wgpu` Metal/Vulkan/DX12 — see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)); **In-Browser `wasm32`: Best-Effort + Deterministic Boot** (Stage 2 `core/jit-wasm` + WebGPU; **WASM Rewind default Off** to prevent browser tab OOM)
- **Determinism Class**: 3D Dual Determinism (guest ARMv7/RAM/Audio/SaveState/`GpuCommandBuffer` bit-exact across Local Native Server CLI & `wasm32` in deterministic scheduling mode; **Host `wgpu` First-Class** on Local Native Server + **WebGPU Best-Effort** in browser)
- **Native Frame Rate**: `59.94 Hz` (`60000 / 1001` qHD OLED/LCD refresh)
- **Display & Calibration**: `960 × 544` qHD (`16:9` widescreen), **`1×–4×` internal PowerVR GXM 3D resolution scaling**, optional **OLED (PCH-1000) / LCD (PCH-2000) color calibration** toggle
- **BIOS / Firmware / Keys (Strict Zero-Keys Clean-Room Policy)**: **Clean-Room `Sce*` OS HLE** — accepts strictly **decrypted `.vpk` / unpacked `.self` / `.elf`** homebrew & user-decrypted dumps (**zero Sony F00D or Vita cryptographic keys in Git or BYO!**); optional local BYO user firmware font / shared modules slot only

---

## 1. Extended `crates/chips/cpu-arm` (ARMv7-A Cortex-A9 + NEON), Cranelift JIT & Multi-Core Execution

- **Extended Tier 1 CPU Crate (`crates/chips/cpu-arm`, Phases 4, 6 & 22)**: `#![no_std]`, `#![forbid(unsafe_code)]`, zero `dyn` in hot loops.
  - **ARMv7-A Cortex-A9 @ `333–444 MHz` (3 Application Cores + VFPv3-D32 + Advanced SIMD NEON)**: Complete ARMv7-A ISA (ARM + Thumb-2 variable-length 16/32-bit instructions, `IT` conditional blocks, `LDREX`/`STREX`/`DMB`/`DSB` atomics, `TPIDRURO` TLS), **VFPv3-D32** floating-point unit, and **128-bit NEON SIMD** (`VADD`/`VMUL`/`VMLA`/`VLD1`/`VST1`/`VTBL` — accelerated via `wasm32 simd128` in browser and native ARM64 NEON / x86-64 vector ops via Cranelift).
  - Manages **`512 MiB` Main RAM + `128 MiB` VRAM** guest address space through 4 KiB Fastmem page tables + Dirty-Page write-watch bits, using **sparse on-demand page allocation in `wasm32`** so lightweight homebrew does not eagerly commit 640 MiB inside a browser tab.
- **2-Backend Execution & Host OS Multi-Threading Behind `BlockExecutor`** (see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)):
  - **Stage 1**: Decoded IR Superblock interpreter + SIMD (deterministic single-thread lockstep verification & headless CLI suites).
  - **Stage 2 (Local Native Server — Strict 60fps Path)**: Phase 5.5 **`crates/core/jit-native`** powered by **Cranelift** (`Apache-2.0 WITH LLVM-exception`) + **64-bit host OS multi-threading** across all 3 Cortex-A9 guest application cores to sustain `333–444 MHz` multi-core workloads within **≤ 14.0 ms**.
  - **Stage 2 (In-Browser `wasm32` — Best-Effort Path)**: Shared ISA-agnostic **`crates/core/jit-wasm`** dynamic WASM-JIT with deterministic quantum scheduling inside the Web Worker.

---

## 2. PowerVR SGX543MP4+ GPU → `SHADER_VITA_GXM` (`1×–4×`) & Binary Shader Transpilation

- **PowerVR SGX543MP4+ / `SceGxm` Pipeline (`ShaderPipelineId = 10`, `SHADER_VITA_GXM`)**:
  - Translates `SceGxm` render passes, color/depth-stencil surfaces, vertex streams, uniform buffers, and texture descriptors (linear, swizzled, tiled, PVRTC/BC1–BC5/RGBA/sRGB/FP16 formats deduplicated via 64-bit content hashes).
  - **Programmable GXM Binary Shader Transpiler (`.gxp` → SPIR-V / WGSL)**: Clean-room USSE/USSE2 binary shader decoder translating `SceGxmProgram` vertex and fragment microcode into **SPIR-V / WGSL** backed by a **persistent disk / OPFS pipeline cache** (eliminating runtime shader stutter) and programmable blending emulation.
  - **`128 MiB` VRAM GPU→GPU Virtual RTT**: Tracks `SceGxmRenderTarget` color and depth-stencil surfaces as GPU-resident virtual textures at matching **`1×–4×` internal resolution scaling** (`960×544` up to `3840×2176`), with an async 1-frame readback cache for rare CPU surface reads.
- **Host `wgpu` First-Class + Browser WebGPU Best-Effort**:
  - **Local Native Server (`crates/host/renderer-wgpu` + `crates/host/server`)**: **Host `wgpu` first-class** (Metal/Vulkan/DX12) delivers full `SHADER_VITA_GXM` feature coverage (storage buffers, compressed textures, programmable blending, `1×–4×` qHD scaling) streamed to `apps/web` over adaptive Raw/LZ4 (`1×`) or low-latency hardware H.264/AV1 → `WebCodecs` (`2×–4×`).
  - **In-Browser `wasm32`**: Runs WebGPU best-effort `SHADER_VITA_GXM` for open homebrew and lightweight workloads.

---

## 3. Clean-Room `Sce*` OS HLE, Strict Zero-Keys Policy & `ux0:` Virtual Storage

- **Clean-Room `Sce*` OS HLE (`sys-vita-hle`)**:
  - Implemented strictly from public ABI/NID specifications and black-box open homebrew testing:
  - **Dynamic PRX / SELF / ELF Loader**: Loads decrypted **`.elf`**, unpacked **`.self`**, and relocatable **`.prx`** modules (`SceKernelLoadModule`), resolving public NID imports cleanly into Rust HLE modules.
  - **Core `Sce*` Modules**:
    - **`SceKernelThreadMgr`** (3-core thread scheduling, priorities, mutexes, lwmutexes, semaphores, event flags, condvars, callbacks) & **`SceSysmem`** (`512 MiB` Main RAM + `128 MiB` VRAM blocks).
    - **`SceGxm`** & **`SceDisplay`** (`960×544` frame presentation, VBlank sync, OLED/LCD color calibration).
    - **`SceCtrl`** (digital buttons + dual analog sticks) & **`SceTouch`** (Front `960×544` capacitive touch + Rear Touch Pad).
    - **`SceAudioOut`**, **`SceAtrac`**, & **`SceAvPlayer`** (100% MIT/Apache-2.0 pure-Rust audio decoders → **16-tap+ SIMD windowed-Sinc 48 kHz DRC resampler** + non-blocking host / `WebCodecs` H.264 video prefetch ring buffer with clean headless CLI skip stub; zero copyleft FFmpeg dependency).
    - **`SceIofilemgr`** (`ux0:` virtual storage, `app0:` content, `savedata0:` saves) & **`SceCommonDialog`** (SaveData, MsgDialog, IME bridged to clean Vanilla TS Web modals and deterministic CLI auto-confirm).
    - **Loopback `SceNet` Stub**: Clean-room local loopback `SceNet` / `SceNetCtl` / `SceHttp` stub so titles performing network initialization checks proceed cleanly without hanging.
- **Strict Zero-Keys Clean-Room Policy & Dual Media Source** (see [`../architecture/06-local-native-server.md`](../architecture/06-local-native-server.md)):
  - Accepts strictly **decrypted `.vpk`**, unpacked **`.self`**, and **`.elf`** homebrew & user-decrypted dumps (**zero Sony F00D or Vita cryptographic keys in Git or BYO!**). Encrypted packages are detected cleanly with a neutral informational notice without attempting proprietary decryption.
  - Optional local **BYO user firmware font / shared modules slot** (`vita-sys-modules`) overrides open permissive fallback fonts/modules when mounted locally.
  - **Local Native Server**: Opens multi-GiB unpacked `app0:`/`ux0:` trees and `.vpk` archives with **0-copy `std::fs::File`** I/O (`crates/host/engine`) and direct native `ux0:` persistence.
  - **In-Browser `wasm32`**: Streams `.vpk` archives via synchronous `BlockStorage` (`FileReaderSync` + 64 KiB LRU); `ux0:` saves persist to OPFS (2s debounced flush + `BroadcastChannel` multi-tab lock guard).

---

## 4. Dual-Analog & Dual-Touch Inputs, Rewind OOM Guard, Cheats & TUI

- **Inputs (128B `InputFrame`)**:
  - `D-Pad`, neutral face buttons (`N/S/E/W`), `L`, `R`, `Start`, `Select`, `Home`, **Dual Analog Sticks (`LX/LY`, `RX/RY`)**, plus optional `L2/R2` trigger shortcuts (`LT/RT`) mapped cleanly onto Rear Touch zones.
  - **Dual Touch (`SceTouch`)**: **Front Touchscreen** (`960 × 544` absolute pointer coordinates) + toggleable **Rear Touch Pad** overlay/modifier mapping, plus responsive neutral MIT SVG virtual touch controls.
- **High-RAM Rewind Policy (WASM Default Off), Movie & Cheats**:
  - Because PlayStation Vita spans **`512 MiB` Main RAM + `128 MiB` VRAM**, **WASM Rewind defaults to Off** in browser mode to prevent tab OOM (user opt-in only for low-footprint homebrew). On the 64-bit **Local Native Server**, adaptive Dirty-Page XOR+`lz4` Rewind is supported with a configurable **256–512 MiB** ring cap.
  - `WMOV` v2 movies (dual analog + front/rear touch deltas), zero-overhead Raw RAM & VitaCheat memory codes.
- **TUI / `DebugInspector`**: 3-core Cortex-A9 ARMv7/Thumb-2/NEON register & disassembly views, `SceKernelThreadMgr` / `SceSysmem` / NID call tracer, `SceGxm` `.gxp` shader & Virtual RTT inspector, `SceAudioOut` / `ux0:` telemetry, breakpoints & ARMv7 GDB-stub.

---

## 5. Strict Phase 25 Verification & Dual Exit Criteria (`sys-vita`)

1. **Tier 1 (CPU / NEON / GXM Transpiler / HLE)**: Extended `cpu-arm` ARMv7-A + Thumb-2 + VFPv3-D32 + NEON unit suites 100% pass (bit-identical across Stage 1 IR, Stage 2 `core/jit-wasm`, and Stage 2 Cranelift `core/jit-native` in deterministic mode); `.gxp` binary shader → SPIR-V/WGSL transpiler, dynamic PRX/SELF/ELF NID loader, and `SceAudioOut`/MIT-codec unit suites pass.
2. **Tier 2 (Manifest-Fetched Open Test Suites)**: Open `VitaSDK` / `vitaGL` homebrew suites testing Cortex-A9 ARMv7/NEON, `SceKernelThreadMgr` multi-threading, `SceGxm` programmable shaders/Virtual RTT, `SceCtrl`/`SceTouch` (front/rear), `SceAudioOut`, `SceIofilemgr` (`ux0:`), and loopback `SceNet` pass in CLI CI.
3. **Tier 3 (Dual Determinism & Parity)**: Guest ARMv7/RAM/audio/SaveState/`GpuCommandBuffer` (`SHADER_VITA_GXM`) bit-exact across Local Native Server CLI & `wasm32` (in deterministic scheduling mode); host `wgpu` first-class & browser WebGPU outputs verified; `wasmulator compare` passes local oracle checks.
4. **Performance (Wave 3 Dual Exit Gate)**:
   - **Local Native Server (Strict Gate)**: **≤ 14.0 ms** (60fps via Cranelift `core/jit-native` + host OS multi-threading + host `wgpu`, instant 0-copy `std::fs::File` access on multi-GiB `ux0:`/`.vpk`, zero shader stutter after disk cache warm-up).
   - **In-Browser `wasm32` Gate**: Deterministic boot of decrypted `.vpk`/`.elf` homebrew without tab OOM (**WASM Rewind default Off**, sparse RAM allocation), gzipped `wasmulator-vita.wasm` **≤ 2.6 MiB**, compliance/SBOM green (**zero Sony F00D / Vita cryptographic keys**).
5. **Functional-Category Local QA Checklist** *(local developer verification; zero commercial titles/hashes committed)*:
   - **60fps 3D `SceGxm` Action / RPG on Local Native Server (`1×–4×` qHD)**: Sustained ≤ 14.0 ms exercising 3-core Cortex-A9 + NEON execution, `.gxp` shader transpilation, Virtual RTT, and OLED/LCD color calibration.
   - **Dual Analog + Front & Rear Touch Interaction**: Responsive `LX/LY`/`RX/RY` sticks, accurate `960×544` front touchscreen input, and Rear Touch / `L2`/`R2` shortcut mapping.
   - **`ux0:` Persistence, `SceCommonDialog` & Media Decoding**: Clean SaveData modal persistence into `ux0:` (Local Native Server filesystem / OPFS in Web), 100% MIT/Apache-2.0 audio decoding, and non-blocking `SceAvPlayer` video / headless CLI fallback.
   - **Dual Execution Parity (Local Native Server + `wasm32` Browser)**: Same decrypted `.vpk`/`.elf` test workload boots deterministically in pure-WASM browser mode (with WASM Rewind Off OOM guard) and scales seamlessly to 60fps when connected to `wasmulator serve` or `@wasmulator/server`.
