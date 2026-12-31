# Core Platform API Specification (`crates/core/api`)

`crates/core/api` (`wasmulator-core-api`) defines the narrow, stable Tier-0 Rust contract between every emulated system (`sys-*`) and every host (`apps/web`, `apps/cli`, `crates/host/*`, `apps/server`). It is `no_std + alloc` compatible and has zero OS, browser, or GPU crate dependencies.

---

## 1. System Metadata & Dynamic Capabilities

Every system crate exports static metadata so both Web UI and CLI/TUI configure viewports, audio, firmware slots, media slots, calibration options, and input controls dynamically without system-specific hardcoding.

```rust
// Active in crates/core/api/src/system.rs (Phases 1–17 — Wave 1 Complete, Wave 2 4/15); reserved wire discriminants 20..=29, 31..=35 activate per phase

#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SystemId {
    // v1 Roadmap (Phases 1–5) — active
    Nes = 1,
    Msx = 2,
    Snes = 3,
    Nds = 4,
    Psp = 5,
    // Post-v1 Wave 1 (Phases 6–15 — Complete) — active
    Gba = 6,
    Gb = 7,
    Psx = 8,
    Pce = 9,
    Pc88 = 10,
    Md = 11,
    Sms = 12,
    X68k = 13,
    Pc98 = 14,
    N64 = 15,
    Dc = 16,
    // Post-v1 Wave 2 (Phases 16–17) — active
    Saturn = 17,
    NeoGeo = 18,
    Cps = 19,
    Sega32x = 30,
    // Post-v1 Expansion Roadmap (Phases 18–25) — reserved wire discriminants (20..=29, 31..=35),
    // activated per phase under the Strict Single Phase Gate:
    // Wave 2 remaining (Phases 18–21, incl. promoted Mega-CD [P19]):
    // Ws = 20,     Ngp = 21,    Vb = 22,   Dos = 23,   Fmtowns = 24,
    // C64 = 25,    Amiga = 26,  Coleco = 27, Atari = 28, Lynx = 29,
    // Mcd = 31 /* "mcd" [P19] */,
    // Wave 3 Next-Gen 3D (Phases 22–25):
    // N3ds = 32 /* "3ds" [P22] */, Gc = 33 /* "gc" [P23] */,
    // Ps2 = 34  /* "ps2" [P24] */, Vita = 35 /* "vita" [P25] */
}

pub struct SystemDescriptor {
    pub id: SystemId,
    pub display_name: &'static str,       // Descriptive neutral name (e.g. "NES", "MSX2+")
    pub native_fps_num: u32,              // Exact rational frame rate (e.g. 39375000 / 655171)
    pub native_fps_den: u32,
    pub displays: &'static [DisplayDescriptor],
    pub input_ports: &'static [InputPortDescriptor],
    pub media_slots: &'static [MediaSlotDescriptor],
    pub firmware_slots: &'static [FirmwareSlotDescriptor],
    pub supports_gpu_3d: bool,
    pub supports_save_state: bool,
    pub default_rewind_stride: u8,        // 1 for 8/16-bit, 4..=10 for NDS/PSP/3D, 0 = default Off in wasm32 (high-RAM Wave 3 e.g. Vita)
}

pub struct DisplayDescriptor {
    pub id: u8,                           // 0 = primary, 1 = secondary (NDS/3DS bottom screen or Dreamcast VMU 48x32 LCD)
    pub max_width: u16,
    pub max_height: u16,
    pub par_num: u16,                     // Pixel Aspect Ratio numerator (e.g. 8 for NTSC 8:7)
    pub par_den: u16,                     // Pixel Aspect Ratio denominator (e.g. 7)
    pub aspect_num: u16,                  // Display Aspect Ratio (e.g. 4:3, 16:9)
    pub aspect_den: u16,
    pub touch_capable: bool,              // true for NDS/3DS bottom screen and PS Vita touch display
    // Presentation metadata (host-handled rotation & stereo modes, introduced as needed):
    // - TATE / vertical screen rotation (90°/270°): supported by `cps`, `ws` (dynamic H↔V), and `lynx` (Normal/±90°)
    // - Stereoscopic dual-eye presentation: supported by `vb` (2D Red/Gray, Red/Cyan Anaglyph, SBS) and optionally `3ds`
}
```

---

## 2. Hybrid Two-Tier Execution Trait (`Machine`)

Normal play executes a full frame in a single call to minimize WASM↔JS crossings; CLI verification, TUI stepping, and GDB-stub use fine-grained stepping.

```rust
pub trait Machine {
    fn descriptor(&self) -> &'static SystemDescriptor;

    /// Hard or soft reset. Must be 100% deterministic given identical media/firmware/config.
    fn reset(&mut self, kind: ResetKind);

    /// Tier 1 (Performance Path): Execute exactly one native video frame.
    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError>;

    /// Tier 2 (Verification / Debug Path): Advance by at most `max_cycles` master cycles.
    fn step_cycles(&mut self, max_cycles: u32, ctx: &mut FrameContext<'_>) -> Result<StepStats, CoreError>;

    /// Tier 2 (Verification / Debug Path): Execute one primary CPU instruction and
    /// optionally emit a `CpuTraceRecord` to `probe`.
    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError>;

    /// Media hot-swap (cartridge, floppy disk swap, cassette, UMD swap).
    fn mount_media(&mut self, slot_id: u8, storage: Box<dyn BlockStorage>) -> Result<(), CoreError>;
    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError>;

    /// SaveState serialization (guest state only, deterministic, version-tagged).
    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError>;
    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError>;

    /// Fastmem Dirty-Page bitset since last snapshot (for O(dirty) Rewind XOR-delta).
    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]);

    /// Apply active frame-level RAM cheats and refresh CoW ROM patch pages (zero hot-loop cost).
    fn sync_cheats(&mut self, cheats: &CheatTable);

    /// Flush dirty battery-backed RAM / Flash / EEPROM / floppy writes to host storage.
    fn flush_persistent_storage(&mut self) -> Result<(), CoreError>;

    /// Optional read-only + debugger inspection interface (zero cost when unused).
    fn inspector(&mut self) -> Option<&mut dyn DebugInspector> { None }
}
```

---

## 3. Dual Determinism Contract

Given identical media, firmware, configuration, and `InputFrame` sequence (with cheats disabled or identical cheat tables):

1. **2D Systems (NES, MSX, SNES, and all Post-v1 2D systems incl. Sega 32X & Mega-CD)**: `run_frame()` **must** produce **bit-identical** `VideoSurface` pixels, 48 kHz `AudioSink` samples, and `SaveState` bytes across native CLI / Local Native Server (`x86_64` / `aarch64`) and `wasm32-unknown-unknown + simd128`.
2. **3D Systems (NDS, PSP, PS1, N64, Dreamcast, Sega Saturn, Nintendo 3DS, GameCube, PS2, PS Vita)**: `run_frame()` **must** produce **bit-identical** guest CPU/RAM state, 48 kHz `AudioSink` samples, `SaveState` bytes, and **`GpuCommandBuffer` binary command streams** across native CLI / Local Native Server and WASM. Because host GPU drivers (native `wgpu` Metal/Vulkan/DX12, browser WebGPU, and WebGL2) differ slightly in sub-pixel rasterization tie-breaking, rendered 3D framebuffers are verified via perceptual PSNR / max-channel delta tolerances (`docs/architecture/04-verification-and-oracle.md`).

---

## 4. Hybrid WASM ↔ JS Boundary ABI (`crates/core/wasm-abi`)

Every system's `.wasm` module (`wasmulator-<sys>.wasm`) exposes a standardized two-channel **Hybrid ABI**:

| Channel | Mechanism | Used For |
| --- | --- | --- |
| **Control & Metadata Plane** | `wasm-bindgen` TypeScript bindings | Initialization, `SystemDescriptor` JSON/struct query, `reset`, `mount_media`, `eject_media`, `save_state`/`load_state`, cheat table updates, display/calibration settings, `DebugInspector` snapshots |
| **Hot Per-Frame Data Plane** | **Raw Linear Memory Pointer Views** (`Uint8Array` / `Float32Array` / `DataView` over `wasm.memory.buffer`) | Zero-copy `InputFrame` write, 2D `VideoSurface` pixel view, 3D `GpuCommandBuffer` byte slice, 48 kHz audio PCM slice, sync `BlockStorage` chunk buffer (`host_block_read` / `host_block_write`) |

- Hot buffers are pre-allocated once inside WASM linear memory at module initialization; `run_frame()` performs **zero JS heap allocations** and **zero JSON/serde crossings**.
- Any WASM linear memory growth (`memory.grow`) bumps a `memory_epoch` counter so JS views refresh safely without stale detached `ArrayBuffer` references.

### Unified Web Host Abstraction (`CoreInstance`: `WasmHybridCore` & `LocalServerCore`)
In `apps/web`, all UI components, input mappers, save/rewind/cheat panels, and canvas/audio presenters program strictly against a single TypeScript **`CoreInstance`** interface that transparently abstracts **both** execution transports:
1. **`WasmHybridCore`**: Executes the per-system `wasmulator-<sys>.wasm` (`wasm32 + simd128`) locally inside a dedicated Web Worker using the Hybrid ABI above.
2. **`LocalServerCore` (Phase 5.5+)**: Connects via **`LocalServerProtocol v1`** over localhost WebSocket (`ws://127.0.0.1:<port>`) to either the pure-Rust native server (`wasmulator serve`) or the Node.js `napi-rs` server (`@wasmulator/server`), both sharing `crates/host/server` + `crates/host/engine` + `crates/host/renderer-wgpu` + `crates/core/jit-native`. See [`06-local-native-server.md`](06-local-native-server.md) for the full wire and security specification.

---

## 5. Video, 3D GPU & Audio Contracts

### Video Surfaces & 3D Command Stream
- **2D Surface**: `VideoSurface { display_id, width, height, stride_bytes, format: Rgba8888 | Rgb565, pixels, interlaced_field }`.
- **3D Command Buffer**: Compact, little-endian binary stream carrying a `ShaderPipelineId`:
  - **Active (`0..=6`, implemented in `crates/core/api/src/video.rs`)**: `0 = Present2D`, `1 = SHADER_NDS_3D` (`Nds3d`), `2 = SHADER_PSP_GU` (`PspGu`), `3 = SHADER_PSX_3D` (`Psx3d`, Phase 8), `4 = SHADER_N64_RDP` (`N64Rdp`, Phase 14), `5 = SHADER_DC_PVR2` (`DcPvr2`, Phase 15), `6 = SHADER_SATURN_VDP1` (`SaturnVdp1`, Phase 16).
  - **Planned Wave 3 Next-Gen 3D (`7..=10`, reserved)**: `7 = SHADER_3DS_PICA200`, `8 = SHADER_GC_GX`, `9 = SHADER_PS2_GS`, `10 = SHADER_VITA_GXM`.
  - Also carries virtual render-target IDs (for GPU→GPU `DISPCAPCNT` / EDRAM / VRAM / VDP1 / EFB / eDRAM reuse), 64-bit texture content hashes, uniform blocks, and indexed/array draw calls.

### Audio Contract
- Canonical host output: **48,000 Hz stereo `f32` interleaved** (automatically adapted if host `AudioContext` runs at 44.1 kHz).
- Every system pushes native-rate samples into `crates/core/runtime` (`wasmulator-runtime`)'s **high-order 16-tap+ windowed-Sinc polyphase DRC resampler**, accelerated by `wasm32 simd128` (`f32x4` lanes, `< 0.05 ms/frame`).
- `AudioSink::push_stereo_f32(&mut self, samples: &[f32])` is guaranteed allocation-free.

---

## 6. Device-Descriptor-Driven Dynamic Input Contract (128B `InputFrame` & Rumble)

Cores declare all supported ports and controls via `InputPortDescriptor`:
- `Gamepad { buttons, axes }` — supports up to **4 local players** (from Phase 4.5 onward: 2P on NES/SNES/MSX/PCE/MD/32X/MCD/Saturn/Neo Geo/Coleco/Atari, up to **4P** on PS1/MD/PCE/N64/Dreamcast/CPS/GameCube/PS2) with **32 digital buttons** (also accommodating dual D-pads on WonderSwan & Virtual Boy and ColecoVision 12-key numeric keypads) and **6 analog axes per player** (`LX`, `LY`, `RX`, `RY`, analog `LT`, analog `RT` — covering Saturn 3D Control Pad, Dreamcast, N64, PS1, Atari paddles, New 3DS C-Stick + `ZL/ZR`, GameCube Main/C-Stick + analog L/R, PS2 DualShock 2, and PS Vita dual sticks) with configurable deadzone.
- `KeyboardMatrix { rows, cols, layouts: &[Intl, Jis, Korean2Bulsik] }` — up to 16×8 = 128 matrix keys (covering MSX, PC-8801, X68000, PC-9801, IBM PC/DOS, FM Towns, C64, Amiga).
- `Pointer { display_id, relative, buttons }` — relative Mouse (MSX/SNES/PC-88/X68k/PC-98/DOS/FM Towns/C64/Amiga) or absolute Touch Screen (NDS/3DS Display 1, PS Vita front/rear touch).
- `Microphone` — NDS & 3DS mic PCM / synthetic blow-noise trigger.

### Canonical 128-Byte `InputFrame` Wire Layout (Phase 4.5 / `WMOV` v2)

```text
Offset  Size  Field
0       16    pad_buttons: [u32; 4]        (4P × 32 digital buttons, LE)
16      48    pad_axes: [[i16; 6]; 4]      (4P × [LX, LY, RX, RY, LT, RT], LE)
64      4     pointer_x: i16, pointer_y: i16 (LE)
68      2     pointer_buttons: u8, pointer_flags: u8
70      2     mic_level: u8, mic_flags: u8
72      16    keyboard_matrix: [u8; 16]    (16 rows × 8 cols = 128 keys)
88      4     keyboard_layout: u8, reserved0: u8, system_flags: u16 (LE)
92      36    reserved: [u8; 36]           (zeroed for future expansion)
Total: 128 bytes (exact 2× cache-line aligned, zero #[repr(C)] padding)
```

### Rumble (Haptic) & Secondary Display Output Contracts
- **4P Rumble Metadata**: `FrameStats` (and the zero-copy WASM summary block) exposes per-port low/high rumble motor intensities (`rumble: [(u8, u8); 4]`, `0..=255`) so `apps/web` drives Web Gamepad `vibrationActuator` on PS1 DualShock, N64 Rumble Pak, Dreamcast Jump Pack, GameCube controllers, and PS2 DualShock 2 with zero extra WASM calls.
- **Secondary Display (`display_id = 1`)**: Active on NDS bottom touchscreen (`256×192`, `touch_capable: true`) and Dreamcast VMU monochrome LCD (`48×32`, `touch_capable: false`), and reused uniformly by planned 3DS bottom touchscreen (`320×240`, `touch_capable: true`).

`apps/web` reads `SystemDescriptor::input_ports` at core load time to auto-generate keyboard/gamepad remapping UIs and responsive **neutral MIT SVG virtual touch overlays**. Per-frame state is packed into the 128-byte binary `InputFrame` struct shared directly with WASM linear memory (and reused verbatim by `.wmov` v2 movie files).

---

## 7. Zero-Overhead Cheat Engine Contract (`CheatEngine`)

Cheats are a first-class v1 platform feature engineered for **zero performance penalty** in hot loops:

1. **RAM Freeze / Conditional Memory Cheats** (Raw `addr:size:val`, Action Replay / Pro Action Replay, NDS ARDS, PSP CWCheat): Executed once per frame at frame boundary via `CheatEngine::apply_frame()` before/after `run_frame()`.
2. **ROM Compare-and-Replace Cheats** (NES / SNES Game Genie): Never checked inside the CPU read hot loop. Toggling a ROM cheat applies a **Copy-on-Write patched 4 KiB page** into the cartridge Fastmem page table; toggling it off restores the original ROM page pointer.
3. **RAM Search / Filter API**: Exposed through `DebugInspector` for Web UI and TUI interactive value searching (`exact`, `changed`, `increased`, `decreased`).
4. **Determinism & Testing**: Disabled by default in CLI verification/oracle runs; if active during `.wmov` movie recording, the active cheat hash is stored in the `WMOV` header.

---

## 8. Debug, Trace & Full TUI Inspector Contract (`DebugProbe` & `DebugInspector`)

```rust
pub struct CpuTraceRecord {
    pub cpu_id: u8,
    pub cycle: u64,
    pub pc: u32,
    pub opcode: u32,
    pub regs: [u32; 16],
    pub flags: u32,
}

pub trait DebugProbe {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord);
    fn on_memory_access(&mut self, cpu_id: u8, addr: u32, value: u32, is_write: bool);
}

pub trait DebugInspector {
    fn cpu_count(&self) -> u8;
    fn read_registers(&self, cpu_id: u8) -> Vec<RegisterEntry>;
    fn disassemble(&self, cpu_id: u8, addr: u32, count: usize) -> Vec<DisasmLine>;
    fn memory_regions(&self) -> &'static [MemoryRegionDesc];
    fn read_memory(&self, region_id: u8, offset: u32, out: &mut [u8]) -> usize;
    fn write_memory(&mut self, region_id: u8, offset: u32, data: &[u8]) -> usize;
    fn inspect_video_state(&self) -> VideoDebugSnapshot; // Tiles, palettes, nametables, OAM, layers
    fn set_breakpoint(&mut self, cpu_id: u8, addr: u32, kind: BreakpointKind) -> u32;
    fn clear_breakpoint(&mut self, id: u32);
}
```

- `DebugProbe` and `DebugInspector` are completely bypassed during release `run_frame()` execution (zero runtime overhead in normal gameplay).
- The `apps/cli` Full Terminal TUI (`wasmulator tui`), the optional **GDB Remote Serial Protocol stub** (`wasmulator debug --gdb`), and the Local Native Server (`crates/host/server`) all consume `DebugInspector` uniformly across all 35 v1 and Post-v1 systems.
