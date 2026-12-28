# Core Platform API Specification (`crates/core-api`)

`crates/core-api` defines the narrow, stable Rust contract between every emulated system (`sys-*`) and every host (`apps/web`, `apps/cli`). It is `no_std + alloc` compatible and has zero OS, browser, or rendering library dependencies.

---

## 1. System Metadata & Capabilities

Every system crate exports static metadata so both Web UI and CLI can configure rendering viewports, audio, firmware slots, media slots, and input controls dynamically without system-specific hardcoding.

```rust
// Conceptual specification — implemented in Phase 1 (crates/core-api)

pub enum SystemId {
    Nes,
    Msx,
    Snes,
    Nds,
    Psp,
}

pub struct SystemDescriptor {
    pub id: SystemId,
    pub display_name: &'static str,       // Descriptive neutral name (e.g. "NES", "MSX2+")
    pub native_fps_num: u32,              // Exact rational frame rate (e.g. 39375000 / 655171 for NES)
    pub native_fps_den: u32,
    pub displays: &'static [DisplayDescriptor],
    pub input_ports: &'static [InputPortDescriptor],
    pub media_slots: &'static [MediaSlotDescriptor],
    pub firmware_slots: &'static [FirmwareSlotDescriptor],
    pub supports_gpu_3d: bool,
    pub supports_save_state: bool,
}

pub struct DisplayDescriptor {
    pub id: u8,                           // 0 = primary, 1 = secondary (NDS bottom screen)
    pub max_width: u16,
    pub max_height: u16,
    pub aspect_num: u16,                  // e.g. 4:3, 16:9
    pub aspect_den: u16,
    pub touch_capable: bool,              // true for NDS bottom screen
}
```

---

## 2. Hybrid Two-Tier Execution Trait (`Machine`)

Normal play executes a full frame in a single call to minimize WASM↔JS boundary crossings; CLI verification and debugging use cycle/instruction stepping.

```rust
pub trait Machine {
    fn descriptor(&self) -> &'static SystemDescriptor;

    /// Hard or soft reset. Must be 100% deterministic given identical media/firmware/seed.
    fn reset(&mut self, kind: ResetKind);

    /// Tier 1 (Performance Path): Execute exactly one native video frame.
    /// Emits video into `ctx.video`, audio into `ctx.audio`, and polls `ctx.input`.
    fn run_frame(&mut self, ctx: &mut FrameContext<'_>) -> Result<FrameStats, CoreError>;

    /// Tier 2 (Verification / Debug Path): Advance by at most `max_cycles` master cycles.
    fn step_cycles(&mut self, max_cycles: u32, ctx: &mut FrameContext<'_>) -> Result<StepStats, CoreError>;

    /// Tier 2 (Verification / Debug Path): Execute one primary CPU instruction and
    /// optionally emit a structured `CpuTraceRecord` to `probe`.
    fn step_instruction(
        &mut self,
        ctx: &mut FrameContext<'_>,
        probe: Option<&mut dyn DebugProbe>,
    ) -> Result<StepStats, CoreError>;

    /// Media hot-swap (floppy disk swap, UMD swap, cartridge insert/eject).
    fn mount_media(&mut self, slot_id: u8, storage: Box<dyn BlockStorage>) -> Result<(), CoreError>;
    fn eject_media(&mut self, slot_id: u8) -> Result<(), CoreError>;

    /// SaveState serialization (deterministic, version-tagged).
    fn save_state(&self, writer: &mut SaveStateWriter) -> Result<(), CoreError>;
    fn load_state(&mut self, reader: &mut SaveStateReader) -> Result<(), CoreError>;

    /// Flush dirty battery-backed RAM / Flash / EEPROM / floppy writes to host storage.
    fn flush_persistent_storage(&mut self) -> Result<(), CoreError>;
}
```

### Determinism Contract
Given the same media image, firmware, initial state, and sequence of `InputFrame` inputs, `run_frame()` **must** produce bit-identical `VideoFrame`, `AudioSink` samples, and `SaveState` bytes across native CLI (`x86_64` / `aarch64`) and `wasm32-unknown-unknown`. Floating-point host-nondeterminism (e.g., audio/3D) must be avoided or explicitly quantized at boundaries.

---

## 3. Video & 3D GPU Output Contract

Each frame produces zero or more 2D surface updates and an optional 3D GPU command buffer:

```rust
pub enum PixelFormat {
    Rgba8888,   // Canonical 32-bit little-endian [R, G, B, A]
    Rgb565,     // Compact 16-bit for bandwidth-sensitive paths
}

pub struct VideoSurface<'a> {
    pub display_id: u8,
    pub width: u16,
    pub height: u16,
    pub stride_bytes: u32,
    pub format: PixelFormat,
    pub pixels: &'a [u8],
    pub interlaced_field: Option<InterlaceField>,
}
```

- **2D Systems (NES, MSX, SNES)**: Write directly into a pre-allocated linear RGBA8888 buffer exposed to the host (zero-copy view into WASM linear memory when `SharedArrayBuffer` or direct `Uint8Array` view is used).
- **3D Systems (NDS, PSP)**: Emit compact binary GPU commands (`GpuCommandBuffer`) describing viewport, projection/modelview matrices, vertex buffers, texture uploads/hashes, blend/depth/alpha states, and draw calls. The host JS/TS renderer executes these via **WebGPU (primary)** or **WebGL2 (fallback)**, and composites 2D overlays (NDS 2D layers, PSP framebuffer blits) on the GPU.

---

## 4. Audio Contract

- All systems target a canonical host output rate of **48,000 Hz stereo `f32` interleaved** (`[L, R, L, R, ...]`).
- Internally, each system generates samples at its native clock rate (or integer-decimated rate) and pushes them through `runtime-common::DrcResampler`, which smoothly adjusts its resampling ratio (`±0.5%` max pitch skew) based on host ring-buffer fill level.
- `AudioSink::push_stereo_f32(&mut self, samples: &[f32])` never allocates inside `run_frame()`.

---

## 5. Device-Descriptor-Driven Dynamic Input Contract

Instead of hardcoding UI layouts per system, every core declares its ports and controls:

```rust
pub enum InputDeviceKind {
    Gamepad {
        buttons: &'static [ButtonDescriptor],
        axes: &'static [AxisDescriptor],       // Analog sticks (PSP)
    },
    KeyboardMatrix {
        rows: u8,
        cols: u8,
        keys: &'static [KeyCellDescriptor],    // Physical key code -> (row, col, label)
    },
    Pointer {
        display_id: u8,                        // Touch screen (NDS) or relative Mouse (MSX/SNES)
        relative: bool,
        buttons: u8,
    },
    Microphone,                                // NDS mic level / PCM sample input
}
```

- **Host Behavior**:
  - `apps/web` inspects `descriptor().input_ports` after loading a system's `.wasm` module and dynamically generates keyboard bindings, Web Gamepad API mappings, virtual touch/button overlays (neutral MIT SVG icons), pointer-lock controls (for MSX/SNES mouse), and touch hit-testing (for NDS bottom screen).
  - User remappings are persisted per `SystemId` in browser storage (`localStorage` / OPFS).
- **Wire Representation**: Per frame, the host packs active inputs into a flat, fixed-layout binary `InputFrame` buffer (bitmasks for digital buttons/matrix rows + `i16` normalized axes/pointer deltas/touch coordinates) to avoid per-frame JS object allocation.

---

## 6. Storage & Firmware Traits

```rust
pub trait BlockStorage: Send {
    fn len(&self) -> u64;
    fn is_writable(&self) -> bool;
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError>;
    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError>;
    fn flush(&mut self) -> Result<(), StorageError>;
}

pub trait FirmwareProvider {
    fn load_firmware(&mut self, slot_id: &str) -> Result<Option<Vec<u8>>, StorageError>;
}
```

See [`03-storage-and-savestate.md`](03-storage-and-savestate.md) for the memory/OPFS/`FileReaderSync` backing implementations and LRU block caching.

---

## 7. Debug & Oracle Probe Contract

```rust
pub struct CpuTraceRecord {
    pub cpu_id: u8,               // 0 = primary, 1 = secondary (ARM7, SPC700, SA-1, etc.)
    pub cycle: u64,
    pub pc: u32,
    pub opcode: u32,
    pub regs: [u32; 16],          // System-defined canonical register order
    pub flags: u32,
}

pub trait DebugProbe {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord);
    fn on_memory_access(&mut self, cpu_id: u8, addr: u32, value: u32, is_write: bool);
}
```

In release WASM builds, `probe` is compiled out via monomorphization (`Option<&mut dyn DebugProbe>` is `None` in `run_frame()`), guaranteeing **zero overhead** during normal gameplay.
