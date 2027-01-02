# Storage, SaveState, Rewind & Movie Specification

## 1. Dual-Mode Synchronous `BlockStorage`

Emulator cores execute synchronously inside `Machine::run_frame()`. All storage access inside Rust cores is therefore **100% synchronous** through `BlockStorage`:

| Media Class | Size Threshold | Examples | Web Worker Backing | CLI / Local Native Server Backing |
| --- | --- | --- | --- | --- |
| **Small Read-Only** | ≤ 64 MiB | NES, MSX ROM/CAS, SNES, small NDS, 32X | In-memory `Vec<u8>` | `Vec<u8>` / `memmap` |
| **Small Read-Write** | ≤ 16 MiB | Battery SRAM/Flash/EEPROM/FRAM/NVRAM, Floppies (`.dsk`, `.d88`, `.xdf`, `.fdi`, `.img`/`.ima`, `.d64`/`.g64`, `.adf`), Mega-CD Backup RAM | Dirty-tracked RAM buffer + debounced flush to OPFS `FileSystemSyncAccessHandle` | Local save / disk file |
| **Large Read-Only** | > 64 MiB (up to 4.7+ GiB) | Large NDS & Neo Geo ROMs, PSP UMD `.iso`/`.cso`, PS1/PCE-CD/Dreamcast/Saturn/Mega-CD/DOS/FM Towns `.cue/.bin`/`.gdi`/`.chd`, Wave 3 multi-GiB discs & cards (3DS decrypted `.3ds/.cci/.cxi/.3dsx`, GameCube `.iso/.gcm/.rvz/.ciso/.dol`, PS2 DVD/CD `.iso/.chd/.cso`, Vita decrypted `.vpk`/`.self`) | **Default: Worker `FileReaderSync` (instant drop-in, 0s copy, saves quota)**; optional user **"Pin to OPFS Library"** (`FileSystemSyncAccessHandle`) + **64 KiB Rust LRU Cache** | **0-copy `std::fs::File`** + 64 KiB LRU Cache (instant seeks on multi-GiB DVDs/images) |
| **Large Read-Write (CoW Overlay)** | > 64 MiB (up to 2 GiB) | Sharp X68000/X68030 SASI/SCSI HDD (`.hdf`/`.hds`), NEC PC-9801/PC-9821 IDE/SASI HDD (`.hdi`/`.nhd`), IBM PC/MS-DOS IDE HDD (`.img`/`.vhd`), Fujitsu FM Towns SCSI HDD (`.hdi`/`.hd0`), Commodore Amiga IDE/SCSI HDD (`.hdf`) | **Immutable original image (`FileReaderSync` or pinned OPFS) + sparse Copy-on-Write OPFS block overlay** persisting only modified 4 KiB / 64 KiB blocks (debounced flush, zero full-image duplication) | Read-only base file + sidecar CoW overlay file (or opt-in direct R/W) |
| **Virtual Filesystem** | Dynamic | PSP Memory Stick (`ms0:/`), PS1/PS2/GameCube Memory Cards, Dreamcast VMU, 3DS SDMC, PS Vita `ux0:` | OPFS directory tree via Worker `FileSystemSyncAccessHandle` | Local host sandbox / configured save directory |

### Default Web Media UX & OPFS Persistence Rules
1. **Zero-Wait Play**: Dropping a 1.5 GB PSP ISO starts immediately via Worker `FileReaderSync` without copying 1.5 GB into browser storage.
2. **Automatic OPFS Persistence (Lightweight Data Only)**: Battery saves, writable `.dsk` diffs, PSP `ms0:/` save data, SaveStates, user settings, and user-supplied BYO-BIOS/firmware/wavebanks are automatically persisted in OPFS.
3. **Optional "Pin to OPFS Library"**: Users who want instant one-click resume across browser restarts for a large ISO/ROM can explicitly pin it into OPFS (with visible quota usage and one-click eviction in `<wmul-storage-panel>`).
4. **100% Local Privacy**: Zero media, firmware, or save bytes ever leave the user's device.

### OPFS Flush & Multi-Tab Lock Concurrency Policy
- **Debounced Auto-Flush**: Dirty battery RAM, floppy disk sectors, and `ms0:/` writes trigger an automatic flush after **2 seconds of write idle**, plus **immediate flush** on pause, manual save, ROM eject, and `pagehide` / `visibilitychange(hidden)` events.
- **Multi-Tab Exclusive Lock Protection**: Because OPFS `FileSystemSyncAccessHandle` acquires an exclusive file lock per tab, opening the same game/save or PSP Memory Stick in a second tab would normally throw `NoModificationAllowedError`.
  - Tabs coordinate active OPFS handles over a **`BroadcastChannel("wasmulator-opfs-locks")`** lease protocol (plus catching `NoModificationAllowedError` as a hard fallback).
  - If a lock conflict occurs, the secondary tab displays a clear non-destructive **Read-Only / Lock Conflict Banner** (never silently overwriting or discarding saves) and offers a button to claim the lock once the other tab closes.

### Dual Media Source on Local Native Server (Implemented — Phase 5.5)
When `apps/web` is paired with the optional **Local Native Server** (`wasmulator serve` or `@wasmulator/server`; see [`06-local-native-server.md`](06-local-native-server.md)), `crates/host/engine` + `crates/host/server` expose a **Dual Media Source** behind the same synchronous `BlockStorage` contract:
1. **0-Copy Native Host Files (`std::fs::File`)**: Media located in user-configured local ROM/disc and save directories opens directly via OS file descriptors (`HostFileBlockStorage` in `crates/host/engine`) — providing instant random-access seeking across **4.7 GiB PS2 DVDs** and **1–4 GiB 3DS / GameCube / PS Vita images**, direct host persistence for Memory Cards / SDMC / `ux0:` / SaveStates, and zero browser OPFS quota pressure.
2. **Browser Drag-and-Drop Fallback**: Dragging a local file into the browser window continues working seamlessly — streaming requested 64 KiB blocks to the server over `LocalServerProtocol v1` (cached in the server's LRU cache) or falling back cleanly to pure in-browser `wasm32` execution when no server is attached.

### Rust LRU Block Cache, CSO/CHD Optical Layer & CoW HDD Overlay (`core/runtime` / `cdrom-drive`)
- **Block Size**: `64 KiB` (32 × 2048-byte ISO9660 sectors).
- **Default Cache Size**: `16 MiB` (256 blocks) in WASM; configurable up to `64–128 MiB` in CLI and 64-bit Local Native Server (`crates/host/engine`).
- **CSO & CHD Support (100% MIT / Apache-2.0 Pure Rust)**:
  - `CsoBlockStorage<S: BlockStorage>` wraps any `BlockStorage`, parses the CSO header/index once, decompresses requested blocks using MIT/Apache-2.0 `miniz_oxide`, and populates the shared LRU cache transparently.
  - `cdrom-drive` (implemented in Phase 8+) adds pure-Rust MIT/Apache-2.0 **`.chd`** (MAME Compressed Hunks of Data — LZMA/Zlib/Zstd/FLAC/Huffman hunks) and `.cue/.bin`/`.gdi` track/CD-DA/XA streaming over the same synchronous `BlockStorage` + LRU pipeline.
- **Copy-on-Write HDD Overlay (`CowBlockStorage<B, O>` / `crates/core/runtime/src/cow_storage.rs`)** *(Implemented in Phases 12, 13, 19 & 20 — `WCOV` v1 sparse overlay)*:
  - Wraps an immutable base `BlockStorage` (`FileReaderSync` or pinned OPFS base HDD image) with a sparse persistent OPFS overlay (`O`) indexed by 4 KiB / 64 KiB block ID and serialized in the compact **`WCOV` v1** binary container (32-byte header, CRC32C checksum, optional `lz4_flex` compression).
  - Reads consult the overlay table first and fall through to the base image; writes update only the sparse overlay with the standard 2s debounced auto-flush + `BroadcastChannel` multi-tab lock guard — active on **Sharp X68000/X68030** (Phase 12), **NEC PC-9801/PC-9821** (Phase 13), **IBM PC/MS-DOS** (Phase 19), **Fujitsu FM Towns** (Phase 19), and **Commodore Amiga** (Phase 20) HDDs without duplicating the entire image into OPFS quota.

---

## 2. SaveState Format Specification (`.wstate` / `WMLT`)

### Binary Container Layout

```text
Offset  Size   Field
0       4      Magic bytes: b"WMLT" (0x57, 0x4D, 0x4C, 0x54)
4       2      Container format version (u16 LE, currently 1)
6       2      Flags (u16 LE: bit 0 = LZ4 compressed payload)
8       2      SystemId (u16 LE: 1..=26, 30, 31 active [Phases 1–20], 27..=29, 32..=35 reserved [Phases 21–25])
10      2      System schema version (u16 LE)
12      4      Uncompressed payload length (u32 LE)
16      4      Payload CRC32C checksum (u32 LE, verified before load)
20      32     Media fingerprint (SHA-256 of ROM header / disc ID)
52      N      Payload (sectioned TLV + deterministic postcard structs)
```

### Guest-Only Scope, Latency Target & Schema Compatibility Policy
- **Pure Guest State Only**: SaveStates serialize strictly deterministic emulated hardware/HLE state. Host-side GPU texture caches, virtual RTT allocations, host `wgpu` shader caches, and CPU decoded IR / WASM-JIT / Cranelift native JIT block caches are **never serialized** and are rebuilt transparently on load.
- **Latency Target**: **≤ 50 ms** for both `save_state()` and `load_state()` even on 32–64 MiB PSP states (using `lz4_flex` MIT).
- **Schema Versioning Policy**:
  - **Pre-v1.0 (`v0.x` development through Phase 5)**: Schema version mismatches are **rejected cleanly** with an explicit user message (no migration maintenance burden during rapid core development).
  - **Per-System Independent v1.0 Freeze (starting upon Phase 5 completion)**: Once Phase 5 (v1) completes, each system freezes its `WMLT` schema independently when promoted to v1.0; from that point onward, backward-compatible section migrations (`SectionTag` + `SectionVersion`) are guaranteed per system without blocking newer Post-v1 systems still in `v0.x`.

---

## 3. All-System Real-Time Rewind Specification (`crates/core/runtime`)

Real-time Rewind is a **mandatory feature across all implemented systems (and all 8/16/32-bit Post-v1 systems)**, engineered to stay strictly within the 2–4 ms / 10 ms / 14 ms Web Worker frame budgets:

- **Adaptive Keyframe + Fastmem Dirty-Page XOR Delta + `lz4`**:
  - **8/16-bit Systems (NES, MSX, SNES, GBA, GB/GBC, PCE, PC-88, MD, 32X, Mega-CD, SMS, Neo Geo, CPS-1/CPS-2, WonderSwan/Color, NGP/NGPC, Virtual Boy, Commodore 64, and planned Wave 2 8/16-bit systems)**: Snapshot stride = **1 frame** (or **1–4 frames** for Mega-CD's ~1 MiB RAM; full guest state is tiny, ~4–256 KiB on 8/16-bit; XOR delta against prior snapshot + `lz4` takes `< 0.15 ms`).
  - **High-RAM Systems (NDS 4 MiB, PSP 32–64 MiB, PS1, X68000/X68030, PC-9801/PC-9821, N64 4–8 MiB, Dreamcast 26 MiB, Saturn, IBM PC/MS-DOS, Fujitsu FM Towns, and Commodore Amiga 500/1200)**: Snapshot stride = **4–10 frames** (configurable per system; adaptive 1–4 on A500 / 4–6 on A1200 AGA). Rather than scanning all 32–64 MiB every keyframe, `Machine::take_dirty_pages()` reads the Fastmem 4 KiB write-watch bitset so the Rewind engine XOR-deltas and `lz4`-compresses **only modified 4 KiB pages** (`< 0.8 ms` per keyframe).
  - When rewinding smoothly frame-by-frame between 4–10-frame keyframes, the engine restores the prior keyframe and micro-replays the intermediate recorded `InputFrame`s headlessly (skipping video presentation for skipped sub-frames).
- **Bounded Memory Cap**: Fixed ring buffer defaulting to **64 MiB** in `wasm32` (user-adjustable and toggleable On/Off in Web UI; oldest frames evict cleanly in FIFO order).
- **Wave 3 High-RAM Rewind Policy (Phase 22–25)**:
  - **64-bit Local Native Server (`crates/host/engine`)**: Uses a configurable **256–512 MiB** ring buffer cap with Dirty-Page XOR + `lz4` keyframes (`4–10` frame stride), supporting smooth rewind on high-RAM Wave 3 targets (3DS 128–256 MiB FCRAM, GameCube 24 MiB Main + 16 MiB ARAM, PS2 32 MiB EE + 4 MiB GS, PS Vita 512 MiB Main + 128 MiB VRAM).
  - **In-Browser `wasm32` Mode**: Strictly bounded by the 64 MiB browser cap to avoid tab OOM within 32-bit WASM address space. Rewind is **opt-in** on 3DS, GameCube, and PS2, and **default Off** (`default_rewind_stride = 0`) on high-RAM targets such as **PS Vita** (`512 MiB` Main RAM + `128 MiB` VRAM) in `wasm32` to prevent browser tab OOM crashes.

---

## 4. Deterministic Input Movie Format (`.wmov` / `WMOV`)

Deterministic input movies are a **mandatory platform feature across all systems** powering reproducible bug reports, automated CLI regression suites, and Web record/playback.

### Binary Container Layout (`WMOV`)

```text
Offset  Size   Field
0       4      Magic bytes: b"WMOV" (0x57, 0x4D, 0x4F, 0x56)
4       2      Format version (u16 LE: 1 = legacy 64B InputFrame, 2 = canonical 128B 4P InputFrame from Phase 4.5+)
6       2      Flags (u16 LE: bit 0 = embeds initial .wstate, bit 1 = active cheats present)
8       2      SystemId (u16 LE: 1..=26, 30, 31 active [Phases 1–20], 27..=29, 32..=35 reserved [Phases 21–25])
10      2      Reserved (0)
12      32     Media fingerprint (SHA-256)
44      32     Firmware fingerprint (SHA-256, all zeros if HLE/none)
76      32     Active CheatTable SHA-256 (all zeros if cheats disabled)
108     8      Total frame count (u64 LE)
116     4      Optional initial .wstate byte length (0 = cold reset from power-on)
120     ...    [Initial .wstate bytes] + [RLE-compressed InputFrame delta stream]
```

- **`WMOV` v1 → v2 Backward Compatibility**: Readers decode both `version == 1` (64B 2P `InputFrame`, automatically zero-extending Ports 2–3 and analog triggers LT/RT into 128B frames) and `version == 2` (native 128B 4P `InputFrame`). Writers emit `version == 2` from Phase 4.5 onward. Existing `.wmov.jsonl` fixtures remain automatically compatible.

### Human-Editable JSONL Interop (CLI)
- `wasmulator movie export <in.wmov> <out.wmov.jsonl>` converts binary `.wmov` into human-readable frame-indexed JSON Lines (usable as committed open-source test inputs under `tests/`).
- `wasmulator movie import <in.wmov.jsonl> <out.wmov>` compiles JSONL back into compact binary `.wmov`.
