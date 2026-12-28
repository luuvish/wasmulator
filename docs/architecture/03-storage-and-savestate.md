# Storage, Media & SaveState Specification

## 1. Dual-Mode Synchronous `BlockStorage`

Emulator cores execute synchronously inside `Machine::run_frame()`. Introducing `async/await` into CPU/DMA/bus read paths would destroy performance and complicate every system core. Therefore, **all storage access inside Rust cores is 100% synchronous** via `BlockStorage`, backed by two host strategies depending on media size and mutability:

| Media Class | Typical Size | Examples | Web Worker Backing | CLI Backing |
| --- | --- | --- | --- | --- |
| **Small Read-Only** | ≤ 64 MiB | NES, MSX ROM, SNES, small NDS | In-memory `Vec<u8>` (copied once into WASM linear memory) | `Vec<u8>` / `memmap` |
| **Small Read-Write** | ≤ 16 MiB | Cartridge Battery SRAM/Flash/EEPROM, MSX Floppy `DSK` | In-memory dirty-tracked buffer + periodic flush to OPFS `FileSystemSyncAccessHandle` | Local save / disk file |
| **Large Read-Only** | > 64 MiB (up to 1.8 GiB) | Large NDS ROMs, PSP UMD `ISO` / `CSO` | Worker **`FileReaderSync`** (instant drop-in, zero upfront copy) **or** OPFS `FileSystemSyncAccessHandle` + **Rust LRU Block Cache** | `std::fs::File` + LRU Block Cache |
| **Virtual Filesystem** | Dynamic | PSP Memory Stick (`ms0:/`) | OPFS directory tree via Worker `FileSystemSyncAccessHandle` | Local directory sandbox |

### Rust LRU Block Cache Design (`runtime-common`)
- **Block Size**: `64 KiB` (aligned to optical disc sectors: 32 × 2048-byte ISO9660 sectors; matches typical CSO compressed blocks).
- **Default Cache Budget**: `16 MiB` (256 blocks) in WASM, configurable up to `64 MiB` in CLI.
- **Zero-Allocation Reads**: Reads crossing cached blocks serve straight from pre-allocated cache slots; cache misses issue a single synchronous host callback (`host_block_read(handle, offset, dst_ptr, len)`).
- **CSO (Compressed ISO) Layer**: Implemented transparently as a `BlockStorage` decorator (`CsoBlockStorage<S: BlockStorage>`) that reads the CSO block index table once, caches decompressed blocks in the LRU cache, and exposes raw 2048-byte UMD sectors identically to uncompressed `.iso`.

### Browser Persistence & Privacy Guarantee
- All user-provided ROMs, disc images, BYO-BIOS files, battery saves, floppy writes, and PSP Memory Stick data reside **exclusively on the user's device** (OPFS / local file handles).
- `apps/web` makes **zero network uploads** of user media or firmware.
- Users can export/import saves and inspect or clear OPFS usage directly from the storage panel.

---

## 2. SaveState Format Specification (`.wstate`)

SaveStates must be fast to serialize/deserialize (especially for NDS 4 MiB RAM and PSP 32–64 MiB RAM), deterministic, and safe against version skew as cores evolve.

### Binary Container Layout (`WMLT`)

```text
Offset  Size   Field
0       4      Magic bytes: b"WMLT" (0x57, 0x4D, 0x4C, 0x54)
4       2      Container format version (u16 LE, currently 1)
6       2      Flags (u16 LE: bit 0 = LZ4 compressed payload)
8       2      SystemId (u16 LE: 1=NES, 2=MSX, 3=SNES, 4=NDS, 5=PSP)
10      2      System schema version (u16 LE, bumped on incompatible state change)
12      4      Uncompressed payload length (u32 LE)
16      4      Payload CRC32C checksum (u32 LE, verified before load)
20      32     Media fingerprint (SHA-256 of ROM header/disc ID — prevents cross-game load)
52      N      Payload (deterministic binary sections)
```

### Sectioned TLV + `postcard` Payload
Inside the payload, system state is organized into explicit tagged chunks (`SectionTag: u16`, `SectionVersion: u16`, `Length: u32`, `Bytes: postcard-encoded struct`):
- Example for NES: `CPU_6502`, `PPU`, `APU`, `WRAM`, `MAPPER`, `SCHEDULER`.
- Example for PSP: `CPU_ALLEGREX`, `VFPU`, `HLE_KERNEL`, `GE_STATE`, `MAIN_RAM`, `VRAM`, `SCRATCHPAD`.

### Why This Design?
1. **Speed**: `postcard` produces tight, deterministic, zero-schema-overhead binary output; optional `lz4_flex` (pure Rust, MIT) compresses large RAM blocks (e.g., 32 MiB PSP RAM) in a few milliseconds inside WASM.
2. **Safety**: Magic, CRC32C, `SystemId`, `SystemSchemaVersion`, and `MediaFingerprint` prevent crashes or silent corruption from incompatible states or wrong games.
3. **Evolvability**: Tagged sections allow adding optional new hardware state fields (or migrating older section versions) cleanly without breaking all prior states.
4. **Testing Utility**: CLI can save a state right before a hard-to-reach bug frame and replay deterministically in CI regression tests.
