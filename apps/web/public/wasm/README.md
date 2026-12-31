# Per-System WASM Modules Directory

Place built `wasm32-unknown-unknown + simd128` system modules here during local builds or deployment (e.g., `wasmulator-nes.wasm`, `wasmulator-msx.wasm`, `wasmulator-snes.wasm`, `wasmulator-nds.wasm`, `wasmulator-psp.wasm`, `wasmulator-gba.wasm`, `wasmulator-gb.wasm`, `wasmulator-psx.wasm`, `wasmulator-pce.wasm`, `wasmulator-pc88.wasm`, `wasmulator-md.wasm`, `wasmulator-sms.wasm`, `wasmulator-x68k.wasm`, `wasmulator-pc98.wasm`, `wasmulator-n64.wasm`, `wasmulator-dc.wasm`, `wasmulator-saturn.wasm`, `wasmulator-32x.wasm`, `wasmulator-neogeo.wasm`, `wasmulator-cps.wasm`).

Prebuilt `.wasm` binaries are intentionally excluded from Git by `.gitignore` and `tools/compliance/check-repo.sh`. When a module is not yet present at `/wasm/wasmulator-<system>.wasm`, the web runtime falls back gracefully to its built-in interactive test-pattern mock core so the UI, renderer, audio, input, storage, and shader subsystems remain testable.
