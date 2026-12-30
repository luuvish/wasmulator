// SPDX-License-Identifier: MIT
//! Node.js `napi-rs` native addon bindings wrapping [`wasmulator_bridge_core`].
//!
//! # Safety Invariants
//!
//! `napi-rs` procedural macros generate `extern "C"` Node-API registration and
//! marshaling shims that interact with Node's `napi_env` / `napi_value` FFI ABI.
//! All business logic, server threading, and media jailing live inside safe Rust
//! in [`wasmulator_bridge_core`]; this crate maintains only thin FFI wrappers and
//! never performs raw guest-memory pointer arithmetic.

/// Returns the `BridgeProtocol` version exposed by this native addon.
#[must_use]
pub const fn bridge_protocol_version() -> u8 {
    wasmulator_bridge_core::BRIDGE_PROTOCOL_VERSION
}
