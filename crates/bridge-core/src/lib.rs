// SPDX-License-Identifier: MIT
//! Shared Local Native Bridge engine for wasmulator.
//!
//! Provides the `BridgeProtocol v1` wire framing, loopback WebSocket/HTTP server,
//! one-time pairing authentication and Origin/Host validation, jailed dual media
//! access, unified host `wgpu` rendering, and adaptive frame encoding shared by
//! both `wasmulator bridge` (`apps/cli`) and `@wasmulator/bridge` (`crates/napi-bridge`).

#![forbid(unsafe_code)]

/// Wire protocol major version spoken by the Local Native Bridge.
pub const BRIDGE_PROTOCOL_VERSION: u8 = 1;

/// Default loopback port for `wasmulator bridge` and `@wasmulator/bridge`.
pub const DEFAULT_BRIDGE_PORT: u16 = 17890;
