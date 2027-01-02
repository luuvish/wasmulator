// SPDX-License-Identifier: MIT
//! Defense-in-depth security primitives for the Local Native Server:
//! - Cryptographically random 128-bit one-time pairing tokens (`getrandom` + base64url)
//! - Constant-time token verification & single-use pairing consumption
//! - Strict `Host` header validation (DNS rebinding defense)
//! - Strict `Origin` header allowlist (CSWSH defense)
//! - Canonicalized [`JailedDir`] preventing `..`, absolute path, NUL, and symlink escapes

use std::fs;
use std::hint::black_box;
use std::path::{Component, Path, PathBuf};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;

use crate::error::ServerError;

/// Generates a cryptographically random 128-bit URL-safe base64 token (no padding, 22 chars).
pub fn generate_token_128() -> Result<String, ServerError> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes)
        .map_err(|e| ServerError::Security(format!("CSPRNG getrandom failed: {e}")))?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

/// Constant-time byte-slice equality check (prevents timing side-channels on token checks).
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff: usize = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let xa = *a.get(i).unwrap_or(&0);
        let xb = *b.get(i).unwrap_or(&0);
        diff |= black_box((xa ^ xb) as usize);
    }
    black_box(diff) == 0
}

/// Outcome of a pairing or session token check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthGrant {
    /// One-time pairing token was consumed and a brand-new ephemeral session token was minted.
    Paired { session_token: String },
    /// Existing active ephemeral session token matched.
    Resumed { session_token: String },
}

/// Manages single-use one-time pairing tokens and active ephemeral per-session tokens.
#[derive(Clone, Debug)]
pub struct PairingAuth {
    active_pairing_token: Option<String>,
    active_session_token: Option<String>,
}

impl PairingAuth {
    /// Initializes a fresh pairing state with a random 128-bit one-time pairing token.
    pub fn new() -> Result<Self, ServerError> {
        Ok(Self {
            active_pairing_token: Some(generate_token_128()?),
            active_session_token: None,
        })
    }

    /// Returns the currently valid one-time pairing token, if not yet consumed.
    pub fn pairing_token(&self) -> Option<&str> {
        self.active_pairing_token.as_deref()
    }

    /// Returns the currently active ephemeral session token, if paired.
    pub fn session_token(&self) -> Option<&str> {
        self.active_session_token.as_deref()
    }

    /// Validates `presented_token` in constant time:
    /// - If it matches the active one-time pairing token: **immediately consumes** the pairing
    ///   token (so reuse is impossible) and mints a fresh 128-bit ephemeral `session_token`.
    /// - If it matches the active `session_token`: grants session resumption.
    /// - Otherwise returns `Err(ServerError::Security(_))`.
    pub fn authenticate(&mut self, presented_token: &str) -> Result<AuthGrant, ServerError> {
        if presented_token.is_empty() {
            return Err(ServerError::Security(String::from(
                "missing authentication token",
            )));
        }

        let pairing_matches = self
            .active_pairing_token
            .as_deref()
            .is_some_and(|expected| {
                constant_time_eq(presented_token.as_bytes(), expected.as_bytes())
            });

        if pairing_matches {
            self.active_pairing_token = None;
            let session_token = generate_token_128()?;
            self.active_session_token = Some(session_token.clone());
            return Ok(AuthGrant::Paired { session_token });
        }

        let session_matches = self
            .active_session_token
            .as_deref()
            .is_some_and(|expected| {
                constant_time_eq(presented_token.as_bytes(), expected.as_bytes())
            });

        if session_matches {
            let session_token = self.active_session_token.clone().unwrap_or_default();
            return Ok(AuthGrant::Resumed { session_token });
        }

        Err(ServerError::Security(String::from(
            "invalid or already-consumed pairing/session token",
        )))
    }

    /// Rotates a fresh 128-bit one-time pairing token upon client disconnect while preserving
    /// any active session token until a new pairing occurs or [`Self::reset`] is called.
    pub fn rotate_pairing_on_disconnect(&mut self) -> Result<String, ServerError> {
        let fresh = generate_token_128()?;
        self.active_pairing_token = Some(fresh.clone());
        Ok(fresh)
    }

    /// Invalidates both pairing and session tokens and generates a brand-new pairing token.
    pub fn reset(&mut self) -> Result<String, ServerError> {
        self.active_session_token = None;
        let fresh = generate_token_128()?;
        self.active_pairing_token = Some(fresh.clone());
        Ok(fresh)
    }
}

/// Validates an HTTP `Host` header against DNS rebinding attacks.
///
/// When `allow_lan == false` (default), ONLY `127.0.0.1:<port>`, `localhost:<port>`, and
/// `[::1]:<port>` (or without `:80` if `bound_port == 80`) are accepted.
#[must_use]
pub fn validate_host_header(host: Option<&str>, bound_port: u16, allow_lan: bool) -> bool {
    let Some(raw) = host else {
        return false;
    };
    let h = raw.trim();
    if h.is_empty()
        || h.bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b'/' || b == b'@')
    {
        return false;
    }

    let (hostname, port_opt) = match parse_host_port(h) {
        Some(parts) => parts,
        None => return false,
    };

    let port_ok = match port_opt {
        Some(p) => p == bound_port,
        None => bound_port == 80,
    };
    if !port_ok {
        return false;
    }

    if allow_lan {
        return is_valid_hostname_chars(hostname);
    }

    hostname.eq_ignore_ascii_case("localhost") || hostname == "127.0.0.1" || hostname == "[::1]"
}

/// Validates an HTTP `Origin` header on WebSocket upgrades against CSWSH attacks.
///
/// Rejects missing, `"null"`, or disallowed origins. Built-in allowlist:
/// - `http://localhost:<bound_port>`, `http://127.0.0.1:<bound_port>`
/// - `http://localhost:5173`, `http://127.0.0.1:5173` (local Vite dev server)
/// - `https://<label>.github.io` and `https://<label>.pages.dev`
/// - Plus any explicit user-supplied `allow_origins` entries.
#[must_use]
pub fn validate_origin_header(
    origin: Option<&str>,
    bound_port: u16,
    allow_origins: &[String],
) -> bool {
    let Some(raw) = origin else {
        return false;
    };
    let origin = raw.trim();
    if origin.is_empty()
        || origin.eq_ignore_ascii_case("null")
        || origin
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return false;
    }

    let Some((scheme, authority)) = split_origin(origin) else {
        return false;
    };
    let Some((host, port_opt)) = parse_host_port(authority) else {
        return false;
    };
    if !is_valid_hostname_chars(host) {
        return false;
    }

    // 1. Exact built-in loopback HTTP origins (bound port & Vite 5173).
    if scheme.eq_ignore_ascii_case("http")
        && (host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "[::1]")
    {
        let eff_port = port_opt.unwrap_or(80);
        if eff_port == bound_port || eff_port == 5173 {
            return true;
        }
    }

    // 2. Official static HTTPS deployment wildcards: https://*.github.io and https://*.pages.dev
    if scheme.eq_ignore_ascii_case("https") && port_opt.is_none_or(|p| p == 443) {
        let lower_host = host.to_ascii_lowercase();
        if matches_wildcard_subdomain(&lower_host, "github.io")
            || matches_wildcard_subdomain(&lower_host, "pages.dev")
        {
            return true;
        }
    }

    // 3. Explicit user allowlist entries (exact match or `https://*.domain` wildcard).
    for allowed in allow_origins {
        let pattern = allowed.trim().trim_end_matches('/');
        if pattern.is_empty() {
            continue;
        }
        if origin_matches_pattern(scheme, host, port_opt, pattern) {
            return true;
        }
    }

    false
}

fn split_origin(origin: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = origin.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return None;
    }
    // Origins must never include paths, queries, fragments, or userinfo.
    if rest.is_empty()
        || rest.contains('/')
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains('@')
    {
        return None;
    }
    Some((scheme, rest))
}

fn parse_host_port(authority: &str) -> Option<(&str, Option<u16>)> {
    if let Some(rest) = authority.strip_prefix('[') {
        let close = rest.find(']')?;
        let host = &authority[..=close + 1];
        let after = &rest[close + 1..];
        if after.is_empty() {
            Some((host, None))
        } else if let Some(port_str) = after.strip_prefix(':') {
            let port = port_str.parse::<u16>().ok()?;
            Some((host, Some(port)))
        } else {
            None
        }
    } else if let Some((host, port_str)) = authority.rsplit_once(':') {
        if host.is_empty() || host.contains(':') {
            return None;
        }
        let port = port_str.parse::<u16>().ok()?;
        Some((host, Some(port)))
    } else if !authority.is_empty() {
        Some((authority, None))
    } else {
        None
    }
}

fn is_valid_hostname_chars(host: &str) -> bool {
    if host.is_empty() {
        return false;
    }
    if host.starts_with('[') && host.ends_with(']') {
        return host[1..host.len() - 1]
            .bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b':');
    }
    host.bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
        && !host.starts_with('.')
        && !host.ends_with('.')
        && !host.contains("..")
}

fn matches_wildcard_subdomain(host_lower: &str, base_domain: &str) -> bool {
    let suffix = format!(".{base_domain}");
    let Some(prefix) = host_lower.strip_suffix(&suffix) else {
        return false;
    };
    if prefix.is_empty() {
        return false;
    }
    prefix.split('.').all(|label| {
        !label.is_empty()
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    })
}

fn origin_matches_pattern(scheme: &str, host: &str, port_opt: Option<u16>, pattern: &str) -> bool {
    let Some((pat_scheme, pat_auth)) = split_origin(pattern) else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case(pat_scheme) {
        return false;
    }
    let Some((pat_host, pat_port_opt)) = parse_host_port(pat_auth) else {
        return false;
    };
    let default_port = if scheme.eq_ignore_ascii_case("https") {
        443
    } else {
        80
    };
    if port_opt.unwrap_or(default_port) != pat_port_opt.unwrap_or(default_port) {
        return false;
    }
    let host_lower = host.to_ascii_lowercase();
    let pat_lower = pat_host.to_ascii_lowercase();
    if let Some(base) = pat_lower.strip_prefix("*.") {
        matches_wildcard_subdomain(&host_lower, base)
    } else {
        host_lower == pat_lower
    }
}

/// Metadata for a regular file discovered inside a [`JailedDir`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JailedFileEntry {
    /// Forward-slash normalized relative path within the jail root.
    pub rel_path: String,
    /// Leaf filename.
    pub name: String,
    /// File size in bytes.
    pub size_bytes: u64,
}

/// Canonicalized directory jail rejecting `..`, absolute paths, NUL bytes, and symlink escapes.
#[derive(Clone, Debug)]
pub struct JailedDir {
    root: PathBuf,
}

impl JailedDir {
    /// Opens an existing directory and canonicalizes its root path.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, ServerError> {
        let canonical = fs::canonicalize(root.as_ref()).map_err(|e| {
            ServerError::Security(format!(
                "failed to canonicalize jailed directory '{}': {e}",
                root.as_ref().display()
            ))
        })?;
        if !canonical.is_dir() {
            return Err(ServerError::Security(format!(
                "jailed path '{}' is not a directory",
                canonical.display()
            )));
        }
        Ok(Self { root: canonical })
    }

    /// Creates the directory if absent and canonicalizes it into a [`JailedDir`].
    pub fn create_or_open(root: impl AsRef<Path>) -> Result<Self, ServerError> {
        if !root.as_ref().exists() {
            fs::create_dir_all(root.as_ref()).map_err(|e| {
                ServerError::Security(format!(
                    "failed to create jailed directory '{}': {e}",
                    root.as_ref().display()
                ))
            })?;
        }
        Self::new(root)
    }

    #[inline]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Validates lexical safety of a client-supplied relative path and returns clean components.
    pub(crate) fn validate_rel_components(rel: &str) -> Result<Vec<String>, ServerError> {
        if rel.is_empty() {
            return Err(ServerError::Security(String::from("empty relative path")));
        }
        if rel.contains('\0') {
            return Err(ServerError::Security(String::from(
                "NUL byte rejected in path",
            )));
        }
        if rel.starts_with('/') || rel.starts_with('\\') || rel.contains('\\') {
            return Err(ServerError::Security(format!(
                "absolute or backslash path rejected: '{rel}'"
            )));
        }
        // Reject Windows-style drive letters (e.g. `C:foo`) even on Unix hosts.
        let bytes = rel.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return Err(ServerError::Security(format!(
                "drive-prefixed path rejected: '{rel}'"
            )));
        }

        let mut parts = Vec::new();
        for comp in Path::new(rel).components() {
            match comp {
                Component::Normal(os) => {
                    let s = os.to_str().ok_or_else(|| {
                        ServerError::Security(String::from("non-UTF-8 path component rejected"))
                    })?;
                    if s == ".." {
                        return Err(ServerError::Security(format!(
                            "parent directory traversal rejected: '{rel}'"
                        )));
                    }
                    parts.push(s.to_string());
                }
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(ServerError::Security(format!(
                        "disallowed path component rejected: '{rel}'"
                    )));
                }
            }
        }
        if parts.is_empty() {
            return Err(ServerError::Security(format!(
                "path resolves to jail root with no file target: '{rel}'"
            )));
        }
        Ok(parts)
    }

    /// Resolves an existing file or directory strictly inside this jail, rejecting symlink escapes.
    pub fn resolve_existing(&self, rel: &str) -> Result<PathBuf, ServerError> {
        let parts = Self::validate_rel_components(rel)?;
        let mut candidate = self.root.clone();
        for part in &parts {
            candidate.push(part);
        }
        let canonical = fs::canonicalize(&candidate).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                ServerError::Session(format!("path not found inside jail: '{rel}'"))
            } else {
                ServerError::Security(format!("failed to resolve '{rel}': {e}"))
            }
        })?;
        if !canonical.starts_with(&self.root) {
            return Err(ServerError::Security(format!(
                "symlink escape outside jail rejected for '{rel}'"
            )));
        }
        Ok(canonical)
    }

    /// Resolves a writable file path inside this jail (target file need not exist yet), verifying
    /// that every existing ancestor and target stays strictly within `self.root` (no symlink escape).
    pub fn resolve_for_write(&self, rel: &str) -> Result<PathBuf, ServerError> {
        let parts = Self::validate_rel_components(rel)?;
        let mut current = self.root.clone();
        for (idx, part) in parts.iter().enumerate() {
            current.push(part);
            let is_last = idx + 1 == parts.len();
            match fs::symlink_metadata(&current) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        // Resolve target symlink if possible; always reject escapes or dangling symlinks.
                        let canonical = fs::canonicalize(&current).map_err(|_| {
                            ServerError::Security(format!(
                                "dangling or escaping symlink rejected in write path '{rel}'"
                            ))
                        })?;
                        if !canonical.starts_with(&self.root) {
                            return Err(ServerError::Security(format!(
                                "symlink escape rejected in write path '{rel}'"
                            )));
                        }
                    } else if !is_last {
                        let canonical = fs::canonicalize(&current).map_err(|e| {
                            ServerError::Security(format!(
                                "failed to verify parent of '{rel}': {e}"
                            ))
                        })?;
                        if !canonical.starts_with(&self.root) {
                            return Err(ServerError::Security(format!(
                                "parent path escapes jail for '{rel}'"
                            )));
                        }
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    // Remaining components do not exist yet; current prefix is already verified.
                }
                Err(e) => {
                    return Err(ServerError::Security(format!(
                        "failed to inspect write path '{rel}': {e}"
                    )));
                }
            }
        }
        Ok(current)
    }

    /// Recursively lists regular files inside this jail up to `max_depth`, skipping escaping symlinks.
    pub fn list_files(&self, max_depth: usize) -> Result<Vec<JailedFileEntry>, ServerError> {
        let mut entries = Vec::new();
        self.walk_dir(&self.root, "", 0, max_depth, &mut entries)?;
        entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        Ok(entries)
    }

    fn walk_dir(
        &self,
        dir: &Path,
        prefix: &str,
        depth: usize,
        max_depth: usize,
        out: &mut Vec<JailedFileEntry>,
    ) -> Result<(), ServerError> {
        if depth > max_depth {
            return Ok(());
        }
        let read_dir = fs::read_dir(dir)?;
        for entry_res in read_dir {
            let Ok(entry) = entry_res else {
                continue;
            };
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            let Ok(canonical) = fs::canonicalize(&path) else {
                continue;
            };
            // Silently ignore any symlink pointing outside the jail root.
            if !canonical.starts_with(&self.root) {
                continue;
            }
            let Ok(meta) = fs::metadata(&canonical) else {
                continue;
            };
            let rel_path = if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix}/{name}")
            };
            if meta.is_dir() {
                self.walk_dir(&canonical, &rel_path, depth + 1, max_depth, out)?;
            } else if meta.is_file() {
                out.push(JailedFileEntry {
                    rel_path,
                    name: name.to_string(),
                    size_bytes: meta.len(),
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairing_token_is_single_use_and_session_token_works() {
        let mut auth = PairingAuth::new().unwrap();
        let pairing = auth.pairing_token().unwrap().to_string();
        assert_eq!(pairing.len(), 22); // 128-bit base64url without padding

        // Wrong token fails.
        assert!(auth.authenticate("wrong_token").is_err());

        // First use of one-time pairing token succeeds and issues an ephemeral session token.
        let session = match auth.authenticate(&pairing).unwrap() {
            AuthGrant::Paired { session_token } => session_token,
            other => panic!("expected Paired, got {other:?}"),
        };
        assert_ne!(session, pairing);
        assert!(auth.pairing_token().is_none());

        // Reuse of the consumed one-time pairing token MUST fail.
        assert!(auth.authenticate(&pairing).is_err());

        // Active ephemeral session token succeeds.
        assert_eq!(
            auth.authenticate(&session).unwrap(),
            AuthGrant::Resumed {
                session_token: session.clone()
            }
        );

        // Rotating pairing token on disconnect generates a new distinct pairing token.
        let rotated = auth.rotate_pairing_on_disconnect().unwrap();
        assert_ne!(rotated, pairing);
        assert!(auth.authenticate(&pairing).is_err());

        // Full reset invalidates old session token too.
        let reset_tok = auth.reset().unwrap();
        assert!(auth.authenticate(&session).is_err());
        assert!(auth.authenticate(&reset_tok).is_ok());
    }

    #[test]
    fn host_header_blocks_dns_rebinding_by_default() {
        assert!(validate_host_header(Some("127.0.0.1:17890"), 17890, false));
        assert!(validate_host_header(Some("localhost:17890"), 17890, false));
        assert!(validate_host_header(Some("LOCALHOST:17890"), 17890, false));
        assert!(validate_host_header(Some("[::1]:17890"), 17890, false));

        // Wrong port, missing header, attacker domains, LAN IPs rejected when allow_lan=false.
        assert!(!validate_host_header(None, 17890, false));
        assert!(!validate_host_header(Some("127.0.0.1:9999"), 17890, false));
        assert!(!validate_host_header(Some("evil.com:17890"), 17890, false));
        assert!(!validate_host_header(
            Some("127.0.0.1.evil.com:17890"),
            17890,
            false
        ));
        assert!(!validate_host_header(
            Some("192.168.1.50:17890"),
            17890,
            false
        ));
        // Explicitly allowed when allow_lan=true with matching port.
        assert!(validate_host_header(
            Some("192.168.1.50:17890"),
            17890,
            true
        ));
    }

    #[test]
    fn origin_allowlist_enforces_strict_cswsh_protection() {
        let extra = vec![String::from("https://play.wasmulator.example")];
        assert!(validate_origin_header(
            Some("http://localhost:17890"),
            17890,
            &extra
        ));
        assert!(validate_origin_header(
            Some("http://127.0.0.1:17890"),
            17890,
            &extra
        ));
        assert!(validate_origin_header(
            Some("http://localhost:5173"),
            17890,
            &extra
        ));
        assert!(validate_origin_header(
            Some("http://127.0.0.1:5173"),
            17890,
            &extra
        ));
        assert!(validate_origin_header(
            Some("https://wasmulator.github.io"),
            17890,
            &extra
        ));
        assert!(validate_origin_header(
            Some("https://preview.wasmulator.pages.dev"),
            17890,
            &extra
        ));
        assert!(validate_origin_header(
            Some("https://play.wasmulator.example"),
            17890,
            &extra
        ));

        // Reject missing, null, wrong scheme, evil suffix spoof, path smuggling, disallowed origin.
        assert!(!validate_origin_header(None, 17890, &extra));
        assert!(!validate_origin_header(Some("null"), 17890, &extra));
        assert!(!validate_origin_header(
            Some("http://wasmulator.github.io"),
            17890,
            &extra
        ));
        assert!(!validate_origin_header(
            Some("https://evilgithub.io"),
            17890,
            &extra
        ));
        assert!(!validate_origin_header(
            Some("https://github.io.evil.com"),
            17890,
            &extra
        ));
        assert!(!validate_origin_header(
            Some("https://attacker.example"),
            17890,
            &extra
        ));
        assert!(!validate_origin_header(
            Some("http://localhost:17890/evil"),
            17890,
            &extra
        ));
    }

    #[test]
    fn jailed_dir_blocks_traversal_absolute_nul_and_symlink_escape() {
        let base = std::env::temp_dir().join(format!(
            "wasmulator_jail_test_{}_{}",
            std::process::id(),
            generate_token_128().unwrap()
        ));
        let jail_root = base.join("roms");
        let outside_dir = base.join("secret");
        fs::create_dir_all(&jail_root).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        let inside_file = jail_root.join("ok.bin");
        fs::write(&inside_file, b"inside").unwrap();
        let outside_file = outside_dir.join("outside.txt");
        fs::write(&outside_file, b"secret").unwrap();

        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside_file, jail_root.join("escape_link.bin")).unwrap();

        let jail = JailedDir::new(&jail_root).unwrap();

        // Valid relative file succeeds.
        assert_eq!(
            jail.resolve_existing("ok.bin").unwrap(),
            fs::canonicalize(&inside_file).unwrap()
        );

        // Traversal, absolute paths, backslash, NUL, drive letter all fail.
        assert!(jail.resolve_existing("../secret/outside.txt").is_err());
        assert!(jail
            .resolve_existing("sub/../../secret/outside.txt")
            .is_err());
        assert!(jail.resolve_existing("/etc/passwd").is_err());
        assert!(jail.resolve_existing("ok.bin\0.txt").is_err());
        assert!(jail.resolve_existing("C:ok.bin").is_err());
        assert!(jail.resolve_existing("a\\b").is_err());

        // Symlink escape MUST fail on read, write, AND be skipped by list_files.
        #[cfg(unix)]
        {
            assert!(jail.resolve_existing("escape_link.bin").is_err());
            assert!(jail.resolve_for_write("escape_link.bin").is_err());
            let listed = jail.list_files(4).unwrap();
            assert_eq!(listed.len(), 1);
            assert_eq!(listed[0].rel_path, "ok.bin");
        }

        let _ = fs::remove_dir_all(&base);
    }
}
