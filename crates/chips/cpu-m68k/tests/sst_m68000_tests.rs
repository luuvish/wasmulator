// SPDX-License-Identifier: MIT
//! Tier 1 hardware QA harness for `SingleStepTests/m68000` JSON and `.json.gz` test vectors.
//!
//! Discovers vector files via `WASMULATOR_M68K_SST_DIR` or the local repo cache
//! `local/test-suites/single-step-m68000` (including nested `v1/` directories).
//! Skips cleanly when the external suite is not cached on fresh clones, while always
//! self-testing the JSON/gzip parser and vector runner on embedded synthetic vectors.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use wasmulator_cpu_m68k::{BusM68k, CpuM68k};

#[derive(Clone, Debug)]
struct SstCpuState {
    d: [u32; 8],
    a: [u32; 7],
    usp: u32,
    ssp: u32,
    sr: u16,
    pc: u32,
    prefetch: [u16; 2],
    ram: Vec<(u32, u8)>,
}

#[derive(Clone, Debug)]
struct SstVector {
    name: String,
    initial: SstCpuState,
    final_state: SstCpuState,
    length: u32,
}

struct SparseBus {
    mem: BTreeMap<u32, u8>,
}

impl SparseBus {
    fn from_ram(ram: &[(u32, u8)]) -> Self {
        let mut mem = BTreeMap::new();
        for &(addr, val) in ram {
            mem.insert(addr & 0x00FF_FFFF, val);
        }
        Self { mem }
    }

    fn get(&self, addr: u32) -> u8 {
        self.mem.get(&(addr & 0x00FF_FFFF)).copied().unwrap_or(0)
    }
}

impl BusM68k for SparseBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.get(addr)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let hi = self.get(addr);
        let lo = self.get(addr.wrapping_add(1));
        u16::from_be_bytes([hi, lo])
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.mem.insert(addr & 0x00FF_FFFF, val);
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let [hi, lo] = val.to_be_bytes();
        self.mem.insert(addr & 0x00FF_FFFF, hi);
        self.mem.insert(addr.wrapping_add(1) & 0x00FF_FFFF, lo);
    }

    fn peek8(&self, addr: u32) -> u8 {
        self.get(addr)
    }
}

/// Pure-Rust RFC 1952 Gzip decoder backed by pre-vetted `miniz_oxide`.
fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.len() < 18 || data[0] != 0x1F || data[1] != 0x8B || data[2] != 8 {
        return Err("invalid gzip header".to_string());
    }
    let flg = data[3];
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        if pos + 2 > data.len() {
            return Err("truncated gzip FEXTRA length".to_string());
        }
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2 + xlen;
    }
    if (flg & 0x08) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x10) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x02) != 0 {
        pos += 2;
    }
    if pos + 8 > data.len() {
        return Err("truncated gzip stream".to_string());
    }
    let deflate_slice = &data[pos..data.len() - 8];
    miniz_oxide::inflate::decompress_to_vec(deflate_slice)
        .map_err(|e| format!("gzip inflate error: {e:?}"))
}

fn parse_u32_field(obj: &Value, key: &str) -> u32 {
    obj.get(key)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("missing numeric field '{key}' in SST vector")) as u32
}

fn parse_state(obj: &Value) -> SstCpuState {
    let mut d = [0u32; 8];
    for (i, slot) in d.iter_mut().enumerate() {
        *slot = parse_u32_field(obj, &format!("d{i}"));
    }
    let mut a = [0u32; 7];
    for (i, slot) in a.iter_mut().enumerate() {
        *slot = parse_u32_field(obj, &format!("a{i}"));
    }
    let usp = parse_u32_field(obj, "usp");
    let ssp = parse_u32_field(obj, "ssp");
    let sr = parse_u32_field(obj, "sr") as u16;
    let pc = parse_u32_field(obj, "pc");

    let pf = obj
        .get("prefetch")
        .and_then(Value::as_array)
        .expect("missing prefetch array");
    let prefetch = [
        pf[0].as_u64().expect("prefetch[0]") as u16,
        pf[1].as_u64().expect("prefetch[1]") as u16,
    ];

    let mut ram = Vec::new();
    if let Some(entries) = obj.get("ram").and_then(Value::as_array) {
        for pair in entries {
            if let Some(arr) = pair.as_array() {
                if arr.len() >= 2 {
                    let addr = arr[0].as_u64().unwrap_or(0) as u32;
                    let val = arr[1].as_u64().unwrap_or(0) as u8;
                    ram.push((addr, val));
                }
            }
        }
    }

    SstCpuState {
        d,
        a,
        usp,
        ssp,
        sr,
        pc,
        prefetch,
        ram,
    }
}

fn parse_sst_json(bytes: &[u8]) -> Vec<SstVector> {
    let root: Value = serde_json::from_slice(bytes).expect("valid SST JSON");
    let items = root.as_array().expect("SST JSON root must be an array");
    items
        .iter()
        .map(|item| SstVector {
            name: item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("<unnamed>")
                .to_string(),
            initial: parse_state(item.get("initial").expect("missing initial")),
            final_state: parse_state(item.get("final").expect("missing final")),
            length: item.get("length").and_then(Value::as_u64).unwrap_or(0) as u32,
        })
        .collect()
}

fn load_sst_file(path: &Path) -> Vec<SstVector> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let is_gz = path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".gz"));
    if is_gz {
        let decompressed =
            gunzip(&raw).unwrap_or_else(|e| panic!("failed decompressing {}: {e}", path.display()));
        parse_sst_json(&decompressed)
    } else {
        parse_sst_json(&raw)
    }
}

fn run_sst_vector(vec: &SstVector, check_cycles: bool) -> Result<(), String> {
    let mut bus = SparseBus::from_ram(&vec.initial.ram);
    let mut cpu = CpuM68k::new();
    cpu.d = vec.initial.d;
    cpu.a[..7].copy_from_slice(&vec.initial.a);
    cpu.sr = vec.initial.sr;
    cpu.usp = vec.initial.usp;
    cpu.ssp = vec.initial.ssp;
    cpu.a[7] = if cpu.in_supervisor() {
        vec.initial.ssp
    } else {
        vec.initial.usp
    };
    cpu.pc = vec.initial.pc;
    cpu.ird = vec.initial.prefetch[0];
    cpu.irc = vec.initial.prefetch[1];

    let cycles = cpu.step(&mut bus);

    let exp = &vec.final_state;
    if cpu.d != exp.d {
        return Err(format!(
            "[{}] D mismatch: got {:08X?}, expected {:08X?}",
            vec.name, cpu.d, exp.d
        ));
    }
    if cpu.a[..7] != exp.a[..7] {
        return Err(format!(
            "[{}] A0..A6 mismatch: got {:08X?}, expected {:08X?}",
            vec.name,
            &cpu.a[..7],
            exp.a
        ));
    }
    if cpu.usp() != exp.usp {
        return Err(format!(
            "[{}] USP mismatch: got {:08X}, expected {:08X}",
            vec.name,
            cpu.usp(),
            exp.usp
        ));
    }
    if cpu.ssp() != exp.ssp {
        return Err(format!(
            "[{}] SSP mismatch: got {:08X}, expected {:08X}",
            vec.name,
            cpu.ssp(),
            exp.ssp
        ));
    }
    if cpu.sr != exp.sr {
        return Err(format!(
            "[{}] SR mismatch: got {:04X}, expected {:04X}",
            vec.name, cpu.sr, exp.sr
        ));
    }
    if cpu.pc != exp.pc {
        return Err(format!(
            "[{}] PC mismatch: got {:08X}, expected {:08X}",
            vec.name, cpu.pc, exp.pc
        ));
    }
    if [cpu.ird, cpu.irc] != exp.prefetch {
        return Err(format!(
            "[{}] prefetch mismatch: got {:04X?}, expected {:04X?}",
            vec.name,
            [cpu.ird, cpu.irc],
            exp.prefetch
        ));
    }
    for &(addr, expected_byte) in &exp.ram {
        let actual = bus.get(addr);
        if actual != expected_byte {
            return Err(format!(
                "[{}] RAM[{addr:06X}] mismatch: got {actual:02X}, expected {expected_byte:02X}",
                vec.name
            ));
        }
    }
    if check_cycles && vec.length > 0 && cycles != vec.length {
        return Err(format!(
            "[{}] cycle mismatch: got {cycles}, expected {}",
            vec.name, vec.length
        ));
    }
    Ok(())
}

fn is_sst_vector_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".json") || n.ends_with(".json.gz"))
}

fn has_sst_files(dir: &Path) -> bool {
    fs::read_dir(dir)
        .ok()
        .map(|rd| {
            rd.filter_map(Result::ok)
                .any(|e| is_sst_vector_file(&e.path()))
        })
        .unwrap_or(false)
}

fn resolve_sst_dir_inside(root: &Path) -> Option<PathBuf> {
    if !root.is_dir() {
        return None;
    }
    if has_sst_files(root) {
        return Some(root.to_path_buf());
    }
    let v1 = root.join("v1");
    if has_sst_files(&v1) {
        return Some(v1);
    }
    if let Ok(entries) = fs::read_dir(root) {
        let mut subdirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        for sub in subdirs {
            if has_sst_files(&sub) {
                return Some(sub);
            }
            let sub_v1 = sub.join("v1");
            if has_sst_files(&sub_v1) {
                return Some(sub_v1);
            }
        }
    }
    None
}

fn discover_sst_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Ok(val) = env::var("WASMULATOR_M68K_SST_DIR") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if let Some(found) = resolve_sst_dir_inside(&candidate) {
                return Some(found);
            }
            if candidate.is_relative() {
                for ancestor in manifest_dir.ancestors() {
                    if let Some(found) = resolve_sst_dir_inside(&ancestor.join(&candidate)) {
                        return Some(found);
                    }
                }
            }
            panic!(
                "WASMULATOR_M68K_SST_DIR is set to '{}' but contains no *.json or *.json.gz files",
                candidate.display()
            );
        }
    }

    for ancestor in manifest_dir.ancestors() {
        let local_root = ancestor.join("local/test-suites/single-step-m68000");
        if let Some(found) = resolve_sst_dir_inside(&local_root) {
            return Some(found);
        }
    }
    None
}

/// Helper to build a valid RFC 1952 gzip buffer using uncompressed deflate blocks for self-test.
fn wrap_gzip_stored(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF];
    // Single final stored deflate block (requires payload.len() <= 65535).
    let len = payload.len() as u16;
    let nlen = !len;
    out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&nlen.to_le_bytes());
    out.extend_from_slice(payload);
    // Trailer: placeholder CRC32 + ISIZE (gunzip only strips the 8-byte trailer).
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out
}

#[test]
fn sst_harness_self_test_json_and_gzip() {
    // Embedded SingleStepTests/m68000-format JSON covering ADD.W D1, D0 (0xD041) and MOVEQ #-1, D2 (0x74FF).
    let json = br#"[
        {
            "name": "d041 [ADD.W D1,D0] synthetic",
            "initial": {
                "d0": 32767, "d1": 1, "d2": 0, "d3": 0, "d4": 0, "d5": 0, "d6": 0, "d7": 0,
                "a0": 0, "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "a6": 0,
                "usp": 4096, "ssp": 8192, "sr": 9984, "pc": 4096,
                "prefetch": [53313, 20081],
                "ram": [[4100, 78], [4101, 113]]
            },
            "final": {
                "d0": 32768, "d1": 1, "d2": 0, "d3": 0, "d4": 0, "d5": 0, "d6": 0, "d7": 0,
                "a0": 0, "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "a6": 0,
                "usp": 4096, "ssp": 8192, "sr": 9994, "pc": 4098,
                "prefetch": [20081, 20081],
                "ram": [[4100, 78], [4101, 113]]
            },
            "length": 4
        },
        {
            "name": "74ff [MOVEQ #-1,D2] synthetic",
            "initial": {
                "d0": 0, "d1": 0, "d2": 1234, "d3": 0, "d4": 0, "d5": 0, "d6": 0, "d7": 0,
                "a0": 0, "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "a6": 0,
                "usp": 4096, "ssp": 8192, "sr": 9984, "pc": 4096,
                "prefetch": [29951, 20081],
                "ram": [[4100, 78], [4101, 113]]
            },
            "final": {
                "d0": 0, "d1": 0, "d2": 4294967295, "d3": 0, "d4": 0, "d5": 0, "d6": 0, "d7": 0,
                "a0": 0, "a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "a6": 0,
                "usp": 4096, "ssp": 8192, "sr": 9992, "pc": 4098,
                "prefetch": [20081, 20081],
                "ram": [[4100, 78], [4101, 113]]
            },
            "length": 4
        }
    ]"#;

    let gz = wrap_gzip_stored(json);
    let unzipped = gunzip(&gz).expect("gunzip self-test");
    let vectors = parse_sst_json(&unzipped);
    assert_eq!(vectors.len(), 2);
    for v in &vectors {
        run_sst_vector(v, true).unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn single_step_tests_m68000_suite() {
    let Some(dir) = discover_sst_dir() else {
        eprintln!(
            "[sst_m68000_tests] SingleStepTests/m68000 not cached \
             (set WASMULATOR_M68K_SST_DIR or populate local/test-suites/single-step-m68000); skipping."
        );
        return;
    };

    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("read SST dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| is_sst_vector_file(p))
        .collect();
    files.sort();
    assert!(
        !files.is_empty(),
        "discovered SST dir {} contained zero vector files",
        dir.display()
    );

    let filter = env::var("WASMULATOR_M68K_SST_FILTER").ok();
    let mut total_files = 0usize;
    let mut total_vectors = 0usize;

    for file in files {
        let name = file
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if let Some(ref f) = filter {
            if !name.contains(f.as_str()) {
                continue;
            }
        }
        let vectors = load_sst_file(&file);
        for v in &vectors {
            run_sst_vector(v, true).unwrap_or_else(|e| panic!("file {name}: {e}"));
        }
        total_files += 1;
        total_vectors += vectors.len();
    }

    eprintln!(
        "[sst_m68000_tests] PASS: {total_vectors} vectors across {total_files} files in {}",
        dir.display()
    );
}
