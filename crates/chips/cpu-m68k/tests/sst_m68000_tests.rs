// SPDX-License-Identifier: MIT
//! Tier 1 hardware QA harness for `SingleStepTests/m68000` `.json.bin`, `.json`, and `.json.gz`
//! test vectors.
//!
//! Auto-discovers vector directories in priority order:
//! 1. `WASMULATOR_M68K_SST_DIR` environment variable
//! 2. `local/test-suites/single-step-m68000` (including nested `v1/`)
//! 3. `local/test-suites/x68k/single-step-m68000` (including nested `v1/`)
//!
//! Skips cleanly when the external suite is not cached on fresh clones, while always
//! self-testing the JSON, gzip, and `.json.bin` (`0x1A3F5D71`) decoders and vector runner
//! on embedded synthetic vectors.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use wasmulator_cpu_m68k::{BusM68k, CpuM68k};

const SST_BIN_FILE_MAGIC: u32 = 0x1A3F_5D71;
const SST_BIN_TEST_MAGIC: u32 = 0xABC1_2367;
const SST_BIN_NAME_MAGIC: u32 = 0x89AB_CDEF;
const SST_BIN_STATE_MAGIC: u32 = 0x0123_4567;
const SST_BIN_TX_MAGIC: u32 = 0x4567_89AB;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SstBusAccess {
    is_write: bool,
    addr: u32,
    data: u16,
    uds: bool,
    lds: bool,
}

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
    has_addr_err: bool,
    /// Expected normal memory read/write transactions (excluding idle `'n'` and fault `'re'`/`'we'`).
    bus_accesses: Vec<SstBusAccess>,
}

struct SparseBus {
    mem: BTreeMap<u32, u8>,
    log: Vec<SstBusAccess>,
}

impl SparseBus {
    fn from_ram(ram: &[(u32, u8)]) -> Self {
        let mut mem = BTreeMap::new();
        for &(addr, val) in ram {
            mem.insert(addr & 0x00FF_FFFF, val);
        }
        Self {
            mem,
            log: Vec::new(),
        }
    }

    fn get(&self, addr: u32) -> u8 {
        self.mem.get(&(addr & 0x00FF_FFFF)).copied().unwrap_or(0)
    }
}

impl BusM68k for SparseBus {
    fn read8(&mut self, addr: u32) -> u8 {
        let a = addr & 0x00FF_FFFF;
        let val = self.get(a);
        let is_odd = (a & 1) != 0;
        self.log.push(SstBusAccess {
            is_write: false,
            addr: a & !1,
            data: if is_odd {
                u16::from(val)
            } else {
                u16::from(val) << 8
            },
            uds: !is_odd,
            lds: is_odd,
        });
        val
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let a = addr & 0x00FF_FFFF;
        let hi = self.get(a);
        let lo = self.get(a.wrapping_add(1));
        let val = u16::from_be_bytes([hi, lo]);
        self.log.push(SstBusAccess {
            is_write: false,
            addr: a,
            data: val,
            uds: true,
            lds: true,
        });
        val
    }

    fn write8(&mut self, addr: u32, val: u8) {
        let a = addr & 0x00FF_FFFF;
        self.mem.insert(a, val);
        let is_odd = (a & 1) != 0;
        self.log.push(SstBusAccess {
            is_write: true,
            addr: a & !1,
            data: if is_odd {
                u16::from(val)
            } else {
                u16::from(val) << 8
            },
            uds: !is_odd,
            lds: is_odd,
        });
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let a = addr & 0x00FF_FFFF;
        let [hi, lo] = val.to_be_bytes();
        self.mem.insert(a, hi);
        self.mem.insert(a.wrapping_add(1) & 0x00FF_FFFF, lo);
        self.log.push(SstBusAccess {
            is_write: true,
            addr: a,
            data: val,
            uds: true,
            lds: true,
        });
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

struct BinCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u8(&mut self) -> u8 {
        let v = *self.buf.get(self.pos).expect("truncated u8 in .json.bin");
        self.pos += 1;
        v
    }

    fn read_u16(&mut self) -> u16 {
        let bytes: [u8; 2] = self.buf[self.pos..self.pos + 2]
            .try_into()
            .expect("truncated u16 in .json.bin");
        self.pos += 2;
        u16::from_le_bytes(bytes)
    }

    fn read_u32(&mut self) -> u32 {
        let bytes: [u8; 4] = self.buf[self.pos..self.pos + 4]
            .try_into()
            .expect("truncated u32 in .json.bin");
        self.pos += 4;
        u32::from_le_bytes(bytes)
    }

    fn read_state(&mut self) -> SstCpuState {
        let start = self.pos;
        let block_size = self.read_u32() as usize;
        let magic = self.read_u32();
        assert_eq!(
            magic, SST_BIN_STATE_MAGIC,
            "invalid .json.bin state block magic 0x{magic:08X}"
        );

        let mut d = [0u32; 8];
        for slot in &mut d {
            *slot = self.read_u32();
        }
        let mut a = [0u32; 7];
        for slot in &mut a {
            *slot = self.read_u32();
        }
        let usp = self.read_u32();
        let ssp = self.read_u32();
        let sr = self.read_u32() as u16;
        // SingleStepTests/m68000 .json.bin stores the internal 68000 PC (4 bytes ahead of IRD).
        // Convert to CpuM68k's architectural instruction PC (address of prefetch[0]).
        let pc = self.read_u32().wrapping_sub(4);
        let prefetch = [self.read_u32() as u16, self.read_u32() as u16];

        let num_ram = self.read_u32() as usize;
        let mut ram = Vec::with_capacity(num_ram * 2);
        for _ in 0..num_ram {
            let addr = self.read_u32();
            let word = self.read_u16();
            let [hi, lo] = word.to_be_bytes();
            ram.push((addr, hi));
            ram.push((addr.wrapping_add(1), lo));
        }

        assert_eq!(
            self.pos,
            start + block_size,
            "state block length mismatch in .json.bin"
        );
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
}

/// Parse a `SingleStepTests/m68000` `.json.bin` (`0x1A3F5D71`) binary vector file.
fn parse_sst_bin(bytes: &[u8]) -> Vec<SstVector> {
    let mut cur = BinCursor::new(bytes);
    let magic = cur.read_u32();
    assert_eq!(
        magic, SST_BIN_FILE_MAGIC,
        "invalid .json.bin file magic 0x{magic:08X}"
    );
    let num_tests = cur.read_u32() as usize;
    let mut vectors = Vec::with_capacity(num_tests);

    for _ in 0..num_tests {
        let test_start = cur.pos;
        let test_size = cur.read_u32() as usize;
        let test_magic = cur.read_u32();
        assert_eq!(
            test_magic, SST_BIN_TEST_MAGIC,
            "invalid .json.bin test block magic 0x{test_magic:08X}"
        );

        // Name sub-block
        let name_start = cur.pos;
        let name_size = cur.read_u32() as usize;
        let name_magic = cur.read_u32();
        assert_eq!(
            name_magic, SST_BIN_NAME_MAGIC,
            "invalid .json.bin name block magic 0x{name_magic:08X}"
        );
        let str_len = cur.read_u32() as usize;
        let name = String::from_utf8_lossy(&cur.buf[cur.pos..cur.pos + str_len]).into_owned();
        cur.pos += str_len;
        assert_eq!(cur.pos, name_start + name_size, "name block size mismatch");

        // Initial and Final CPU state sub-blocks
        let initial = cur.read_state();
        let final_state = cur.read_state();

        // Transactions sub-block
        let tx_start = cur.pos;
        let tx_size = cur.read_u32() as usize;
        let tx_magic = cur.read_u32();
        assert_eq!(
            tx_magic, SST_BIN_TX_MAGIC,
            "invalid .json.bin transactions block magic 0x{tx_magic:08X}"
        );
        let total_cycles = cur.read_u32();
        let num_tx = cur.read_u32() as usize;
        let mut bus_accesses = Vec::with_capacity(num_tx);
        let mut has_addr_err = false;
        for _ in 0..num_tx {
            let kind = cur.read_u8();
            let _cycles = cur.read_u32();
            if kind == 0 {
                continue;
            }
            let _fc = cur.read_u32();
            let addr = cur.read_u32() & 0x00FF_FFFF;
            let data = cur.read_u32() as u16;
            let uds = cur.read_u32() != 0;
            let lds = cur.read_u32() != 0;
            match kind {
                1 => bus_accesses.push(SstBusAccess {
                    is_write: true,
                    addr,
                    data,
                    uds,
                    lds,
                }),
                2 => bus_accesses.push(SstBusAccess {
                    is_write: false,
                    addr,
                    data,
                    uds,
                    lds,
                }),
                4 | 5 => {
                    has_addr_err = true;
                }
                _ => {}
            }
        }
        assert_eq!(cur.pos, tx_start + tx_size, "tx block size mismatch");
        assert_eq!(cur.pos, test_start + test_size, "test block size mismatch");

        vectors.push(SstVector {
            name,
            initial,
            final_state,
            length: total_cycles,
            has_addr_err,
            bus_accesses,
        });
    }

    assert_eq!(cur.pos, bytes.len(), "trailing bytes in .json.bin");
    vectors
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
            has_addr_err: false,
            bus_accesses: Vec::new(),
        })
        .collect()
}

fn load_sst_file(path: &Path) -> Vec<SstVector> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if fname.ends_with(".json.bin") {
        parse_sst_bin(&raw)
    } else if fname.ends_with(".gz") {
        let decompressed =
            gunzip(&raw).unwrap_or_else(|e| panic!("failed decompressing {}: {e}", path.display()));
        parse_sst_json(&decompressed)
    } else {
        parse_sst_json(&raw)
    }
}

struct VectorOutcome {
    state_err: Option<String>,
    cycle_err: Option<String>,
    bus_err: Option<String>,
}

fn eval_sst_vector(vec: &SstVector) -> VectorOutcome {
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

    let cycles = cpu.step_without_trace(&mut bus);

    let exp = &vec.final_state;
    let mut state_err = None;
    if cpu.d != exp.d {
        state_err = Some(format!(
            "[{}] D mismatch: got {:08X?}, expected {:08X?}",
            vec.name, cpu.d, exp.d
        ));
    } else if cpu.a[..7] != exp.a[..7] {
        state_err = Some(format!(
            "[{}] A0..A6 mismatch: got {:08X?}, expected {:08X?}",
            vec.name,
            &cpu.a[..7],
            exp.a
        ));
    } else if cpu.usp() != exp.usp {
        state_err = Some(format!(
            "[{}] USP mismatch: got {:08X}, expected {:08X}",
            vec.name,
            cpu.usp(),
            exp.usp
        ));
    } else if cpu.ssp() != exp.ssp {
        state_err = Some(format!(
            "[{}] SSP mismatch: got {:08X}, expected {:08X}",
            vec.name,
            cpu.ssp(),
            exp.ssp
        ));
    } else if cpu.sr != exp.sr {
        state_err = Some(format!(
            "[{}] SR mismatch: got {:04X}, expected {:04X} (init SR={:04X})",
            vec.name, cpu.sr, exp.sr, vec.initial.sr
        ));
    } else if cpu.pc != exp.pc {
        state_err = Some(format!(
            "[{}] PC mismatch: got {:08X}, expected {:08X}",
            vec.name, cpu.pc, exp.pc
        ));
    } else if [cpu.ird, cpu.irc] != exp.prefetch {
        state_err = Some(format!(
            "[{}] prefetch mismatch: got {:04X?}, expected {:04X?}",
            vec.name,
            [cpu.ird, cpu.irc],
            exp.prefetch
        ));
    } else {
        for &(addr, expected_byte) in &exp.ram {
            let actual = bus.get(addr);
            if actual != expected_byte {
                state_err = Some(format!(
                    "[{}] RAM[{addr:06X}] mismatch: got {actual:02X}, expected {expected_byte:02X}",
                    vec.name
                ));
                break;
            }
        }
        if state_err.is_none() && !exp.ram.is_empty() {
            let mut exp_map = BTreeMap::new();
            for &(addr, val) in &exp.ram {
                exp_map.insert(addr & 0x00FF_FFFF, val);
            }
            for (&addr, &actual) in &bus.mem {
                let expected = exp_map.get(&addr).copied().unwrap_or(0);
                if actual != expected {
                    state_err = Some(format!(
                        "[{}] unexpected RAM[{addr:06X}] write: got {actual:02X}, expected {expected:02X}",
                        vec.name
                    ));
                    break;
                }
            }
        }
    }

    let cycle_err = if vec.length > 0 && cycles != vec.length {
        Some(format!(
            "[{}] cycle mismatch: got {cycles}, expected {}",
            vec.name, vec.length
        ))
    } else {
        None
    };

    let bus_err = if !vec.bus_accesses.is_empty() && bus.log != vec.bus_accesses {
        Some(format!(
            "[{}] bus transaction mismatch: got {} accesses, expected {}",
            vec.name,
            bus.log.len(),
            vec.bus_accesses.len()
        ))
    } else {
        None
    };

    VectorOutcome {
        state_err,
        cycle_err,
        bus_err,
    }
}

fn run_sst_vector(vec: &SstVector, check_cycles: bool) -> Result<(), String> {
    let outcome = eval_sst_vector(vec);
    if let Some(err) = outcome.state_err {
        return Err(err);
    }
    if check_cycles {
        if let Some(err) = outcome.cycle_err {
            return Err(err);
        }
    }
    if let Some(err) = outcome.bus_err {
        return Err(err);
    }
    Ok(())
}

fn is_sst_vector_file(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        n.ends_with(".json.bin") || n.ends_with(".json") || n.ends_with(".json.gz")
    })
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
                "WASMULATOR_M68K_SST_DIR is set to '{}' but contains no *.json.bin, *.json, or *.json.gz files",
                candidate.display()
            );
        }
    }

    for rel in [
        "local/test-suites/single-step-m68000",
        "local/test-suites/x68k/single-step-m68000",
    ] {
        for ancestor in manifest_dir.ancestors() {
            let local_root = ancestor.join(rel);
            if let Some(found) = resolve_sst_dir_inside(&local_root) {
                return Some(found);
            }
        }
    }
    None
}

/// Helper to build a valid RFC 1952 gzip buffer using uncompressed deflate blocks for self-test.
fn wrap_gzip_stored(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF];
    let len = payload.len() as u16;
    let nlen = !len;
    out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&nlen.to_le_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out
}

/// Helper to encode a synthetic `SingleStepTests/m68000` `.json.bin` state sub-block.
fn encode_sst_bin_state(state: &SstCpuState, words: &[(u32, u16)]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&SST_BIN_STATE_MAGIC.to_le_bytes());
    for v in state.d {
        body.extend_from_slice(&v.to_le_bytes());
    }
    for v in state.a {
        body.extend_from_slice(&v.to_le_bytes());
    }
    body.extend_from_slice(&state.usp.to_le_bytes());
    body.extend_from_slice(&state.ssp.to_le_bytes());
    body.extend_from_slice(&u32::from(state.sr).to_le_bytes());
    // .json.bin stores internal PC = inst_pc + 4.
    body.extend_from_slice(&state.pc.wrapping_add(4).to_le_bytes());
    body.extend_from_slice(&u32::from(state.prefetch[0]).to_le_bytes());
    body.extend_from_slice(&u32::from(state.prefetch[1]).to_le_bytes());
    body.extend_from_slice(&(words.len() as u32).to_le_bytes());
    for &(addr, w) in words {
        body.extend_from_slice(&addr.to_le_bytes());
        body.extend_from_slice(&w.to_le_bytes());
    }

    let total_size = (4 + body.len()) as u32;
    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(&total_size.to_le_bytes());
    out.extend_from_slice(&body);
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
fn sst_harness_self_test_json_bin() {
    // Synthetic SingleStepTests/m68000 .json.bin (0x1A3F5D71) payload for NOP (0x4E71).
    let init = SstCpuState {
        d: [1, 2, 3, 4, 5, 6, 7, 8],
        a: [0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70],
        usp: 0x0000_4000,
        ssp: 0x0000_8000,
        sr: 0xA705, // T=1 preserved without Trace firing in single-step mode
        pc: 0x0000_1000,
        prefetch: [0x4E71, 0x7001],
        ram: Vec::new(),
    };
    let fin = SstCpuState {
        pc: 0x0000_1002,
        prefetch: [0x7001, 0x1234],
        ..init.clone()
    };
    let words = [(0x1000, 0x4E71), (0x1002, 0x7001), (0x1004, 0x1234)];

    // Name block
    let name_bytes = b"000 NOP 4e71";
    let name_size = (12 + name_bytes.len()) as u32;
    let mut name_blk = Vec::new();
    name_blk.extend_from_slice(&name_size.to_le_bytes());
    name_blk.extend_from_slice(&SST_BIN_NAME_MAGIC.to_le_bytes());
    name_blk.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
    name_blk.extend_from_slice(name_bytes);

    let init_blk = encode_sst_bin_state(&init, &words);
    let fin_blk = encode_sst_bin_state(&fin, &words);

    // Transactions block: 1 read of 0x1234 at 0x1004 (4 cycles).
    let mut tx_body = Vec::new();
    tx_body.extend_from_slice(&SST_BIN_TX_MAGIC.to_le_bytes());
    tx_body.extend_from_slice(&4u32.to_le_bytes()); // total_cycles
    tx_body.extend_from_slice(&1u32.to_le_bytes()); // num_tx
    tx_body.push(2u8); // read
    tx_body.extend_from_slice(&4u32.to_le_bytes()); // cycles
    tx_body.extend_from_slice(&6u32.to_le_bytes()); // FC = supervisor program
    tx_body.extend_from_slice(&0x0000_1004u32.to_le_bytes()); // addr
    tx_body.extend_from_slice(&0x0000_1234u32.to_le_bytes()); // data
    tx_body.extend_from_slice(&1u32.to_le_bytes()); // UDS
    tx_body.extend_from_slice(&1u32.to_le_bytes()); // LDS
    let tx_size = (4 + tx_body.len()) as u32;
    let mut tx_blk = Vec::new();
    tx_blk.extend_from_slice(&tx_size.to_le_bytes());
    tx_blk.extend_from_slice(&tx_body);

    let test_size = (8 + name_blk.len() + init_blk.len() + fin_blk.len() + tx_blk.len()) as u32;
    let mut file = Vec::new();
    file.extend_from_slice(&SST_BIN_FILE_MAGIC.to_le_bytes());
    file.extend_from_slice(&1u32.to_le_bytes());
    file.extend_from_slice(&test_size.to_le_bytes());
    file.extend_from_slice(&SST_BIN_TEST_MAGIC.to_le_bytes());
    file.extend_from_slice(&name_blk);
    file.extend_from_slice(&init_blk);
    file.extend_from_slice(&fin_blk);
    file.extend_from_slice(&tx_blk);

    let vectors = parse_sst_bin(&file);
    assert_eq!(vectors.len(), 1);
    assert_eq!(vectors[0].name, "000 NOP 4e71");
    let outcome = eval_sst_vector(&vectors[0]);
    assert!(outcome.state_err.is_none(), "{:?}", outcome.state_err);
    assert!(outcome.cycle_err.is_none(), "{:?}", outcome.cycle_err);
    assert!(outcome.bus_err.is_none(), "{:?}", outcome.bus_err);
}

#[test]
fn single_step_tests_m68000_suite() {
    let Some(dir) = discover_sst_dir() else {
        eprintln!(
            "[sst_m68000_tests] SingleStepTests/m68000 not cached \
             (set WASMULATOR_M68K_SST_DIR or populate local/test-suites/{{x68k/}}single-step-m68000); skipping."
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
    let report_all = env::var("WASMULATOR_M68K_SST_REPORT")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let mut total_files = 0usize;
    let mut passed_files = 0usize;
    let mut total_vectors = 0usize;
    let mut passed_state = 0usize;
    let mut passed_cycles = 0usize;
    let mut passed_bus = 0usize;
    let mut first_failure: Option<String> = None;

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
        let mut file_state_fail = 0usize;
        let mut file_cycle_fail = 0usize;
        let mut file_bus_fail = 0usize;
        let mut file_nonae_state_fail = 0usize;
        let mut file_nonae_cycle_fail = 0usize;
        let mut file_bus_ok = 0usize;
        let mut sample_state_err: Option<String> = None;
        let mut sample_cycle_err: Option<String> = None;
        let mut sample_bus_err: Option<String> = None;
        let mut sample_nonae_err: Option<String> = None;

        for v in &vectors {
            let outcome = eval_sst_vector(v);
            if let Some(err) = outcome.state_err {
                file_state_fail += 1;
                if !v.has_addr_err {
                    file_nonae_state_fail += 1;
                    if sample_nonae_err.is_none() {
                        sample_nonae_err = Some(format!("state: {err}"));
                    }
                }
                if sample_state_err.is_none() {
                    sample_state_err = Some(err);
                }
            } else {
                passed_state += 1;
            }
            if let Some(err) = outcome.cycle_err {
                file_cycle_fail += 1;
                if !v.has_addr_err {
                    file_nonae_cycle_fail += 1;
                    if sample_nonae_err.is_none() {
                        sample_nonae_err = Some(format!("cycle: {err}"));
                    }
                }
                if sample_cycle_err.is_none() {
                    sample_cycle_err = Some(err);
                }
            } else {
                passed_cycles += 1;
            }
            if let Some(err) = outcome.bus_err {
                file_bus_fail += 1;
                if sample_bus_err.is_none() {
                    sample_bus_err = Some(err);
                }
            } else {
                file_bus_ok += 1;
                passed_bus += 1;
            }
            if !report_all && (file_state_fail > 0 || file_cycle_fail > 0 || file_bus_fail > 0) {
                let msg = sample_state_err
                    .or(sample_cycle_err)
                    .or(sample_bus_err)
                    .unwrap_or_else(|| "mismatch".to_string());
                panic!("file {name}: {msg}");
            }
        }

        total_files += 1;
        total_vectors += vectors.len();
        if file_state_fail == 0 && file_cycle_fail == 0 && file_bus_fail == 0 {
            passed_files += 1;
        } else if first_failure.is_none() {
            let msg = sample_state_err
                .as_deref()
                .or(sample_cycle_err.as_deref())
                .or(sample_bus_err.as_deref())
                .unwrap_or("mismatch");
            first_failure = Some(format!("file {name}: {msg}"));
        }

        if report_all && (file_state_fail > 0 || file_cycle_fail > 0 || file_bus_ok < vectors.len())
        {
            eprintln!(
                "  {name:<26} st={file_state_fail:4} cy={file_cycle_fail:4} | nonAE(st={file_nonae_state_fail:4} cy={file_nonae_cycle_fail:4}) | bus={file_bus_ok:4}/{:<4}",
                vectors.len()
            );
            if let Some(ref e) = sample_nonae_err {
                eprintln!("    NON-AE: {e}");
            } else if let Some(ref e) = sample_state_err {
                eprintln!("    AE-st:  {e}");
            }
        }
    }

    eprintln!(
        "[sst_m68000_tests] SUMMARY: {passed_files}/{total_files} suites PASS | \
         state {passed_state}/{total_vectors} | cycles {passed_cycles}/{total_vectors} | \
         bus_exact {passed_bus}/{total_vectors} | dir={}",
        dir.display()
    );

    if let Some(err) = first_failure {
        panic!("SingleStepTests/m68000 failures ({passed_files}/{total_files} suites passed); first: {err}");
    }
}
