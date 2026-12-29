// SPDX-License-Identifier: MIT
//! Tier 1 hardware QA harness for `SingleStepTests/r3000` (55 MIPS I instruction suites,
//! 55,000 single-step vectors).
//!
//! Discovers the `v1/*.json.bin` vector directory via `WASMULATOR_R3000_SST_DIR` or the
//! local repo cache `local/test-suites/single-step-r3000/**/v1`. Skips cleanly when the
//! external suite is not cached on fresh clones.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use wasmulator_cpu_mips_r3000a::{cop0, BusR3000a, CpuR3000a, DecodedBlockCache};

const ACTION_READ: u32 = 1;
const ACTION_WRITE: u32 = 2;
const ACTION_FETCH: u32 = 4;

#[derive(Clone, Debug)]
struct SstState {
    r: [u32; 32],
    hi: u32,
    lo: u32,
    epc: u32,
    tar: u32,
    cause: u32,
    pc: u32,
    branch_slot: bool,
    branch_take: bool,
    branch_target: u32,
    load_target: i32,
    load_val: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct SstCycle {
    actions: u32,
    sz: u32,
    addr: u32,
    val: u32,
}

#[derive(Clone, Debug)]
struct SstVector {
    name: String,
    opcode: u32,
    opcode_addr: u32,
    initial: SstState,
    final_state: SstState,
    cycles: Vec<SstCycle>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u32(&mut self) -> u32 {
        let b: [u8; 4] = self.buf[self.pos..self.pos + 4]
            .try_into()
            .expect("truncated u32 in .json.bin");
        self.pos += 4;
        u32::from_le_bytes(b)
    }

    fn read_i32(&mut self) -> i32 {
        self.read_u32() as i32
    }

    fn read_i64(&mut self) -> i64 {
        let b: [u8; 8] = self.buf[self.pos..self.pos + 8]
            .try_into()
            .expect("truncated i64 in .json.bin");
        self.pos += 8;
        i64::from_le_bytes(b)
    }

    fn read_pascal_51(&mut self) -> String {
        let slice = &self.buf[self.pos..self.pos + 51];
        self.pos += 51;
        let len = (slice[0] as usize).min(50);
        String::from_utf8_lossy(&slice[1..1 + len]).into_owned()
    }

    fn read_state(&mut self) -> SstState {
        let mut r = [0u32; 32];
        for reg in &mut r {
            *reg = self.read_u32();
        }
        let hi = self.read_u32();
        let lo = self.read_u32();
        let epc = self.read_u32();
        let tar = self.read_u32();
        let cause = self.read_u32();
        let pc = self.read_u32();
        let branch_target = self.read_u32();
        let branch_slot = self.read_u32() != 0;
        let branch_take = self.read_u32() != 0;
        let load_target = self.read_i32();
        let load_val = self.read_u32();
        SstState {
            r,
            hi,
            lo,
            epc,
            tar,
            cause,
            pc,
            branch_slot,
            branch_take,
            branch_target,
            load_target,
            load_val,
        }
    }

    fn read_cycles(&mut self) -> Vec<SstCycle> {
        let count = self.read_u32() as usize;
        let mut cycles = Vec::with_capacity(count);
        for _ in 0..count {
            let val = self.read_i64() as u32;
            let actions = self.read_u32();
            let addr = self.read_i64() as u32;
            let sz = self.read_u32();
            cycles.push(SstCycle {
                actions,
                sz,
                addr,
                val,
            });
        }
        cycles
    }
}

fn parse_bin_file(path: &Path) -> Vec<SstVector> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let mut cur = Cursor::new(&bytes);
    let num_tests = cur.read_i32();
    assert!(
        num_tests >= 0,
        "negative test count {num_tests} in {}",
        path.display()
    );
    let mut vectors = Vec::with_capacity(num_tests as usize);
    for _ in 0..num_tests {
        let name = cur.read_pascal_51();
        let opcode = cur.read_u32();
        let opcode_addr = cur.read_u32();
        let initial = cur.read_state();
        let final_state = cur.read_state();
        let cycles = cur.read_cycles();
        vectors.push(SstVector {
            name,
            opcode,
            opcode_addr,
            initial,
            final_state,
            cycles,
        });
    }
    assert_eq!(cur.pos, bytes.len(), "trailing bytes in {}", path.display());
    vectors
}

fn has_json_bin_files(dir: &Path) -> bool {
    fs::read_dir(dir)
        .ok()
        .map(|rd| {
            rd.filter_map(Result::ok).any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.ends_with(".json.bin"))
            })
        })
        .unwrap_or(false)
}

fn resolve_v1_inside(root: &Path) -> Option<PathBuf> {
    if !root.is_dir() {
        return None;
    }
    if has_json_bin_files(root) {
        return Some(root.to_path_buf());
    }
    let direct_v1 = root.join("v1");
    if has_json_bin_files(&direct_v1) {
        return Some(direct_v1);
    }
    if let Ok(entries) = fs::read_dir(root) {
        let mut subdirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        subdirs.sort();
        for sub in subdirs {
            let v1 = sub.join("v1");
            if has_json_bin_files(&v1) {
                return Some(v1);
            }
        }
    }
    None
}

fn discover_sst_v1_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Ok(val) = env::var("WASMULATOR_R3000_SST_DIR") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if let Some(found) = resolve_v1_inside(&candidate) {
                return Some(found);
            }
            if candidate.is_relative() {
                for ancestor in manifest_dir.ancestors() {
                    if let Some(found) = resolve_v1_inside(&ancestor.join(&candidate)) {
                        return Some(found);
                    }
                }
            }
            panic!(
                "WASMULATOR_R3000_SST_DIR is set to '{}' but contains no *.json.bin files",
                candidate.display()
            );
        }
    }

    for ancestor in manifest_dir.ancestors() {
        let local_root = ancestor.join("local/test-suites/single-step-r3000");
        if let Some(found) = resolve_v1_inside(&local_root) {
            return Some(found);
        }
    }
    None
}

#[inline]
fn mask_for_size(sz: u32) -> u32 {
    match sz {
        1 => 0x0000_00FF,
        2 => 0x0000_FFFF,
        4 => 0xFFFF_FFFF,
        _ => 0xFFFF_FFFF,
    }
}

/// Bus driven directly by a `SingleStepTests/r3000` vector's expected cycle transcript.
struct SstBus<'a> {
    opcode: u32,
    opcode_addr: u32,
    irq_line: bool,
    expected_cycles: &'a [SstCycle],
    read_cursor: usize,
    observed: Vec<SstCycle>,
    fast_page_hint: bool,
}

impl<'a> SstBus<'a> {
    fn new(vec: &'a SstVector, fast_page_hint: bool) -> Self {
        Self {
            opcode: vec.opcode,
            opcode_addr: vec.opcode_addr,
            irq_line: (vec.initial.cause & cop0::cause::IP2) != 0,
            expected_cycles: &vec.cycles,
            read_cursor: 0,
            observed: Vec::with_capacity(vec.cycles.len()),
            fast_page_hint,
        }
    }

    fn next_expected_read(&mut self, addr: u32, sz: u32) -> u32 {
        while self.read_cursor < self.expected_cycles.len() {
            let cyc = self.expected_cycles[self.read_cursor];
            self.read_cursor += 1;
            if cyc.actions == ACTION_READ {
                if cyc.addr == addr && cyc.sz == sz {
                    return cyc.val;
                }
                // Still return the cycle value so mismatches surface cleanly in cycle diff.
                return cyc.val;
            }
        }
        0
    }
}

impl BusR3000a for SstBus<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        let val = self.next_expected_read(addr, 1) as u8;
        self.observed.push(SstCycle {
            actions: ACTION_READ,
            sz: 1,
            addr,
            val: u32::from(val),
        });
        val
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let val = self.next_expected_read(addr, 2) as u16;
        self.observed.push(SstCycle {
            actions: ACTION_READ,
            sz: 2,
            addr,
            val: u32::from(val),
        });
        val
    }

    fn read32(&mut self, addr: u32) -> u32 {
        let val = self.next_expected_read(addr, 4);
        self.observed.push(SstCycle {
            actions: ACTION_READ,
            sz: 4,
            addr,
            val,
        });
        val
    }

    fn write8(&mut self, addr: u32, val: u8) {
        self.observed.push(SstCycle {
            actions: ACTION_WRITE,
            sz: 1,
            addr,
            val: u32::from(val),
        });
    }

    fn write16(&mut self, addr: u32, val: u16) {
        self.observed.push(SstCycle {
            actions: ACTION_WRITE,
            sz: 2,
            addr,
            val: u32::from(val),
        });
    }

    fn write32(&mut self, addr: u32, val: u32) {
        self.observed.push(SstCycle {
            actions: ACTION_WRITE,
            sz: 4,
            addr,
            val,
        });
    }

    fn peek32(&self, addr: u32) -> u32 {
        if addr == self.opcode_addr {
            self.opcode
        } else {
            0
        }
    }

    fn fetch32(&mut self, addr: u32) -> u32 {
        let val = if addr == self.opcode_addr {
            self.opcode
        } else {
            0
        };
        self.observed.push(SstCycle {
            actions: ACTION_FETCH,
            sz: 4,
            addr,
            val,
        });
        val
    }

    fn irq_pending(&self) -> bool {
        self.irq_line
    }

    fn has_pc_hook_in_page(&self, _page_vaddr: u32) -> bool {
        !self.fast_page_hint
    }
}

fn apply_initial_state(cpu: &mut CpuR3000a<DecodedBlockCache>, init: &SstState) {
    cpu.invalidate_all();
    let st = cpu.state_mut();
    st.reset();
    st.icache_enabled = false;
    st.gpr = init.r;
    st.gpr[0] = 0;
    st.hi = init.hi;
    st.lo = init.lo;
    st.cop0.sr = 0; // Kernel mode, BEV = 0 (vector 0x8000_0080), IEc = 0, IsC = 0
    st.cop0.epc = init.epc;
    st.cop0.jumpdest = init.tar;
    st.cop0.cause = init.cause;
    st.pc = init.pc;
    st.in_delay_slot = init.branch_slot;
    st.branch_taken = init.branch_take;
    st.next_pc = if init.branch_slot && init.branch_take {
        init.branch_target
    } else {
        init.pc.wrapping_add(4)
    };
    if init.load_target > 0 {
        st.load_delay_reg = init.load_target as u8;
        st.load_delay_val = init.load_val;
    } else {
        st.load_delay_reg = 0;
        st.load_delay_val = 0;
    }
}

fn check_vector_state(
    suite: &str,
    vec: &SstVector,
    cpu: &CpuR3000a<DecodedBlockCache>,
    observed_cycles: &[SstCycle],
    check_fetch_cycle: bool,
) -> Result<(), String> {
    let fin = &vec.final_state;
    let st = cpu.state();

    for i in 0..32 {
        if st.gpr[i] != fin.r[i] {
            return Err(format!(
                "{suite} {} (op={:#010x}): R{i} got {:#010x}, expected {:#010x}",
                vec.name, vec.opcode, st.gpr[i], fin.r[i]
            ));
        }
    }
    if st.hi != fin.hi {
        return Err(format!(
            "{suite} {} (op={:#010x}): HI got {:#010x}, expected {:#010x}",
            vec.name, vec.opcode, st.hi, fin.hi
        ));
    }
    if st.lo != fin.lo {
        return Err(format!(
            "{suite} {} (op={:#010x}): LO got {:#010x}, expected {:#010x}",
            vec.name, vec.opcode, st.lo, fin.lo
        ));
    }
    if st.pc != fin.pc {
        return Err(format!(
            "{suite} {} (op={:#010x}): PC got {:#010x}, expected {:#010x}",
            vec.name, vec.opcode, st.pc, fin.pc
        ));
    }
    if st.cop0.epc != fin.epc {
        return Err(format!(
            "{suite} {} (op={:#010x}): EPC got {:#010x}, expected {:#010x}",
            vec.name, vec.opcode, st.cop0.epc, fin.epc
        ));
    }
    if st.cop0.jumpdest != fin.tar {
        return Err(format!(
            "{suite} {} (op={:#010x}): TAR/JUMPDEST got {:#010x}, expected {:#010x}",
            vec.name, vec.opcode, st.cop0.jumpdest, fin.tar
        ));
    }
    if st.cop0.cause != fin.cause {
        return Err(format!(
            "{suite} {} (op={:#010x}): CAUSE got {:#010x}, expected {:#010x} (init CAUSE={:#010x})",
            vec.name, vec.opcode, st.cop0.cause, fin.cause, vec.initial.cause
        ));
    }
    if st.in_delay_slot != fin.branch_slot || st.branch_taken != fin.branch_take {
        return Err(format!(
            "{suite} {} (op={:#010x}): branch (slot={}, take={}), expected (slot={}, take={})",
            vec.name,
            vec.opcode,
            st.in_delay_slot,
            st.branch_taken,
            fin.branch_slot,
            fin.branch_take
        ));
    }
    let expected_next_pc = if fin.branch_slot && fin.branch_take {
        fin.branch_target
    } else {
        fin.pc.wrapping_add(4)
    };
    if st.next_pc != expected_next_pc {
        return Err(format!(
            "{suite} {} (op={:#010x}): next_pc got {:#010x}, expected {:#010x}",
            vec.name, vec.opcode, st.next_pc, expected_next_pc
        ));
    }

    // Load-delay slot: target == 0 in Ares is a dead load to $zero (hardwired 0),
    // which CpuR3000a discards immediately as (0, 0).
    let (exp_ld_reg, exp_ld_val) = if fin.load_target > 0 {
        (fin.load_target as u8, fin.load_val)
    } else {
        (0u8, 0u32)
    };
    if st.load_delay_reg != exp_ld_reg || st.load_delay_val != exp_ld_val {
        return Err(format!(
            "{suite} {} (op={:#010x}): load_delay got ({}, {:#010x}), expected ({}, {:#010x})",
            vec.name, vec.opcode, st.load_delay_reg, st.load_delay_val, exp_ld_reg, exp_ld_val
        ));
    }

    let observed_filtered: Vec<SstCycle> = observed_cycles
        .iter()
        .copied()
        .filter(|c| check_fetch_cycle || c.actions != ACTION_FETCH)
        .collect();
    let expected_filtered: Vec<SstCycle> = vec
        .cycles
        .iter()
        .copied()
        .filter(|c| check_fetch_cycle || c.actions != ACTION_FETCH)
        .map(|mut c| {
            c.val &= mask_for_size(c.sz);
            c
        })
        .collect();
    if observed_filtered != expected_filtered {
        return Err(format!(
            "{suite} {} (op={:#010x}): bus cycles mismatch\n  got:      {observed_filtered:x?}\n  expected: {expected_filtered:x?}",
            vec.name, vec.opcode
        ));
    }

    Ok(())
}

#[test]
fn single_step_tests_r3000_all_55_suites_step_and_block_cache() {
    let Some(v1_dir) = discover_sst_v1_dir() else {
        eprintln!(
            "skipping SingleStepTests/r3000: set WASMULATOR_R3000_SST_DIR or cache local/test-suites/single-step-r3000"
        );
        return;
    };

    let mut files: Vec<PathBuf> = fs::read_dir(&v1_dir)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", v1_dir.display()))
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".json.bin"))
        })
        .collect();
    files.sort();
    assert_eq!(
        files.len(),
        55,
        "expected all 55 SingleStepTests/r3000 v1/*.json.bin files in {}",
        v1_dir.display()
    );

    let mut cpu_step = CpuR3000a::new();
    let mut cpu_block_fast = CpuR3000a::new();
    let mut cpu_block_slow = CpuR3000a::new();

    let mut total_vectors = 0usize;
    let mut total_passed = 0usize;
    let mut suite_failures: Vec<(String, usize, usize, String)> = Vec::new();

    for path in &files {
        let suite_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        let vectors = parse_bin_file(path);
        let mut suite_fail_count = 0usize;
        let mut first_err = String::new();

        for vec in &vectors {
            total_vectors += 1;

            // 1. Single-step reference execution (CpuR3000a::step)
            apply_initial_state(&mut cpu_step, &vec.initial);
            let mut bus_step = SstBus::new(vec, false);
            let step_cyc = cpu_step.step(&mut bus_step);
            let step_res =
                check_vector_state(&suite_name, vec, &cpu_step, &bus_step.observed, true);

            // 2. DecodedBlockCache fast path (has_pc_hook_in_page = false)
            apply_initial_state(&mut cpu_block_fast, &vec.initial);
            let mut bus_block_fast = SstBus::new(vec, true);
            let fast_cyc = cpu_block_fast.step_block(&mut bus_block_fast, 1);

            // 3. DecodedBlockCache slow path (has_pc_hook_in_page = true)
            apply_initial_state(&mut cpu_block_slow, &vec.initial);
            let mut bus_block_slow = SstBus::new(vec, false);
            let slow_cyc = cpu_block_slow.step_block(&mut bus_block_slow, 1);

            let parity_res = if let Err(e) = step_res {
                Err(e)
            } else if fast_cyc != step_cyc || cpu_block_fast.state() != cpu_step.state() {
                Err(format!(
                    "{suite_name} {}: DecodedBlockCache(fast) diverged from step() (cyc {fast_cyc} vs {step_cyc})",
                    vec.name
                ))
            } else if slow_cyc != step_cyc || cpu_block_slow.state() != cpu_step.state() {
                Err(format!(
                    "{suite_name} {}: DecodedBlockCache(slow) diverged from step() (cyc {slow_cyc} vs {step_cyc})",
                    vec.name
                ))
            } else {
                // Verify DecodedBlockCache data bus reads/writes match expected cycles as well.
                check_vector_state(
                    &suite_name,
                    vec,
                    &cpu_block_fast,
                    &bus_block_fast.observed,
                    false,
                )
                .and_then(|()| {
                    check_vector_state(
                        &suite_name,
                        vec,
                        &cpu_block_slow,
                        &bus_block_slow.observed,
                        false,
                    )
                })
            };

            match parity_res {
                Ok(()) => total_passed += 1,
                Err(e) => {
                    suite_fail_count += 1;
                    if first_err.is_empty() {
                        first_err = e;
                    }
                }
            }
        }

        if suite_fail_count > 0 {
            suite_failures.push((suite_name, suite_fail_count, vectors.len(), first_err));
        }
    }

    if !suite_failures.is_empty() {
        let mut msg = format!(
            "SingleStepTests/r3000 FAILED: {}/55 suites failed ({total_passed}/{total_vectors} vectors passed):\n",
            suite_failures.len()
        );
        for (suite, fails, total, sample) in &suite_failures {
            msg.push_str(&format!(
                "  - {suite}: {fails}/{total} failed; first: {sample}\n"
            ));
        }
        panic!("{msg}");
    }

    eprintln!(
        "SingleStepTests/r3000 PASS: 55/55 suites, {total_passed}/{total_vectors} vectors passed (step + DecodedBlockCache fast/slow parity)"
    );
}
