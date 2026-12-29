// SPDX-License-Identifier: MIT
//! Comprehensive integration tests for `wasmulator-psp` (`crates/systems/sys-psp`):
//! - Zero-key ELF32 / relocatable PRX (`ET_PRX`) / `EBOOT.PBP` + `PARAM.SFO` / ISO9660 + CSO
//! - Instant-boot 1.6 GiB sparse synthetic UMD streaming test (zero OOM, `u64` >1.5 GiB reads)
//! - Clean encrypted `~PSP` rejection (`CoreError::EncryptedMediaUnsupported`)
//! - Full HLE kernel coverage: ThreadMan, SysMem, IoFileMgr (`umd0:/` + `ms0:/`), sceUmd,
//!   sceDisplay, sceGe `WGP1` + Virtual RTT + SW3D, sceCtrl, sceAudio + sceSasCore 48 kHz,
//!   sceMpeg / sceAtrac3plus / sceMp3, sceRtc / scePower, sceUtility (Web JSON & CLI headless),
//!   sceFont (open procedural + BYO `psp-font`), loopback sceNet*/sceWlan*/sceNetAdhoc*
//! - SaveState split-run determinism & latency (`≤ 50 ms`), Dirty-Page Rewind round-trip,
//!   CWCheat static & pointer cheats, DebugInspector, Stage 1 vs Stage 2 JIT `WGP1` parity,
//!   and `WasmulatorPsp` Hybrid ABI verification.

use std::collections::BTreeMap;
use std::time::Instant;

use wasmulator_core_api::{
    button_bits, BlockStorage, BreakpointKind, CoreError, DebugInspector, FrameContext,
    GpuCommandBuffer, GpuCommandOpcode, InputFrame, Machine, MemoryBlockStorage, OwnedFramebuffer,
    ShaderPipelineId, StorageError, SystemId, VecAudioSink,
};
use wasmulator_psp::hle::{
    nid_for_syscall, psp_ctrl, SyscallId, PSP_UTILITY_DIALOG_NONE, PSP_UTILITY_DIALOG_QUIT,
    PSP_UTILITY_DIALOG_VISIBLE,
};
use wasmulator_psp::{
    build_synthetic_smoke_elf, firmware_ids, media_slots, PspConfig, PspMachine,
    PspUtilityDialogRequest, WasmulatorPsp, CSO_MAGIC, ELF_MAGIC, ENCRYPTED_PSP_MAGIC, ET_EXEC,
    ET_PRX, PBP_MAGIC, PRX_DEFAULT_LOAD_BASE, PSP_SCHEMA_VERSION, PSP_SCREEN_HEIGHT,
    PSP_SCREEN_WIDTH, SFO_MAGIC,
};
use wasmulator_psp_ge::regs::{cmd, encode_ge_float24, pack_ge_cmd};
use wasmulator_psp_ge::CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK;
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};

// ============================================================================
// Synthetic Media Builders (PARAM.SFO, EBOOT.PBP, ISO9660, CSO, 1.6 GiB Sparse UMD)
// ============================================================================

fn build_param_sfo(title: &str, disc_id: &str) -> Vec<u8> {
    let entries: [(&str, &str); 4] = [
        ("CATEGORY", "UG"),
        ("DISC_ID", disc_id),
        ("DISC_VERSION", "1.00"),
        ("TITLE", title),
    ];
    let mut keys = Vec::new();
    let mut data = Vec::new();
    let mut index = Vec::new();

    for (k, v) in entries {
        let k_off = keys.len() as u16;
        keys.extend_from_slice(k.as_bytes());
        keys.push(0);

        let d_off = data.len() as u32;
        let v_bytes = v.as_bytes();
        let data_len = (v_bytes.len() + 1) as u32;
        let data_max = (data_len + 3) & !3;
        data.extend_from_slice(v_bytes);
        data.resize(d_off as usize + data_max as usize, 0);

        index.push((k_off, 0x0204u16, data_len, data_max, d_off));
    }
    while keys.len() % 4 != 0 {
        keys.push(0);
    }

    let key_table_off = 20 + entries.len() * 16;
    let data_table_off = key_table_off + keys.len();
    let mut out = Vec::new();
    out.extend_from_slice(&SFO_MAGIC);
    out.extend_from_slice(&0x0000_0101u32.to_le_bytes());
    out.extend_from_slice(&(key_table_off as u32).to_le_bytes());
    out.extend_from_slice(&(data_table_off as u32).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (k_off, fmt, len, max_len, d_off) in index {
        out.extend_from_slice(&k_off.to_le_bytes());
        out.extend_from_slice(&fmt.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&max_len.to_le_bytes());
        out.extend_from_slice(&d_off.to_le_bytes());
    }
    out.extend_from_slice(&keys);
    out.extend_from_slice(&data);
    out
}

fn build_pbp(sfo: &[u8], data_psp: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&PBP_MAGIC);
    out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    let off0 = 40u32;
    let off1 = off0 + sfo.len() as u32;
    let off7 = off1 + data_psp.len() as u32;
    let offsets = [off0, off1, off1, off1, off1, off1, off1, off7];
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(sfo);
    out.extend_from_slice(data_psp);
    out
}

fn push_iso_dir_record(dir: &mut Vec<u8>, lba: u32, size: u32, is_dir: bool, name: &[u8]) {
    let base_len = 33 + name.len();
    let rec_len = if base_len % 2 == 1 {
        base_len + 1
    } else {
        base_len
    };
    let mut rec = vec![0u8; rec_len];
    rec[0] = rec_len as u8;
    rec[2..6].copy_from_slice(&lba.to_le_bytes());
    rec[6..10].copy_from_slice(&lba.to_be_bytes());
    rec[10..14].copy_from_slice(&size.to_le_bytes());
    rec[14..18].copy_from_slice(&size.to_be_bytes());
    rec[25] = if is_dir { 0x02 } else { 0x00 };
    rec[28..30].copy_from_slice(&1u16.to_le_bytes());
    rec[30..32].copy_from_slice(&1u16.to_be_bytes());
    rec[32] = name.len() as u8;
    rec[33..33 + name.len()].copy_from_slice(name);
    dir.extend_from_slice(&rec);
}

fn build_iso_pvd(vol_sectors: u32, root_lba: u32, root_size: u32, vol_id: &str) -> [u8; 2048] {
    let mut pvd = [0u8; 2048];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    let vid = vol_id.as_bytes();
    let n = vid.len().min(32);
    pvd[40..40 + n].copy_from_slice(&vid[..n]);
    pvd[80..84].copy_from_slice(&vol_sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&vol_sectors.to_be_bytes());
    pvd[128..130].copy_from_slice(&2048u16.to_le_bytes());
    pvd[130..132].copy_from_slice(&2048u16.to_be_bytes());
    // Root directory record at offset 156 (34 bytes)
    pvd[156] = 34;
    pvd[156 + 2..156 + 6].copy_from_slice(&root_lba.to_le_bytes());
    pvd[156 + 6..156 + 10].copy_from_slice(&root_lba.to_be_bytes());
    pvd[156 + 10..156 + 14].copy_from_slice(&root_size.to_le_bytes());
    pvd[156 + 14..156 + 18].copy_from_slice(&root_size.to_be_bytes());
    pvd[156 + 25] = 0x02;
    pvd[156 + 32] = 1;
    pvd[156 + 33] = 0;
    pvd
}

/// Builds a compact ISO9660 UMD image with `PSP_GAME/PARAM.SFO`, `PSP_GAME/SYSDIR/BOOT.BIN`,
/// optional `PSP_GAME/SYSDIR/EBOOT.BIN`, and `PSP_GAME/USRDIR/HELLO.TXT`.
fn build_synthetic_umd_iso(
    sfo: &[u8],
    boot_bin: Option<&[u8]>,
    eboot_bin: Option<&[u8]>,
    hello_txt: &[u8],
) -> Vec<u8> {
    // Sector map:
    // 16: PVD
    // 17: Root dir -> PSP_GAME (lba 18)
    // 18: PSP_GAME dir -> PARAM.SFO (lba 21), SYSDIR (lba 19), USRDIR (lba 20)
    // 19: SYSDIR dir -> BOOT.BIN / EBOOT.BIN
    // 20: USRDIR dir -> HELLO.TXT
    let sfo_lba = 21u32;
    let sfo_secs = (sfo.len() as u32).div_ceil(2048).max(1);
    let mut next_lba = sfo_lba + sfo_secs;

    let boot_lba = next_lba;
    if let Some(b) = boot_bin {
        next_lba += (b.len() as u32).div_ceil(2048).max(1);
    }
    let eboot_lba = next_lba;
    if let Some(e) = eboot_bin {
        next_lba += (e.len() as u32).div_ceil(2048).max(1);
    }
    let hello_lba = next_lba;
    next_lba += (hello_txt.len() as u32).div_ceil(2048).max(1);
    let total_sectors = next_lba + 2;

    let mut root_dir = Vec::new();
    push_iso_dir_record(&mut root_dir, 17, 2048, true, &[0]);
    push_iso_dir_record(&mut root_dir, 17, 2048, true, &[1]);
    push_iso_dir_record(&mut root_dir, 18, 2048, true, b"PSP_GAME");

    let mut psp_game_dir = Vec::new();
    push_iso_dir_record(&mut psp_game_dir, 18, 2048, true, &[0]);
    push_iso_dir_record(&mut psp_game_dir, 17, 2048, true, &[1]);
    push_iso_dir_record(
        &mut psp_game_dir,
        sfo_lba,
        sfo.len() as u32,
        false,
        b"PARAM.SFO;1",
    );
    push_iso_dir_record(&mut psp_game_dir, 19, 2048, true, b"SYSDIR");
    push_iso_dir_record(&mut psp_game_dir, 20, 2048, true, b"USRDIR");

    let mut sysdir = Vec::new();
    push_iso_dir_record(&mut sysdir, 19, 2048, true, &[0]);
    push_iso_dir_record(&mut sysdir, 18, 2048, true, &[1]);
    if let Some(b) = boot_bin {
        push_iso_dir_record(&mut sysdir, boot_lba, b.len() as u32, false, b"BOOT.BIN;1");
    }
    if let Some(e) = eboot_bin {
        push_iso_dir_record(
            &mut sysdir,
            eboot_lba,
            e.len() as u32,
            false,
            b"EBOOT.BIN;1",
        );
    }

    let mut usrdir = Vec::new();
    push_iso_dir_record(&mut usrdir, 20, 2048, true, &[0]);
    push_iso_dir_record(&mut usrdir, 18, 2048, true, &[1]);
    push_iso_dir_record(
        &mut usrdir,
        hello_lba,
        hello_txt.len() as u32,
        false,
        b"HELLO.TXT;1",
    );

    let mut iso = vec![0u8; total_sectors as usize * 2048];
    let pvd = build_iso_pvd(total_sectors, 17, 2048, "WMLT_UMD_TEST");
    iso[16 * 2048..17 * 2048].copy_from_slice(&pvd);
    iso[17 * 2048..17 * 2048 + root_dir.len()].copy_from_slice(&root_dir);
    iso[18 * 2048..18 * 2048 + psp_game_dir.len()].copy_from_slice(&psp_game_dir);
    iso[19 * 2048..19 * 2048 + sysdir.len()].copy_from_slice(&sysdir);
    iso[20 * 2048..20 * 2048 + usrdir.len()].copy_from_slice(&usrdir);
    iso[sfo_lba as usize * 2048..sfo_lba as usize * 2048 + sfo.len()].copy_from_slice(sfo);
    if let Some(b) = boot_bin {
        iso[boot_lba as usize * 2048..boot_lba as usize * 2048 + b.len()].copy_from_slice(b);
    }
    if let Some(e) = eboot_bin {
        iso[eboot_lba as usize * 2048..eboot_lba as usize * 2048 + e.len()].copy_from_slice(e);
    }
    iso[hello_lba as usize * 2048..hello_lba as usize * 2048 + hello_txt.len()]
        .copy_from_slice(hello_txt);
    iso
}

/// Compresses a raw ISO into CSO v1 (`CISO`) with deflate blocks.
fn compress_iso_to_cso(iso: &[u8]) -> Vec<u8> {
    let block_size = 2048usize;
    let num_blocks = iso.len().div_ceil(block_size);
    let mut blocks = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let start = b * block_size;
        let mut raw = [0u8; 2048];
        let avail = iso.len().saturating_sub(start).min(block_size);
        raw[..avail].copy_from_slice(&iso[start..start + avail]);
        let comp = miniz_oxide::deflate::compress_to_vec(&raw, 6);
        if comp.len() < block_size {
            blocks.push((false, comp));
        } else {
            blocks.push((true, raw.to_vec()));
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(&CSO_MAGIC);
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&(iso.len() as u64).to_le_bytes());
    out.extend_from_slice(&(block_size as u32).to_le_bytes());
    out.push(1); // version
    out.push(0); // align = 0
    out.extend_from_slice(&[0, 0]);

    let mut offset = (24 + (num_blocks + 1) * 4) as u32;
    for (uncomp, payload) in &blocks {
        let entry = offset | if *uncomp { 0x8000_0000 } else { 0 };
        out.extend_from_slice(&entry.to_le_bytes());
        offset += payload.len() as u32;
    }
    out.extend_from_slice(&offset.to_le_bytes());
    for (_, payload) in &blocks {
        out.extend_from_slice(payload);
    }
    out
}

/// Sparse 1.6 GiB virtual `BlockStorage` backing only populated 2048-byte sectors (< 64 KiB RAM!).
struct SparseLargeUmdStorage {
    total_len: u64,
    sectors: BTreeMap<u64, [u8; 2048]>,
    read_calls: u64,
}

impl SparseLargeUmdStorage {
    fn new_1_6_gib(sfo: &[u8], boot_bin: &[u8], far_payload: &[u8], far_lba: u32) -> Self {
        let total_sectors: u64 = 820_000; // 820,000 * 2048 = 1,679,360,000 bytes (~1.56 GiB)
        let mut s = Self {
            total_len: total_sectors * 2048,
            sectors: BTreeMap::new(),
            read_calls: 0,
        };
        let pvd = build_iso_pvd(total_sectors as u32, 17, 2048, "WMLT_SPARSE_16GB");
        s.write_blob_at_lba(16, &pvd);

        let mut root_dir = Vec::new();
        push_iso_dir_record(&mut root_dir, 17, 2048, true, &[0]);
        push_iso_dir_record(&mut root_dir, 17, 2048, true, &[1]);
        push_iso_dir_record(&mut root_dir, 18, 2048, true, b"PSP_GAME");
        s.write_blob_at_lba(17, &root_dir);

        let mut psp_game = Vec::new();
        push_iso_dir_record(&mut psp_game, 18, 2048, true, &[0]);
        push_iso_dir_record(&mut psp_game, 17, 2048, true, &[1]);
        push_iso_dir_record(&mut psp_game, 24, sfo.len() as u32, false, b"PARAM.SFO;1");
        push_iso_dir_record(&mut psp_game, 19, 2048, true, b"SYSDIR");
        push_iso_dir_record(&mut psp_game, 20, 2048, true, b"USRDIR");
        s.write_blob_at_lba(18, &psp_game);

        let mut sysdir = Vec::new();
        push_iso_dir_record(&mut sysdir, 19, 2048, true, &[0]);
        push_iso_dir_record(&mut sysdir, 18, 2048, true, &[1]);
        push_iso_dir_record(&mut sysdir, 32, boot_bin.len() as u32, false, b"BOOT.BIN;1");
        s.write_blob_at_lba(19, &sysdir);

        let mut usrdir = Vec::new();
        push_iso_dir_record(&mut usrdir, 20, 2048, true, &[0]);
        push_iso_dir_record(&mut usrdir, 18, 2048, true, &[1]);
        push_iso_dir_record(
            &mut usrdir,
            far_lba,
            far_payload.len() as u32,
            false,
            b"FAR_DATA.BIN;1",
        );
        s.write_blob_at_lba(20, &usrdir);

        s.write_blob_at_lba(24, sfo);
        s.write_blob_at_lba(32, boot_bin);
        s.write_blob_at_lba(u64::from(far_lba), far_payload);
        s
    }

    fn write_blob_at_lba(&mut self, lba: u64, data: &[u8]) {
        for (idx, chunk) in data.chunks(2048).enumerate() {
            let mut sec = [0u8; 2048];
            sec[..chunk.len()].copy_from_slice(chunk);
            self.sectors.insert(lba + idx as u64, sec);
        }
    }
}

impl BlockStorage for SparseLargeUmdStorage {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.total_len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.total_len,
            });
        }
        self.read_calls += 1;
        let target = out.len().min((self.total_len - offset) as usize);
        let mut done = 0usize;
        while done < target {
            let cur = offset + done as u64;
            let lba = cur / 2048;
            let in_sec = (cur % 2048) as usize;
            let take = (target - done).min(2048 - in_sec);
            if let Some(sec) = self.sectors.get(&lba) {
                out[done..done + take].copy_from_slice(&sec[in_sec..in_sec + take]);
            } else {
                out[done..done + take].fill(0);
            }
            done += take;
        }
        Ok(done)
    }
}

/// Helper to build a tiny minimal static MIPS ELF32 executing `code_words` at `0x0890_0000`.
fn build_mini_elf(code_words: &[u32], data_at_0x2000: &[u8]) -> Vec<u8> {
    let base: u32 = 0x0890_0000;
    let total_mem = 0x4000usize;
    let mut elf = vec![0u8; 0x100 + total_mem];
    elf[0..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = 1;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    elf[18..20].copy_from_slice(&8u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..28].copy_from_slice(&base.to_le_bytes());
    elf[28..32].copy_from_slice(&52u32.to_le_bytes());
    elf[40..42].copy_from_slice(&52u16.to_le_bytes());
    elf[42..44].copy_from_slice(&32u16.to_le_bytes());
    elf[44..46].copy_from_slice(&1u16.to_le_bytes());

    let ph = 52;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[ph + 4..ph + 8].copy_from_slice(&0x100u32.to_le_bytes());
    elf[ph + 8..ph + 12].copy_from_slice(&base.to_le_bytes());
    elf[ph + 12..ph + 16].copy_from_slice(&base.to_le_bytes());
    elf[ph + 16..ph + 20].copy_from_slice(&(total_mem as u32).to_le_bytes());
    elf[ph + 20..ph + 24].copy_from_slice(&(total_mem as u32).to_le_bytes());
    elf[ph + 24..ph + 28].copy_from_slice(&7u32.to_le_bytes());
    elf[ph + 28..ph + 32].copy_from_slice(&0x1000u32.to_le_bytes());

    for (i, &w) in code_words.iter().enumerate() {
        let off = 0x100 + i * 4;
        elf[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    let copy_len = data_at_0x2000.len().min(0x2000);
    elf[0x100 + 0x2000..0x100 + 0x2000 + copy_len].copy_from_slice(&data_at_0x2000[..copy_len]);
    elf
}

/// Runs `n` frames on `machine` with `input`, returning `(fb, audio_samples, last_wgp1)`.
fn run_frames(
    machine: &mut PspMachine,
    n: usize,
    input: &InputFrame,
) -> (OwnedFramebuffer, Vec<f32>, GpuCommandBuffer) {
    let mut fb = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);
    for _ in 0..n {
        fb.begin_frame();
        gpu.clear();
        let mut ctx = FrameContext::new(input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        machine.run_frame(&mut ctx).expect("run_frame succeeded");
    }
    (fb, audio.samples().to_vec(), gpu)
}

// ============================================================================
// 1. Zero-Key Loader Tests: ~PSP Rejection, Relocatable PRX, PBP, ISO, CSO, 1.6 GiB Sparse UMD
// ============================================================================

#[test]
fn encrypted_tilde_psp_rejected_cleanly_across_raw_pbp_and_umd() {
    let mut m = PspMachine::new();

    // 1. Raw `~PSP` executable
    let mut raw_enc = vec![0u8; 256];
    raw_enc[0..4].copy_from_slice(&ENCRYPTED_PSP_MAGIC);
    let err = m.load_executable_bytes(raw_enc.clone()).unwrap_err();
    assert!(matches!(err, CoreError::EncryptedMediaUnsupported(_)));

    // 2. `EBOOT.PBP` wrapping encrypted `~PSP` in `DATA.PSP`
    let sfo = build_param_sfo("Encrypted Title", "ULUS99999");
    let pbp_enc = build_pbp(&sfo, &raw_enc);
    let err = m.load_executable_bytes(pbp_enc).unwrap_err();
    assert!(matches!(err, CoreError::EncryptedMediaUnsupported(_)));

    // 3. UMD ISO9660 with encrypted `EBOOT.BIN` and no unencrypted `BOOT.BIN`
    let iso_enc = build_synthetic_umd_iso(&sfo, None, Some(&raw_enc), b"hi");
    let err = m.load_executable_bytes(iso_enc).unwrap_err();
    assert!(matches!(err, CoreError::EncryptedMediaUnsupported(_)));

    // 4. UMD ISO9660 with encrypted `EBOOT.BIN` PLUS unencrypted `BOOT.BIN` -> boots `BOOT.BIN`!
    let smoke = build_synthetic_smoke_elf();
    let iso_fallback = build_synthetic_umd_iso(&sfo, Some(&smoke), Some(&raw_enc), b"hi");
    m.load_executable_bytes(iso_fallback).unwrap();
    assert_eq!(m.title_sfo().unwrap().disc_id, "ULUS99999");
}

#[test]
fn relocatable_prx_relocations_and_nid_stub_linking() {
    // Construct a genuine `ET_PRX = 0xFFA0` relocatable ELF with:
    // - Segment 0 at relative vaddr 0x0000 (relocated to `PRX_DEFAULT_LOAD_BASE = 0x0890_0000`)
    // - `R_MIPS_HI16` + `R_MIPS_LO16` loading address of data word `0x0200`
    // - `R_MIPS_32` relocating a pointer inside `.data` + `.lib.stub` table pointers
    // - `R_MIPS_26` relocating `jal` to an imported `sceKernelDevkitVersion` stub!
    let mut seg = vec![0u8; 0x400];
    let w32 = |buf: &mut [u8], off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };

    // Code at 0x0000:
    // 0x00: jal 0x0080 (stub for sceKernelDevkitVersion) -> relocated via R_MIPS_26!
    // 0x04: nop
    // 0x08: lui $t0, 0x0000 -> R_MIPS_HI16 targeting 0x0200
    // 0x0C: addiu $t0, $t0, 0x0200 -> R_MIPS_LO16 targeting 0x0200
    // 0x10: sw $v0, 0($t0)   (writes DevkitVersion 0x06060010 to relocated 0x0890_0200!)
    // 0x14: lw $t1, 4($t0)   (loads relocated R_MIPS_32 pointer from 0x0204 -> should be 0x0890_0220!)
    // 0x18: lw $t2, 0($t1)   (loads sentinel 0x1357_9BDF!)
    // 0x1C: sw $t2, 8($t0)
    // 0x20: jal 0x0088       (stub for sceDisplayWaitVblankStart -> yields!)
    // 0x24: nop
    // 0x28: j 0x0020         (loop on VBlank)
    // 0x2C: nop
    w32(&mut seg, 0x00, (0x03 << 26) | (0x0080 >> 2));
    w32(&mut seg, 0x04, 0);
    w32(&mut seg, 0x08, (0x0F << 26) | (8 << 16)); // lui $t0, 0
    w32(
        &mut seg,
        0x0C,
        (0x09 << 26) | (8 << 21) | (8 << 16) | 0x0200,
    ); // addiu $t0, $t0, 0x200
    w32(&mut seg, 0x10, (0x2B << 26) | (8 << 21) | (2 << 16)); // sw $v0, 0($t0)
    w32(&mut seg, 0x14, (0x23 << 26) | (8 << 21) | (9 << 16) | 4); // lw $t1, 4($t0)
    w32(&mut seg, 0x18, (0x23 << 26) | (9 << 21) | (10 << 16)); // lw $t2, 0($t1)
    w32(&mut seg, 0x1C, (0x2B << 26) | (8 << 21) | (10 << 16) | 8); // sw $t2, 8($t0)
    w32(&mut seg, 0x20, (0x03 << 26) | (0x0088 >> 2));
    w32(&mut seg, 0x24, 0);
    w32(&mut seg, 0x28, (0x02 << 26) | (0x0020 >> 2));
    w32(&mut seg, 0x2C, 0);

    // SceModuleInfo at 0x100 (52 bytes): stub_top = 0x140, stub_end = 0x168 (2 libs x 20B)
    seg[0x104..0x10C].copy_from_slice(b"test_prx");
    w32(&mut seg, 0x12C, 0x0140);
    w32(&mut seg, 0x130, 0x0168);

    // .lib.stub[0] at 0x140: SysMemUserForUser -> sceKernelDevkitVersion (stub at 0x0080)
    w32(&mut seg, 0x140, 0x01A0); // lib name ptr (relocated!)
    seg[0x148] = 5;
    seg[0x14A] = 1; // 1 stub
    w32(&mut seg, 0x14C, 0x0180); // nid table ptr (relocated!)
    w32(&mut seg, 0x150, 0x0080); // stub table ptr (relocated!)

    // .lib.stub[1] at 0x154: sceDisplay -> sceDisplayWaitVblankStart (stub at 0x0088)
    w32(&mut seg, 0x154, 0x01C0);
    seg[0x15C] = 5;
    seg[0x15E] = 1;
    w32(&mut seg, 0x160, 0x0184);
    w32(&mut seg, 0x164, 0x0088);

    // NIDs at 0x180, 0x184
    w32(
        &mut seg,
        0x180,
        nid_for_syscall(SyscallId::KernelDevkitVersion).unwrap(),
    );
    w32(
        &mut seg,
        0x184,
        nid_for_syscall(SyscallId::DisplayWaitVblankStart).unwrap(),
    );
    seg[0x1A0..0x1A0 + 17].copy_from_slice(b"SysMemUserForUser");
    seg[0x1C0..0x1C0 + 10].copy_from_slice(b"sceDisplay");

    // Data at 0x200: [0]=out_devkit, [4]=reloc ptr to 0x220, [8]=out_sentinel, [0x20]=0x13579BDF
    w32(&mut seg, 0x204, 0x0220);
    w32(&mut seg, 0x220, 0x1357_9BDF);

    // Build PT_PRXRELOC entries (`r_offset`, `r_info = r_type | (ofs_seg << 8) | (addr_seg << 16)`)
    let relocs: [(u32, u32); 14] = [
        (0x00, 4),  // R_MIPS_26 jal 0x0080
        (0x08, 5),  // R_MIPS_HI16
        (0x0C, 6),  // R_MIPS_LO16
        (0x20, 4),  // R_MIPS_26 jal 0x0088
        (0x28, 4),  // R_MIPS_26 j 0x0020
        (0x12C, 2), // R_MIPS_32 stub_top
        (0x130, 2), // R_MIPS_32 stub_end
        (0x140, 2), // R_MIPS_32 lib0 name
        (0x14C, 2), // R_MIPS_32 lib0 nid
        (0x150, 2), // R_MIPS_32 lib0 stub
        (0x154, 2), // R_MIPS_32 lib1 name
        (0x160, 2), // R_MIPS_32 lib1 nid
        (0x164, 2), // R_MIPS_32 lib1 stub
        (0x204, 2), // R_MIPS_32 data ptr -> 0x0890_0220
    ];
    let mut reloc_bytes = Vec::new();
    for (off, info) in relocs {
        reloc_bytes.extend_from_slice(&off.to_le_bytes());
        reloc_bytes.extend_from_slice(&info.to_le_bytes());
    }

    let seg_off = 0x100u32;
    let rel_off = seg_off + seg.len() as u32;
    let mut prx = vec![0u8; rel_off as usize + reloc_bytes.len()];
    prx[0..4].copy_from_slice(&ELF_MAGIC);
    prx[4] = 1;
    prx[5] = 1;
    prx[6] = 1;
    prx[16..18].copy_from_slice(&ET_PRX.to_le_bytes());
    prx[18..20].copy_from_slice(&8u16.to_le_bytes());
    prx[20..24].copy_from_slice(&1u32.to_le_bytes());
    prx[24..28].copy_from_slice(&0u32.to_le_bytes()); // e_entry = 0 (relocated to 0x0890_0000)
    prx[28..32].copy_from_slice(&52u32.to_le_bytes()); // e_phoff
    prx[40..42].copy_from_slice(&52u16.to_le_bytes());
    prx[42..44].copy_from_slice(&32u16.to_le_bytes());
    prx[44..46].copy_from_slice(&2u16.to_le_bytes()); // 2 program headers

    // Phdr 0: PT_LOAD with p_paddr = 0x100 (SceModuleInfo offset!)
    let ph0 = 52;
    prx[ph0..ph0 + 4].copy_from_slice(&1u32.to_le_bytes());
    prx[ph0 + 4..ph0 + 8].copy_from_slice(&seg_off.to_le_bytes());
    prx[ph0 + 8..ph0 + 12].copy_from_slice(&0u32.to_le_bytes());
    prx[ph0 + 12..ph0 + 16].copy_from_slice(&0x0100u32.to_le_bytes());
    prx[ph0 + 16..ph0 + 20].copy_from_slice(&(seg.len() as u32).to_le_bytes());
    prx[ph0 + 20..ph0 + 24].copy_from_slice(&(seg.len() as u32).to_le_bytes());

    // Phdr 1: PT_PRXRELOC (0x7000_00A0)
    let ph1 = 52 + 32;
    prx[ph1..ph1 + 4].copy_from_slice(&0x7000_00A0u32.to_le_bytes());
    prx[ph1 + 4..ph1 + 8].copy_from_slice(&rel_off.to_le_bytes());
    prx[ph1 + 16..ph1 + 20].copy_from_slice(&(reloc_bytes.len() as u32).to_le_bytes());

    prx[seg_off as usize..rel_off as usize].copy_from_slice(&seg);
    prx[rel_off as usize..].copy_from_slice(&reloc_bytes);

    let mut m = PspMachine::new();
    m.load_executable_bytes(prx).unwrap();
    let _ = run_frames(&mut m, 2, &InputFrame::neutral());

    assert_eq!(
        m.bus().mem.read32(PRX_DEFAULT_LOAD_BASE + 0x200),
        0x0606_0010
    );
    assert_eq!(
        m.bus().mem.read32(PRX_DEFAULT_LOAD_BASE + 0x204),
        PRX_DEFAULT_LOAD_BASE + 0x220
    );
    assert_eq!(
        m.bus().mem.read32(PRX_DEFAULT_LOAD_BASE + 0x208),
        0x1357_9BDF
    );
}

#[test]
fn pbp_cso_and_1_6_gib_sparse_umd_streaming_boot_without_oom() {
    let smoke = build_synthetic_smoke_elf();
    let sfo = build_param_sfo("Clean Room PBP", "NPUH12345");

    // 1. EBOOT.PBP + PARAM.SFO
    let pbp = build_pbp(&sfo, &smoke);
    let mut m = PspMachine::new();
    m.load_executable_bytes(pbp).unwrap();
    let meta = m.title_sfo().expect("PBP SFO parsed");
    assert_eq!(meta.title, "Clean Room PBP");
    assert_eq!(meta.disc_id, "NPUH12345");
    let _ = run_frames(&mut m, 2, &InputFrame::neutral());
    assert!(m.bus().mem.read32(0x0890_2D00) >= 2);

    // 2. CSO compressed ISO9660 UMD + disc0:/ IoFileMgr + sceUmdUser
    let iso = build_synthetic_umd_iso(&sfo, Some(&smoke), None, b"HELLO-FROM-CSO-UMD");
    let cso = compress_iso_to_cso(&iso);
    assert_eq!(&cso[0..4], &CSO_MAGIC);
    m.load_executable_bytes(cso).unwrap();
    assert_eq!(m.title_sfo().unwrap().disc_id, "NPUH12345");

    // Open and read `disc0:/PSP_GAME/USRDIR/HELLO.TXT` through HLE IoFileMgr!
    let fd = {
        let bus = m.bus_mut();
        bus.hle
            .io
            .io_open("disc0:/PSP_GAME/USRDIR/HELLO.TXT", 1, bus.umd.as_mut())
    };
    assert!(fd >= 3, "expected valid fd, got {fd}");
    let dst = 0x08A0_0000;
    let n = {
        let bus = m.bus_mut();
        bus.hle
            .io
            .io_read(fd, dst, 32, &mut bus.mem, bus.umd.as_mut())
    };
    assert_eq!(n, 18);
    assert_eq!(m.bus().mem.read_cstr(dst, 32), "HELLO-FROM-CSO-UMD");
    assert_eq!(m.bus_mut().hle.io.io_close(fd), 0);

    // 3. 1.6 GiB sparse synthetic UMD instant boot + >1.5 GiB u64 offset read (zero OOM!)
    let far_lba: u32 = 780_000; // 780,000 * 2048 = 1,597,440,000 bytes (~1.49 GiB > 1.5 GB!)
    let far_magic = b"STREAMED-BEYOND-1.5GB-OFFSET!";
    let sparse = SparseLargeUmdStorage::new_1_6_gib(&sfo, &smoke, far_magic, far_lba);
    assert!(sparse.len() > 1_600_000_000);

    let t0 = Instant::now();
    m.mount_media(media_slots::UMD_DISC, Box::new(sparse))
        .unwrap();
    let mount_ms = t0.elapsed().as_millis();
    assert!(
        mount_ms < 250,
        "1.6 GiB sparse UMD should mount instantaneously, took {mount_ms} ms"
    );

    let fd_far = {
        let bus = m.bus_mut();
        bus.hle
            .io
            .io_open("umd0:/PSP_GAME/USRDIR/FAR_DATA.BIN", 1, bus.umd.as_mut())
    };
    assert!(fd_far >= 3);
    let n_far = {
        let bus = m.bus_mut();
        bus.hle
            .io
            .io_read(fd_far, 0x08A0_1000, 64, &mut bus.mem, bus.umd.as_mut())
    };
    assert_eq!(n_far as usize, far_magic.len());
    assert_eq!(
        m.bus().mem.read_cstr(0x08A0_1000, 64),
        "STREAMED-BEYOND-1.5GB-OFFSET!"
    );

    let (_, _, gpu) = run_frames(&mut m, 3, &InputFrame::neutral());
    assert!(!gpu.is_empty());
}

// ============================================================================
// 2. Synthetic Smoke Homebrew: CPU/VFPU, GE 3D WGP1 + SW3D, Ctrl, Audio/SasCore, Threads, I/O, Net
// ============================================================================

#[test]
fn synthetic_smoke_exercises_vfpu_ge_sw3d_ctrl_audio_threads_io_and_net() {
    let mut m = PspMachine::new();
    m.set_psp_3d_scale(2);

    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = button_bits::UP | button_bits::A | button_bits::L; // UP + E (Circle) + L
    inp.pad_axes[0] = [24_000, -16_000, 0, 0, 0, 0];

    let (fb, audio_samples, gpu) = run_frames(&mut m, 5, &inp);

    // 1. Telemetry checks written by guest MIPS32 code
    let telem = 0x0890_2D00;
    assert!(m.bus().mem.read32(telem) >= 5, "frame counter incremented");
    assert_eq!(
        m.bus().mem.read32(telem + 4),
        0xCAFE_BEEF,
        "worker thread ran DelayThread + SignalSema"
    );
    assert!(
        m.bus().mem.read32(telem + 8) >= 0x0880_0000,
        "SysMemUserForUser allocated user heap block"
    );
    assert_eq!(
        m.bus().mem.read32(telem + 12),
        u32::from_le_bytes(*b"WMLT"),
        "IoFileMgr ms0:/smoke.bin write & read-back matched"
    );
    assert_eq!(m.bus().mem.read32(telem + 16), 1, "sceWlan switch ON");

    // 2. sceCtrl digital + analog stick verified inside guest RAM
    let guest_buttons = m.bus().mem.read32(telem + 24);
    assert_ne!(guest_buttons & psp_ctrl::UP, 0);
    assert_ne!(guest_buttons & psp_ctrl::CIRCLE, 0);
    assert_ne!(guest_buttons & psp_ctrl::LTRIGGER, 0);
    let analog_packed = m.bus().mem.read32(telem + 28);
    let lx = (analog_packed & 0xFF) as u8;
    let ly = ((analog_packed >> 8) & 0xFF) as u8;
    assert!(lx > 200, "expected positive analog lx > 200, got {lx}");
    assert!(ly < 80, "expected negative analog ly < 80, got {ly}");

    // 3. VFPU `vadd.q` result in RAM (`[240+2, 56+1, 0.5+0, 1.0+0]`)
    assert_eq!(f32::from_bits(m.bus().mem.read32(0x0890_2060)), 242.0);
    assert_eq!(f32::from_bits(m.bus().mem.read32(0x0890_2064)), 57.0);
    assert_eq!(f32::from_bits(m.bus().mem.read32(0x0890_2068)), 0.5);
    assert_eq!(f32::from_bits(m.bus().mem.read32(0x0890_206C)), 1.0);

    // 4. Deterministic `WGP1` `SHADER_PSP_GU` stream emitted
    assert!(!gpu.is_empty());
    let has_psp_pipeline = gpu.iter().any(|c| {
        c.opcode == GpuCommandOpcode::BindPipeline
            && c.payload.len() >= 2
            && u16::from_le_bytes([c.payload[0], c.payload[1]]) == ShaderPipelineId::PspGu as u16
    });
    assert!(has_psp_pipeline, "expected SHADER_PSP_GU pipeline bind");
    assert!(gpu
        .iter()
        .any(|c| c.opcode == GpuCommandOpcode::DrawIndexed));

    // 5. SW3D rasterized visible non-uniform colored pixels into 480x272 RGBA8888
    let px = fb.presented_pixels(0).expect("480x272 surface presented");
    assert_eq!(px.len(), 480 * 272 * 4);
    let distinct_rgb: std::collections::HashSet<[u8; 3]> = px
        .chunks_exact(4)
        .step_by(17)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    assert!(
        distinct_rgb.len() > 8,
        "expected rich shaded triangle pixels, got {} distinct colors",
        distinct_rgb.len()
    );

    // 6. 48 kHz SIMD Sinc resampled audio output is non-silent and bounded in [-1, 1]
    assert!(
        audio_samples.len() >= 48_000 / 60 * 5 * 2 - 200,
        "expected ~5 frames of 48 kHz stereo audio, got {} samples",
        audio_samples.len()
    );
    let peak = audio_samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.01 && peak <= 1.0, "unexpected audio peak: {peak}");
}

// ============================================================================
// 3. Dedicated HLE Subsystem Tests (Utility JSON & CLI, Sync, Virtual RTT, Media, Net, Font)
// ============================================================================

#[test]
fn sce_utility_web_json_modal_roundtrip_and_cli_auto_confirm() {
    // 1. Web Interactive Mode (`new_for_wasm`): SaveData + MsgDialog + OSK via JSON!
    let mut web = PspMachine::new_for_wasm();
    let params_save = 0x08B0_0000u32;
    let payload_buf = 0x08B0_1000u32;
    web.bus_mut()
        .mem
        .write_bytes(payload_buf, b"SAVE-PAYLOAD-123");
    web.bus_mut().mem.write32(params_save + 0x30, 1); // mode = Save
    web.bus_mut()
        .mem
        .write_cstr(params_save + 0x3C, 13, "ULUS00001");
    web.bus_mut()
        .mem
        .write_cstr(params_save + 0x4C, 20, "SLOT0");
    web.bus_mut()
        .mem
        .write_cstr(params_save + 0x64, 13, "DATA.BIN");
    web.bus_mut().mem.write32(params_save + 0x74, payload_buf);
    web.bus_mut().mem.write32(params_save + 0x78, 16);
    web.bus_mut().mem.write32(params_save + 0x7C, 16);
    web.bus_mut()
        .mem
        .write_cstr(params_save + 0x80, 128, "Test Save");

    {
        let bus = web.bus_mut();
        assert_eq!(
            bus.hle
                .sys_net
                .utility_savedata_init(params_save, &bus.mem, &bus.hle.io),
            0
        );
        assert_eq!(
            bus.hle
                .sys_net
                .utility_update(&mut bus.mem, &mut bus.hle.io, &bus.config),
            0
        );
        assert_eq!(
            bus.hle.sys_net.utility_get_status(),
            PSP_UTILITY_DIALOG_VISIBLE
        );
    }

    let req_json = web.poll_utility_dialog_json();
    assert!(req_json.contains("\"kind\":\"savedata\""));
    assert!(req_json.contains("\"requestId\":1"));
    assert!(req_json.contains("\"gameTitle\":\"ULUS00001\""));
    // Second poll before new dialog returns empty string.
    assert!(web.poll_utility_dialog_json().is_empty());

    web.respond_utility_dialog_json(
        r#"{"requestId":1,"kind":"savedata","status":"confirmed","selectedSlot":"SLOT0"}"#,
    )
    .unwrap();
    assert_eq!(
        web.bus_mut().hle.sys_net.utility_get_status(),
        PSP_UTILITY_DIALOG_QUIT
    );
    assert_eq!(
        web.bus()
            .hle
            .io
            .read_ms0_file("PSP/SAVEDATA/ULUS00001SLOT0/DATA.BIN"),
        Some(&b"SAVE-PAYLOAD-123"[..])
    );
    assert_eq!(web.bus_mut().hle.sys_net.utility_shutdown_start(), 0);
    let _ = web.bus_mut().hle.sys_net.utility_get_status(); // FINISHED -> NONE
    assert_eq!(
        web.bus_mut().hle.sys_net.utility_get_status(),
        PSP_UTILITY_DIALOG_NONE
    );

    // OSK JSON round-trip writing UTF-16LE back to guest RAM
    let params_osk = 0x08B0_2000u32;
    let osk_data = 0x08B0_2100u32;
    let osk_desc = 0x08B0_2200u32;
    let osk_out = 0x08B0_2300u32;
    web.bus_mut().mem.write_utf16le(osk_desc, 32, "Name?");
    web.bus_mut().mem.write32(params_osk + 0x30, 1);
    web.bus_mut().mem.write32(params_osk + 0x34, osk_data);
    web.bus_mut().mem.write32(osk_data + 0x10, osk_desc);
    web.bus_mut().mem.write32(osk_data + 0x18, 32);
    web.bus_mut().mem.write32(osk_data + 0x1C, osk_out);
    web.bus_mut().mem.write32(osk_data + 0x24, 16);
    {
        let bus = web.bus_mut();
        assert_eq!(bus.hle.sys_net.utility_osk_init(params_osk, &bus.mem), 0);
        assert_eq!(
            bus.hle
                .sys_net
                .utility_update(&mut bus.mem, &mut bus.hle.io, &bus.config),
            0
        );
    }
    let osk_req = web.poll_utility_dialog().expect("OSK dialog pending");
    assert!(matches!(osk_req, PspUtilityDialogRequest::Osk { .. }));
    web.respond_utility_dialog_json(
        r#"{"requestId":2,"kind":"osk","status":"confirmed","text":"ALICE"}"#,
    )
    .unwrap();
    assert_eq!(web.bus().mem.read_utf16le(osk_out, 32), "ALICE");

    // 2. CLI Headless Auto-Confirm Mode (`PspMachine::new()`)
    let mut cli = PspMachine::new();
    let msg_params = 0x08B0_3000u32;
    cli.bus_mut()
        .mem
        .write_cstr(msg_params + 0x3C, 64, "Proceed?");
    cli.bus_mut().mem.write32(msg_params + 0x23C, 0x10); // Yes/No
    {
        let bus = cli.bus_mut();
        assert_eq!(
            bus.hle.sys_net.utility_msgdialog_init(msg_params, &bus.mem),
            0
        );
        // First update: INIT -> VISIBLE; second update: auto-confirms -> QUIT!
        bus.hle
            .sys_net
            .utility_update(&mut bus.mem, &mut bus.hle.io, &bus.config);
        bus.hle
            .sys_net
            .utility_update(&mut bus.mem, &mut bus.hle.io, &bus.config);
    }
    assert_eq!(
        cli.bus_mut().hle.sys_net.utility_get_status(),
        PSP_UTILITY_DIALOG_QUIT
    );
    assert_eq!(cli.bus().mem.read32(msg_params + 0x240), 1); // YES
}

#[test]
fn hle_sync_virtual_rtt_media_font_power_and_loopback_net() {
    let mut m = PspMachine::new();

    // 1. ThreadMan sync primitives: EventFlag, Mutex, LwMutex, Alarm, Callback
    let evf = m.bus_mut().hle.threads.create_event_flag("ev", 0, 0x01);
    assert_eq!(m.bus_mut().hle.threads.clear_event_flag(evf, 0), 0);
    let mut cpu_dummy = m.cpu().state().clone();
    {
        let bus = m.bus_mut();
        let (r, _) = bus
            .hle
            .threads
            .set_event_flag(evf, 0x06, &mut bus.mem, &mut cpu_dummy);
        assert_eq!(r, 0);
        let (r2, blocked) = bus.hle.threads.wait_event_flag(
            evf,
            0x06,
            0x20, // AND + CLEAR
            0x08B1_0000,
            0,
            true,
            false,
            &mut bus.mem,
            &mut cpu_dummy,
        );
        assert_eq!((r2, blocked), (0, false));
    }
    assert_eq!(m.bus().mem.read32(0x08B1_0000), 0x06);

    let mtx = m.bus_mut().hle.threads.create_mutex("mtx", 0, 0);
    {
        let bus = m.bus_mut();
        assert_eq!(
            bus.hle
                .threads
                .lock_mutex(mtx, 1, 0, true, &bus.mem, &mut cpu_dummy),
            (0, false)
        );
        assert_eq!(
            bus.hle.threads.unlock_mutex(mtx, 1, &mut cpu_dummy),
            (0, false)
        );
        assert_eq!(bus.hle.threads.delete_mutex(mtx), 0);
    }

    // 2. Virtual EDRAM RTT + CPU EDRAM Readback async flag (0x0100) + Stall update
    let rtt_fbp: u32 = 0x0408_0000;
    let dl_addr = 0x08B2_0000u32;
    let vtx_addr = 0x08B2_0400u32;
    let vtype = (7u32 << 2) | (3 << 7) | (1 << 23);
    for (i, &(x, y)) in [(40.0f32, 40.0f32), (160.0, 40.0), (100.0, 140.0)]
        .iter()
        .enumerate()
    {
        let a = vtx_addr + (i * 16) as u32;
        m.bus_mut().mem.write32(a, 0xFF00_FF80);
        m.bus_mut().mem.write32(a + 4, x.to_bits());
        m.bus_mut().mem.write32(a + 8, y.to_bits());
        m.bus_mut().mem.write32(a + 12, 0.5f32.to_bits());
    }
    let dl_cmds = [
        pack_ge_cmd(cmd::FBP, rtt_fbp & 0x00FF_FFFF),
        pack_ge_cmd(cmd::FBW, 512 | ((rtt_fbp >> 8) & 0x00FF_0000)),
        pack_ge_cmd(cmd::PSM, 3),
        pack_ge_cmd(cmd::REGION1, 0),
        pack_ge_cmd(cmd::REGION2, 479 | (271 << 10)),
        pack_ge_cmd(cmd::SCISSOR1, 0),
        pack_ge_cmd(cmd::SCISSOR2, 479 | (271 << 10)),
        pack_ge_cmd(cmd::XSCALE, encode_ge_float24(240.0)),
        pack_ge_cmd(cmd::YSCALE, encode_ge_float24(-136.0)),
        pack_ge_cmd(cmd::XPOS, encode_ge_float24(240.0)),
        pack_ge_cmd(cmd::YPOS, encode_ge_float24(136.0)),
        pack_ge_cmd(cmd::VTYPE, vtype),
        pack_ge_cmd(cmd::BASE, (vtx_addr >> 8) & 0x00FF_0000),
        pack_ge_cmd(cmd::VADDR, vtx_addr & 0x00FF_FFFF),
        pack_ge_cmd(cmd::PRIM, (3 << 16) | 3),
        pack_ge_cmd(cmd::FINISH, 0),
        pack_ge_cmd(cmd::END, 0),
    ];
    for (i, &w) in dl_cmds.iter().enumerate() {
        m.bus_mut().mem.write32(dl_addr + (i * 4) as u32, w);
    }
    let stall_at = dl_addr + 14 * 4; // Stall right before PRIM!
    let qid = {
        let bus = m.bus_mut();
        bus.ge.begin_frame();
        bus.hle
            .display
            .ge_enqueue(dl_addr, stall_at, -1, false, &mut bus.mem, &mut bus.ge)
    };
    assert_eq!(m.bus().hle.display.ge_list_sync(qid), 3); // Stalled
    {
        let bus = m.bus_mut();
        assert_eq!(
            bus.hle
                .display
                .ge_update_stall(qid, 0, &mut bus.mem, &mut bus.ge),
            0
        );
    }
    assert_eq!(m.bus().hle.display.ge_list_sync(qid), 0); // Finished
                                                          // Trigger async CPU readback request on RTT EDRAM range!
    assert_eq!(m.bus_mut().ge.request_edram_cpu_readback(rtt_fbp), Some(1));
    let mut gpu = GpuCommandBuffer::with_capacity(16 * 1024);
    m.bus_mut().ge.emit_gpu_commands(&mut gpu);
    let has_async_capture = gpu.iter().any(|c| {
        c.opcode == GpuCommandOpcode::CaptureVirtualRtt
            && (c.flags & CAPTURE_RTT_FLAG_ASYNC_CPU_READBACK) != 0
    });
    assert!(
        has_async_capture,
        "expected CaptureVirtualRtt with async CPU readback flag 0x0100"
    );

    // 3. sceFont procedural glyph rendering + optional BYO `psp-font` mount/clear
    let glyph_img = 0x08B3_0000u32;
    let glyph_buf = 0x08B3_0100u32;
    m.bus_mut().mem.write32(glyph_img, 2); // 8-bit grayscale
    m.bus_mut().mem.write16(glyph_img + 0x0C, 8);
    m.bus_mut().mem.write16(glyph_img + 0x0E, 8);
    m.bus_mut().mem.write16(glyph_img + 0x10, 8);
    m.bus_mut().mem.write32(glyph_img + 0x14, glyph_buf);
    {
        let bus = m.bus_mut();
        assert_eq!(
            bus.hle
                .sys_net
                .font_render_glyph(b'A' as u16, glyph_img, &mut bus.mem),
            0
        );
    }
    let mut pixels_on = 0usize;
    for i in 0..64u32 {
        if m.bus().mem.peek8(glyph_buf + i) == 0xFF {
            pixels_on += 1;
        }
    }
    assert!(pixels_on > 10, "expected rasterized open glyph 'A'");
    m.mount_firmware(firmware_ids::FONT, vec![1, 2, 3, 4])
        .unwrap();
    assert!(m.bus().font_firmware.is_some());
    m.clear_firmware(firmware_ids::FONT).unwrap();
    assert!(m.bus().font_firmware.is_none());

    // 4. scePower clock update + sceNetInet loopback send/recv echo
    assert_eq!(
        m.bus_mut().hle.sys_net.power_set_clock_freq(333, 333, 166),
        0
    );
    assert_eq!(m.bus().hle.sys_net.cpu_freq_mhz, 333);

    let sock = m.bus_mut().hle.sys_net.loopback_socket_open();
    m.bus_mut().mem.write_bytes(0x08B4_0000, b"PING-LOOPBACK");
    {
        let bus = m.bus_mut();
        assert_eq!(
            bus.hle
                .sys_net
                .loopback_send(sock, 0x08B4_0000, 13, &bus.mem),
            13
        );
        assert_eq!(
            bus.hle
                .sys_net
                .loopback_recv(sock, 0x08B4_0100, 32, &mut bus.mem),
            13
        );
    }
    assert_eq!(m.bus().mem.read_cstr(0x08B4_0100, 32), "PING-LOOPBACK");

    // 5. sceMpeg non-blocking AU advance + ms0:/ Slot 1 persistence export/import round-trip
    m.bus_mut().mem.write32(0x08B5_0000, 0x0410_0000);
    {
        let bus = m.bus_mut();
        assert_eq!(
            bus.hle
                .audio_media
                .mpeg_avc_decode(0x08B5_0000, 512, 0x08B5_0010, &mut bus.mem),
            0
        );
    }
    assert_eq!(m.bus().mem.read32(0x08B5_0010), 1);

    m.bus_mut()
        .hle
        .io
        .write_ms0_file("PSP/SAVEDATA/TEST/A.BIN", b"PERSIST".to_vec());
    let exported = m.export_media_bytes(media_slots::MEMORY_STICK);
    let mut m2 = PspMachine::new();
    m2.mount_media(
        media_slots::MEMORY_STICK,
        Box::new(MemoryBlockStorage::new_writable(exported)),
    )
    .unwrap();
    assert_eq!(
        m2.bus().hle.io.read_ms0_file("PSP/SAVEDATA/TEST/A.BIN"),
        Some(&b"PERSIST"[..])
    );
}

// ============================================================================
// 4. SaveState Split-Run Determinism & Latency (<= 50 ms), Dirty-Page Rewind,
//    CWCheat, DebugInspector, Stage 1 vs Stage 2 Parity, WasmulatorPsp ABI
// ============================================================================

#[test]
fn savestate_split_run_determinism_and_latency_within_50ms() {
    let mut continuous = PspMachine::new();
    let mut split = PspMachine::new();

    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = button_bits::RIGHT | button_bits::B;
    inp.pad_axes[0] = [12_000, 8_000, 0, 0, 0, 0];

    let _ = run_frames(&mut continuous, 8, &inp);
    let _ = run_frames(&mut split, 8, &inp);

    let t_save = Instant::now();
    let blob = save_machine_state(&split, PSP_SCHEMA_VERSION, true).unwrap();
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;

    let (_, cont_audio, cont_gpu) = run_frames(&mut continuous, 6, &inp);

    // Corrupt split machine by running extra frames with different input, then restore!
    let _ = run_frames(&mut split, 4, &InputFrame::neutral());
    let t_load = Instant::now();
    load_machine_state(
        &mut split,
        &blob,
        PSP_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!(
        "SaveState latency: save={save_ms:.2} ms, load={load_ms:.2} ms, size={} bytes",
        blob.len()
    );

    let (_, split_audio, split_gpu) = run_frames(&mut split, 6, &inp);

    assert_eq!(
        cont_gpu.as_bytes(),
        split_gpu.as_bytes(),
        "WGP1 stream must be bit-exact across SaveState split-run"
    );
    assert_eq!(
        cont_audio, split_audio,
        "48 kHz audio must be bit-exact across SaveState split-run"
    );
    assert_eq!(continuous.cpu().state(), split.cpu().state());
    assert_eq!(
        continuous.bus().mem.read32(0x0890_2D00),
        split.bus().mem.read32(0x0890_2D00)
    );

    // Strict latency budget: <= 50 ms in release builds (debug opt-level=0 skips timing gate).
    if !cfg!(debug_assertions) {
        assert!(
            save_ms <= 50.0,
            "SaveState save latency {save_ms:.2} ms exceeded 50.0 ms"
        );
        assert!(
            load_ms <= 50.0,
            "SaveState load latency {load_ms:.2} ms exceeded 50.0 ms"
        );
    }
}

#[test]
fn dirty_page_rewind_roundtrip_determinism() {
    let mut m = PspMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 6,
        max_bytes: 64 * 1024 * 1024,
        schema_version: PSP_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(4096);

    let mut frame_counters = Vec::new();
    for f in 0..18u64 {
        let mut inp = InputFrame::neutral();
        inp.pad_axes[0][0] = ((f as i16) * 1000).clamp(-32_000, 32_000);
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        let stats = m.run_frame(&mut ctx).unwrap();
        frame_counters.push(m.bus().mem.read32(0x0890_2D00));
        rewind
            .record_machine_frame(&mut m, stats.frame_number, inp)
            .unwrap();
    }

    assert!(rewind.stats().keyframes_stored >= 3);
    // Rewind 7 frames (crossing a stride-6 keyframe boundary + headless micro-replay!)
    let landed = rewind.rewind_frames(7, &mut m, &mut fb).unwrap();
    assert_eq!(landed, 11);
    assert_eq!(m.bus().mem.read32(0x0890_2D00), frame_counters[10]);
}

#[test]
fn cwcheat_static_and_pointer_ram_writes() {
    let mut m = PspMachine::new();
    let mut engine = CheatEngine::new();

    // Static 32-bit CWCheat at user RAM offset 0x0015_0000 -> 0x0895_0000
    engine
        .parse_and_add(SystemId::Psp, "Coins", "_L 0x20150000 0x0000270F")
        .unwrap();
    // Dynamic 0x6 pointer CWCheat: base ptr at 0x0895_0010 -> points to 0x0895_0100, +0x10 = 0xBEEF
    m.bus_mut().mem.write32(0x0895_0010, 0x0895_0100);
    engine
        .parse_and_add(
            SystemId::Psp,
            "PtrWrite",
            "_L 0x60150010 0x0000BEEF\n_L 0x00010001 0x00000010",
        )
        .unwrap();

    m.sync_cheats(engine.table());
    assert_eq!(m.bus().mem.read32(0x0895_0000), 9999);

    let applied = engine.apply_frame_to_inspector(&mut m);
    assert!(applied >= 2);
    assert_eq!(m.bus().mem.read16(0x0895_0110), 0xBEEF);
}

#[test]
fn debug_inspector_regs_disasm_memory_and_breakpoints() {
    // Tiny program: addiu $v0, $zero, 42; sw $v0, 0($t0); addiu $v0, $v0, 1; j loop
    let prog = [
        (0x0F << 26) | (8 << 16) | 0x0890,             // lui $t0, 0x0890
        (0x0D << 26) | (8 << 21) | (8 << 16) | 0x2000, // ori $t0, $t0, 0x2000
        (0x09 << 26) | (2 << 16) | 42,                 // addiu $v0, $zero, 42
        (0x2B << 26) | (8 << 21) | (2 << 16),          // sw $v0, 0($t0)
        (0x09 << 26) | (2 << 21) | (2 << 16) | 1,      // addiu $v0, $v0, 1
        (0x02 << 26) | (0x0890_0008 >> 2),             // j 0x0890_0008
        0,
    ];
    let elf = build_mini_elf(&prog, &[]);
    let mut m = PspMachine::new();
    m.load_executable_bytes(elf).unwrap();

    assert_eq!(m.cpu_count(), 1);
    assert_eq!(m.memory_regions().len(), 5);

    let regs = m.read_registers(0);
    assert!(regs.iter().any(|r| r.name == "$v0"));
    assert!(regs.iter().any(|r| r.name == "$f0"));
    assert!(regs.iter().any(|r| r.name == "S000"));
    assert!(regs.iter().any(|r| r.name == "VCR_CC"));

    assert!(m.write_register(0, "$t1", 0x1234_5678));
    assert_eq!(m.cpu().gpr(9), 0x1234_5678);
    assert!(m.write_register(0, "S000", 3.25f32.to_bits()));
    assert_eq!(m.cpu().vfpu().regs[0][0][0], 3.25f32.to_bits());

    let disasm = m.disassemble(0, 0x0890_0000, 3);
    assert_eq!(disasm.len(), 3);
    assert!(disasm[0].text.contains("lui"));
    assert!(disasm[2].text.contains("addiu"));

    // Execution breakpoint at 0x0890_0010 (`addiu $v0, $v0, 1`)
    let bp = m.set_breakpoint(0, 0x0890_0010, BreakpointKind::Execute);
    let mut fb = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    let inp = InputFrame::neutral();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    let step = m.step_cycles(100, &mut ctx).unwrap();
    assert_eq!(step.hit_breakpoint, Some(bp));
    assert_eq!(m.cpu().pc(), 0x0890_0010);
    assert_eq!(m.bus().mem.read32(0x0890_2000), 42);
    m.clear_breakpoint(bp);

    let vstat = m.inspect_video_state();
    assert_eq!(vstat.layers.len(), 3);
    assert!(vstat
        .extra_registers
        .iter()
        .any(|r| r.name == "GE_3D_SCALE"));
}

#[test]
fn stage1_ir_and_stage2_wasm_jit_produce_bit_exact_wgp1_and_audio() {
    let mut stage1 = PspMachine::with_config(PspConfig::default().with_use_wasm_jit(false));
    let mut stage2 = PspMachine::with_config(PspConfig::default().with_use_wasm_jit(true));

    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = button_bits::LEFT | button_bits::Y;
    inp.pad_axes[0] = [-18_000, 14_000, 0, 0, 0, 0];

    let (fb1, aud1, gpu1) = run_frames(&mut stage1, 20, &inp);
    let (fb2, aud2, gpu2) = run_frames(&mut stage2, 20, &inp);

    assert!(
        stage2.jit().compilations() > 0,
        "expected Stage 2 WasmJitBackend to compile hot blocks"
    );
    assert_eq!(
        gpu1.as_bytes(),
        gpu2.as_bytes(),
        "WGP1 SHADER_PSP_GU command buffer must be bit-exact between Stage 1 & Stage 2"
    );
    assert_eq!(
        aud1, aud2,
        "48 kHz audio must be bit-exact between Stage 1 & Stage 2"
    );
    assert_eq!(
        fb1.presented_pixels(0),
        fb2.presented_pixels(0),
        "SW3D framebuffer must be bit-exact between Stage 1 & Stage 2"
    );
    assert_eq!(stage1.cpu().state(), stage2.cpu().state());
}

#[test]
fn wasmulator_psp_hybrid_abi_end_to_end() {
    let mut wasm = WasmulatorPsp::new();
    let desc = wasm.descriptor_json();
    assert!(desc.contains("\"PSP\""));
    assert!(desc.contains("\"psp-font\""));
    assert!(desc.contains("\"lx\""));

    wasm.set_psp_3d_scale(3);
    assert_eq!(wasm.bridge().machine().config().internal_3d_scale, 3);
    assert!(!wasm.bridge().machine().config().software_3d_enabled);
    assert!(wasm.poll_utility_dialog_json().is_empty());

    let audio_frames = wasm.run_frame(0.5, true).unwrap();
    assert!(audio_frames >= 700);
    assert!(wasm.gpu_cmd_buffer_len() > 12);
    assert_eq!(wasm.frame_number(), 1);

    let state = wasm.save_state(true).unwrap();
    wasm.run_frame(0.5, true).unwrap();
    assert_eq!(wasm.frame_number(), 2);
    wasm.load_state(&state, true).unwrap();
    assert_eq!(wasm.bridge().machine().frame_number(), 1);
    wasm.run_frame(0.5, true).unwrap();
    assert_eq!(wasm.frame_number(), 2);

    // Export Memory Stick container (`WMS0` magic)
    let ms0 = wasm.export_media(media_slots::MEMORY_STICK);
    assert_eq!(&ms0[0..4], b"WMS0");

    // Reset works cleanly
    wasm.reset(true);
    assert_eq!(wasm.frame_number(), 0);
}

#[test]
fn hle_atrac3plus_mp3_display_formats_ctrl_latch_rtc_and_lwmutex() {
    use wasmulator_sound_psp::{
        ATRAC3PLUS_SAMPLES_PER_FRAME, ATRAC3PLUS_SUBFORMAT_GUID, WAVE_FORMAT_EXTENSIBLE,
    };

    let mut m = PspMachine::with_config(PspConfig::default().with_software_3d_enabled(false));

    // 1. sceAtrac3plus: RIFF/WAVE AT3+ container decode through HLE AudioMediaHleState
    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&0u32.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&40u32.to_le_bytes());
    wav.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&44_100u32.to_le_bytes());
    wav.extend_from_slice(&8000u32.to_le_bytes());
    wav.extend_from_slice(&384u16.to_le_bytes());
    wav.extend_from_slice(&0u16.to_le_bytes());
    wav.extend_from_slice(&22u16.to_le_bytes());
    wav.extend_from_slice(&(ATRAC3PLUS_SAMPLES_PER_FRAME as u16).to_le_bytes());
    wav.extend_from_slice(&3u32.to_le_bytes());
    wav.extend_from_slice(&ATRAC3PLUS_SUBFORMAT_GUID);
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(384u32 * 2).to_le_bytes());
    for i in 0..(384 * 2) {
        wav.push(((i * 29 + 7) & 0xFF) as u8);
    }
    let riff_sz = (wav.len() - 8) as u32;
    wav[4..8].copy_from_slice(&riff_sz.to_le_bytes());

    let at3_addr = 0x08B6_0000u32;
    let at3_out = 0x08B6_4000u32;
    let at3_samples = 0x08B6_2000u32;
    let at3_end = 0x08B6_2004u32;
    let at3_rem = 0x08B6_2008u32;
    m.bus_mut().mem.write_bytes(at3_addr, &wav);
    let at3_id = {
        let bus = m.bus_mut();
        bus.hle
            .audio_media
            .atrac_set_data_and_get_id(at3_addr, wav.len() as u32, &bus.mem)
    };
    assert!(at3_id >= 0);
    {
        let bus = m.bus_mut();
        assert_eq!(
            bus.hle.audio_media.atrac_decode_data(
                at3_id,
                at3_out,
                at3_samples,
                at3_end,
                at3_rem,
                &mut bus.mem
            ),
            0
        );
    }
    assert_eq!(
        m.bus().mem.read32(at3_samples),
        ATRAC3PLUS_SAMPLES_PER_FRAME as u32
    );
    assert_eq!(m.bus().mem.read32(at3_end), 0);
    assert_eq!(m.bus_mut().hle.audio_media.atrac_release(at3_id), 0);

    // 2. sceMp3: MPEG-1 Layer III frame decode through HLE AudioMediaHleState
    let mut mp3_frame = vec![0u8; 417];
    mp3_frame[0] = 0xFF;
    mp3_frame[1] = 0xFB;
    mp3_frame[2] = 0x90;
    mp3_frame[3] = 0x00;
    let mp3_src = 0x08B7_0000u32;
    let mp3_out_buf = 0x08B7_1000u32;
    let mp3_arg = 0x08B7_4000u32;
    let mp3_out_ptr = 0x08B7_4100u32;
    m.bus_mut().mem.write_bytes(mp3_src, &mp3_frame);
    m.bus_mut().mem.write32(mp3_arg + 16, mp3_src);
    m.bus_mut()
        .mem
        .write32(mp3_arg + 20, mp3_frame.len() as u32);
    m.bus_mut().mem.write32(mp3_arg + 24, mp3_out_buf);
    m.bus_mut().mem.write32(mp3_arg + 28, 1152 * 4);
    let mp3_h = {
        let bus = m.bus_mut();
        bus.hle.audio_media.mp3_reserve_handle(mp3_arg, &bus.mem)
    };
    assert!(mp3_h >= 0);
    let mp3_bytes = {
        let bus = m.bus_mut();
        bus.hle
            .audio_media
            .mp3_decode(mp3_h, mp3_out_ptr, &mut bus.mem)
    };
    assert_eq!(mp3_bytes, 1152 * 4);
    assert_eq!(m.bus().mem.read32(mp3_out_ptr), mp3_out_buf);
    assert_eq!(m.bus_mut().hle.audio_media.mp3_release_handle(mp3_h), 0);

    // 3. sceDisplay 2D EDRAM pixel formats: 5650, 5551, 4444, 8888
    let mut fb = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    // Format 0 (RGB565): pure red (0x001F) at (0,0)
    m.bus_mut().mem.write16(0x0400_0000, 0x001F);
    {
        let bus = m.bus_mut();
        bus.ge.begin_frame();
        bus.hle
            .display
            .set_frame_buf(0x0400_0000, 512, 0, 1, &mut bus.ge);
        fb.begin_frame();
        bus.hle
            .display
            .present_frame(&mut fb, &bus.mem, &mut bus.ge, &bus.config);
    }
    let p0 = fb.presented_pixels(0).unwrap();
    assert_eq!((p0[0], p0[1], p0[2], p0[3]), (255, 0, 0, 255));

    // Format 1 (ABGR5551): pure green (0x03E0) at (0,0)
    m.bus_mut().mem.write16(0x0400_0000, 0x03E0);
    {
        let bus = m.bus_mut();
        bus.hle
            .display
            .set_frame_buf(0x0400_0000, 512, 1, 1, &mut bus.ge);
        fb.begin_frame();
        bus.hle
            .display
            .present_frame(&mut fb, &bus.mem, &mut bus.ge, &bus.config);
    }
    let p1 = fb.presented_pixels(0).unwrap();
    assert_eq!((p1[0], p1[1], p1[2], p1[3]), (0, 255, 0, 255));

    // Format 2 (ABGR4444): pure blue (0x0F00) at (0,0)
    m.bus_mut().mem.write16(0x0400_0000, 0x0F00);
    {
        let bus = m.bus_mut();
        bus.hle
            .display
            .set_frame_buf(0x0400_0000, 512, 2, 1, &mut bus.ge);
        fb.begin_frame();
        bus.hle
            .display
            .present_frame(&mut fb, &bus.mem, &mut bus.ge, &bus.config);
    }
    let p2 = fb.presented_pixels(0).unwrap();
    assert_eq!((p2[0], p2[1], p2[2], p2[3]), (0, 0, 255, 255));

    // Format 3 (ABGR8888): RGBA(0x12, 0x34, 0x56, 0xFF) at (0,0)
    m.bus_mut().mem.write32(0x0400_0000, 0xFF56_3412);
    {
        let bus = m.bus_mut();
        bus.hle
            .display
            .set_frame_buf(0x0400_0000, 512, 3, 1, &mut bus.ge);
        fb.begin_frame();
        bus.hle
            .display
            .present_frame(&mut fb, &bus.mem, &mut bus.ge, &bus.config);
    }
    let p3 = fb.presented_pixels(0).unwrap();
    assert_eq!((p3[0], p3[1], p3[2], p3[3]), (0x12, 0x34, 0x56, 0xFF));

    // 4. sceCtrl negative read, latch transitions, and HOLD switch
    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = button_bits::A | button_bits::L;
    let cfg = m.config();
    m.bus_mut().hle.ctrl.update_from_input(&inp, 1000, &cfg);
    let latch = m.bus_mut().hle.ctrl.read_latch(true);
    let neg_samples = m.bus().hle.ctrl.read_samples(1, false);
    let expected_mask = psp_ctrl::CIRCLE | psp_ctrl::LTRIGGER;
    assert_eq!(latch.ui_make, expected_mask);
    assert_eq!(neg_samples[0].buttons, !expected_mask);

    // HOLD switch (`pad_buttons[0] & bit 13`) silences all gameplay buttons & centers analog
    let mut hold_inp = inp;
    hold_inp.pad_buttons[0] |= 1 << 13;
    hold_inp.pad_axes[0] = [30_000, -30_000, 0, 0, 0, 0];
    m.bus_mut()
        .hle
        .ctrl
        .update_from_input(&hold_inp, 2000, &cfg);
    let pos_samples = m.bus().hle.ctrl.read_samples(1, true);
    assert_eq!(pos_samples[0].buttons, psp_ctrl::HOLD);
    assert_eq!(pos_samples[0].lx, 128);
    assert_eq!(pos_samples[0].ly, 128);

    // 5. sceRtc deterministic tick conversion + LwMutex + Alarm
    let dt_addr = 0x08B8_0100u32;
    wasmulator_psp::hle::SysNetHleState::write_psp_datetime(
        &mut m.bus_mut().mem,
        dt_addr,
        5_000_000,
    );
    assert_eq!(m.bus().mem.read16(dt_addr), 2025);
    assert_eq!(m.bus().mem.read16(dt_addr + 10), 5);

    let lw_addr = 0x08B8_0200u32;
    let mut cpu_dummy = m.cpu().state().clone();
    {
        let bus = m.bus_mut();
        assert_eq!(
            bus.hle
                .threads
                .create_lw_mutex(lw_addr, "lw", 0, 0, &mut bus.mem),
            0
        );
        assert_eq!(
            bus.hle
                .threads
                .lock_lw_mutex(lw_addr, 1, 0, true, &mut bus.mem, &mut cpu_dummy),
            (0, false)
        );
        assert_eq!(
            bus.hle
                .threads
                .unlock_lw_mutex(lw_addr, 1, &mut bus.mem, &mut cpu_dummy),
            (0, false)
        );
        assert_eq!(bus.hle.threads.delete_lw_mutex(lw_addr), 0);
        let alarm = bus.hle.threads.set_alarm(500, 0x0890_0100, 0);
        assert!(alarm > 0);
        assert_eq!(bus.hle.threads.cancel_alarm(alarm), 0);
    }
}

#[test]
fn hle_real_rom_nids_ge_get_cmd_kernel_lib_power_int_and_dmac() {
    use wasmulator_cpu_mips_allegrex::reg;
    use wasmulator_psp::hle::{resolve_nid, SyscallId};

    // 1. Verify exact NID resolution for all real-ROM PSPBench / PSPSDK imports
    assert_eq!(
        resolve_nid("sceGe_user", 0xDC93_CFEF),
        Some(SyscallId::GeGetCmd)
    );
    assert_eq!(
        resolve_nid("Kernel_Library", 0x0929_68F4),
        Some(SyscallId::KernelCpuSuspendIntr)
    );
    assert_eq!(
        resolve_nid("Kernel_Library", 0x5F10_D406),
        Some(SyscallId::KernelCpuResumeIntr)
    );
    assert_eq!(
        resolve_nid("Kernel_Library", 0x1839_852A),
        Some(SyscallId::KernelMemcpy)
    );
    assert_eq!(
        resolve_nid("Kernel_Library", 0xA089_ECA4),
        Some(SyscallId::KernelMemset)
    );
    assert_eq!(
        resolve_nid("scePower", 0xFDB5_BFE9),
        Some(SyscallId::PowerGetCpuClockFrequencyInt)
    );
    assert_eq!(
        resolve_nid("scePower", 0xBD68_1969),
        Some(SyscallId::PowerGetBusClockFrequencyInt)
    );
    assert_eq!(
        resolve_nid("sceDmac", 0x617F_3FE6),
        Some(SyscallId::DmacMemcpy)
    );
    assert_eq!(
        resolve_nid("UtilsForUser", 0xBFA9_8062),
        Some(SyscallId::KernelDcacheInvalidateRange)
    );
    assert_eq!(
        resolve_nid("StdioForUser", 0x172D_316E),
        Some(SyscallId::KernelStdin)
    );
    assert_eq!(
        resolve_nid("StdioForUser", 0xA6BA_B2E9),
        Some(SyscallId::KernelStdout)
    );
    assert_eq!(
        resolve_nid("StdioForUser", 0xF78B_A90A),
        Some(SyscallId::KernelStderr)
    );
    assert_eq!(
        resolve_nid("ModuleMgrForUser", 0xD675_EBB8),
        Some(SyscallId::KernelSelfStopUnloadModule)
    );

    let mut m = PspMachine::new();
    let call_sys = |m: &mut PspMachine, id: SyscallId, a0: u32, a1: u32, a2: u32| -> u32 {
        let mut cpu = m.cpu().state().clone();
        cpu.write_gpr(reg::A0 as u8, a0);
        cpu.write_gpr(reg::A1 as u8, a1);
        cpu.write_gpr(reg::A2 as u8, a2);
        let bus = m.bus_mut();
        let cfg = bus.config;
        let has_font = bus.font_firmware.is_some();
        bus.hle.dispatch_syscall(
            id as u32,
            &mut cpu,
            &mut bus.mem,
            &mut bus.ge,
            &mut bus.audio,
            &mut bus.sas,
            bus.umd.as_mut(),
            has_font,
            &cfg,
        );
        cpu.read_gpr(reg::V0 as u8)
    };

    // 2. sceGeGetCmd returns ((cmd << 24) | arg24) for 0..=255 and invalid-index error >= 256
    m.bus_mut()
        .ge
        .state
        .apply_register_cmd(cmd::FBP, 0x08_8000, 0);
    m.bus_mut().ge.state.apply_register_cmd(cmd::PSM, 3, 0);
    assert_eq!(
        call_sys(&mut m, SyscallId::GeGetCmd, u32::from(cmd::FBP), 0, 0),
        (u32::from(cmd::FBP) << 24) | 0x08_8000
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::GeGetCmd, u32::from(cmd::PSM), 0, 0),
        (u32::from(cmd::PSM) << 24) | 3
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::GeGetCmd, 300, 0, 0),
        0x8000_0107
    );

    // 3. sceKernelCpuSuspendIntr / sceKernelCpuResumeIntr
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelCpuSuspendIntr, 0, 0, 0),
        1
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelCpuSuspendIntr, 0, 0, 0),
        0
    );
    assert_eq!(call_sys(&mut m, SyscallId::KernelCpuResumeIntr, 1, 0, 0), 0);
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelCpuSuspendIntr, 0, 0, 0),
        1
    );
    assert_eq!(call_sys(&mut m, SyscallId::KernelCpuResumeIntr, 1, 0, 0), 0);

    // 4. scePowerGetCpuClockFrequencyInt / scePowerGetBusClockFrequencyInt
    assert_eq!(
        call_sys(&mut m, SyscallId::PowerGetCpuClockFrequencyInt, 0, 0, 0),
        222
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::PowerGetBusClockFrequencyInt, 0, 0, 0),
        111
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::PowerSetClockFrequency, 333, 333, 166),
        0
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::PowerGetCpuClockFrequencyInt, 0, 0, 0),
        333
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::PowerGetBusClockFrequencyInt, 0, 0, 0),
        166
    );

    // 5. sceKernelMemset, sceKernelMemcpy, and sceDmacMemcpy (RAM <-> RAM & RAM <-> EDRAM)
    let ram_src = 0x08B9_0000u32;
    let ram_dst = 0x08B9_1000u32;
    let vram_buf = 0x0410_0000u32;
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelMemset, ram_src, 0xAB, 256),
        ram_src
    );
    assert_eq!(m.bus().mem.peek8(ram_src), 0xAB);
    assert_eq!(m.bus().mem.peek8(ram_src + 255), 0xAB);

    // RAM -> EDRAM via sceDmacMemcpy (returns 0)
    assert_eq!(
        call_sys(&mut m, SyscallId::DmacMemcpy, vram_buf, ram_src, 256),
        0
    );
    assert_eq!(m.bus().mem.peek8(vram_buf), 0xAB);
    assert_eq!(m.bus().mem.peek8(vram_buf + 255), 0xAB);

    // EDRAM -> RAM via sceKernelMemcpy (returns dst)
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelMemcpy, ram_dst, vram_buf, 256),
        ram_dst
    );
    assert_eq!(m.bus().mem.peek8(ram_dst), 0xAB);
    assert_eq!(m.bus().mem.peek8(ram_dst + 255), 0xAB);

    // Overlapping RAM -> RAM copy
    m.bus_mut().mem.write_bytes(ram_src, b"ABCDEFGH");
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelMemcpy, ram_src + 2, ram_src, 6),
        ram_src + 2
    );
    let mut overlap = [0u8; 8];
    m.bus().mem.read_bytes(ram_src, &mut overlap);
    assert_eq!(&overlap, b"ABABCDEF");

    // 6. StdioForUser & UtilsForUser cache invalidate
    assert_eq!(call_sys(&mut m, SyscallId::KernelStdin, 0, 0, 0), 0);
    assert_eq!(call_sys(&mut m, SyscallId::KernelStdout, 0, 0, 0), 1);
    assert_eq!(call_sys(&mut m, SyscallId::KernelStderr, 0, 0, 0), 2);
    assert_eq!(
        call_sys(
            &mut m,
            SyscallId::KernelDcacheInvalidateRange,
            ram_src,
            256,
            0
        ),
        0
    );
}

#[test]
fn textured_3d_savestate_rewind_fast_forward_and_sw3d_opaque_alpha() {
    use wasmulator_psp_ge::TexturePixelFormat;

    // Run synthetic smoke machine, inject a textured 3D display list with alpha=0 vertices,
    // and verify:
    // 1. SW3D forces A=255 on every presented pixel (no alpha/stencil leak).
    // 2. Fast-Forward (present_video=false) does NOT advance TextureCache uploaded hashes.
    // 3. SaveState save -> load -> run_frame(gpu_commands: Some) never panics on TextureCache.
    // 4. 30-frame Rewind round-trip on active textured 3D never panics and emits fresh WGP1.
    let mut m = PspMachine::new();
    let mut fb = OwnedFramebuffer::new_single(PSP_SCREEN_WIDTH, PSP_SCREEN_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    let mut gpu = GpuCommandBuffer::with_capacity(64 * 1024);

    let tex_addr = 0x08B0_0000u32;
    let vtx_addr = 0x08B0_2000u32;
    let dl_addr = 0x08B0_4000u32;

    let setup_textured_dl = |m: &mut PspMachine| {
        for i in 0..16u32 {
            // Texture with A=0x00 to explicitly test SW3D A=255 LCD clamping!
            m.bus_mut().mem.write32(tex_addr + i * 4, 0x0040_80E0);
        }
        // Through-mode textured sprite: u16 uv + 8888 color (A=0) + f32 pos
        m.bus_mut().mem.write16(vtx_addr, 0);
        m.bus_mut().mem.write16(vtx_addr + 2, 0);
        m.bus_mut().mem.write32(vtx_addr + 4, 0x00FF_FFFF);
        m.bus_mut().mem.write32(vtx_addr + 8, 10.0f32.to_bits());
        m.bus_mut().mem.write32(vtx_addr + 12, 10.0f32.to_bits());
        m.bus_mut().mem.write32(vtx_addr + 16, 0.0f32.to_bits());

        m.bus_mut().mem.write16(vtx_addr + 20, 4);
        m.bus_mut().mem.write16(vtx_addr + 22, 4);
        m.bus_mut().mem.write32(vtx_addr + 24, 0x00FF_FFFF);
        m.bus_mut().mem.write32(vtx_addr + 28, 120.0f32.to_bits());
        m.bus_mut().mem.write32(vtx_addr + 32, 120.0f32.to_bits());
        m.bus_mut().mem.write32(vtx_addr + 36, 0.0f32.to_bits());

        let dl = [
            pack_ge_cmd(cmd::CLEAR, 0),
            pack_ge_cmd(cmd::OFFSETADDR, 0),
            pack_ge_cmd(cmd::TMODE, 0),
            pack_ge_cmd(cmd::FBP, 0),
            pack_ge_cmd(cmd::FBW, 512),
            pack_ge_cmd(cmd::REGION1, 0),
            pack_ge_cmd(cmd::REGION2, 479 | (271 << 10)),
            pack_ge_cmd(cmd::SCISSOR1, 0),
            pack_ge_cmd(cmd::SCISSOR2, 479 | (271 << 10)),
            pack_ge_cmd(cmd::TME, 1),
            pack_ge_cmd(cmd::TPSM, TexturePixelFormat::Psm8888 as u32),
            pack_ge_cmd(cmd::TBP0, tex_addr & 0x00FF_FFFF),
            pack_ge_cmd(cmd::TBW0, ((tex_addr >> 8) & 0x00FF_0000) | 4),
            pack_ge_cmd(cmd::TSIZE0, 2 | (2 << 8)), // 4×4
            pack_ge_cmd(cmd::TFUNC, 3 | (1 << 8)),  // Replace + tex alpha
            pack_ge_cmd(cmd::VTYPE, (1 << 23) | 2 | (7 << 2) | (3 << 7)),
            pack_ge_cmd(cmd::BASE, (vtx_addr >> 8) & 0x00FF_0000),
            pack_ge_cmd(cmd::VADDR, vtx_addr & 0x00FF_FFFF),
            pack_ge_cmd(cmd::PRIM, (6 << 16) | 2),
            pack_ge_cmd(cmd::END, 0),
        ];
        for (i, &w) in dl.iter().enumerate() {
            m.bus_mut().mem.write32(dl_addr + (i as u32) * 4, w);
        }
    };

    setup_textured_dl(&mut m);

    // 1. Fast-Forward (present_video = false): must NOT mark texture uploaded!
    {
        let bus = m.bus_mut();
        bus.ge.begin_frame();
        bus.hle
            .display
            .ge_enqueue(dl_addr, 0, -1, false, &mut bus.mem, &mut bus.ge);
    }
    let inp = InputFrame::neutral();
    gpu.clear();
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio).with_present_video(false);
        ctx.gpu_commands = Some(&mut gpu);
        m.run_frame(&mut ctx).unwrap();
    }
    assert_eq!(m.bus().ge.tex_cache.uploaded_len(), 0);
    assert!(gpu.is_empty());

    // 2. Execute textured list + present SW3D -> all pixels must have A == 255!
    {
        let bus = m.bus_mut();
        bus.ge.begin_frame();
        bus.hle
            .display
            .ge_enqueue(dl_addr, 0, -1, false, &mut bus.mem, &mut bus.ge);
        gpu.clear();
        bus.ge.emit_gpu_commands(&mut gpu);
        assert!(
            gpu.iter()
                .any(|c| c.opcode == GpuCommandOpcode::UploadTexture),
            "first presented frame after fast-forward must still emit UploadTexture"
        );
        fb.begin_frame();
        bus.hle
            .display
            .present_frame(&mut fb, &bus.mem, &mut bus.ge, &bus.config);
    }
    let pixels = fb.presented_pixels(0).unwrap();
    assert!(
        pixels.chunks_exact(4).all(|px| px[3] == 255),
        "SW3D LCD presentation must clamp A=255 on all pixels"
    );

    // 3. SaveState -> LoadState -> textured draw + emit_gpu_commands must NEVER panic!
    let saved = save_machine_state(&m, PSP_SCHEMA_VERSION, true).unwrap();
    load_machine_state(
        &mut m,
        &saved,
        PSP_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    {
        let bus = m.bus_mut();
        bus.ge.begin_frame();
        bus.hle
            .display
            .ge_enqueue(dl_addr, 0, -1, false, &mut bus.mem, &mut bus.ge);
        gpu.clear();
        bus.ge.emit_gpu_commands(&mut gpu);
        assert!(gpu
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::UploadTexture));
    }

    // 4. 30-frame Rewind with stride=6 on active machine (using RewindBuffer::rewind_frames_with_gpu)
    let mut rw = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 6,
        max_bytes: 64 * 1024 * 1024,
        schema_version: PSP_SCHEMA_VERSION,
    });
    let f0 = m.frame_number();
    rw.record_machine_frame(&mut m, f0, inp).unwrap();
    for _ in 0..36 {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.run_frame(&mut ctx).unwrap();
        let fn_cur = m.frame_number();
        rw.record_machine_frame(&mut m, fn_cur, inp).unwrap();
    }
    gpu.clear();
    let target = rw
        .rewind_frames_with_gpu(30, &mut m, &mut fb, Some(&mut gpu))
        .unwrap();
    assert_eq!(target, m.frame_number());
    assert!(
        gpu.iter()
            .any(|c| c.opcode == GpuCommandOpcode::UploadTexture),
        "rewind_frames_with_gpu on an active textured 3D frame must emit UploadTexture without panic"
    );
    // A brand-new textured draw immediately after rewind must also succeed and upload cleanly!
    {
        let bus = m.bus_mut();
        bus.mem.write32(tex_addr, 0x00FF_1122);
        bus.ge.begin_frame();
        bus.hle
            .display
            .ge_enqueue(dl_addr, 0, -1, false, &mut bus.mem, &mut bus.ge);
        gpu.clear();
        bus.ge.emit_gpu_commands(&mut gpu);
        assert!(gpu
            .iter()
            .any(|c| c.opcode == GpuCommandOpcode::UploadTexture));
    }
}

#[test]
fn hle_async_io_volatile_mem_threadman_refer_and_ctrl_vblank_yield() {
    use wasmulator_cpu_mips_allegrex::reg;
    use wasmulator_psp::hle::{resolve_nid, SyscallId};

    // 1. Verify NID resolution for all newly added Phase 5 QA HLE syscalls
    assert_eq!(
        resolve_nid("IoFileMgrForUser", 0x89AA_9906),
        Some(SyscallId::IoOpenAsync)
    );
    assert_eq!(
        resolve_nid("IoFileMgrForUser", 0xA0B5_A7C2),
        Some(SyscallId::IoReadAsync)
    );
    assert_eq!(
        resolve_nid("IoFileMgrForUser", 0x0FAC_AB19),
        Some(SyscallId::IoWriteAsync)
    );
    assert_eq!(
        resolve_nid("IoFileMgrForUser", 0xFF59_40B6),
        Some(SyscallId::IoCloseAsync)
    );
    assert_eq!(
        resolve_nid("IoFileMgrForUser", 0xE23E_EC33),
        Some(SyscallId::IoWaitAsync)
    );
    assert_eq!(
        resolve_nid("IoFileMgrForUser", 0x3251_EA56),
        Some(SyscallId::IoPollAsync)
    );
    assert_eq!(
        resolve_nid("IoFileMgrForUser", 0xB293_727F),
        Some(SyscallId::IoChangeAsyncPriority)
    );
    assert_eq!(
        resolve_nid("sceSuspendForUser", 0x3E02_71D3),
        Some(SyscallId::KernelVolatileMemLock)
    );
    assert_eq!(
        resolve_nid("sceSuspendForUser", 0xA14F_40B2),
        Some(SyscallId::KernelVolatileMemTryLock)
    );
    assert_eq!(
        resolve_nid("sceSuspendForUser", 0xA569_E425),
        Some(SyscallId::KernelVolatileMemUnlock)
    );
    assert_eq!(
        resolve_nid("SysMemUserForUser", 0x13A5_ABEF),
        Some(SyscallId::KernelPrintf)
    );
    assert_eq!(
        resolve_nid("SysMemUserForUser", 0x7591_C7DB),
        Some(SyscallId::KernelSetCompiledSdkVersion)
    );
    assert_eq!(
        resolve_nid("SysMemUserForUser", 0xFC11_4573),
        Some(SyscallId::KernelGetCompiledSdkVersion)
    );
    assert_eq!(
        resolve_nid("ThreadManForUser", 0xBC6F_EBC5),
        Some(SyscallId::KernelReferSemaStatus)
    );
    assert_eq!(
        resolve_nid("ThreadManForUser", 0xA66B_0120),
        Some(SyscallId::KernelReferEventFlagStatus)
    );
    assert_eq!(
        resolve_nid("ThreadManForUser", 0x9441_6130),
        Some(SyscallId::KernelGetThreadmanIdList)
    );

    let mut m = PspMachine::new();
    let call_sys = |m: &mut PspMachine, id: SyscallId, a0: u32, a1: u32, a2: u32, a3: u32| -> u32 {
        let mut cpu = m.cpu().state().clone();
        cpu.write_gpr(reg::A0 as u8, a0);
        cpu.write_gpr(reg::A1 as u8, a1);
        cpu.write_gpr(reg::A2 as u8, a2);
        cpu.write_gpr(reg::A3 as u8, a3);
        let bus = m.bus_mut();
        let cfg = bus.config;
        let has_font = bus.font_firmware.is_some();
        bus.hle.dispatch_syscall(
            id as u32,
            &mut cpu,
            &mut bus.mem,
            &mut bus.ge,
            &mut bus.audio,
            &mut bus.sas,
            bus.umd.as_mut(),
            has_font,
            &cfg,
        );
        cpu.read_gpr(reg::V0 as u8)
    };

    // 2. sceSuspendForUser 4 MiB volatile memory at 0x0840_0000
    let ptr_out = 0x08B8_0000u32;
    let size_out = 0x08B8_0004u32;
    assert_eq!(
        call_sys(
            &mut m,
            SyscallId::KernelVolatileMemTryLock,
            0,
            ptr_out,
            size_out,
            0
        ),
        0
    );
    assert_eq!(m.bus().mem.read32(ptr_out), 0x0840_0000);
    assert_eq!(m.bus().mem.read32(size_out), 0x0040_0000);
    // Second TryLock while held must report VMEM_INUSE (0x802B_0200).
    assert_eq!(
        call_sys(
            &mut m,
            SyscallId::KernelVolatileMemTryLock,
            0,
            ptr_out,
            size_out,
            0
        ),
        0x802B_0200
    );
    // Volatile region must be readable & writable directly in Main RAM.
    m.bus_mut().mem.write32(0x0840_0100, 0xCAFE_BABE);
    assert_eq!(m.bus().mem.read32(0x0840_0100), 0xCAFE_BABE);
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelVolatileMemUnlock, 0, 0, 0, 0),
        0
    );
    assert_eq!(
        call_sys(
            &mut m,
            SyscallId::KernelVolatileMemLock,
            0,
            ptr_out,
            size_out,
            0
        ),
        0
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelVolatileMemUnlock, 0, 0, 0, 0),
        0
    );

    // 3. Compiled SDK version & sceKernelPrintf
    assert_eq!(
        call_sys(
            &mut m,
            SyscallId::KernelSetCompiledSdkVersion,
            0x0606_0010,
            0,
            0,
            0
        ),
        0
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelGetCompiledSdkVersion, 0, 0, 0, 0),
        0x0606_0010
    );
    let fmt_addr = 0x08B8_0020u32;
    m.bus_mut().mem.write_cstr(fmt_addr, 32, "hello-psp");
    assert_eq!(
        call_sys(&mut m, SyscallId::KernelPrintf, fmt_addr, 0, 0, 0),
        0
    );

    // 4. IoFileMgrForUser Async Open -> Write -> Seek -> Read -> Wait -> Close
    let path_addr = 0x08B8_0100u32;
    let wbuf_addr = 0x08B8_0200u32;
    let rbuf_addr = 0x08B8_0300u32;
    let res64_addr = 0x08B8_0400u32;
    m.bus_mut()
        .mem
        .write_cstr(path_addr, 64, "ms0:/async_test.bin");
    m.bus_mut().mem.write_bytes(wbuf_addr, b"PSP-ASYNC-OK");

    let fd = call_sys(&mut m, SyscallId::IoOpenAsync, path_addr, 0x0603, 0o777, 0) as i32;
    assert!(fd >= 3, "expected valid async fd, got {fd}");
    assert_eq!(
        call_sys(
            &mut m,
            SyscallId::IoChangeAsyncPriority,
            fd as u32,
            0x10,
            0,
            0
        ),
        0
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::IoWaitAsync, fd as u32, res64_addr, 0, 0),
        0
    );
    assert_eq!(m.bus().mem.read32(res64_addr) as i32, fd);

    assert_eq!(
        call_sys(&mut m, SyscallId::IoWriteAsync, fd as u32, wbuf_addr, 12, 0),
        0
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::IoWaitAsync, fd as u32, res64_addr, 0, 0),
        0
    );
    assert_eq!(m.bus().mem.read32(res64_addr), 12);

    assert_eq!(
        call_sys(&mut m, SyscallId::IoLseek32Async, fd as u32, 0, 0, 0),
        0
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::IoPollAsync, fd as u32, res64_addr, 0, 0),
        0
    );
    assert_eq!(m.bus().mem.read32(res64_addr), 0);

    assert_eq!(
        call_sys(&mut m, SyscallId::IoReadAsync, fd as u32, rbuf_addr, 12, 0),
        0
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::IoWaitAsync, fd as u32, res64_addr, 0, 0),
        0
    );
    assert_eq!(m.bus().mem.read32(res64_addr), 12);
    let mut got = [0u8; 12];
    m.bus().mem.read_bytes(rbuf_addr, &mut got);
    assert_eq!(&got, b"PSP-ASYNC-OK");

    assert_eq!(
        call_sys(&mut m, SyscallId::IoCloseAsync, fd as u32, 0, 0, 0),
        0
    );
    assert_eq!(
        call_sys(&mut m, SyscallId::IoWaitAsync, fd as u32, res64_addr, 0, 0),
        0
    );
    assert_eq!(m.bus().mem.read32(res64_addr), 0);

    // 5. ThreadManForUser ReferSemaStatus, ReferEventFlagStatus, GetThreadmanIdList
    let name_addr = 0x08B8_0500u32;
    let info_addr = 0x08B8_0600u32;
    let list_addr = 0x08B8_0700u32;
    let count_addr = 0x08B8_0780u32;
    m.bus_mut().mem.write_cstr(name_addr, 32, "test_sync");
    let semid = call_sys(&mut m, SyscallId::KernelCreateSema, name_addr, 0, 2, 5) as i32;
    assert!(semid > 0);
    assert_eq!(
        call_sys(
            &mut m,
            SyscallId::KernelReferSemaStatus,
            semid as u32,
            info_addr,
            0,
            0
        ),
        0
    );
    assert_eq!(m.bus().mem.read32(info_addr), 56);
    assert_eq!(m.bus().mem.read32(info_addr + 40), 2);
    assert_eq!(m.bus().mem.read32(info_addr + 44), 2);
    assert_eq!(m.bus().mem.read32(info_addr + 48), 5);

    let evfid = call_sys(
        &mut m,
        SyscallId::KernelCreateEventFlag,
        name_addr,
        0,
        0xA5,
        0,
    ) as i32;
    assert!(evfid > 0);
    assert_eq!(
        call_sys(
            &mut m,
            SyscallId::KernelReferEventFlagStatus,
            evfid as u32,
            info_addr,
            0,
            0
        ),
        0
    );
    assert_eq!(m.bus().mem.read32(info_addr), 52);
    assert_eq!(m.bus().mem.read32(info_addr + 40), 0xA5);
    assert_eq!(m.bus().mem.read32(info_addr + 44), 0xA5);

    let n_threads = call_sys(
        &mut m,
        SyscallId::KernelGetThreadmanIdList,
        1,
        list_addr,
        16,
        count_addr,
    );
    assert!(n_threads >= 1);
    assert_eq!(m.bus().mem.read32(count_addr), n_threads);
    let n_semas = call_sys(
        &mut m,
        SyscallId::KernelGetThreadmanIdList,
        2,
        list_addr,
        16,
        count_addr,
    );
    assert_eq!(n_semas, 1);
    assert_eq!(m.bus().mem.read32(list_addr) as i32, semid);

    // 6. sceCtrlReadBufferPositive yields to VBlank on second call within the same frame
    let pad_addr = 0x08B8_0800u32;
    let mut cpu = m.cpu().state().clone();
    cpu.write_gpr(reg::A0 as u8, pad_addr);
    cpu.write_gpr(reg::A1 as u8, 1);
    let cfg = m.config();
    let act1 = {
        let bus = m.bus_mut();
        bus.hle.dispatch_syscall(
            SyscallId::CtrlReadBufferPositive as u32,
            &mut cpu,
            &mut bus.mem,
            &mut bus.ge,
            &mut bus.audio,
            &mut bus.sas,
            None,
            false,
            &cfg,
        )
    };
    assert_eq!(act1, wasmulator_cpu_mips_allegrex::SyscallAction::Continue);
    assert_eq!(cpu.read_gpr(reg::V0 as u8), 1);

    let act2 = {
        let bus = m.bus_mut();
        bus.hle.dispatch_syscall(
            SyscallId::CtrlReadBufferPositive as u32,
            &mut cpu,
            &mut bus.mem,
            &mut bus.ge,
            &mut bus.audio,
            &mut bus.sas,
            None,
            false,
            &cfg,
        )
    };
    assert_eq!(act2, wasmulator_cpu_mips_allegrex::SyscallAction::Yield);
    // Advance vcount and verify poll_ctrl_read_waiters wakes the thread with fresh buttons!
    let mut press_x = InputFrame::neutral();
    press_x.pad_buttons[0] = button_bits::B;
    m.bus_mut().hle.display.vcount += 1;
    m.bus_mut()
        .hle
        .ctrl
        .update_from_input(&press_x, 16_683, &cfg);
    let woke = {
        let bus = m.bus_mut();
        bus.hle.poll_ctrl_read_waiters(&mut bus.mem)
    };
    assert!(woke);
    assert_eq!(m.bus().mem.read32(pad_addr + 4), psp_ctrl::CROSS);
}
