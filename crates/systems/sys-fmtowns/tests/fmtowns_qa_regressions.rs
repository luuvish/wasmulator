// SPDX-License-Identifier: MIT
//! Clean-room Phase 19 Real-Hardware QA Regression Suite for `wasmulator-fmtowns`.
//!
//! Dedicated regression coverage for every Phase 19 FM Towns & Web/Host defect:
//! `FMT-01`..`FMT-22`, `WH-01`, `WH-03a/b`, `WH-04b`, `WH-05`, `WH-10`, `WH-12`,
//! `WH-13a/b`, and `WH-14b`.

use std::sync::{Arc, Mutex};

use wasmulator_core_api::{
    button_bits, pointer_flags, BlockStorage, CoreError, CpuTraceRecord, DebugProbe, FrameContext,
    InputFrame, Machine, MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind,
    SaveStateReader, SaveStateWriter, StorageError, SystemId, VecAudioSink,
};
use wasmulator_cpu_x86::{reg, seg, SegmentReg, X86Bus};
use wasmulator_fdc_disk::{
    D88Image, D88MediaType, D88_DENSITY_MFM, FDI_HEADER_SIZE, FDI_TYPE_2HD_1230K,
    GEOM_FMTOWNS_1180K, GEOM_FMTOWNS_1230K,
};
use wasmulator_fmtowns::{
    build_synthetic_cdrom_iso, build_synthetic_cue_and_bin, build_synthetic_floppy_bin,
    build_synthetic_scsi_hdi, firmware_ids, firmware_sizes, media_slots, pack_grb555,
    vram_1layer_to_2layer_offset, DualPic, FmTownsConfig, FmTownsGameport, FmTownsMachine,
    FmTownsProfile, FmTownsScanlineMode, PitChannel, FMTOWNS_MAX_HEIGHT, FMTOWNS_MAX_WIDTH,
    FMTOWNS_SCHEMA_VERSION,
};
use wasmulator_jis_font::{
    fmtowns_font16_read, fmtowns_jis_to_rom_offset, FMTOWNS_ANK16_ROM_OFFSET,
    FMTOWNS_ANK8_ROM_OFFSET,
};
use wasmulator_runtime::{load_machine_state, save_machine_state, SchemaPolicy};

/// Shared writable in-memory `BlockStorage` that lets tests inspect live flush-back persistence
/// (`WH-03a/b`, `FMT-07`).
#[derive(Clone)]
struct SharedSpyStorage {
    data: Arc<Mutex<Vec<u8>>>,
    flushes: Arc<Mutex<u32>>,
    dirty: bool,
}

impl SharedSpyStorage {
    fn new(initial: Vec<u8>) -> Self {
        Self {
            data: Arc::new(Mutex::new(initial)),
            flushes: Arc::new(Mutex::new(0)),
            dirty: false,
        }
    }

    fn snapshot(&self) -> Vec<u8> {
        self.data.lock().unwrap().clone()
    }

    fn flush_count(&self) -> u32 {
        *self.flushes.lock().unwrap()
    }
}

impl BlockStorage for SharedSpyStorage {
    fn len(&self) -> u64 {
        self.data.lock().unwrap().len() as u64
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        let guard = self.data.lock().unwrap();
        let off = offset as usize;
        if off >= guard.len() || buf.is_empty() {
            return Ok(0);
        }
        let n = (guard.len() - off).min(buf.len());
        buf[..n].copy_from_slice(&guard[off..off + n]);
        Ok(n)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let mut guard = self.data.lock().unwrap();
        let off = offset as usize;
        if off >= guard.len() || data.is_empty() {
            return Ok(0);
        }
        let n = (guard.len() - off).min(data.len());
        guard[off..off + n].copy_from_slice(&data[..n]);
        self.dirty = true;
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        *self.flushes.lock().unwrap() += 1;
        self.dirty = false;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

fn run_one_frame_capture(
    m: &mut FmTownsMachine,
    input: InputFrame,
) -> (Vec<u8>, u16, u16, Vec<f32>) {
    let mut video = OwnedFramebuffer::new_single(FMTOWNS_MAX_WIDTH, FMTOWNS_MAX_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(48_000);
    video.begin_frame();
    let mut ctx = FrameContext {
        input: &input,
        video: &mut video,
        audio: &mut audio,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: true,
    };
    m.run_frame(&mut ctx).expect("run_frame succeeded");
    let w = m.bus().video.active_width;
    let h = m.bus().video.active_height;
    let bytes = video.presented_pixels(0).unwrap()[..(w as usize * h as usize * 4)].to_vec();
    (bytes, w, h, audio.samples().to_vec())
}

fn step_machine_cycles(m: &mut FmTownsMachine, cycles: u32) {
    let inp = InputFrame::neutral();
    let mut video = OwnedFramebuffer::new_single(FMTOWNS_MAX_WIDTH, FMTOWNS_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let mut ctx = FrameContext {
        input: &inp,
        video: &mut video,
        audio: &mut audio,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: false,
    };
    m.step_cycles(cycles, &mut ctx)
        .expect("step_cycles succeeded");
}

/// Installs a 32-bit flat protected-mode IDT gate pointing to `handler_eip` in CS=0x08.
fn install_pm_idt_gate(m: &mut FmTownsMachine, vector: u8, handler_eip: u32) {
    let idt_base = m.cpu_state().idtr.base;
    let gate_addr = idt_base + u32::from(vector) * 8;
    let lo = (handler_eip & 0xFFFF) as u16;
    let hi = ((handler_eip >> 16) & 0xFFFF) as u16;
    let mut gate = [0u8; 8];
    gate[0..2].copy_from_slice(&lo.to_le_bytes());
    gate[2..4].copy_from_slice(&0x0008u16.to_le_bytes());
    gate[4] = 0x00;
    gate[5] = 0x8E; // Present 32-bit interrupt gate
    gate[6..8].copy_from_slice(&hi.to_le_bytes());
    m.bus_mut().write_ram_slice(gate_addr, &gate);
}

// ============================================================================
// WH-01: Machine::inspector() & Browser WASM WasmMachineBridge Debug Round-Trip
// ============================================================================

#[test]
fn wh01_machine_inspector_override_and_wasm_bridge_debug_roundtrip() {
    let mut m = FmTownsMachine::new();
    {
        let insp = m
            .inspector()
            .expect("FmTownsMachine must override Machine::inspector() -> Some(self)");
        let regions = insp.memory_regions();
        assert_eq!(regions.len(), 8);
        assert_eq!(regions[0].name, "MAIN_RAM");
        assert_eq!(
            insp.write_memory(0, 0x02_1000, &[0xDE, 0xAD, 0xBE, 0xEF]),
            4
        );
        let mut out = [0u8; 4];
        assert_eq!(insp.read_memory(0, 0x02_1000, &mut out), 4);
        assert_eq!(out, [0xDE, 0xAD, 0xBE, 0xEF]);
    }

    #[cfg(feature = "wasm")]
    {
        use wasmulator_fmtowns::WasmulatorFmTowns;
        let mut w = WasmulatorFmTowns::new();
        let regions_json = w.bridge_mut().debug_memory_regions_json();
        assert!(
            regions_json.contains("\"MAIN_RAM\""),
            "WasmMachineBridge must expose non-empty debug_memory_regions_json: {regions_json}"
        );
        let written = w
            .bridge_mut()
            .debug_write_memory(0, 0x02_2000, &[0x12, 0x34, 0x56, 0x78]);
        assert_eq!(written, 4);
        let read_back = w.bridge_mut().debug_read_memory(0, 0x02_2000, 4);
        assert_eq!(read_back, vec![0x12, 0x34, 0x56, 0x78]);
        let regs_json = w.bridge_mut().debug_registers_json(0);
        assert!(
            regs_json.contains("\"EAX\"") && regs_json.contains("\"CR0\""),
            "WasmMachineBridge debug_registers_json must contain x86 registers: {regs_json}"
        );
    }
}

// ============================================================================
// WH-04b, WH-05, WH-12, WH-14b: Rewind Clear, CUE Hot-Swap, Leak-Free Drain & Guard
// ============================================================================

#[test]
fn wh04b_wh05_wh12_wh14b_cue_hotswap_drain_and_standalone_cue_guard() {
    let mut m = FmTownsMachine::new();

    // WH-14b: 2048-byte standalone .cue text must be rejected by mount_media AND swap_disc
    let mut cue_2048 =
        b"FILE \"track01.bin\" BINARY\r\n  TRACK 01 MODE1/2048\r\n    INDEX 01 00:00:00\r\n"
            .to_vec();
    cue_2048.resize(2048, b' ');
    assert!(
        m.mount_media(
            media_slots::CDROM,
            Box::new(MemoryBlockStorage::new_read_only(cue_2048.clone())),
        )
        .is_err(),
        "mount_media(CDROM) must reject 2048-byte standalone .cue text"
    );
    assert!(
        m.swap_disc(Box::new(MemoryBlockStorage::new_read_only(cue_2048)))
            .is_err(),
        "swap_disc must reject 2048-byte standalone .cue text"
    );

    // WH-12: load_cue_manifest drains staged_cue_tracks (no permanent clone leak)
    let (cue, track_name, bin) = build_synthetic_cue_and_bin();
    m.mount_cue_track(track_name.clone(), bin.clone());
    assert!(!m.bus().storage.cdc.staged_cue_tracks.is_empty());
    m.load_cue_manifest(&cue).unwrap();
    assert!(
        m.bus().storage.cdc.staged_cue_tracks.is_empty(),
        "staged_cue_tracks must be drained via core::mem::take after load_cue_manifest"
    );

    // WH-05: swap_cue_manifest hot-swaps CD-ROM without resetting guest RAM!
    m.bus_mut().write_ram_u32(0x0003_4000, 0xCAFE_BABE);
    m.mount_cue_track(track_name, bin);
    m.swap_cue_manifest(&cue).unwrap();
    assert!(m.bus().storage.cdc.staged_cue_tracks.is_empty());
    assert!(m.bus().storage.cdc.has_disc());
    assert_eq!(
        m.bus().read_ram_u32(0x0003_4000),
        0xCAFE_BABE,
        "swap_cue_manifest must preserve guest RAM without hard reset"
    );

    #[cfg(feature = "wasm")]
    {
        use wasmulator_fmtowns::WasmulatorFmTowns;
        let mut w = WasmulatorFmTowns::new();
        w.set_rewind_config(true, 16 * 1024 * 1024, 1);
        for _ in 0..6 {
            let _ = w.run_frame(0.5, true).unwrap();
        }
        assert!(
            w.bridge().rewind_stats().total_frames_rewindable > 0,
            "expected buffered rewind frames before clear_firmware"
        );
        // WH-04b: clear_firmware must clear rewind buffer cleanly
        w.mount_firmware(firmware_ids::SYS, &vec![0x90u8; firmware_sizes::SYS_BYTES])
            .unwrap();
        w.clear_firmware(firmware_ids::SYS).unwrap();
        assert_eq!(
            w.bridge().rewind_stats().total_frames_rewindable,
            0,
            "clear_firmware must clear rewind buffer"
        );

        // WH-05: WasmulatorFmTowns::swap_cue_manifest preserves guest RAM
        w.bridge_mut()
            .debug_write_memory(0, 0x0003_4100, &0x1357_9BDFu32.to_le_bytes());
        let (cue2, tname2, bin2) = build_synthetic_cue_and_bin();
        w.mount_cue_track(&tname2, &bin2);
        w.swap_cue_manifest(&cue2).unwrap();
        let ram = w.bridge_mut().debug_read_memory(0, 0x0003_4100, 4);
        assert_eq!(ram, 0x1357_9BDFu32.to_le_bytes());
    }
}

// ============================================================================
// WH-13a/b: Native Cranelift JIT Stats & Browser useWasmJit Isolation
// ============================================================================

#[cfg(feature = "native-jit")]
#[test]
fn wh13_native_jit_stats_json_and_wasm_jit_flag_isolation() {
    let mut m = FmTownsMachine::new_with_native_jit();
    assert!(m.native_jit_enabled());
    for _ in 0..10 {
        let _ = run_one_frame_capture(&mut m, InputFrame::neutral());
    }
    let stats = m.jit_stats_json();
    assert!(
        stats.contains("\"enabled\":true"),
        "jit_stats_json must report enabled:true under native-jit: {stats}"
    );
    assert!(
        !stats.contains("\"blocksExecuted\":0,"),
        "expected non-zero blocksExecuted under native-jit: {stats}"
    );

    #[cfg(not(feature = "jit-wasm"))]
    {
        // WH-13a: When jit-wasm is not compiled, set_use_wasm_jit must NEVER disable native_jit!
        m.set_use_wasm_jit(true);
        assert!(m.native_jit_enabled());
        m.set_use_wasm_jit(false);
        assert!(m.native_jit_enabled());
    }
}

// ============================================================================
// FMT-01: $0404 Bit 7 Polarity & Unconditional $0480 Boot ROM Window
// ============================================================================

#[test]
fn fmt01_port_0404_polarity_and_unconditional_0480_boot_rom() {
    let mut m = FmTownsMachine::new();
    // Reset a raw bus so we inspect true power-on defaults before smoke ROM writes
    m.bus_mut().reset(true);

    // Power-on default: $0404 = 0x00 -> low-1MiB FMR window ACTIVE at $C0000..$DFFFF
    assert_eq!(m.bus_mut().io_read8(0x0404), 0x00);
    m.bus_mut().write8(0x000C_0000, 0x77);
    assert_eq!(
        m.bus().video.vram[0],
        0x77,
        "$0404=0x00 must map FMR VRAM at $000C_0000"
    );
    assert_ne!(
        m.bus().read_ram_byte(0x000C_0000),
        0x77,
        "FMR VRAM write must not write into Main RAM at $000C_0000"
    );

    // Set $0404 = 0x80 -> Main RAM exposed at $C0000..$DFFFF, WHILE $0480=0x00 STILL maps Boot ROM!
    m.bus_mut().io_write8(0x0404, 0x80);
    m.bus_mut().io_write8(0x0480, 0x00);
    m.bus_mut().write8(0x000C_0000, 0x5A);
    assert_eq!(
        m.bus().read_ram_byte(0x000C_0000),
        0x5A,
        "$0404=0x80 must expose Main RAM at $000C_0000"
    );
    assert_eq!(
        m.bus().video.vram[0],
        0x77,
        "Main RAM write with $0404=0x80 must leave VRAM intact"
    );

    // Mount recognizable BYO SYS ROM top 32 KiB (offset 0x38000 -> physical $000F_8000)
    let mut sys = vec![0x90u8; firmware_sizes::SYS_BYTES];
    sys[0x38000] = 0xE9;
    sys[0x38001] = 0x42;
    m.mount_firmware(firmware_ids::SYS, sys).unwrap();
    m.bus_mut().io_write8(0x0404, 0x80); // Low-1MiB window OFF
    m.bus_mut().io_write8(0x0480, 0x00); // Boot ROM ON
    assert_eq!(
        m.bus().peek8(0x000F_8000),
        0xE9,
        "$0480=0x00 must keep Boot ROM readable at $000F_8000 even when $0404=0x80"
    );

    // Set $0480 = 0x01 -> Boot ROM unmapped, Main RAM exposed at $000F_8000
    m.bus_mut().io_write8(0x0480, 0x01);
    m.bus_mut().write8(0x000F_8000, 0xA5);
    assert_eq!(m.bus().peek8(0x000F_8000), 0xA5);
    assert_eq!(m.bus().read_ram_byte(0x000F_8000), 0xA5);

    // Clear $0480 back to 0x00 -> Boot ROM re-appears immediately
    m.bus_mut().io_write8(0x0480, 0x00);
    assert_eq!(m.bus().peek8(0x000F_8000), 0xE9);
}

// ============================================================================
// FMT-02: Mid-Slice SMC Yield for DMA & HLE INT 93h Across All CPU Backends
// ============================================================================

fn run_mid_slice_smc_program(mut m: FmTownsMachine) {
    // Build a 2-sector ISO:
    // Sector 0: `MOV EAX, 0x2222_2222; RET` (`B8 22 22 22 22 C3`)
    // Sector 1: `MOV EAX, 0x3333_3333; RET` (`B8 33 33 33 33 C3`)
    let mut iso = vec![0u8; 4 * 2048];
    iso[0..6].copy_from_slice(&[0xB8, 0x22, 0x22, 0x22, 0x22, 0xC3]);
    iso[2048..2054].copy_from_slice(&[0xB8, 0x33, 0x33, 0x33, 0x33, 0xC3]);
    m.mount_media(
        media_slots::CDROM,
        Box::new(MemoryBlockStorage::new_read_only(iso)),
    )
    .unwrap();

    // Target worker at 0x0003_1000: initially `MOV EAX, 0x1111_1111; RET`
    m.bus_mut()
        .write_ram_slice(0x0003_1000, &[0xB8, 0x11, 0x11, 0x11, 0x11, 0xC3]);

    // Build 32-bit flat PM driver at 0x0003_0000:
    // 1. Warm worker 0x0003_1000 100 times in a tight loop (compiles & caches in Stage 1 / 2A / 2B!)
    // 2. Store result into [0x0003_2000] (expect 0x1111_1111)
    // 3. Trigger CDC DMA Ch3 reading LBA 0 -> 0x0003_1000 (overwriting worker mid-slice!)
    // 4. Immediately CALL 0x0003_1000, store result into [0x0003_2004] (expect 0x2222_2222)
    // 5. Trigger HLE INT 93h (AH=05, AL=C0, ECX=1, DX=1, ES:EDI=0x0003_1000) overwriting worker again!
    // 6. Immediately CALL 0x0003_1000, store result into [0x0003_2008] (expect 0x3333_3333)
    // 7. CLI; HLT
    let mut code = Vec::new();
    let emit_out_imm = |c: &mut Vec<u8>, port: u16, val: u8| {
        c.extend_from_slice(&[0x66, 0xBA]); // MOV DX, imm16
        c.extend_from_slice(&port.to_le_bytes());
        c.extend_from_slice(&[0xB0, val, 0xEE]); // MOV AL, val; OUT DX, AL
    };

    // MOV ECX, 100
    code.extend_from_slice(&[0xB9, 100, 0, 0, 0]);
    let loop_off = code.len();
    // MOV EBX, 0x0003_1000; CALL EBX
    code.push(0xBB);
    code.extend_from_slice(&0x0003_1000u32.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD3]);
    // DEC ECX; JNZ loop_off
    code.push(0x49);
    let rel = (loop_off as i32 - (code.len() as i32 + 2)) as i8;
    code.extend_from_slice(&[0x75, rel as u8]);
    // MOV [0x0003_2000], EAX
    code.push(0xA3);
    code.extend_from_slice(&0x0003_2000u32.to_le_bytes());

    // Program DMAC Ch3 -> 0x0003_1000, 2048 bytes (count = 2047 = 0x07FF)
    emit_out_imm(&mut code, 0x00A1, 0x03);
    emit_out_imm(&mut code, 0x00A2, 0xFF);
    emit_out_imm(&mut code, 0x00A3, 0x07);
    emit_out_imm(&mut code, 0x00A4, 0x00);
    emit_out_imm(&mut code, 0x00A5, 0x10);
    emit_out_imm(&mut code, 0x00A6, 0x03);
    emit_out_imm(&mut code, 0x00A7, 0x00);
    emit_out_imm(&mut code, 0x00AA, 0x04); // I/O -> Mem byte mode
    emit_out_imm(&mut code, 0x00AF, 0x07); // Unmask Ch3
    emit_out_imm(&mut code, 0x04C0, 0x03); // CDC DMA + IRQ enable
    for p in [0x00u8, 0x02, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00] {
        emit_out_imm(&mut code, 0x04C4, p);
    }
    emit_out_imm(&mut code, 0x04C2, 0x02); // Read Mode 1 LBA 0
    emit_out_imm(&mut code, 0x04C6, 0x10); // Arm DMA Ch3 transfer (overwrites 0x0003_1000!)

    // Immediately CALL 0x0003_1000 -> store at [0x0003_2004]
    code.push(0xBB);
    code.extend_from_slice(&0x0003_1000u32.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD3, 0xA3]);
    code.extend_from_slice(&0x0003_2004u32.to_le_bytes());

    // Now invoke HLE INT 93h (AH=05, AL=C0, ECX=1, DX=1, EDI=0x0003_1000)
    code.extend_from_slice(&[0xB8, 0xC0, 0x05, 0x00, 0x00]); // MOV EAX, 0x05C0
    code.extend_from_slice(&[0xB9, 0x01, 0x00, 0x00, 0x00]); // MOV ECX, 1
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]); // MOV EDX, 1
    code.push(0xBF);
    code.extend_from_slice(&0x0003_1000u32.to_le_bytes()); // MOV EDI, 0x0003_1000
    code.extend_from_slice(&[0xCD, 0x93]); // INT 93h

    // Immediately CALL 0x0003_1000 -> store at [0x0003_2008]
    code.push(0xBB);
    code.extend_from_slice(&0x0003_1000u32.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD3, 0xA3]);
    code.extend_from_slice(&0x0003_2008u32.to_le_bytes());
    code.extend_from_slice(&[0xFA, 0xF4]); // CLI; HLT

    m.bus_mut().write_ram_slice(0x0003_0000, &code);
    m.cpu_state_mut().eip = 0x0003_0000;
    m.cpu_state_mut().eflags &= !0x0200; // CLI so external IRQs don't perturb test
    m.cpu_state_mut().halted = false;

    // Single large slice covering the entire warm-up + DMA overwrite + INT 93h overwrite!
    step_machine_cycles(&mut m, 150_000);

    assert_eq!(m.bus().read_ram_u32(0x0003_2000), 0x1111_1111);
    assert_eq!(
        m.bus().read_ram_u32(0x0003_2004),
        0x2222_2222,
        "mid-slice CDC DMA overwrite must invalidate JIT cache via should_yield()"
    );
    assert_eq!(
        m.bus().read_ram_u32(0x0003_2008),
        0x3333_3333,
        "mid-slice HLE INT 93h overwrite must invalidate JIT cache via should_yield()"
    );
}

#[test]
fn fmt02_mid_slice_smc_yield_stage1_stage2a_stage2b_and_soft_reset() {
    // Stage 1 IR
    run_mid_slice_smc_program(FmTownsMachine::new());

    // Stage 2A WASM JIT
    #[cfg(feature = "jit-wasm")]
    {
        let mut wj = FmTownsMachine::new();
        wj.set_use_wasm_jit(true);
        run_mid_slice_smc_program(wj);
    }

    // Stage 2B Cranelift Native JIT
    #[cfg(feature = "native-jit")]
    {
        run_mid_slice_smc_program(FmTownsMachine::new_with_native_jit());
    }

    // Mid-slice soft reset (`OUT 0020h, 0x01`) yields immediately and does NOT execute trailing write
    let mut sr = FmTownsMachine::new();
    sr.bus_mut().write_ram_u32(0x0003_3000, 0x0000_0000);
    // MOV AL, 1; OUT 0x20, AL; MOV DWORD PTR [0x0003_3000], 0xBAD0_BAD0; HLT
    let mut sr_code = vec![0xB0, 0x01, 0xE6, 0x20, 0xC7, 0x05];
    sr_code.extend_from_slice(&0x0003_3000u32.to_le_bytes());
    sr_code.extend_from_slice(&0xBAD0_BAD0u32.to_le_bytes());
    sr_code.push(0xF4);
    sr.bus_mut().write_ram_slice(0x0003_0000, &sr_code);
    sr.cpu_state_mut().eip = 0x0003_0000;
    sr.cpu_state_mut().eflags &= !0x0200;
    step_machine_cycles(&mut sr, 2000);
    assert_ne!(
        sr.bus().read_ram_u32(0x0003_3000),
        0xBAD0_BAD0,
        "OUT 0020h, 1 must yield immediately and trigger soft reset before next instruction"
    );
}

// ============================================================================
// FMT-03: Port $0484 Strictly Dictionary ROM Bank, A20 Always Enabled
// ============================================================================

#[test]
fn fmt03_port_0484_is_dict_bank_and_a20_remains_open() {
    let mut m = FmTownsMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0x0484, 0x00);
    assert!(
        bus.a20_enabled(),
        "FM Towns A20 must remain permanently true"
    );
    assert_eq!(bus.io_read8(0x0484), 0x00);

    bus.io_write8(0x0484, 0x05);
    assert!(bus.a20_enabled());
    assert_eq!(bus.io_read8(0x0484), 0x05);

    // High 32-bit addresses with bit 20 set must remain untouched!
    assert_eq!(bus.peek8(0xFFFC_0000), b'W');
    bus.write8(0x0000_1234, 0x11);
    bus.write8(0x0010_1234, 0x22);
    assert_eq!(bus.peek8(0x0000_1234), 0x11);
    assert_eq!(bus.peek8(0x0010_1234), 0x22);

    bus.write8(0x8010_0000, 0x99);
    assert_eq!(bus.peek8(0x8010_0000), 0x99);
    // Font ROM at $C210_0000 (bit 20 = 1) still accessible
    let fnt_sample = bus.peek8(0xC210_0000 + FMTOWNS_ANK16_ROM_OFFSET + u32::from(b'A') * 16 + 3);
    assert_ne!(fnt_sample, 0xFF);
}

// ============================================================================
// FMT-04: Per-Scanline Stepping, HSYNC Toggle, $0026 Delay, >500 Hz YM2612,
//         VBlank Line-Compare IRQ & Mid-Frame Raster Split
// ============================================================================

#[test]
fn fmt04_hsync_loop_free_run_us_ym2612_gt500hz_vblank_cmp_and_raster_split() {
    // 1. HSYNC polling loop ($044C bit 1) + 1 µs free-running timer ($0026/$0027) delay loop
    {
        let mut m = FmTownsMachine::new();
        // Wait for HSYNC=1, then HSYNC=0, then wait 60 µs via $0026/$0027, write 0x1234_5678 to [0x0003_2000], HLT
        let mut code = Vec::new();
        // wait_hsync_hi: MOV DX, 0x044C; IN AL, DX; TEST AL, 2; JZ wait_hsync_hi
        let l1 = code.len();
        code.extend_from_slice(&[0x66, 0xBA, 0x4C, 0x04, 0xEC, 0xA8, 0x02]);
        let r1 = (l1 as i32 - (code.len() as i32 + 2)) as i8;
        code.extend_from_slice(&[0x74, r1 as u8]);
        // wait_hsync_lo: IN AL, DX; TEST AL, 2; JNZ wait_hsync_lo
        let l2 = code.len();
        code.extend_from_slice(&[0xEC, 0xA8, 0x02]);
        let r2 = (l2 as i32 - (code.len() as i32 + 2)) as i8;
        code.extend_from_slice(&[0x75, r2 as u8]);
        // Read initial 16-bit free_run_us from port 0x0026 -> BX
        code.extend_from_slice(&[0x66, 0xBA, 0x26, 0x00, 0x66, 0xED, 0x66, 0x89, 0xC3]);
        // wait_60us: IN AX, DX; SUB AX, BX; CMP AX, 60; JB wait_60us
        let l3 = code.len();
        code.extend_from_slice(&[0x66, 0xED, 0x66, 0x29, 0xD8, 0x66, 0x3D, 60, 0x00]);
        let r3 = (l3 as i32 - (code.len() as i32 + 2)) as i8;
        code.extend_from_slice(&[0x72, r3 as u8]);
        // MOV DWORD PTR [0x0003_2000], 0x1234_5678; HLT
        code.extend_from_slice(&[0xC7, 0x05]);
        code.extend_from_slice(&0x0003_2000u32.to_le_bytes());
        code.extend_from_slice(&0x1234_5678u32.to_le_bytes());
        code.push(0xF4);

        m.bus_mut().write_ram_slice(0x0003_0000, &code);
        m.cpu_state_mut().eip = 0x0003_0000;
        m.cpu_state_mut().eflags &= !0x0200;
        let _ = run_one_frame_capture(&mut m, InputFrame::neutral());
        assert_eq!(
            m.bus().read_ram_u32(0x0003_2000),
            0x1234_5678,
            "HSYNC high/low wait loop + $0026 60µs delay loop must complete cleanly in 1 frame"
        );
    }

    // 2. >500 Hz YM2612 Timer A IRQ precision (~1 kHz = ~16 IRQs in 1 single 60 Hz frame!)
    {
        let mut m = FmTownsMachine::new();
        // Install IRQ13 (INT 0x4D) ISR at 0x0003_1000:
        // PUSH EAX; PUSH EDX; INC DWORD PTR [0x0003_2100];
        // Re-arm & clear Timer A flag (YM2612 reg 0x27 = 0x15 -> ports 0x04D8/0x04DA);
        // EOI Slave + Master; POP EDX; POP EAX; IRETD
        let mut isr = vec![0x50, 0x52, 0xFF, 0x05];
        isr.extend_from_slice(&0x0003_2100u32.to_le_bytes());
        isr.extend_from_slice(&[
            0x66, 0xBA, 0xD8, 0x04, 0xB0, 0x27, 0xEE, // OUT 04D8h, 0x27
            0x66, 0xBA, 0xDA, 0x04, 0xB0, 0x15,
            0xEE, // OUT 04DAh, 0x15 (reset A + enable A + load A)
            0xB0, 0x20, 0xE6, 0x10, 0xE6, 0x00, // Slave EOI + Master EOI
            0x5A, 0x58, 0xCF, // POP EDX; POP EAX; IRETD
        ]);
        m.bus_mut().write_ram_slice(0x0003_1000, &isr);
        install_pm_idt_gate(&mut m, 0x4D, 0x0003_1000);
        m.bus_mut().write_ram_u32(0x0003_2100, 0);

        // Idle STI; HLT loop at 0x0003_0000
        m.bus_mut()
            .write_ram_slice(0x0003_0000, &[0xFB, 0xF4, 0xEB, 0xFD]);
        m.cpu_state_mut().eip = 0x0003_0000;

        // Unmask Slave IRQ13 (bit 5) and Master cascade IRQ7 (bit 7), mask VSYNC/Timer
        m.bus_mut().io_write8(0x0002, 0x7F);
        m.bus_mut().io_write8(0x0012, 0xDF);
        // Program YM2612 Timer A = 975 (~1.0 ms -> ~16 IRQs per 16.67 ms frame!)
        m.bus_mut().io_write8(0x04D8, 0x24);
        m.bus_mut().io_write8(0x04DA, (975u16 >> 2) as u8);
        m.bus_mut().io_write8(0x04D8, 0x25);
        m.bus_mut().io_write8(0x04DA, (975u16 & 3) as u8);
        m.bus_mut().io_write8(0x04D8, 0x27);
        m.bus_mut().io_write8(0x04DA, 0x15);

        let _ = run_one_frame_capture(&mut m, InputFrame::neutral());
        let count = m.bus().read_ram_u32(0x0003_2100);
        assert!(
            count >= 12,
            "expected >500 Hz YM2612 Timer A IRQ rate (>= 12 IRQs/frame), got {count}"
        );
    }

    // 3. VBlank line-compare IRQ (R31 = 250 >= active_height 240)
    {
        let mut m = FmTownsMachine::new();
        let mut isr = vec![0x50, 0x52, 0xFF, 0x05];
        isr.extend_from_slice(&0x0003_2200u32.to_le_bytes());
        // Ack CRTC HSYNC IRQ via $044C = 0x08 + Slave/Master EOI
        isr.extend_from_slice(&[
            0x66, 0xBA, 0x4C, 0x04, 0xB0, 0x08, 0xEE, 0xB0, 0x20, 0xE6, 0x10, 0xE6, 0x00, 0x5A,
            0x58, 0xCF,
        ]);
        m.bus_mut().write_ram_slice(0x0003_1100, &isr);
        install_pm_idt_gate(&mut m, 0x4B, 0x0003_1100); // IRQ11 = INT 0x4B
        m.bus_mut().write_ram_u32(0x0003_2200, 0);
        m.bus_mut()
            .write_ram_slice(0x0003_0000, &[0xFB, 0xF4, 0xEB, 0xFD]);
        m.cpu_state_mut().eip = 0x0003_0000;

        m.bus_mut().io_write8(0x0002, 0x7F);
        m.bus_mut().io_write8(0x0012, 0xF7); // Unmask IRQ11 (bit 3)
        m.bus_mut().io_write8(0x0440, 31);
        m.bus_mut().io_write16(0x0442, 250); // Compare line 250 (inside VBlank!)
        m.bus_mut().io_write8(0x0440, 30);
        m.bus_mut().io_write16(0x0442, 0x0008); // HSYNC line-compare IRQ only

        let _ = run_one_frame_capture(&mut m, InputFrame::neutral());
        assert_eq!(
            m.bus().read_ram_u32(0x0003_2200),
            1,
            "line-compare IRQ in VBlank (line 250 >= 240) must fire once per frame"
        );
    }

    // 4. Mid-frame raster palette split at scanline 120
    {
        let mut m = FmTownsMachine::new();
        // Fill Page 0 with color index 1; set Palette[1] = Red initially
        m.bus_mut().video.vram[..320 * 240].fill(1);
        m.bus_mut().video.write_io(0x0448, 0);
        m.bus_mut().video.write_io(0x044A, 0x05); // Page 0 only
        m.bus_mut().video.write_io(0xFD90, 1);
        m.bus_mut().video.write_io(0xFD92, 0x00); // B
        m.bus_mut().video.write_io(0xFD94, 0xFF); // R
        m.bus_mut().video.write_io(0xFD96, 0x00); // G

        // Line-120 ISR switches Palette[1] from Red to Pure Green!
        let full_isr: [u8; 39] = [
            0x50, 0x52, // PUSH EAX; PUSH EDX
            0x66, 0xBA, 0x90, 0xFD, 0xB0, 0x01, 0xEE, // OUT FD90h, 1
            0x66, 0xBA, 0x94, 0xFD, 0xB0, 0x00, 0xEE, // OUT FD94h, 0 (R=0)
            0x66, 0xBA, 0x96, 0xFD, 0xB0, 0xFF, 0xEE, // OUT FD96h, 0xFF (G=255)
            0x66, 0xBA, 0x4C, 0x04, 0xB0, 0x08, 0xEE, // Ack CRTC HSYNC IRQ
            0xB0, 0x20, 0xE6, 0x10, 0xE6, 0x00, // EOI Slave + Master
            0x5A, 0x58, 0xCF, // POP EDX; POP EAX; IRETD
        ];
        m.bus_mut().write_ram_slice(0x0003_1200, &full_isr);
        install_pm_idt_gate(&mut m, 0x4B, 0x0003_1200);
        m.bus_mut()
            .write_ram_slice(0x0003_0000, &[0xFB, 0xF4, 0xEB, 0xFD]);
        m.cpu_state_mut().eip = 0x0003_0000;
        m.bus_mut().io_write8(0x0002, 0x7F);
        m.bus_mut().io_write8(0x0012, 0xF7);
        m.bus_mut().io_write8(0x0440, 31);
        m.bus_mut().io_write16(0x0442, 120);
        m.bus_mut().io_write8(0x0440, 30);
        m.bus_mut().io_write16(0x0442, 0x0008);

        let (px, w, _h, _) = run_one_frame_capture(&mut m, InputFrame::neutral());
        let top_px = &px[(10 * w as usize + 10) * 4..(10 * w as usize + 10) * 4 + 4];
        let bot_px = &px[(180 * w as usize + 10) * 4..(180 * w as usize + 10) * 4 + 4];
        assert_eq!(top_px, &[0xFF, 0x00, 0x00, 0xFF], "top half must be Red");
        assert_eq!(
            bot_px,
            &[0x00, 0xFF, 0x00, 0xFF],
            "bottom half after line-120 raster split must be Green"
        );
    }
}

// ============================================================================
// FMT-05: Authentic FM Towns CRTC R9..R29 + VideoOut $0448/$044A Modes
// ============================================================================

#[test]
fn fmt05_authentic_crtc_modes_and_vout0_controls() {
    let mut m = FmTownsMachine::new();
    let v = &mut m.bus_mut().video;
    let set_r = |vid: &mut wasmulator_fmtowns::FmTownsVideo, r: u8, val: u16| {
        vid.write_io(0x0440, r);
        vid.write_crtc_data16(val);
    };

    // 1. 256x240 mode (HDE0 - HDS0 = 512, CLKDIV=1 (/2) -> 256; VDE0 - VDS0 = 480 -> 240)
    set_r(v, 9, 0x0100);
    set_r(v, 10, 0x0300);
    set_r(v, 11, 0x0100);
    set_r(v, 12, 0x0300);
    set_r(v, 13, 0x0024);
    set_r(v, 14, 0x0204);
    set_r(v, 15, 0x0024);
    set_r(v, 16, 0x0204);
    set_r(v, 28, 0x803A); // 2-layer
    set_r(v, 29, 0x0005); // CLKDIV=1 (/2)
    assert_eq!((v.active_width, v.active_height), (256, 240));

    // 2. 640x400 mode (HDE0 - HDS0 = 640, CLKDIV=0 (/1); VDE0 - VDS0 = 800 -> 400)
    set_r(v, 9, 0x0129);
    set_r(v, 10, 0x03A9);
    set_r(v, 13, 0x0024);
    set_r(v, 14, 0x0344);
    set_r(v, 28, 0x8009); // 1-layer 256-color
    set_r(v, 29, 0x0001); // CLKDIV=0 (/1)
    assert_eq!((v.active_width, v.active_height), (640, 400));

    // 3. 640x480 1-layer mode (VDE0 - VDS0 = 960 -> 480, LO0 = R20 = 80 -> 640 bytes/line)
    set_r(v, 13, 0x0024);
    set_r(v, 14, 0x03E4);
    set_r(v, 20, 80); // LO0 = 80 * 8 = 640 B/line
    assert_eq!((v.active_width, v.active_height), (640, 480));
    v.write_io(0xFD90, 7);
    v.write_io(0xFD92, 0xCC); // B
    v.write_io(0xFD94, 0xAA); // R
    v.write_io(0xFD96, 0xBB); // G
                              // Write pixel (x=12, y=3) in 1-layer VRAM (offset 3*640 + 12)
    v.write_vram_1layer(3 * 640 + 12, 7);
    v.write_io(0x0448, 0);
    v.write_io(0x044A, 0x05); // SDOUT Page 0 enabled
    v.render_frame();
    let off = (3 * 640 + 12) * 4;
    assert_eq!(&v.framebuffer[off..off + 4], &[0xAA, 0xBB, 0xCC, 0xFF]);

    // 4. Verify FA0 (R17) scrolling shifts displayed origin & VOUT0 SDOUT=0 disables output
    set_r(v, 17, 1); // Shift start address by 1 * 8 = 8 bytes horizontally
    v.render_frame();
    let shifted_off = (3 * 640 + 4) * 4;
    assert_eq!(
        &v.framebuffer[shifted_off..shifted_off + 4],
        &[0xAA, 0xBB, 0xCC, 0xFF]
    );
    v.write_io(0x0448, 0);
    v.write_io(0x044A, 0x00); // Both layers disabled
    v.render_frame();
    assert_eq!(
        &v.framebuffer[shifted_off..shifted_off + 4],
        &[0, 0, 0, 0xFF]
    );
}

// ============================================================================
// FMT-06: Towns CDC CD-DA SaveState Determinism, Opcodes, Flags, PIO/DMA, >32 Sec, TOC/SubQ
// ============================================================================

#[test]
fn fmt06_cdc_cdda_savestate_opcodes_flags_pio_dma_streaming_toc_subq() {
    // 1. Bit-exact CD-DA SaveState split-run determinism (mid-sector save/load!)
    let (cue, track_name, bin) = build_synthetic_cue_and_bin();
    let setup_cdda = || {
        let mut m = FmTownsMachine::new();
        m.mount_cue_track(track_name.clone(), bin.clone());
        m.load_cue_manifest(&cue).unwrap();
        // Start CD-DA playback on Track 2 (LBA 20..29 -> MSF 00:02:20..00:02:29)
        for &p in &[0x00u8, 0x02, 0x20, 0x00, 0x02, 0x29, 0x00, 0x00] {
            m.bus_mut().io_write8(0x04C4, p);
        }
        m.bus_mut().io_write8(0x04C2, 0x64); // Play CD-DA + STS + IRQ
        m
    };

    let mut ref_m = setup_cdda();
    let mut ref_audio = Vec::new();
    for _ in 0..8 {
        let (_, _, _, a) = run_one_frame_capture(&mut ref_m, InputFrame::neutral());
        ref_audio.extend_from_slice(&a);
    }

    let mut split_m = setup_cdda();
    for _ in 0..4 {
        let _ = run_one_frame_capture(&mut split_m, InputFrame::neutral());
    }
    // Confirm we are genuinely mid-sector (cdda_sample_idx > 0) at save time!
    assert!(split_m.bus().storage.cdc.cdda_playing);
    assert!(split_m.bus().storage.cdc.cdda_sample_idx > 0);
    let saved = save_machine_state(&split_m, FMTOWNS_SCHEMA_VERSION, true).unwrap();

    let mut restored_m = setup_cdda();
    load_machine_state(
        &mut restored_m,
        &saved,
        FMTOWNS_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .unwrap();
    let mut tail_audio = Vec::new();
    for _ in 0..4 {
        let (_, _, _, a) = run_one_frame_capture(&mut restored_m, InputFrame::neutral());
        tail_audio.extend_from_slice(&a);
    }
    assert_eq!(
        &ref_audio[ref_audio.len() - tail_audio.len()..],
        tail_audio.as_slice(),
        "mid-sector CD-DA SaveState split-run audio must be 100% bit-exact"
    );

    // 2. Authentic CD-DA Pause (0x85), Resume (0x87), Stop (0x84)
    let bus = restored_m.bus_mut();
    for &p in &[0x00u8, 0x02, 0x20, 0x00, 0x02, 0x29, 0x00, 0x00] {
        bus.io_write8(0x04C4, p);
    }
    bus.io_write8(0x04C2, 0x04); // Start CD-DA Track 2 fresh
    bus.io_write8(0x04C2, 0x85); // Pause
    assert!(bus.storage.cdc.cdda_playing && bus.storage.cdc.cdda_paused);
    assert_eq!(bus.storage.cdc.next_cdda_sample(), (0, 0));
    bus.io_write8(0x04C2, 0x87); // Resume
    assert!(bus.storage.cdc.cdda_playing && !bus.storage.cdc.cdda_paused);
    assert_eq!(bus.storage.cdc.next_cdda_sample(), (12_000, -12_000));
    bus.io_write8(0x04C2, 0x84); // Stop
    assert!(!bus.storage.cdc.cdda_playing);

    // 3. Command bits 6 (IRQ) and 5 (STS) + param_fifo clear
    bus.storage.cdc.status_fifo.clear();
    bus.storage.cdc.mei_flag = false;
    bus.io_write8(0x04C4, 0xAA);
    bus.io_write8(0x04C2, 0x00); // Seek, NO STS, NO IRQ
    assert!(bus.storage.cdc.status_fifo.is_empty());
    assert!(!bus.storage.cdc.mei_flag);
    assert!(
        bus.storage.cdc.param_fifo.is_empty(),
        "param_fifo must be cleared after exec_command"
    );
    bus.io_write8(0x04C2, 0x20); // Seek + STS only (no IRQ)
    assert_eq!(bus.storage.cdc.status_fifo.len(), 4);
    assert!(!bus.storage.cdc.mei_flag);
    bus.io_write8(0x04C2, 0x60); // Seek + STS + IRQ
    assert_eq!(bus.storage.cdc.status_fifo.len(), 4);
    assert!(bus.storage.cdc.mei_flag);

    // 4. Multi-packet TOC (0x65) & 3-packet SubQ (0x66)
    bus.io_write8(0x04C2, 0x65); // Read TOC + STS + IRQ
                                 // A0 (2 pkts) + A1 (2 pkts) + A2 (2 pkts) + 2 tracks (4 pkts) + terminator (1 pkt) = 11 pkts = 44 bytes!
    assert_eq!(bus.storage.cdc.status_fifo.len(), 44);
    assert_eq!(bus.io_read8(0x04C2), 0x16);
    bus.io_write8(0x04C2, 0x66); // Read SubQ + STS + IRQ
                                 // 3 SubQ packets (0x18 Track/Index, 0x19 Rel MSF, 0x19 Abs MSF) = 12 bytes!
    assert_eq!(bus.storage.cdc.status_fifo.len(), 12);
    let mut subq = [0u8; 12];
    for slot in &mut subq {
        *slot = bus.io_read8(0x04C2);
    }
    assert_eq!([subq[0], subq[4], subq[8]], [0x18, 0x19, 0x19]);

    // 5. PIO reads NOT stolen by DMAC Ch3 when dma_enable/$04C6 off + >32-sector streaming (40 sectors)
    let mut big_iso = vec![0u8; 48 * 2048];
    for s in 0..48usize {
        big_iso[s * 2048] = (s + 0x10) as u8;
        big_iso[s * 2048 + 2047] = (s ^ 0xA5) as u8;
    }
    let mut m2 = FmTownsMachine::new();
    m2.mount_media(
        media_slots::CDROM,
        Box::new(MemoryBlockStorage::new_read_only(big_iso)),
    )
    .unwrap();
    let b2 = m2.bus_mut();
    // Arm DMAC Ch3 in memory, but leave CDC $04C0 dma_enable = 0!
    b2.io_write8(0x00A1, 0x03);
    b2.io_write8(0x00A2, 0xFF);
    b2.io_write8(0x00A3, 0x07);
    b2.io_write8(0x00A4, 0x00);
    b2.io_write8(0x00A5, 0x00);
    b2.io_write8(0x00A6, 0x04);
    b2.io_write8(0x00A7, 0x00);
    b2.io_write8(0x00AA, 0x04);
    b2.io_write8(0x00AF, 0x07);
    b2.io_write8(0x04C0, 0x00); // dma_enable = 0!
                                // Read 40 sectors: LBA 0 (00:02:00) .. LBA 39 (00:02:39 BCD = 0x39)
    for &p in &[0x00u8, 0x02, 0x00, 0x00, 0x02, 0x39, 0x00, 0x00] {
        b2.io_write8(0x04C4, p);
    }
    b2.io_write8(0x04C2, 0x02); // Read Mode 1 (PIO, not armed for DMA!)
    assert_eq!(
        b2.read_ram_byte(0x0004_0000),
        0,
        "DMAC Ch3 must not steal PIO CDC data when dma_enable/$04C6 is unarmed"
    );
    // Stream all 40 sectors via PIO $04C4 (past old 32-sector clamp!)
    for s in 0..40usize {
        let first = b2.io_read8(0x04C4);
        assert_eq!(first, (s + 0x10) as u8, "sector {s} first byte mismatch");
        for _ in 1..2047 {
            let _ = b2.io_read8(0x04C4);
        }
        let last = b2.io_read8(0x04C4);
        assert_eq!(last, (s ^ 0xA5) as u8, "sector {s} last byte mismatch");
    }
}

// ============================================================================
// FMT-07 + WH-03a/b + FMT-20: Authentic MB8877A FDC, Live Persistence & All Formats
// ============================================================================

#[test]
fn fmt07_wh03_fmt20_mb8877a_dma_hle_persistence_and_1230k_1180k_fdi_d88() {
    let mut m = FmTownsMachine::new();

    // 1. Mount headerless 1.23M (1,261,568 B) backed by SharedSpyStorage
    let raw_1230k = build_synthetic_floppy_bin();
    assert_eq!(raw_1230k.len(), 1_261_568);
    let spy = SharedSpyStorage::new(raw_1230k);
    m.mount_media(media_slots::FDD0, Box::new(spy.clone()))
        .unwrap();
    assert_eq!(
        m.bus().storage.fdc.disk_geometry(0),
        Some(GEOM_FMTOWNS_1230K)
    );

    // 2. Mount headerless 1.18M (1,182,720 B, 77x2x15x512) into FDD1 (`FMT-20`)
    let raw_1180k = vec![0xE5u8; 1_182_720];
    m.mount_media(
        media_slots::FDD1,
        Box::new(MemoryBlockStorage::new_writable(raw_1180k)),
    )
    .unwrap();
    assert_eq!(
        m.bus().storage.fdc.disk_geometry(1),
        Some(GEOM_FMTOWNS_1180K)
    );

    // 3. Hardware MB8877A ($0200..$020E) + uPD71071 DMA Ch0 WRITE SECTOR to C=0, H=0, R=2 (1024 B)
    let hw_pattern: Vec<u8> = (0..1024usize).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    {
        let bus = m.bus_mut();
        bus.write_ram_slice(0x0004_0000, &hw_pattern);
        // Program DMAC Ch0: Mem -> I/O (`0x08`), byte mode, 1024 bytes (count = 1023 = 0x03FF)
        bus.io_write8(0x00A1, 0x00); // Ch0
        bus.io_write8(0x00A2, 0xFF);
        bus.io_write8(0x00A3, 0x03);
        bus.io_write8(0x00A4, 0x00);
        bus.io_write8(0x00A5, 0x00);
        bus.io_write8(0x00A6, 0x04);
        bus.io_write8(0x00A7, 0x00);
        bus.io_write8(0x00AA, 0x08); // Mem -> I/O byte mode
        bus.io_write8(0x00AF, 0x0E); // Unmask Ch0

        // MB8877A: Select FDD0 ($020C=0x01), Motor ON + Side 0 + IRQEN ($0208=0x13), Track=0, Sector=2, Write Sector (0xA0)
        bus.io_write8(0x020C, 0x01);
        bus.io_write8(0x0208, 0x13);
        bus.io_write8(0x0202, 0x00);
        bus.io_write8(0x0204, 0x02);
        bus.io_write8(0x0200, 0xA0); // MB8877A Write Sector!
        for _ in 0..400 {
            bus.step_devices(5_000);
            if !bus.storage.fdc.is_busy() {
                break;
            }
        }
        assert!(
            !bus.storage.fdc.is_busy(),
            "MB8877A Write Sector must complete"
        );
        assert_eq!(
            bus.io_read8(0x0200) & 0x7C,
            0,
            "MB8877A Write Sector must succeed with no error bits"
        );
    }

    // 4. HLE write to C=0, H=0, R=3 (offset 2048)
    let hle_pattern = vec![0xA5u8; 1024];
    m.bus_mut()
        .storage
        .hle_fdd_write_sector(0, 0, 0, 3, &hle_pattern)
        .unwrap();

    // Verify dirty flag, export_media_bytes (contains BOTH hw DMA + HLE writes!), and flush_persistent_storage!
    assert!(m.media_slot_dirty(media_slots::FDD0));
    let exported = m.export_media_bytes(media_slots::FDD0);
    assert_eq!(&exported[1024..2048], hw_pattern.as_slice());
    assert_eq!(&exported[2048..3072], hle_pattern.as_slice());

    m.flush_persistent_storage().unwrap();
    assert!(
        !m.media_slot_dirty(media_slots::FDD0),
        "flush_persistent_storage must clear FDD dirty flag"
    );
    assert!(spy.flush_count() >= 1);
    let persisted = spy.snapshot();
    assert_eq!(
        &persisted[1024..2048],
        hw_pattern.as_slice(),
        "hardware MB8877A DMA write must persist to backing host BlockStorage!"
    );
    assert_eq!(
        &persisted[2048..3072],
        hle_pattern.as_slice(),
        "HLE floppy write must persist to backing host BlockStorage!"
    );

    // 5. Verify hardware MB8877A Read Sector (0x80) + DMA Ch0 reads back exact hw_pattern!
    {
        let bus = m.bus_mut();
        bus.io_write8(0x00A1, 0x00);
        bus.io_write8(0x00A2, 0xFF);
        bus.io_write8(0x00A3, 0x03);
        bus.io_write8(0x00A4, 0x00);
        bus.io_write8(0x00A5, 0x10);
        bus.io_write8(0x00A6, 0x04);
        bus.io_write8(0x00A7, 0x00);
        bus.io_write8(0x00AA, 0x04); // I/O -> Mem byte mode
        bus.io_write8(0x00AF, 0x0E);
        bus.io_write8(0x0202, 0x00);
        bus.io_write8(0x0204, 0x02);
        bus.io_write8(0x0200, 0x80); // MB8877A Read Sector
        for _ in 0..400 {
            bus.step_devices(5_000);
            if !bus.storage.fdc.is_busy() {
                break;
            }
        }
        let mut read_back = vec![0u8; 1024];
        for (i, slot) in read_back.iter_mut().enumerate() {
            *slot = bus.read_ram_byte(0x0004_1000 + i as u32);
        }
        assert_eq!(read_back, hw_pattern);
    }

    // 6. Verify .fdi and .d88 containers mount, accept writes, and round-trip via export_media_bytes
    let mut fdi_bytes = vec![0u8; FDI_HEADER_SIZE + GEOM_FMTOWNS_1230K.byte_len() as usize];
    fdi_bytes[4..8].copy_from_slice(&FDI_TYPE_2HD_1230K.to_le_bytes());
    fdi_bytes[8..12].copy_from_slice(&(FDI_HEADER_SIZE as u32).to_le_bytes());
    fdi_bytes[12..16].copy_from_slice(&(GEOM_FMTOWNS_1230K.byte_len() as u32).to_le_bytes());
    fdi_bytes[16..20].copy_from_slice(&u32::from(GEOM_FMTOWNS_1230K.sector_size).to_le_bytes());
    fdi_bytes[20..24]
        .copy_from_slice(&u32::from(GEOM_FMTOWNS_1230K.sectors_per_track).to_le_bytes());
    fdi_bytes[24..28].copy_from_slice(&u32::from(GEOM_FMTOWNS_1230K.sides).to_le_bytes());
    fdi_bytes[28..32].copy_from_slice(&u32::from(GEOM_FMTOWNS_1230K.tracks).to_le_bytes());
    let fdi_spy = SharedSpyStorage::new(fdi_bytes);
    m.mount_media(media_slots::FDD0, Box::new(fdi_spy.clone()))
        .unwrap();
    m.bus_mut()
        .storage
        .hle_fdd_write_sector(0, 0, 0, 1, &[0x3Cu8; 1024])
        .unwrap();
    let fdi_exp = m.export_media_bytes(media_slots::FDD0);
    assert_eq!(fdi_exp.len(), FDI_HEADER_SIZE + 1_261_568);
    assert_eq!(
        &fdi_exp[FDI_HEADER_SIZE..FDI_HEADER_SIZE + 1024],
        &[0x3Cu8; 1024]
    );
    m.flush_persistent_storage().unwrap();
    assert_eq!(
        &fdi_spy.snapshot()[FDI_HEADER_SIZE..FDI_HEADER_SIZE + 1024],
        &[0x3Cu8; 1024]
    );

    let mut d88 = D88Image::new_blank(D88MediaType::TwoHd, "FMTOWNS");
    let ids: Vec<(u8, u8, u8, u8)> = (1..=8).map(|r| (0, 0, r, 3)).collect();
    d88.format_track_from_ids(0, &ids, D88_DENSITY_MFM, 0x00)
        .unwrap();
    let d88_bytes = d88.to_bytes();
    m.mount_media(
        media_slots::FDD1,
        Box::new(MemoryBlockStorage::new_writable(d88_bytes)),
    )
    .unwrap();
    m.bus_mut()
        .storage
        .hle_fdd_write_sector(1, 0, 0, 2, &[0x6Du8; 1024])
        .unwrap();
    let d88_exp = m.export_media_bytes(media_slots::FDD1);
    let reparsed = D88Image::parse(&d88_exp).unwrap();
    let (_, sec2) = reparsed.find_sector(0, 0, 0, 2, 3).unwrap();
    assert_eq!(sec2.data.as_slice(), &[0x6Du8; 1024]);
}

// ============================================================================
// FMT-08: Authentic FM Towns SCSI ($0C30/$0C32), 256B .hdi, Alloc Len & Streaming
// ============================================================================

#[test]
fn fmt08_authentic_scsi_bus_256b_hdi_alloc_len_and_streaming() {
    // Build a 256-byte sector Anex86 `.hdi` (300 sectors so we can stream 256 blocks!)
    let mut hdi256 = vec![0u8; 4096 + 300 * 256];
    hdi256[8..12].copy_from_slice(&4096u32.to_le_bytes()); // header_size
    hdi256[12..16].copy_from_slice(&(300u32 * 256).to_le_bytes()); // data_size
    hdi256[16..20].copy_from_slice(&256u32.to_le_bytes()); // sector_size = 256!
    hdi256[20..24].copy_from_slice(&15u32.to_le_bytes()); // spt
    hdi256[24..28].copy_from_slice(&4u32.to_le_bytes()); // heads
    hdi256[28..32].copy_from_slice(&5u32.to_le_bytes()); // cyls (5*4*15 = 300)
    for lba in 0..300usize {
        let base = 4096 + lba * 256;
        hdi256[base] = (lba & 0xFF) as u8;
        hdi256[base + 1] = (lba >> 8) as u8;
        hdi256[base + 255] = 0xAA;
    }

    let mut m = FmTownsMachine::new();
    m.mount_media(
        media_slots::HDD0,
        Box::new(MemoryBlockStorage::new_read_only(hdi256)),
    )
    .unwrap();
    let bus = m.bus_mut();

    let select_target0 = |b: &mut wasmulator_fmtowns::FmTownsBus| {
        assert_eq!(b.io_read8(0x0C32) & 0xF8, 0x00, "expected BusFree");
        b.io_write8(0x0C30, 0x81); // Host ID 7 | Target 0
        b.io_write8(0x0C32, 0x04); // Assert SEL
        assert_eq!(b.io_read8(0x0C32) & 0x08, 0x08, "BUSY must assert on SEL");
        b.io_write8(0x0C32, 0x00); // Release SEL -> Command phase (REQ|CD|BUSY = 0x98)
        assert_eq!(b.io_read8(0x0C32) & 0xF8, 0x98, "expected Command phase");
    };

    // 1. READ CAPACITY(10) reports authentic 256-byte block size!
    select_target0(bus);
    for b in [0x25u8, 0, 0, 0, 0, 0, 0, 0, 0, 0] {
        bus.io_write8(0x0C30, b);
    }
    assert_eq!(
        bus.io_read8(0x0C32) & 0xF8,
        0xC8,
        "expected DataIn phase (REQ|IO|BUSY)"
    );
    let mut cap = [0u8; 8];
    for slot in &mut cap {
        *slot = bus.io_read8(0x0C30);
    }
    assert_eq!(u32::from_be_bytes([cap[0], cap[1], cap[2], cap[3]]), 299);
    assert_eq!(u32::from_be_bytes([cap[4], cap[5], cap[6], cap[7]]), 256);
    assert_eq!(
        bus.io_read8(0x0C32) & 0xF8,
        0xD8,
        "expected Status phase (REQ|IO|CD|BUSY)"
    );
    assert_eq!(bus.io_read8(0x0C30), 0x00);
    assert_eq!(
        bus.io_read8(0x0C32) & 0xF8,
        0xF8,
        "expected MessageIn phase (REQ|IO|MSG|CD|BUSY)"
    );
    assert_eq!(bus.io_read8(0x0C30), 0x00);

    // 2. INQUIRY with Allocation Length = 5 returns 5 bytes and enters Status cleanly!
    select_target0(bus);
    for b in [0x12u8, 0, 0, 0, 5, 0] {
        bus.io_write8(0x0C30, b);
    }
    let mut inq5 = [0u8; 5];
    for slot in &mut inq5 {
        *slot = bus.io_read8(0x0C30);
    }
    assert_eq!(inq5[2], 0x02); // SCSI-2
    assert_eq!(
        bus.io_read8(0x0C32) & 0xF8,
        0xD8,
        "INQUIRY(alloc=5) must enter Status immediately"
    );
    assert_eq!(bus.io_read8(0x0C30), 0x00);
    assert_eq!(bus.io_read8(0x0C30), 0x00);

    // 3. REQUEST SENSE with Allocation Length = 4 returns 4 bytes cleanly
    select_target0(bus);
    for b in [0x03u8, 0, 0, 0, 4, 0] {
        bus.io_write8(0x0C30, b);
    }
    let mut sense4 = [0u8; 4];
    for slot in &mut sense4 {
        *slot = bus.io_read8(0x0C30);
    }
    assert_eq!(sense4[0], 0x70);
    assert_eq!(bus.io_read8(0x0C32) & 0xF8, 0xD8);
    assert_eq!(bus.io_read8(0x0C30), 0x00);
    assert_eq!(bus.io_read8(0x0C30), 0x00);

    // 4. WRITE(10) 1 sector (256B) to LBA 3 does NOT corrupt LBA 4!
    select_target0(bus);
    for b in [0x2Au8, 0, 0, 0, 0, 3, 0, 0, 1, 0] {
        bus.io_write8(0x0C30, b);
    }
    assert_eq!(
        bus.io_read8(0x0C32) & 0xF8,
        0x88,
        "expected DataOut phase (REQ|BUSY)"
    );
    for _ in 0..256 {
        bus.io_write8(0x0C30, 0x55);
    }
    assert_eq!(bus.io_read8(0x0C30), 0x00);
    assert_eq!(bus.io_read8(0x0C30), 0x00);
    let mut s34 = Vec::new();
    bus.storage.scsi.read_sectors(3, 2, &mut s34).unwrap();
    assert_eq!(s34.len(), 512);
    assert_eq!(s34[0], 0x55);
    assert_eq!(s34[255], 0x55);
    assert_eq!(
        s34[256], 4,
        "LBA 4 must remain untouched after 256B write to LBA 3"
    );
    assert_eq!(s34[511], 0xAA);

    // 5. Streaming READ(6) with blocks=0 -> 256 blocks (past old 128-block clamp!)
    select_target0(bus);
    for b in [0x08u8, 0, 0, 10, 0, 0] {
        bus.io_write8(0x0C30, b);
    }
    for blk in 0..256usize {
        let lo = bus.io_read8(0x0C30);
        let hi = bus.io_read8(0x0C30);
        for _ in 2..255 {
            let _ = bus.io_read8(0x0C30);
        }
        let tail = bus.io_read8(0x0C30);
        let expect_lba = 10 + blk;
        assert_eq!(lo, (expect_lba & 0xFF) as u8);
        assert_eq!(hi, (expect_lba >> 8) as u8);
        assert_eq!(tail, 0xAA);
    }
    assert_eq!(bus.io_read8(0x0C30), 0x00); // GOOD
    assert_eq!(bus.io_read8(0x0C30), 0x00); // MessageIn

    // 6. RST ($0C32 bit 0) aborts active command cleanly back to BusFree
    select_target0(bus);
    bus.io_write8(0x0C32, 0x01); // RST
    assert_eq!(bus.io_read8(0x0C32) & 0xF8, 0x00);
}

// ============================================================================
// FMT-09: 1-Layer Interleaved VRAM, Page 1 Wrap & Zoomed Stride
// ============================================================================

#[test]
fn fmt09_vram_1layer_interleave_page1_wrap_and_zoomed_stride() {
    let mut m = FmTownsMachine::new();
    let bus = m.bus_mut();

    // 1. $8010_0000 32-bit dword interleave across Bank 0 ($8000_0000) and Bank 1 ($8004_0000)
    assert_eq!(vram_1layer_to_2layer_offset(0), 0x00000);
    assert_eq!(vram_1layer_to_2layer_offset(4), 0x40000);
    assert_eq!(vram_1layer_to_2layer_offset(8), 0x00004);
    assert_eq!(vram_1layer_to_2layer_offset(12), 0x40004);
    for i in 0..16u32 {
        bus.write8(0x8010_0000 + i, (0x10 + i) as u8);
    }
    // Even dwords -> Bank 0, Odd dwords -> Bank 1
    assert_eq!(bus.peek8(0x8000_0000), 0x10);
    assert_eq!(bus.peek8(0x8000_0003), 0x13);
    assert_eq!(bus.peek8(0x8004_0000), 0x14);
    assert_eq!(bus.peek8(0x8004_0003), 0x17);
    assert_eq!(bus.peek8(0x8000_0004), 0x18);
    assert_eq!(bus.peek8(0x8004_0004), 0x1C);
    for i in 0..16u32 {
        assert_eq!(bus.peek8(0x8010_0000 + i), (0x10 + i) as u8);
    }

    // 2. Page 1 vertical scroll wraps strictly within 0x40000..=0x7FFFF (never leaks Page 0!)
    let v = &mut bus.video;
    v.reset();
    v.vram[0..0x40000].fill(1); // Page 0 filled with index 1 (Red)
    v.vram[0x40000..0x80000].fill(0); // Page 1 all zeros except bottom pixel
    v.write_io(0xFD90, 1);
    v.write_io(0xFD92, 0x00);
    v.write_io(0xFD94, 0xFF); // Red
    v.write_io(0xFD96, 0x00);
    v.write_io(0xFD90, 2);
    v.write_io(0xFD92, 0xFF); // Blue
    v.write_io(0xFD94, 0x00);
    v.write_io(0xFD96, 0x00);
    v.vram[0x40000] = 2; // First byte of Page 1 = Blue
                         // Configure 2-layer 256-color on Page 1 only, FA1 = 0xFFFF (near end of 256 KiB Page 1)
    v.write_io(0x0440, 28);
    v.write_crtc_data16(0x802A); // CL1=2 (256-color), CL0=2, SCSEL=2
    v.write_io(0x0440, 21);
    v.write_crtc_data16(0xFFFF); // FA1 -> byte offset 0x3FFFC in Page 1 -> wraps to 0x40000 on line 0/1!
    v.write_io(0x0440, 24);
    v.write_crtc_data16(80); // LO1 = 320 B/line
    v.write_io(0x0448, 0);
    v.write_io(0x044A, 0x1A); // Page 1 ONLY enabled (SDOUT bits 1,3)
    v.render_frame();
    // Pixel (4, 0) wraps past 0x7FFFF to 0x40000 (Blue), NEVER to 0x00000 (Red)!
    assert_eq!(&v.framebuffer[4 * 4..5 * 4], &[0x00, 0x00, 0xFF, 0xFF]);

    // 3. 2x Horizontal Zoom with 160-byte stride (LO0 = 40) on 320px screen!
    v.reset();
    v.write_io(0xFD90, 3);
    v.write_io(0xFD92, 0x00);
    v.write_io(0xFD94, 0x00);
    v.write_io(0xFD96, 0xFF); // Green
    v.write_io(0x0440, 27);
    v.write_crtc_data16(0x0001); // HZ0 = 2x, VZ0 = 1x
    v.write_io(0x0440, 20);
    v.write_crtc_data16(40); // LO0 = 40 * 4 = 160 bytes/line!
    v.write_io(0x0448, 0);
    v.write_io(0x044A, 0x05); // Page 0 only
    v.vram[160] = 3; // Row 1, logical x=0 at offset 160!
    v.render_frame();
    let row1_x0 = (320) * 4;
    assert_eq!(
        &v.framebuffer[row1_x0..row1_x0 + 4],
        &[0x00, 0xFF, 0x00, 0xFF],
        "2x zoomed row 1 must read from offset 160 (no .max(320) stride clamp)"
    );
    assert_eq!(
        &v.framebuffer[row1_x0 + 4..row1_x0 + 8],
        &[0x00, 0xFF, 0x00, 0xFF],
        "2x horizontal zoom must duplicate pixel to x=1"
    );
}

// ============================================================================
// FMT-10: $C218_0000 F20, Authentic FMT_FNT.ROM Offsets, BYO FNT & Low-1MiB CVRAM/Kanji
// ============================================================================

#[test]
fn fmt10_f20_addr_font16_offsets_byo_fnt_and_low_1mib_cvram_kanji() {
    let mut m = FmTownsMachine::new();

    // 1. Authentic FM Towns JIS -> FMT_FNT.ROM offsets
    assert_eq!(fmtowns_jis_to_rom_offset(0x3021), Some(0x08020));
    assert_eq!(fmtowns_jis_to_rom_offset(0x4959), Some(0x16720));
    assert_eq!(FMTOWNS_ANK8_ROM_OFFSET, 0x3D000);
    assert_eq!(FMTOWNS_ANK16_ROM_OFFSET, 0x3D800);
    assert_eq!(
        m.bus().peek8(0xC210_0000 + 0x08020),
        fmtowns_font16_read(0x08020)
    );

    // 2. FMT_F20.ROM mapped at $C218_0000..=$C21F_FFFF (NOT $C208_0000!)
    m.mount_firmware(firmware_ids::F20, vec![0xD7u8; firmware_sizes::F20_BYTES])
        .unwrap();
    assert_eq!(m.bus().peek8(0xC218_0000), 0xD7);
    assert_eq!(m.bus().peek8(0xC21F_FFFF), 0xD7);
    assert_ne!(
        m.bus().peek8(0xC208_0000),
        0xD7,
        "$C208_0000 is Dictionary ROM, not FMT_F20.ROM"
    );

    // 3. BYO fmtowns-fnt honored across $C210_0000, $FF94..$FF97, $000C_A000..$000C_A01F & INT 91h
    let mut custom_fnt = vec![0u8; firmware_sizes::FNT_BYTES];
    // Custom 0x3021 row 0 = 0xAA 0x55
    custom_fnt[0x08020] = 0xAA;
    custom_fnt[0x08021] = 0x55;
    // Custom ANK16 'A' (0x41) row 0 = 0xF0
    custom_fnt[(FMTOWNS_ANK16_ROM_OFFSET as usize) + 0x41 * 16] = 0xF0;
    m.mount_firmware(firmware_ids::FNT, custom_fnt).unwrap();

    assert_eq!(m.bus().peek8(0xC210_0000 + 0x08020), 0xAA);
    assert_eq!(m.bus().peek8(0xC210_0000 + 0x08021), 0x55);

    // Kanji I/O ports $FF94..$FF97
    m.bus_mut().io_write8(0xFF94, 0x30);
    m.bus_mut().io_write8(0xFF95, 0x21);
    assert_eq!(m.bus_mut().io_read8(0xFF96), 0xAA);
    assert_eq!(m.bus_mut().io_read8(0xFF97), 0x55);

    // Low-1MiB Kanji window ($000C_A000..$000C_A01F) & CVRAM ($000C_8000..$000C_8FFF) with $0404=0x00
    m.bus_mut().io_write8(0x0404, 0x00);
    m.bus_mut().io_write8(0xFF94, 0x30);
    m.bus_mut().io_write8(0xFF95, 0x21);
    assert_eq!(m.bus().peek8(0x000C_A000), 0xAA);
    assert_eq!(m.bus().peek8(0x000C_A001), 0x55);

    m.bus_mut().write8(0x000C_8000, 0x42);
    assert_eq!(m.bus().peek8(0x000C_8000), 0x42);
    assert_eq!(m.bus().video.cvram[0], 0x42);
    assert_ne!(m.bus().video.sprite_ram[0], 0x42);
}

// ============================================================================
// FMT-11: 1024-Sprite VOFS Reg4/5, Reg6, SUX/SUY, All 8 ROT, SPYS & Page 1 Scroll
// ============================================================================

#[test]
fn fmt11_sprite_vofs_sux_suy_all_8_rot_spys_and_page1_scroll() {
    let mut m = FmTownsMachine::new();
    let v = &mut m.bus_mut().video;

    // Asymmetric 16x16 GRB555 pattern 16 (strip 2, col 0 -> offset 8192):
    // Top-left (0,0) = Red, Top-right (15,0) = Green, Bottom-left (0,15) = Blue, Bottom-right (15,15) = White
    let red = pack_grb555(31, 0, 0, false);
    let green = pack_grb555(0, 31, 0, false);
    let blue = pack_grb555(0, 0, 31, false);
    let white = pack_grb555(31, 31, 31, false);
    let put_pat = |sram: &mut [u8], x: usize, y: usize, col: u16| {
        let off = 2 * 4096 + y * 256 + x * 2;
        sram[off..off + 2].copy_from_slice(&col.to_le_bytes());
    };
    put_pat(&mut v.sprite_ram, 0, 0, red);
    put_pat(&mut v.sprite_ram, 15, 0, green);
    put_pat(&mut v.sprite_ram, 0, 15, blue);
    put_pat(&mut v.sprite_ram, 15, 15, white);

    let set_sprite = |sram: &mut [u8], idx: usize, x: u16, y: u16, attr: u16, col: u16| {
        let off = idx * 8;
        sram[off..off + 2].copy_from_slice(&x.to_le_bytes());
        sram[off + 2..off + 4].copy_from_slice(&y.to_le_bytes());
        sram[off + 4..off + 6].copy_from_slice(&attr.to_le_bytes());
        sram[off + 6..off + 8].copy_from_slice(&col.to_le_bytes());
    };

    let read_p1_px = |vid: &wasmulator_fmtowns::FmTownsVideo, x: usize, y: usize| -> u16 {
        let base = 0x40000usize + usize::from(vid.sprite_disp_page & 1) * 0x20000;
        let off = base + ((y * 512 + x * 2) & 0x1_FFFF);
        u16::from_le_bytes([vid.vram[off], vid.vram[off + 1]])
    };

    // 1. Test all 8 ROT[2:0] orientations (ATTR bits 14..12) + Sprite #0 at (0,0) direct-color!
    for rot in 0..8u16 {
        // Use index 1023 (so only 1 sprite draws!)
        let attr = 16u16 | (rot << 12);
        set_sprite(&mut v.sprite_ram, 1023, 0, 0, attr, 0x0000);
        v.write_io(0x0450, 0);
        v.write_io(0x0452, 0xFF);
        v.write_io(0x0450, 1);
        v.write_io(0x0452, 0x83); // SPEN=1, start_idx=1023
        v.write_io(0x0450, 4);
        v.write_io(0x0452, 0x00); // VOFS lo = 0
        v.write_io(0x0450, 5);
        v.write_io(0x0452, 0x00); // VOFS hi = 0
        v.write_io(0x0450, 6);
        v.write_io(0x0452, 0x01); // Trigger transfer

        let tl = read_p1_px(v, 0, 0);
        let tr = read_p1_px(v, 15, 0);
        let bl = read_p1_px(v, 0, 15);
        let br = read_p1_px(v, 15, 15);
        let expected = match rot {
            0 => (red, green, blue, white),
            1 => (green, red, white, blue), // H-flip
            2 => (blue, white, red, green), // V-flip
            3 => (white, blue, green, red), // 180 deg
            4 => (red, blue, green, white), // Transpose
            5 => (green, white, red, blue), // H-flip + Transpose
            6 => (blue, red, white, green), // V-flip + Transpose
            7 => (white, green, blue, red), // HV + Transpose
            _ => unreachable!(),
        };
        assert_eq!((tl, tr, bl, br), expected, "ROT={rot} orientation mismatch");
    }

    // 2. VOFS via Reg 4 & Reg 5 bit 0 shifts sprite vertically when ATTR OFFS (bit 15) = 1, and Reg 6 reads DISP/DP status
    set_sprite(&mut v.sprite_ram, 1023, 8, 10, 16 | 0x8000, 0x0000);
    v.write_io(0x0450, 4);
    v.write_io(0x0452, 20); // VOFS = +20 -> Y = 30
    v.write_io(0x0450, 5);
    v.write_io(0x0452, 0);
    v.write_io(0x0450, 6);
    v.write_io(0x0452, 0x01);
    assert_eq!(read_p1_px(v, 8, 30), red);
    // Without OFFS (bit 15 = 0), sprite stays at Y = 10
    set_sprite(&mut v.sprite_ram, 1023, 8, 10, 16, 0x0000);
    v.write_io(0x0450, 6);
    v.write_io(0x0452, 0x01);
    assert_eq!(read_p1_px(v, 8, 10), red);
    v.write_io(0x0450, 6);
    let r6 = v.read_io(0x0452);
    assert_eq!(r6 & 0x80, 0x80, "Reg 6 must expose SPEN bit 7");
    assert_eq!(
        r6 & 0x01,
        0x01,
        "Reg 6 must expose busy bit 0 right after transfer"
    );

    // 3. Independent SUX (bit 10) and SUY (bit 11)
    v.write_io(0x0450, 4);
    v.write_io(0x0452, 0);
    // SUX only (8px wide x 16px tall)
    set_sprite(&mut v.sprite_ram, 1023, 0, 0, 16 | (1 << 10), 0x0000);
    v.write_io(0x0450, 6);
    v.write_io(0x0452, 0x01);
    assert_eq!(
        read_p1_px(v, 0, 15),
        blue,
        "SUX must preserve full 16px height"
    );
    assert_eq!(read_p1_px(v, 15, 0), 0x8000, "SUX must halve width to 8px");

    // SUY only (16px wide x 8px tall)
    set_sprite(&mut v.sprite_ram, 1023, 0, 0, 16 | (1 << 11), 0x0000);
    v.write_io(0x0450, 6);
    v.write_io(0x0452, 0x01);
    assert_eq!(
        read_p1_px(v, 15, 0),
        green,
        "SUY must preserve full 16px width"
    );
    assert_eq!(read_p1_px(v, 0, 15), 0x8000, "SUY must halve height to 8px");

    // 4. COL bit 13 (0x2000 SPYS) hides sprite cleanly
    set_sprite(&mut v.sprite_ram, 1023, 0, 0, 16, 0x2000);
    v.write_io(0x0450, 6);
    v.write_io(0x0452, 0x01);
    assert_eq!(
        read_p1_px(v, 0, 0),
        0x8000,
        "SPYS (COL bit 13) must hide sprite"
    );

    // 5. SPEN=1 honors Page 1 CRTC FA1 scroll (does NOT force scroll=0!)
    set_sprite(&mut v.sprite_ram, 1023, 16, 0, 16, 0x0000);
    v.write_io(0x0450, 6);
    v.write_io(0x0452, 0x01);
    // FA1 = 8 -> shifts by 8 * 4 = 32 bytes = 16 GRB555 pixels -> sprite at x=16 renders at screen x=0!
    v.write_io(0x0440, 21);
    v.write_crtc_data16(8);
    v.write_io(0x0448, 0);
    v.write_io(0x044A, 0x1A); // Page 1 only
    v.render_frame();
    assert_eq!(
        &v.framebuffer[0..4],
        &[0xFF, 0x00, 0x00, 0xFF],
        "SPEN=1 must honor Page 1 CRTC FA1 scroll"
    );
}

// ============================================================================
// FMT-12: RF5C68 Loop IRQ13, Immediate PIC Sync & MB87078 Electronic Volume
// ============================================================================

#[test]
fn fmt12_rf5c68_loop_irq13_pic_sync_and_mb87078_electronic_volume() {
    let mut m = FmTownsMachine::new();
    let bus = m.bus_mut();

    // Load Wave RAM Bank 0 ($C220_0000..): 4 balanced AC sign-magnitude samples (+64, +64, -64, -64) then $FF loop sentinel!
    // RF5C68 control registers live at $C220_1000..$C220_1008.
    bus.write8(0xC220_1007, 0x80); // CTRL: Enable=1, Bank=0
    bus.write8(0xC220_0000, 0x40);
    bus.write8(0xC220_0001, 0x40);
    bus.write8(0xC220_0002, 0xC0);
    bus.write8(0xC220_0003, 0xC0);
    bus.write8(0xC220_0004, 0xFF); // Loop sentinel!
                                   // Program Ch0: ENV=0xFF, PAN=0xFF, FD=0x0800 (1.0x), LS=0x0000, ST=0x00, Key-ON Ch0
    bus.write8(0xC220_1007, 0xC0); // Select Ch0
    bus.write8(0xC220_1000, 0xFF);
    bus.write8(0xC220_1001, 0xFF);
    bus.write8(0xC220_1002, 0x00);
    bus.write8(0xC220_1003, 0x08);
    bus.write8(0xC220_1004, 0x00);
    bus.write8(0xC220_1005, 0x00);
    bus.write8(0xC220_1006, 0x00);
    bus.write8(0xC220_1008, 0xFE); // Active-low Key-ON Ch0

    // Enable PCM IRQ Ch0 in $04EC and unmask PIC IRQ13
    bus.io_write8(0x04EC, 0x01);
    bus.io_write8(0x0002, 0x7F);
    bus.io_write8(0x0012, 0xDF);

    // Step enough CPU cycles for RF5C68 Ch0 to hit $FF sentinel!
    bus.step_devices(20_000);
    assert_ne!(
        bus.io_read8(0x04EB) & 0x01,
        0,
        "RF5C68 $FF loop sentinel must set $04EB bit 0"
    );
    assert_ne!(
        bus.io_read8(0x04E9) & 0x02,
        0,
        "$04E9 bit 1 (PCM IRQ) must assert on RF5C68 loop event"
    );
    assert_eq!(
        bus.chipset.pic.ack_irq(),
        Some(0x4D),
        "RF5C68 loop event must assert PIC IRQ13 (INT 4Dh)"
    );
    bus.io_write8(0x0010, 0x20);
    bus.io_write8(0x0000, 0x20);

    // Immediate PIC sync when clearing $04EB W1C (before next step_devices!)
    bus.io_write8(0x04EB, 0x01);
    assert_eq!(bus.io_read8(0x04E9) & 0x02, 0);
    assert_eq!(
        bus.chipset.pic.ack_irq(),
        None,
        "clearing PCM IRQ must immediately lower PIC irq::SOUND"
    );

    // MB87078 Electronic Volume ($04E0 data + $04E1 control/channel/EN/C32 latch)
    let measure_rms = |b: &mut wasmulator_fmtowns::FmTownsBus| -> f32 {
        let mut sink = VecAudioSink::with_capacity_frames(4096);
        // Warmup past the 16-tap Sinc resampler & DC-blocker history from the previous gain step
        b.step_devices(400_000);
        let _ = b.audio.flush_audio(&mut sink, 0.5);
        sink.clear();
        b.step_devices(60_000);
        let _ = b.audio.flush_audio(&mut sink, 0.5);
        let samples = sink.samples();
        let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        (sum_sq / (samples.len().max(1) as f64)).sqrt() as f32
    };

    // Full gain (0 dB, C32=1, EN=1) on FM/PCM channels 4 & 5: C0(0x20) | Chip1(0x10) | EN(0x08) | C32(0x04) | ch
    bus.io_write8(0x04E0, 0x3F);
    bus.io_write8(0x04E1, 0x20 | 0x10 | 0x08 | 0x04); // Ch4 full
    bus.io_write8(0x04E1, 0x20 | 0x10 | 0x08 | 0x04 | 0x01); // Ch5 full
    let rms_full = measure_rms(bus);
    assert!(
        rms_full > 0.01,
        "expected audible PCM at full volume, rms={rms_full}"
    );

    // -32 dB attenuation (C32 = 0, EN = 1)
    bus.io_write8(0x04E0, 0x3F);
    bus.io_write8(0x04E1, 0x20 | 0x10 | 0x08);
    bus.io_write8(0x04E1, 0x20 | 0x10 | 0x08 | 0x01);
    let rms_att = measure_rms(bus);
    assert!(
        rms_att < rms_full * 0.15,
        "-32 dB C32=0 must heavily attenuate output: full={rms_full}, att={rms_att}"
    );

    // Mute (EN = 0)
    bus.io_write8(0x04E1, 0x10); // Ch4 EN=0
    bus.io_write8(0x04E1, 0x10 | 0x01); // Ch5 EN=0
    let rms_muted = measure_rms(bus);
    assert!(
        rms_muted < 0.0001,
        "MB87078 EN=0 must mute FM/PCM channels: rms={rms_muted}"
    );
}

// ============================================================================
// FMT-13: $0060 Timer Control, PIT0 Ch0/Ch1 IRQ0, PIT0 Ch2 Beeper & Mode 3
// ============================================================================

#[test]
fn fmt13_timer_ctrl_60_pit0_ch0_ch1_irq0_ch2_beeper_and_mode3() {
    // 1. PitChannel stops on write_ctrl until loaded & toggles at full Mode 3 frequency
    let mut ch = PitChannel::new();
    ch.write_ctrl(0x36); // Mode 3, lobyte/hibyte
    assert!(
        !ch.running,
        "write_ctrl must stop PIT channel until count is loaded"
    );
    assert!(!ch.step_ticks(100));
    ch.write_data(10);
    assert!(!ch.running, "high byte not yet loaded");
    ch.write_data(0);
    assert!(ch.running);
    let mut edges = 0u32;
    let mut prev = ch.out_high;
    for _ in 0..20 {
        let _ = ch.step_ticks(1);
        if ch.out_high != prev {
            edges += 1;
            prev = ch.out_high;
        }
    }
    assert_eq!(
        edges, 4,
        "Mode 3 period=10 must toggle output twice per period (4 edges in 20 ticks)"
    );

    // 2. $0060 Timer 0 (bit 0), Timer 1 (bit 1), Clear/Ack (bit 7), and PIT0 Ch2 Beeper (bit 2)
    let mut m = FmTownsMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0x0002, 0xFE); // Unmask IRQ0 only

    // Program PIT0 Ch0 (small reload = 100), enable Timer 0 IRQ via $0060 = 0x01
    bus.io_write8(0x0046, 0x34); // Ch0 Mode 2
    bus.io_write8(0x0040, 100);
    bus.io_write8(0x0040, 0);
    bus.io_write8(0x0060, 0x01); // Bit 0 = Timer 0 IRQ0 enable!
    bus.step_devices(50_000);
    assert_ne!(
        bus.io_read8(0x0060) & 0x01,
        0,
        "Timer 0 status bit 0 must set"
    );
    assert_eq!(bus.chipset.pic.ack_irq(), Some(0x40));
    bus.io_write8(0x0000, 0x20);

    // Bit 7 write clears/acks Timer 0 IRQ flag
    bus.io_write8(0x0060, 0x80);
    assert_eq!(bus.io_read8(0x0060) & 0x03, 0);
    assert_eq!(bus.chipset.pic.ack_irq(), None);

    // Program PIT0 Ch1 -> enable Timer 1 IRQ via $0060 = 0x02
    bus.io_write8(0x0046, 0x74); // Ch1 Mode 2
    bus.io_write8(0x0042, 100);
    bus.io_write8(0x0042, 0);
    bus.io_write8(0x0060, 0x02); // Bit 1 = Timer 1 IRQ0 enable!
    bus.step_devices(50_000);
    assert_ne!(
        bus.io_read8(0x0060) & 0x02,
        0,
        "Timer 1 status bit 1 must set"
    );
    assert_eq!(bus.chipset.pic.ack_irq(), Some(0x40));
    bus.io_write8(0x0000, 0x20);

    // PIT0 Ch2 ($0044) drives beeper when $0060 bit 2 = 1 (NOT Ch1!)
    bus.io_write8(0x0046, 0xB6); // Ch2 Mode 3
    bus.io_write8(0x0044, 0x00);
    bus.io_write8(0x0044, 0x04); // 1024 -> 307200 / 1024 = 300 Hz
    bus.io_write8(0x0060, 0x00);
    assert_eq!(bus.chipset.active_beeper_hz(), 0.0);
    bus.io_write8(0x0060, 0x04);
    assert!((bus.chipset.active_beeper_hz() - 300.0).abs() < 1.0);
}

// ============================================================================
// FMT-14: Authentic OKI MSM58321 RTC Protocol ($0070 / $0080)
// ============================================================================

#[test]
fn fmt14_oki_msm58321_rtc_protocol() {
    let mut m = FmTownsMachine::new();
    let bus = m.bus_mut();

    // Write Minutes-ones (reg 0x02) = 7 using authentic CS(0x80) + AW(0x01) / WR(0x04) / RD(0x02)
    bus.io_write8(0x0070, 0x02);
    bus.io_write8(0x0080, 0x81); // CS + Address Write
    bus.io_write8(0x0070, 0x07);
    bus.io_write8(0x0080, 0x84); // CS + Write (must NOT clobber reg_addr with 0x07!)
    bus.io_write8(0x0070, 0x0F); // Clobber data latch to verify Read truly loads from reg 0x02
    bus.io_write8(0x0080, 0x82); // CS + Read
    assert_eq!(bus.io_read8(0x0070) & 0x0F, 0x07);

    // Reg 0x05 (hours tens) sets bit 3 (0x08) for 24-hour mode
    bus.io_write8(0x0070, 0x05);
    bus.io_write8(0x0080, 0x81);
    bus.io_write8(0x0080, 0x82);
    assert_ne!(
        bus.io_read8(0x0070) & 0x08,
        0,
        "OKI MSM58321 reg 0x05 must set bit 3 for 24-hour mode"
    );

    // Writing reg 0x0D must NOT trigger an RF5C01 bank switch that hides reg 0x02!
    bus.io_write8(0x0070, 0x0D);
    bus.io_write8(0x0080, 0x81);
    bus.io_write8(0x0070, 0x01);
    bus.io_write8(0x0080, 0x84);
    bus.io_write8(0x0070, 0x02);
    bus.io_write8(0x0080, 0x81);
    bus.io_write8(0x0080, 0x82);
    assert_eq!(bus.io_read8(0x0070) & 0x0F, 0x07);
}

// ============================================================================
// FMT-15 + WH-10: Gameport SELECT/RUN Swap, L1/R1 Isolation & COM-Strobed Mouse
// ============================================================================

#[test]
fn fmt15_wh10_gameport_select_run_c_button_and_com_strobed_mouse() {
    // 1. Authentic SELECT = UP+DOWN (!0x03) and START/RUN = LEFT+RIGHT (!0x0C)
    let sel = FmTownsGameport::encode_pad_byte(button_bits::SELECT, false);
    assert_eq!(sel & 0x0F, 0x0C, "SELECT must pull UP+DOWN (bits 0..1) low");
    let run = FmTownsGameport::encode_pad_byte(button_bits::START, false);
    assert_eq!(
        run & 0x0F,
        0x03,
        "START/RUN must pull LEFT+RIGHT (bits 2..3) low"
    );

    // 2. WH-10: W3C L1 (`L | Z`) triggers ONLY Z (bit 0 low, bit 3 C HIGH); R1 triggers ONLY C!
    let l1 = FmTownsGameport::encode_pad_byte(button_bits::L | button_bits::Z, true);
    assert_eq!(l1 & 0x01, 0, "L1 (L|Z) must assert Z (bit 0 low)");
    assert_ne!(
        l1 & 0x08,
        0,
        "L1 (L|Z) must NOT assert C (bit 3 must remain high)"
    );
    let r1 = FmTownsGameport::encode_pad_byte(button_bits::R, true);
    assert_eq!(r1 & 0x08, 0, "R1 (R) must assert C (bit 3 low)");
    assert_ne!(r1 & 0x01, 0, "R1 (R) must NOT assert Z");

    // 3. Genuine 6-bit $04D6 COM-strobed Bus Mouse readout on Port 1 & Port 2 (no fictional bits 6/7!)
    let mut gp = FmTownsGameport::new();
    let mut inp = InputFrame::neutral();
    inp.pointer_x = 0x2A;
    inp.pointer_y = -16; // 0xF0
    inp.pointer_buttons = 0x01; // Left button
    inp.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    gp.apply_input(&inp);

    // Port 1 COM strobe (`0x0F -> 0x1F -> 0x0F -> 0x1F`, strictly 6-bit `$04D6`)
    gp.write_com(0x0F);
    assert_eq!(gp.com_out & 0xC0, 0);
    gp.write_com(0x1F);
    let x_hi = gp.read_port1();
    assert_eq!(
        x_hi & 0x10,
        0,
        "Left mouse button must be active-low on bit 4"
    );
    assert_eq!(x_hi & 0x0F, 0x02);
    gp.write_com(0x0F);
    let x_lo = gp.read_port1() & 0x0F;
    assert_eq!(x_lo, 0x0A);
    gp.write_com(0x1F);
    let y_hi = gp.read_port1() & 0x0F;
    assert_eq!(y_hi, 0x0F);
    gp.write_com(0x0F);
    let y_lo = gp.read_port1() & 0x0F;
    assert_eq!(y_lo, 0x00);

    // Port 2 explicit mouse mode via COM2 (`0x20`)
    gp.set_mouse_port(Some(1));
    gp.apply_input(&inp);
    gp.write_com(0x2F);
    assert_eq!(gp.read_port2() & 0x0F, 0x02);
    gp.write_com(0x0F);
    assert_eq!(gp.read_port2() & 0x0F, 0x0A);
}

// ============================================================================
// FMT-16: Keyboard ALT Make/Break Bit 4 & Immediate IRQ1 Sync on $0600 Read
// ============================================================================

#[test]
fn fmt16_keyboard_alt_make_break_and_irq1_sync() {
    let mut m = FmTownsMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0x0002, 0xFD); // Unmask IRQ1 only

    // Press ALT (0x56 = byte 10 bit 6) + 'A' (0x1E = byte 3 bit 6)
    let mut mat = [0u8; 16];
    mat[0x56 >> 3] |= 1 << (0x56 & 7);
    assert!(bus.chipset.kbd.apply_matrix(mat, 0));
    // Drain ALT's own 2-byte packet
    let _ = bus.io_read8(0x0600);
    let _ = bus.io_read8(0x0600);

    // Now press 'A' while ALT is held!
    mat[0x1E >> 3] |= 1 << (0x1E & 7);
    assert!(bus.chipset.kbd.apply_matrix(mat, 0));
    bus.chipset.pic.raise_irq(1);
    let make_hdr = bus.io_read8(0x0600);
    let make_sc = bus.io_read8(0x0600);
    assert_eq!(make_sc, 0x1E);
    assert_eq!(
        make_hdr & 0x10,
        0x00,
        "ALT+key Make header must have bit 4 == 0 (got 0x{make_hdr:02X})"
    );
    assert_eq!(make_hdr & 0xE0, 0xC0, "ALT+key Make must use 0xC0 prefix");
    assert_eq!(
        bus.chipset.pic.ack_irq(),
        None,
        "reading last FIFO byte from $0600 must immediately lower IRQ1"
    );

    // Release 'A' while ALT is held -> Break header must have bit 4 == 1 (0xD0)
    mat[0x1E >> 3] &= !(1 << (0x1E & 7));
    // Also press 'B' (0x2D) so 4 bytes (2 packets) are queued to test residual IRQ1!
    mat[0x2D >> 3] |= 1 << (0x2D & 7);
    assert!(bus.chipset.kbd.apply_matrix(mat, 0));
    bus.chipset.pic.raise_irq(1);
    let brk_hdr = bus.io_read8(0x0600);
    let brk_sc = bus.io_read8(0x0600);
    assert_eq!(brk_sc, 0x1E);
    assert_eq!(
        brk_hdr & 0x10,
        0x10,
        "ALT+key Break header must have bit 4 == 1 (got 0x{brk_hdr:02X})"
    );
    // Residual packet remains -> IRQ1 must stay asserted!
    assert_eq!(bus.chipset.pic.ack_irq(), Some(0x41));
    bus.io_write8(0x0000, 0x20);
    let _ = bus.io_read8(0x0600);
    let _ = bus.io_read8(0x0600);
    assert_eq!(bus.chipset.pic.ack_irq(), None);
}

// ============================================================================
// FMT-17: Paged PM INT 93h Translation, Authentic IPL4 Boot & INT 13h CHS Wrap
// ============================================================================

#[test]
fn fmt17_paged_pm_int93_ipl4_boot_and_int13_chs_wrap() {
    // 1. Paged 32-bit PM INT 93h reads CD-ROM sector into non-identity mapped physical page!
    {
        let mut m = FmTownsMachine::new();
        let iso = build_synthetic_cdrom_iso();
        m.mount_media(
            media_slots::CDROM,
            Box::new(MemoryBlockStorage::new_read_only(iso)),
        )
        .unwrap();

        // Build 386 page directory at 0x0008_0000 and page table 0 at 0x0008_1000:
        // Identity-map 0x0000_0000..0x001F_FFFF, and map linear 0x0020_0000 -> physical 0x0009_0000!
        let pd = 0x0008_0000u32;
        let pt = 0x0008_1000u32;
        m.bus_mut().write_ram_u32(pd, pt | 0x03); // PDE 0 -> PT at 0x81000 (Present | RW)
        for p in 0..1024u32 {
            let phys = if p == 0x200 { 0x0009_0000 } else { p * 4096 };
            m.bus_mut().write_ram_u32(pt + p * 4, phys | 0x03);
        }
        m.cpu_state_mut().cr3 = pd;
        m.cpu_state_mut().cr0 |= 0x8000_0000; // Enable CR0.PG!
        assert!(m.cpu_state().is_paging());

        // Execute `MOV EAX, 0x05C0; MOV ECX, 0; MOV EDX, 1; MOV EDI, 0x0020_0000; INT 93h; HLT`
        let mut code = vec![
            0xB8, 0xC0, 0x05, 0x00, 0x00, // MOV EAX, 0x05C0
            0xB9, 0x00, 0x00, 0x00, 0x00, // MOV ECX, 0
            0xBA, 0x01, 0x00, 0x00, 0x00, // MOV EDX, 1
            0xBF, 0x00, 0x00, 0x20, 0x00, // MOV EDI, 0x0020_0000
            0xCD, 0x93, // INT 93h
            0xF4, // HLT
        ];
        m.bus_mut().write_ram_slice(0x0003_0000, &code);
        code.clear();
        m.cpu_state_mut().eip = 0x0003_0000;
        m.cpu_state_mut().eflags &= !0x0200;
        step_machine_cycles(&mut m, 5_000);

        assert_eq!(
            m.bus().read_ram_u32(0x0009_0000),
            u32::from_le_bytes(*b"IPL4"),
            "paged INT 93h must write to translated physical 0x0009_0000"
        );
        assert_eq!(
            m.bus().read_ram_u32(0x0020_0000),
            0,
            "paged INT 93h must NOT write directly to unmapped linear address 0x0020_0000"
        );
    }

    // 2. Authentic "IPL4" boot: 16 CD sectors + AX=0x0001/BX=0, 4 FDD sectors + AX=0x0002/BX=0, 4 HDD sectors + AX=0x0008/BX=0
    {
        let mut iso = vec![0u8; 20 * 2048];
        iso[0..4].copy_from_slice(b"IPL4");
        iso[4] = 0xF4; // HLT
        iso[15 * 2048..15 * 2048 + 4].copy_from_slice(&0x1515_1515u32.to_le_bytes());
        let mut m = FmTownsMachine::new();
        m.mount_media(
            media_slots::CDROM,
            Box::new(MemoryBlockStorage::new_read_only(iso)),
        )
        .unwrap();
        m.reset(ResetKind::Hard);
        assert_eq!(m.cpu_state().reg16(reg::AX), 0x0001);
        assert_eq!(m.cpu_state().reg16(reg::BX), 0x0000);
        assert_eq!(
            m.bus().read_ram_u32(0x000B_0000 + 15 * 2048),
            0x1515_1515,
            "CD-ROM IPL4 boot must load all 16 sectors (32 KiB)"
        );

        let mut fdd = vec![0u8; 1_261_568];
        fdd[0..4].copy_from_slice(b"IPL4");
        fdd[4] = 0xF4;
        fdd[3 * 1024..3 * 1024 + 4].copy_from_slice(&0x0404_0404u32.to_le_bytes());
        let mut m_fdd = FmTownsMachine::new();
        m_fdd
            .mount_media(
                media_slots::FDD0,
                Box::new(MemoryBlockStorage::new_writable(fdd)),
            )
            .unwrap();
        m_fdd.reset(ResetKind::Hard);
        assert_eq!(m_fdd.cpu_state().reg16(reg::AX), 0x0002);
        assert_eq!(m_fdd.cpu_state().reg16(reg::BX), 0x0000);
        assert_eq!(
            m_fdd.bus().read_ram_u32(0x000B_0000 + 3 * 1024),
            0x0404_0404,
            "FDD IPL4 boot must load 4 sectors"
        );

        let mut hdi = build_synthetic_scsi_hdi();
        hdi[4096..4100].copy_from_slice(b"IPL4");
        hdi[4100] = 0xF4;
        hdi[4096 + 3 * 512..4096 + 3 * 512 + 4].copy_from_slice(&0x0808_0808u32.to_le_bytes());
        let mut m_hdd = FmTownsMachine::new();
        m_hdd
            .mount_media(
                media_slots::HDD0,
                Box::new(MemoryBlockStorage::new_read_only(hdi)),
            )
            .unwrap();
        m_hdd.reset(ResetKind::Hard);
        assert_eq!(m_hdd.cpu_state().reg16(reg::AX), 0x0008);
        assert_eq!(m_hdd.cpu_state().reg16(reg::BX), 0x0000);
        assert_eq!(
            m_hdd.bus().read_ram_u32(0x000B_0000 + 3 * 512),
            0x0808_0808,
            "SCSI HDD IPL4 boot must load 4 sectors"
        );
    }

    // 3. INT 13h AH=02 wraps cleanly across track/head boundaries (1.23M: 8 spt -> R=7,8 -> H=1 R=1,2)
    {
        let mut fdd = vec![0u8; 1_261_568];
        // Tag sectors: (0,0,7)=LBA 6, (0,0,8)=LBA 7, (0,1,1)=LBA 8, (0,1,2)=LBA 9
        for lba in 6..10usize {
            fdd[lba * 1024] = (0xA0 + lba) as u8;
        }
        let mut m = FmTownsMachine::new();
        m.mount_media(
            media_slots::FDD0,
            Box::new(MemoryBlockStorage::new_writable(fdd)),
        )
        .unwrap();
        // Real-mode INT 13h: AH=02, AL=4, CH=0, CL=7, DH=0, DL=0, ES=0x3000, BX=0x0000
        let code: [u8; 15] = [
            0xB8, 0x04, 0x02, // MOV AX, 0x0204
            0xB9, 0x07, 0x00, // MOV CX, 0x0007 (C=0, R=7)
            0xBA, 0x00, 0x00, // MOV DX, 0x0000 (H=0, DL=0)
            0xBB, 0x00, 0x00, // MOV BX, 0x0000
            0xCD, 0x13, // INT 13h
            0xF4, // HLT
        ];
        m.bus_mut().write_ram_slice(0x0002_0000, &code);
        let cpu = m.cpu_state_mut();
        cpu.cr0 &= !1; // Real mode
        cpu.segs[seg::CS] = SegmentReg::new_real_code(0x2000);
        cpu.segs[seg::ES] = SegmentReg::new_real(0x3000);
        cpu.segs[seg::DS] = SegmentReg::new_real(0x2000);
        cpu.segs[seg::SS] = SegmentReg::new_real(0x2000);
        cpu.set_reg32(reg::ESP, 0x1000);
        cpu.eip = 0;
        cpu.eflags &= !0x0200;
        step_machine_cycles(&mut m, 5_000);

        assert_eq!(
            m.cpu_state().reg8(4),
            0x00,
            "INT 13h cross-track read must succeed"
        );
        assert_eq!(m.bus().read_ram_byte(0x0003_0000), 0xA6);
        assert_eq!(m.bus().read_ram_byte(0x0003_0400), 0xA7);
        assert_eq!(m.bus().read_ram_byte(0x0003_0800), 0xA8);
        assert_eq!(m.bus().read_ram_byte(0x0003_0C00), 0xA9);
    }
}

// ============================================================================
// FMT-18: uPD71071 DMAC Ch0 Word Mode, $00AB DRQ Bits, Mem-to-Mem & CDC dei_flag
// ============================================================================

#[test]
fn fmt18_dmac_ch0_word_mode_drq_status_mem_to_mem_and_cdc_dei() {
    let mut m = FmTownsMachine::new();

    // 1. Mem-to-Mem (`device_ctrl bit 0 = 1`, Ch0 -> Ch1 via software request `$00AE = 0x01`)
    let bus = m.bus_mut();
    bus.write_ram_slice(0x0004_0000, b"FMTOWNS_DMA_M2M!");
    // Ch0 = source 0x0004_0000
    bus.io_write8(0x00A1, 0x00);
    bus.io_write8(0x00A4, 0x00);
    bus.io_write8(0x00A5, 0x00);
    bus.io_write8(0x00A6, 0x04);
    bus.io_write8(0x00A7, 0x00);
    bus.io_write8(0x00AA, 0x00); // Byte mode
                                 // Ch1 = dest 0x0004_0100, 16 bytes (count = 15)
    bus.io_write8(0x00A1, 0x01);
    bus.io_write8(0x00A2, 15);
    bus.io_write8(0x00A3, 0);
    bus.io_write8(0x00A4, 0x00);
    bus.io_write8(0x00A5, 0x01);
    bus.io_write8(0x00A6, 0x04);
    bus.io_write8(0x00A7, 0x00);
    bus.io_write8(0x00AA, 0x00);
    bus.io_write8(0x00A8, 0x01); // device_ctrl bit 0 = Mem-to-Mem enable
    bus.io_write8(0x00AE, 0x01); // Software request bit 0 -> triggers copy!
    let mut dst = [0u8; 16];
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = bus.read_ram_byte(0x0004_0100 + i as u32);
    }
    assert_eq!(&dst, b"FMTOWNS_DMA_M2M!");
    bus.io_write8(0x00A8, 0x00); // Disable Mem-to-Mem

    // 2. Ch0 16-bit word-mode DMA read from MB8877A + $00AB live DRQ bit 4!
    let mut fdd = vec![0u8; 1_261_568];
    for (i, slot) in fdd.iter_mut().enumerate().take(1024) {
        *slot = ((i ^ 0x5A) & 0xFF) as u8;
    }
    m.mount_media(
        media_slots::FDD0,
        Box::new(MemoryBlockStorage::new_writable(fdd.clone())),
    )
    .unwrap();
    {
        let bus = m.bus_mut();
        // Start MB8877A Read Sector with Ch0 masked first so we can observe live DRQ in $00AB bit 4!
        bus.io_write8(0x00AF, 0x0F); // Mask all DMA channels
        bus.io_write8(0x020C, 0x01);
        bus.io_write8(0x0208, 0x13);
        bus.io_write8(0x0202, 0x00);
        bus.io_write8(0x0204, 0x01);
        bus.io_write8(0x0200, 0x80); // Read Sector
        for _ in 0..2000 {
            bus.step_devices(200);
            if bus.storage.fdc.drq() {
                break;
            }
        }
        assert!(bus.storage.fdc.drq());
        assert_ne!(
            bus.io_read8(0x00AB) & 0x10,
            0,
            "$00AB bit 4 must reflect live FDC Ch0 DRQ"
        );

        // Now program Ch0 in 16-bit WORD mode (mode bit 0 = 1 -> 0x05), 512 words = 1024 bytes (count = 511 = 0x01FF)!
        bus.io_write8(0x00A1, 0x00);
        bus.io_write8(0x00A2, 0xFF);
        bus.io_write8(0x00A3, 0x01);
        bus.io_write8(0x00A4, 0x00);
        bus.io_write8(0x00A5, 0x20);
        bus.io_write8(0x00A6, 0x04);
        bus.io_write8(0x00A7, 0x00);
        bus.io_write8(0x00AA, 0x05); // I/O -> Mem WORD mode!
        bus.io_write8(0x00AF, 0x0E); // Unmask Ch0
        for _ in 0..400 {
            bus.step_devices(5_000);
            if !bus.storage.fdc.is_busy() {
                break;
            }
        }
        for (i, &expected) in fdd.iter().enumerate().take(1024) {
            assert_eq!(bus.read_ram_byte(0x0004_2000 + i as u32), expected);
        }
    }

    // 3. Ch3 TC does NOT raise premature dei_flag when CDC still has unread bytes!
    let iso = build_synthetic_cdrom_iso();
    m.mount_media(
        media_slots::CDROM,
        Box::new(MemoryBlockStorage::new_read_only(iso)),
    )
    .unwrap();
    let bus = m.bus_mut();
    bus.io_write8(0x00A1, 0x03);
    bus.io_write8(0x00A2, 0xFF); // Only 1024 bytes (half a sector!)
    bus.io_write8(0x00A3, 0x03);
    bus.io_write8(0x00A4, 0x00);
    bus.io_write8(0x00A5, 0x30);
    bus.io_write8(0x00A6, 0x04);
    bus.io_write8(0x00A7, 0x00);
    bus.io_write8(0x00AA, 0x04);
    bus.io_write8(0x00AF, 0x07);
    bus.io_write8(0x04C0, 0x03);
    for &p in &[0x00u8, 0x02, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00] {
        bus.io_write8(0x04C4, p);
    }
    bus.io_write8(0x04C2, 0x02);
    bus.io_write8(0x04C6, 0x10);
    assert!(bus.storage.cdc.has_unread_data());
    assert!(
        !bus.storage.cdc.dei_flag,
        "DMAC Ch3 TC must NOT raise premature dei_flag while 1024 unread bytes remain in CDC FIFO"
    );
    assert_ne!(
        bus.io_read8(0x00AB) & 0x80,
        0,
        "$00AB bit 7 must reflect live CDC Ch3 DRQ while unread data remains"
    );
}

// ============================================================================
// FMT-19: CMOS RAM I/O Mirror Even-Port Stride 2 ($3000..=$6FFE)
// ============================================================================

#[test]
fn fmt19_cmos_even_port_stride2_matches_mmio() {
    let mut m = FmTownsMachine::new();
    let bus = m.bus_mut();
    for i in 0..16u16 {
        let port = 0x3000 + i * 2;
        bus.io_write8(port, (0x30 + i) as u8);
    }
    for i in 0..16u16 {
        assert_eq!(bus.peek8(0xC214_0000 + u32::from(i)), (0x30 + i) as u8);
        assert_eq!(bus.io_read8(0x3000 + i * 2), (0x30 + i) as u8);
    }
    // Odd ports are unmapped open bus (0xFF)
    assert_eq!(bus.io_read8(0x3001), 0xFF);
    // High end of 8 KiB CMOS: offset 8191 -> port 0x3000 + 8191 * 2 = 0x6FFE
    bus.io_write8(0x6FFE, 0x9E);
    assert_eq!(bus.peek8(0xC214_1FFF), 0x9E);
}

// ============================================================================
// FMT-21: DualPic ICW3 Defaults, SFNM Cascade Nesting & Truncated MAIN_RAM Reject
// ============================================================================

#[test]
fn fmt21_dual_pic_icw3_sfnm_nesting_and_truncated_main_ram_rejection() {
    // 1. Default ICW3 (0x80 Master / 0x07 Slave) & SFNM nested Slave IRQ (IRQ11 -> IRQ9)
    let mut pic = DualPic::new();
    assert_eq!(pic.master.icw3, 0x80);
    assert_eq!(pic.slave.icw3, 0x07);
    assert_ne!(
        pic.master.icw4 & 0x10,
        0,
        "Master default ICW4 must enable SFNM"
    );
    pic.master.imr = 0x00;
    pic.slave.imr = 0x00;

    // Raise & ack lower-priority Slave IRQ11 (INT 0x4B) -> Master cascade IR7 is now in-service!
    pic.raise_irq(11);
    assert_eq!(pic.ack_irq(), Some(0x4B));
    assert_ne!(pic.master.isr & 0x80, 0);
    assert_ne!(pic.slave.isr & 0x08, 0);

    // Raise higher-priority Slave IRQ9 (INT 0x49) while IRQ11 is still in-service:
    // Under SFNM, Master cascade IR7 MUST NOT block IRQ9!
    pic.raise_irq(9);
    assert_eq!(
        pic.ack_irq(),
        Some(0x49),
        "SFNM must allow higher-priority Slave IRQ9 to preempt IRQ11"
    );

    // Without SFNM (icw4 bit 4 = 0), Master cascade IR7 blocks nested Slave IRQs
    pic.reset();
    pic.master.icw4 &= !0x10;
    pic.master.imr = 0x00;
    pic.slave.imr = 0x00;
    pic.raise_irq(11);
    assert_eq!(pic.ack_irq(), Some(0x4B));
    pic.raise_irq(9);
    assert_eq!(
        pic.ack_irq(),
        None,
        "non-SFNM Master must block nested Slave IRQ while cascade IR7 is in-service"
    );

    // 2. Truncated MAIN_RAM chunk in savestate must return Err(CoreError::InvalidState)!
    let m = FmTownsMachine::new();
    let valid_bytes = save_machine_state(&m, FMTOWNS_SCHEMA_VERSION, false).unwrap();
    let mut writer = SaveStateWriter::new(SystemId::FmTowns, FMTOWNS_SCHEMA_VERSION);
    m.save_state(&mut writer).unwrap();
    let orig_payload = writer.into_payload();
    let orig_reader =
        SaveStateReader::from_payload(SystemId::FmTowns, FMTOWNS_SCHEMA_VERSION, orig_payload)
            .unwrap();
    let mut trunc_writer = SaveStateWriter::new(SystemId::FmTowns, FMTOWNS_SCHEMA_VERSION);
    for tag in [
        "CPU_X86",
        "MAIN_RAM",
        "VRAM",
        "SPRITE_RAM",
        "VIDEO",
        "AUDIO",
        "STORAGE",
        "BUS",
        "SCHEDULER",
    ] {
        let (ver, bytes) = orig_reader.read_section_bytes(tag).unwrap();
        if tag == "MAIN_RAM" {
            assert!(bytes.len() >= 4096);
            trunc_writer
                .write_section_bytes(tag, ver, &bytes[..bytes.len() - 1024])
                .unwrap();
        } else {
            trunc_writer.write_section_bytes(tag, ver, bytes).unwrap();
        }
    }
    let corrupted = trunc_writer.into_payload();
    let mut corrupt_reader =
        SaveStateReader::from_payload(SystemId::FmTowns, FMTOWNS_SCHEMA_VERSION, corrupted)
            .unwrap();

    let mut dst_m = FmTownsMachine::new();
    let err = dst_m.load_state(&mut corrupt_reader);
    assert!(
        matches!(err, Err(CoreError::InvalidState(_))),
        "load_state must reject truncated MAIN_RAM with CoreError::InvalidState, got {err:?}"
    );
    // Valid WMLT still loads cleanly
    load_machine_state(
        &mut dst_m,
        &valid_bytes,
        FMTOWNS_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .unwrap();
}

// ============================================================================
// FMT-22: 386DX Label Alignment, Paged step_instruction & INT 91h Color16/Color32768
// ============================================================================

struct LastOpcodeProbe(Option<u32>);

impl DebugProbe for LastOpcodeProbe {
    fn on_cpu_trace(&mut self, record: &CpuTraceRecord) {
        self.0 = Some(record.opcode);
    }
}

#[test]
fn fmt22_label_386dx_step_instruction_paging_and_int91_color16_color32768() {
    // 1. FmTowns33 display label aligned to 386DX
    assert_eq!(
        FmTownsProfile::FmTowns33.display_name(),
        "FM Towns II (33 MHz 386DX)"
    );
    let mut m = FmTownsMachine::with_config(FmTownsConfig {
        profile: FmTownsProfile::FmTowns33,
        ram_mb: 16,
        scanline_mode: FmTownsScanlineMode::Off,
        use_wasm_jit: false,
    });
    assert_eq!(m.descriptor().display_name, "FM Towns II (33 MHz 386DX)");

    // 2. step_instruction translates paged lin_pc to physical address for DebugProbe opcode
    let pd = 0x0008_0000u32;
    let pt = 0x0008_1000u32;
    m.bus_mut().write_ram_u32(pd, pt | 0x03);
    for p in 0..1024u32 {
        let phys = if p == 0x201 { 0x0009_1000 } else { p * 4096 };
        m.bus_mut().write_ram_u32(pt + p * 4, phys | 0x03);
    }
    m.bus_mut().write_ram_byte(0x0009_1000, 0x90); // Physical NOP
    m.bus_mut().write_ram_byte(0x0020_1000, 0xF4); // Unmapped linear decoy HLT
    m.cpu_state_mut().cr3 = pd;
    m.cpu_state_mut().cr0 |= 0x8000_0000;
    m.cpu_state_mut().eip = 0x0020_1000;
    m.cpu_state_mut().eflags &= !0x0200;

    let inp = InputFrame::neutral();
    let mut video = OwnedFramebuffer::new_single(FMTOWNS_MAX_WIDTH, FMTOWNS_MAX_HEIGHT);
    let mut audio = NullAudioSink::new();
    let mut ctx = FrameContext {
        input: &inp,
        video: &mut video,
        audio: &mut audio,
        gpu_commands: None,
        drc_fill_ratio: 0.5,
        present_video: false,
    };
    let mut probe = LastOpcodeProbe(None);
    m.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
    assert_eq!(
        probe.0,
        Some(0x90),
        "step_instruction must translate paged lin_pc to read physical opcode 0x90"
    );

    // 3. INT 91h blits Kanji (AH=00) & ANK (AH=01) in both Color16 (4bpp) and Color32768 (16bpp)!
    let test_int91_mode = |cr0: u16, lo0: u16, expect_color16: bool| {
        let mut tm = FmTownsMachine::new();
        tm.bus_mut().video.vram.fill(0);
        tm.bus_mut().io_write8(0x0440, 28);
        tm.bus_mut().io_write16(0x0442, cr0);
        tm.bus_mut().io_write8(0x0440, 20);
        tm.bus_mut().io_write16(0x0442, lo0);

        // Call INT 91h AH=00 (JIS 0x3021 at x=0, y=0, color=0x05) then AH=01 (ANK 'A' at x=32, y=0, color=0x07)
        let full: [u8; 37] = [
            0xB8, 0x05, 0x00, 0x00, 0x00, // MOV EAX, 0x0005 (AH=00, AL=05)
            0xBB, 0x21, 0x30, 0x00, 0x00, // MOV EBX, 0x3021
            0xB9, 0x00, 0x00, 0x00, 0x00, // MOV ECX, 0
            0xBA, 0x00, 0x00, 0x00, 0x00, // MOV EDX, 0
            0xCD, 0x91, // INT 91h (Kanji)
            0xB8, 0x07, 0x01, 0x00, 0x00, // MOV EAX, 0x0107 (AH=01, AL=07)
            0xBB, b'A', 0x00, 0x00, 0x00, // MOV EBX, 'A'
            0xB1, 32, // MOV CL, 32
            0xCD, 0x91, // INT 91h (ANK)
            0xF4, // HLT
        ];
        tm.bus_mut().write_ram_slice(0x0003_0000, &full);
        tm.cpu_state_mut().eip = 0x0003_0000;
        tm.cpu_state_mut().eflags &= !0x0200;
        step_machine_cycles(&mut tm, 5_000);

        let stride = usize::from(lo0) * 4;
        let kanji_nonzero: usize = (0..16)
            .map(|r| {
                let row = &tm.bus().video.vram
                    [r * stride..r * stride + if expect_color16 { 8 } else { 32 }];
                row.iter().filter(|&&b| b != 0).count()
            })
            .sum();
        let ank_x_off = if expect_color16 { 16 } else { 64 };
        let ank_nonzero: usize = (0..16)
            .map(|r| {
                let row = &tm.bus().video.vram[r * stride + ank_x_off
                    ..r * stride + ank_x_off + if expect_color16 { 4 } else { 16 }];
                row.iter().filter(|&&b| b != 0).count()
            })
            .sum();
        assert!(
            kanji_nonzero > 8,
            "INT 91h AH=00 must blit Kanji pixels (expect_color16={expect_color16})"
        );
        assert!(
            ank_nonzero > 4,
            "INT 91h AH=01 must blit ANK pixels (expect_color16={expect_color16})"
        );
    };

    // Color16 (CL0 = 1 -> 0x8006, 320px 4bpp -> LO0 = 40 = 160 B/line)
    test_int91_mode(0x8006, 40, true);
    // Color32768 (CL0 = 3 -> 0x800E, 320px 16bpp -> LO0 = 160 = 640 B/line)
    test_int91_mode(0x800E, 160, false);
}
