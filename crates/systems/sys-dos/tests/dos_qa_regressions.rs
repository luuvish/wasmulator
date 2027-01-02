// SPDX-License-Identifier: MIT
//! Phase 19 IBM PC / MS-DOS real-hardware QA regression suite covering every defect:
//! `DOS-01`..`DOS-24`, `DOS-27`, `WH-01`, `WH-03a/b/c`, `WH-04b`, `WH-05`,
//! `WH-12`, `WH-13a`, and `WH-14b`.

use std::sync::{Arc, Mutex};

use wasmulator_core_api::{
    AudioSink, BlockStorage, DebugInspector, FrameContext, InputFrame, InterlaceField, Machine,
    MemoryBlockStorage, PixelFormat, ResetKind, SaveStateReader, SaveStateWriter, StorageError,
    VideoSink, VideoSurface, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_x86::{reg, X86Bus};
use wasmulator_runtime::sha256;

use wasmulator_dos::chipset::{set1_to_ascii_full, Pit8254};
use wasmulator_dos::video::vga_font_block_offset;
use wasmulator_dos::{
    build_synthetic_smoke_cdrom_cue_and_bin, build_synthetic_smoke_fdd_image,
    build_synthetic_smoke_hdd_image, firmware_ids, irq, media_slots, probe_dos_hdd_geometry,
    DosAudio, DosConfig, DosMachine, DosProfile, VideoModeKind, DOS_DISPLAY_MAX_HEIGHT,
    DOS_DISPLAY_MAX_WIDTH,
};

struct TestSink {
    pixels: Vec<u8>,
    width: u16,
    height: u16,
    samples: Vec<f32>,
}

impl TestSink {
    fn new() -> Self {
        Self {
            pixels: vec![
                0;
                usize::from(DOS_DISPLAY_MAX_WIDTH)
                    * usize::from(DOS_DISPLAY_MAX_HEIGHT)
                    * 4
            ],
            width: 0,
            height: 0,
            samples: Vec::new(),
        }
    }
}

impl VideoSink for TestSink {
    fn surface_mut(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        format: PixelFormat,
    ) -> Option<VideoSurface<'_>> {
        if display_id != 0 || format != PixelFormat::Rgba8888 {
            return None;
        }
        let need = usize::from(width) * usize::from(height) * 4;
        Some(VideoSurface {
            display_id,
            width,
            height,
            stride_bytes: u32::from(width) * 4,
            format,
            interlaced_field: InterlaceField::Progressive,
            pixels: &mut self.pixels[..need],
        })
    }

    fn present(
        &mut self,
        display_id: u8,
        width: u16,
        height: u16,
        _: PixelFormat,
        _: InterlaceField,
    ) {
        if display_id == 0 {
            self.width = width;
            self.height = height;
        }
    }
}

impl AudioSink for TestSink {
    fn sample_rate_hz(&self) -> u32 {
        CANONICAL_SAMPLE_RATE_HZ
    }

    fn push_stereo_f32(&mut self, samples: &[f32]) {
        self.samples.extend_from_slice(samples);
    }
}

fn step_frames(m: &mut DosMachine, frames: usize, input: &InputFrame) -> TestSink {
    let mut v = TestSink::new();
    let mut a = TestSink::new();
    for _ in 0..frames {
        let mut ctx = FrameContext {
            input,
            video: &mut v,
            audio: &mut a,
            gpu_commands: None,
            drc_fill_ratio: 0.5,
            present_video: true,
        };
        m.run_frame(&mut ctx).expect("run_frame");
    }
    v.samples = a.samples;
    v
}

fn run_com(cfg: DosConfig, com: Vec<u8>, frames: usize) -> (DosMachine, TestSink) {
    let mut m = DosMachine::with_config(cfg);
    m.mount_media(
        media_slots::EXEC,
        Box::new(MemoryBlockStorage::new_read_only(com)),
    )
    .expect("mount .COM");
    let sink = step_frames(&mut m, frames, &InputFrame::neutral());
    (m, sink)
}

fn audio_hash(samples: &[f32]) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_bits().to_le_bytes());
    }
    sha256(&bytes)
}

type SpyBacking = Arc<Mutex<(Vec<u8>, usize)>>;

/// Shared spy `BlockStorage` to verify live persistence, host write-back, and `flush()` (`WH-03a/b`).
struct SpyBlockStorage {
    state: SpyBacking,
}

impl SpyBlockStorage {
    fn new(initial: Vec<u8>) -> (Self, SpyBacking) {
        let state = Arc::new(Mutex::new((initial, 0)));
        (
            Self {
                state: Arc::clone(&state),
            },
            state,
        )
    }
}

impl BlockStorage for SpyBlockStorage {
    fn len(&self) -> u64 {
        self.state.lock().unwrap().0.len() as u64
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        let guard = self.state.lock().unwrap();
        let off = offset as usize;
        if off >= guard.0.len() {
            return Ok(0);
        }
        let n = buf.len().min(guard.0.len() - off);
        buf[..n].copy_from_slice(&guard.0[off..off + n]);
        Ok(n)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let mut guard = self.state.lock().unwrap();
        let off = offset as usize;
        if off >= guard.0.len() {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: guard.0.len() as u64,
            });
        }
        let n = data.len().min(guard.0.len() - off);
        guard.0[off..off + n].copy_from_slice(&data[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.state.lock().unwrap().1 += 1;
        Ok(())
    }
}

/// Helper: programs a 16-bit DPMI stub that enters PM and switches its initial 16-bit CS (`0x0C`)
/// to a newly allocated 32-bit CS LDT descriptor before jumping to `code32`.
/// Returns `(com_bytes, pm32_code_base_offset_in_psp_seg)`.
fn build_dpmi_32bit_harness(code32: &[u8]) -> Vec<u8> {
    let mut com = Vec::new();
    // INT 2Fh AX=1687h -> ES:DI entry point
    com.extend_from_slice(&[0xB8, 0x87, 0x16, 0xCD, 0x2F]);
    com.extend_from_slice(&[0x89, 0x3E, 0x50, 0x00]); // [0x50] = DI
    com.extend_from_slice(&[0x8C, 0x06, 0x52, 0x00]); // [0x52] = ES
                                                      // Enter 32-bit DPMI client (AX=1)
    com.extend_from_slice(&[0xB8, 0x01, 0x00, 0xFF, 0x1E, 0x50, 0x00]);
    // Now in 16-bit PM (CS=0x0C D=0, DS=ES=SS=0x14).
    // Allocate 1 LDT descriptor: INT 31h AX=0000h CX=1 -> AX=sel32
    com.extend_from_slice(&[0xB8, 0x00, 0x00, 0xB9, 0x01, 0x00, 0xCD, 0x31]);
    com.extend_from_slice(&[0x89, 0xC6]); // MOV SI, AX (save sel32)
                                          // Get CS base via INT 31h AX=0006h BX=CS -> CX:DX
    com.extend_from_slice(&[0x8C, 0xCB, 0xB8, 0x06, 0x00, 0xCD, 0x31]);
    // Set sel32 base via INT 31h AX=0007h BX=SI
    com.extend_from_slice(&[0x89, 0xF3, 0xB8, 0x07, 0x00, 0xCD, 0x31]);
    // Set sel32 limit = 0xFFFF via INT 31h AX=0008h CX=0 DX=0xFFFF
    com.extend_from_slice(&[0xB8, 0x08, 0x00, 0x31, 0xC9, 0xBA, 0xFF, 0xFF, 0xCD, 0x31]);
    // Set sel32 rights = 32-bit code (`CX = 0x409A`) via INT 31h AX=0009h
    com.extend_from_slice(&[0xB8, 0x09, 0x00, 0xB9, 0x9A, 0x40, 0xCD, 0x31]);
    // Store far pointer [0x54] = code32_off (u16), [0x56] = sel32
    let patch_off = com.len() + 4;
    com.extend_from_slice(&[0xC7, 0x06, 0x54, 0x00, 0x00, 0x00]); // MOV WORD [0x54], off
    com.extend_from_slice(&[0x89, 0x36, 0x56, 0x00]); // MOV [0x56], SI
    com.extend_from_slice(&[0xFF, 0x2E, 0x54, 0x00]); // JMP FAR [0x54]

    let code32_off = (0x0100 + com.len()) as u16;
    com[patch_off..patch_off + 2].copy_from_slice(&code32_off.to_le_bytes());
    com.extend_from_slice(code32);
    com
}

// ============================================================================
// WH-01: Machine::inspector() override & WasmulatorDos debug / cheat round-trip
// ============================================================================

#[test]
fn wh01_machine_inspector_is_some_and_roundtrips() {
    let mut m = DosMachine::new();
    let insp = m
        .inspector()
        .expect("DosMachine must override Machine::inspector() -> Some(self)");
    let regions = insp.memory_regions();
    assert!(regions.len() >= 4);
    assert_eq!(insp.write_memory(2, 0x0500, &[0xDE, 0xAD, 0xBE, 0xEF]), 4);
    let mut out = [0u8; 4];
    assert_eq!(insp.read_memory(2, 0x0500, &mut out), 4);
    assert_eq!(out, [0xDE, 0xAD, 0xBE, 0xEF]);
}

#[cfg(feature = "wasm")]
#[test]
fn wh01_wasmulator_dos_debug_and_cheats_roundtrip() {
    use wasmulator_dos::WasmulatorDos;

    let mut w = WasmulatorDos::new();
    let regions_json = w.debug_memory_regions_json();
    assert!(
        regions_json.contains("CONV_RAM"),
        "expected CONV_RAM region in {regions_json}"
    );
    assert_eq!(
        w.debug_write_memory(2, 0x0600, &[0x12, 0x34, 0x56, 0x78]),
        4
    );
    assert_eq!(
        w.debug_read_memory(2, 0x0600, 4),
        vec![0x12, 0x34, 0x56, 0x78]
    );
    let regs_json = w.debug_registers_json(0);
    assert!(regs_json.contains("EIP") || regs_json.contains("CS"));
    let disasm_json = w.debug_disassemble_json(0, 0x000F_FFF0, 4);
    assert!(disasm_json.starts_with('[') && disasm_json.len() > 2);
    let video_json = w.debug_video_snapshot_json();
    assert!(video_json.contains("width"));

    // Cheat round-trip through WasmMachineBridge (requires Machine::inspector()!)
    w.add_cheat("Gold", "RAM:00000620:CAFE").expect("add_cheat");
    w.run_frame(0.5, false).expect("run_frame");
    assert_eq!(w.debug_read_memory(2, 0x0620, 2), vec![0xFE, 0xCA]);
}

// ============================================================================
// DOS-01: SMC cache invalidation on INT 13h, FDC DMA, INT 21h 3Fh & EMS 44h
// ============================================================================

fn build_two_stage_mbr_vbr_floppy() -> Vec<u8> {
    let mut img = vec![0u8; 1_474_560];

    // Stage 1 MBR at LBA 0 (loaded to 0000:7C00):
    // 1. Copy 256 words from 0000:7C00 -> 0000:0600
    // 2. JMP FAR 0000:0600 + reloc_off
    // 3. Call INT 13h AH=02h to overwrite 0000:7C00 with Stage 2 VBR (CHS 0/0/2)
    // 4. JMP FAR 0000:7C00 (same physical PC that was ALREADY compiled/cached!)
    let mut mbr = Vec::new();
    mbr.extend_from_slice(&[0xFA]); // CLI
    mbr.extend_from_slice(&[0x31, 0xC0, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0]); // DS=ES=SS=0
    mbr.extend_from_slice(&[0xBC, 0x00, 0x7C]); // MOV SP, 0x7C00
    mbr.extend_from_slice(&[0xBE, 0x00, 0x7C, 0xBF, 0x00, 0x06]); // SI=7C00, DI=0600
    mbr.extend_from_slice(&[0xB9, 0x00, 0x01, 0xFC, 0xF3, 0xA5]); // MOV CX, 256; CLD; REP MOVSW
                                                                  // JMP FAR 0000:(0x0600 + reloc_off)
    let jmp_patch = mbr.len() + 1;
    mbr.extend_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0x00]);
    let reloc_off = (0x0600 + mbr.len()) as u16;
    mbr[jmp_patch..jmp_patch + 2].copy_from_slice(&reloc_off.to_le_bytes());

    // Relocated at 0000:06xx: INT 13h AH=02h AL=1 CH=0 CL=2 DH=0 DL=0 ES:BX=0000:7C00
    mbr.extend_from_slice(&[0xB8, 0x01, 0x02]); // MOV AX, 0201h
    mbr.extend_from_slice(&[0xB9, 0x02, 0x00]); // MOV CX, 0002h
    mbr.extend_from_slice(&[0xBA, 0x00, 0x00]); // MOV DX, 0000h
    mbr.extend_from_slice(&[0xBB, 0x00, 0x7C]); // MOV BX, 7C00h
    mbr.extend_from_slice(&[0xCD, 0x13]); // INT 13h
    mbr.extend_from_slice(&[0xEA, 0x00, 0x7C, 0x00, 0x00]); // JMP FAR 0000:7C00

    img[..mbr.len()].copy_from_slice(&mbr);
    img[510] = 0x55;
    img[511] = 0xAA;

    // Stage 2 VBR at LBA 1 (CHS 0/0/2), loaded directly on top of 0000:7C00:
    // Writes 0xCAFE to [0000:0500] and halts cleanly.
    let vbr: [u8; 10] = [
        0xC7, 0x06, 0x00, 0x05, 0xFE, 0xCA, // MOV WORD [0x0500], 0xCAFE
        0xFB, // STI
        0xF4, // HLT
        0xEB, 0xFD, // JMP $-3
    ];
    img[512..512 + vbr.len()].copy_from_slice(&vbr);
    img[512 + 510] = 0x55;
    img[512 + 511] = 0xAA;
    img
}

fn run_mbr_chainload_test(cfg: DosConfig, use_native_jit: bool) {
    let mut m = DosMachine::with_config(cfg);
    #[cfg(feature = "native-jit")]
    m.set_native_jit_enabled(use_native_jit);
    #[cfg(not(feature = "native-jit"))]
    let _ = use_native_jit;

    m.mount_media(
        media_slots::FDD_A,
        Box::new(MemoryBlockStorage::new_read_only(
            build_two_stage_mbr_vbr_floppy(),
        )),
    )
    .expect("mount 2-stage floppy");
    m.reset(ResetKind::Hard);
    step_frames(&mut m, 3, &InputFrame::neutral());
    assert_eq!(
        m.bus().peek_conv_ram16(0x0500),
        0xCAFE,
        "2-stage MBR->VBR chainload overwriting 0000:7C00 must invalidate cached Stage 1 block"
    );
}

#[test]
fn dos01_mbr_vbr_chainload_smc_stage1_wasmjit_and_nativejit() {
    run_mbr_chainload_test(DosConfig::pc386dx(), false);
    #[cfg(feature = "jit-wasm")]
    {
        let mut cfg = DosConfig::pc386dx();
        cfg.use_wasm_jit = true;
        run_mbr_chainload_test(cfg, false);
    }
    #[cfg(feature = "native-jit")]
    run_mbr_chainload_test(DosConfig::pc386dx(), true);
}

#[test]
fn dos01_int21_read_and_ems_remap_invalidate_cached_code() {
    // Self-modifying .COM:
    // 1. Create "PATCH.BIN" containing `MOV AX, 0x7777; RET`
    // 2. Call hot subroutine `target` 32 times (compiles into JIT/IR cache -> returns 0x1111)
    // 3. Open "PATCH.BIN" and INT 21h AH=3Fh Read directly over `target`!
    // 4. Call `target` again -> MUST return 0x7777, NOT stale cached 0x1111!
    let mut com = Vec::new();
    // Call `target` 32 times to make it hot in Stage 1 / Cranelift JIT
    com.extend_from_slice(&[0xB9, 0x20, 0x00]); // MOV CX, 32
    let loop_hot = com.len();
    let call1_patch = com.len() + 1;
    com.extend_from_slice(&[0xE8, 0x00, 0x00]); // CALL target
    let loop_rel = (loop_hot as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0xE2, loop_rel as u8]); // LOOP loop_hot
    com.extend_from_slice(&[0xA3, 0x00, 0x04]); // MOV [0x0400], AX (0x1111)

    // Create PATCH.BIN, write 4 bytes (`B8 77 77 C3`), close
    com.extend_from_slice(&[0xB4, 0x3C, 0x31, 0xC9]);
    let dx_name1 = com.len() + 1;
    com.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21, 0x89, 0xC3]);
    com.extend_from_slice(&[0xB4, 0x40, 0xB9, 0x04, 0x00]);
    let dx_patch_bytes = com.len() + 1;
    com.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21, 0xB4, 0x3E, 0xCD, 0x21]);

    // Open PATCH.BIN and INT 21h 3Fh read directly over `target`!
    com.extend_from_slice(&[0xB8, 0x00, 0x3D]);
    let dx_name2 = com.len() + 1;
    com.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21, 0x89, 0xC3]);
    com.extend_from_slice(&[0xB4, 0x3F, 0xB9, 0x04, 0x00]);
    let dx_target = com.len() + 1;
    com.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21, 0xB4, 0x3E, 0xCD, 0x21]);

    // Call `target` again -> must execute newly read `MOV AX, 0x7777; RET`!
    let call2_patch = com.len() + 1;
    com.extend_from_slice(&[0xE8, 0x00, 0x00]);
    com.extend_from_slice(&[0xA3, 0x02, 0x04]); // MOV [0x0402], AX (0x7777)

    // EMS INT 67h 44h remap SMC test: alloc 2 pages, write `MOV AX, 0xAAAA; RETF` to page 0
    // and `MOV AX, 0xBBBB; RETF` to page 1, call D000:0000 on page 0 (32x), remap to page 1, call again!
    com.extend_from_slice(&[0xB4, 0x43, 0xBB, 0x02, 0x00, 0xCD, 0x67]); // DX = handle
                                                                        // Map logical 0 -> phys 0
    com.extend_from_slice(&[0xB8, 0x00, 0x44, 0xBB, 0x00, 0x00, 0xCD, 0x67]);
    com.extend_from_slice(&[0xB8, 0x00, 0xD0, 0x8E, 0xC0]); // ES = 0xD000
    com.extend_from_slice(&[
        0x26, 0xC7, 0x06, 0x00, 0x00, 0xB8, 0xAA, // MOV WORD ES:[0], 0xAAB8
        0x26, 0xC7, 0x06, 0x02, 0x00, 0xAA,
        0xCB, // MOV WORD ES:[2], 0xCBAA -> MOV AX, 0xAAAA; RETF
    ]);
    // Map logical 1 -> phys 0
    com.extend_from_slice(&[0xB8, 0x00, 0x44, 0xBB, 0x01, 0x00, 0xCD, 0x67]);
    com.extend_from_slice(&[
        0x26, 0xC7, 0x06, 0x00, 0x00, 0xB8, 0xBB, 0x26, 0xC7, 0x06, 0x02, 0x00, 0xBB,
        0xCB, // MOV AX, 0xBBBB; RETF
    ]);
    // Map logical 0 -> phys 0, call D000:0000 32x -> [0x0404] = 0xAAAA
    com.extend_from_slice(&[0xB8, 0x00, 0x44, 0xBB, 0x00, 0x00, 0xCD, 0x67]);
    com.extend_from_slice(&[0xB9, 0x20, 0x00]);
    let ems_loop = com.len();
    com.extend_from_slice(&[0x9A, 0x00, 0x00, 0x00, 0xD0]); // CALL FAR D000:0000
    let ems_rel = (ems_loop as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0xE2, ems_rel as u8]);
    com.extend_from_slice(&[0xA3, 0x04, 0x04]); // [0x0404] = 0xAAAA
                                                // Map logical 1 -> phys 0, call D000:0000 -> [0x0406] = 0xBBBB
    com.extend_from_slice(&[0xB8, 0x00, 0x44, 0xBB, 0x01, 0x00, 0xCD, 0x67]);
    com.extend_from_slice(&[0x9A, 0x00, 0x00, 0x00, 0xD0]);
    com.extend_from_slice(&[0xA3, 0x06, 0x04]); // [0x0406] = 0xBBBB
    com.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);

    let target_pos = com.len();
    let target_off = (0x0100 + target_pos) as u16;
    com.extend_from_slice(&[0xB8, 0x11, 0x11, 0xC3]); // MOV AX, 0x1111; RET

    let name_off = (0x0100 + com.len()) as u16;
    com.extend_from_slice(b"PATCH.BIN\0");
    let patch_off = (0x0100 + com.len()) as u16;
    com.extend_from_slice(&[0xB8, 0x77, 0x77, 0xC3]); // MOV AX, 0x7777; RET

    let rel1 = (target_pos as i32 - (call1_patch as i32 + 2)) as i16;
    let rel2 = (target_pos as i32 - (call2_patch as i32 + 2)) as i16;
    com[call1_patch..call1_patch + 2].copy_from_slice(&rel1.to_le_bytes());
    com[call2_patch..call2_patch + 2].copy_from_slice(&rel2.to_le_bytes());
    com[dx_name1..dx_name1 + 2].copy_from_slice(&name_off.to_le_bytes());
    com[dx_name2..dx_name2 + 2].copy_from_slice(&name_off.to_le_bytes());
    com[dx_patch_bytes..dx_patch_bytes + 2].copy_from_slice(&patch_off.to_le_bytes());
    com[dx_target..dx_target + 2].copy_from_slice(&target_off.to_le_bytes());

    for use_jit in [false, true] {
        let mut m = DosMachine::with_config(DosConfig::pc386dx());
        #[cfg(feature = "native-jit")]
        m.set_native_jit_enabled(use_jit);
        #[cfg(not(feature = "native-jit"))]
        if use_jit {
            continue;
        }
        m.mount_media(
            media_slots::EXEC,
            Box::new(MemoryBlockStorage::new_read_only(com.clone())),
        )
        .unwrap();
        step_frames(&mut m, 3, &InputFrame::neutral());
        let psp = u32::from(m.bus().dos.psp_seg) << 4;
        assert_eq!(m.bus().peek_conv_ram16(psp + 0x0400), 0x1111);
        assert_eq!(m.bus().peek_conv_ram16(psp + 0x0402), 0x7777);
        assert_eq!(m.bus().peek_conv_ram16(psp + 0x0404), 0xAAAA);
        assert_eq!(m.bus().peek_conv_ram16(psp + 0x0406), 0xBBBB);
    }
}

#[test]
fn dos01_fdc_dma_overwriting_hot_code_invalidates_jit() {
    // Floppy sector 0/0/2 holds `MOV AX, 0x9999; RETF`.
    // Guest runs hot code at 0000:5000 (`MOV AX, 0x2222; RETF`) 32 times, then programs
    // hardware DMA1 Ch2 + uPD765A `0x06` Read Sector to overwrite 0000:5000 with sector 0/0/2,
    // and calls 0000:5000 again -> MUST return 0x9999 across Stage 1 and Cranelift JIT!
    let mut fdd = vec![0u8; 1_474_560];
    fdd[512..516].copy_from_slice(&[0xB8, 0x99, 0x99, 0xCB]); // MOV AX, 0x9999; RETF

    let mut com = Vec::new();
    // Write initial subroutine at 0000:5000: MOV AX, 0x2222; RETF
    com.extend_from_slice(&[0x31, 0xC0, 0x8E, 0xC0]); // ES = 0
    com.extend_from_slice(&[
        0x26, 0xC7, 0x06, 0x00, 0x50, 0xB8, 0x22, 0x26, 0xC7, 0x06, 0x02, 0x50, 0x22, 0xCB,
    ]);
    // Call 0000:5000 32x -> [0x0400] = 0x2222
    com.extend_from_slice(&[0xB9, 0x20, 0x00]);
    let l1 = com.len();
    com.extend_from_slice(&[0x9A, 0x00, 0x50, 0x00, 0x00]);
    let r1 = (l1 as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0xE2, r1 as u8]);
    com.extend_from_slice(&[0xA3, 0x00, 0x04]);

    // Program DMA1 Ch2 write-to-mem at phys 0x0000_5000, count 511 (512 bytes)
    let out_imm = |buf: &mut Vec<u8>, port: u16, val: u8| {
        buf.extend_from_slice(&[0xBA]);
        buf.extend_from_slice(&port.to_le_bytes());
        buf.extend_from_slice(&[0xB0, val, 0xEE]); // MOV DX, port; MOV AL, val; OUT DX, AL
    };
    out_imm(&mut com, 0x0A, 0x06); // Mask Ch2
    out_imm(&mut com, 0x0C, 0x00); // Clear FF
    out_imm(&mut com, 0x0B, 0x46); // Single-cycle Write-to-Mem Ch2
    out_imm(&mut com, 0x04, 0x00); // Addr lo = 0x00
    out_imm(&mut com, 0x04, 0x50); // Addr hi = 0x50 -> 0x5000
    out_imm(&mut com, 0x81, 0x00); // Page 0
    out_imm(&mut com, 0x05, 0xFF); // Count lo = 0xFF
    out_imm(&mut com, 0x05, 0x01); // Count hi = 0x01 (512 B)
    out_imm(&mut com, 0x0A, 0x02); // Unmask Ch2

    // FDC DOR = 0x1C (Motor A + DMA/IRQ + Run) & issue 0x06 Read Data CHS 0/0/2
    out_imm(&mut com, 0x3F2, 0x1C);
    for b in [0x46u8, 0x00, 0x00, 0x00, 0x02, 0x02, 0x12, 0x1B, 0xFF] {
        out_imm(&mut com, 0x3F5, b);
    }
    // Wait until FDC result phase is ready (MSR & 0xC0 == 0xC0)
    let wait_fdc = com.len();
    com.extend_from_slice(&[0xBA, 0xF4, 0x03, 0xEC]); // IN AL, 0x3F4
    com.extend_from_slice(&[0x24, 0xC0, 0x3C, 0xC0]); // AND AL, 0xC0; CMP AL, 0xC0
    let j_wait = (wait_fdc as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0x75, j_wait as u8]); // JNE wait_fdc
                                                  // Read 7 result bytes
    com.extend_from_slice(&[0xB9, 0x07, 0x00, 0xBA, 0xF5, 0x03]);
    let r_loop = com.len();
    com.extend_from_slice(&[0xEC]);
    let r_rel = (r_loop as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0xE2, r_rel as u8]);

    // Call 0000:5000 again -> MUST return 0x9999!
    com.extend_from_slice(&[0x9A, 0x00, 0x50, 0x00, 0x00]);
    com.extend_from_slice(&[0xA3, 0x02, 0x04]);
    com.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);

    for use_jit in [false, true] {
        let mut m = DosMachine::with_config(DosConfig::pc386dx());
        #[cfg(feature = "native-jit")]
        m.set_native_jit_enabled(use_jit);
        #[cfg(not(feature = "native-jit"))]
        if use_jit {
            continue;
        }
        m.mount_media(
            media_slots::FDD_A,
            Box::new(MemoryBlockStorage::new_writable(fdd.clone())),
        )
        .unwrap();
        m.mount_media(
            media_slots::EXEC,
            Box::new(MemoryBlockStorage::new_read_only(com.clone())),
        )
        .unwrap();
        step_frames(&mut m, 4, &InputFrame::neutral());
        let psp = u32::from(m.bus().dos.psp_seg) << 4;
        assert_eq!(m.bus().peek_conv_ram16(psp + 0x0400), 0x2222);
        assert_eq!(m.bus().peek_conv_ram16(psp + 0x0402), 0x9999);
    }
}

// ============================================================================
// DOS-02: High-rate PIT, Port $61 15.08us, Gameport RC, AdLib 80us, SB16 F2/F3
// ============================================================================

#[test]
fn dos02_pit_1000hz_irqs_per_frame() {
    // Hook INT 08h to increment [0x0400] and send EOI; program PIT Ch0 = 1193 (~1000 Hz).
    // Over 1 VGA 70.086 Hz frame (~14.27 ms), expect ~14..17 IRQs!
    let mut com = Vec::new();
    com.extend_from_slice(&[0xFA]); // CLI
                                    // Set IVT[8] = CS:isr
    com.extend_from_slice(&[0x31, 0xC0, 0x8E, 0xC0]); // ES = 0
    let isr_patch = com.len() + 5;
    com.extend_from_slice(&[0x26, 0xC7, 0x06, 0x20, 0x00, 0x00, 0x00]); // MOV ES:[0x20], isr
    com.extend_from_slice(&[0x8C, 0xC8, 0x26, 0xA3, 0x22, 0x00]); // MOV ES:[0x22], CS
                                                                  // Program PIT Ch0 Mode 2 divisor = 1193 (0x04A9)
    com.extend_from_slice(&[0xB0, 0x34, 0xE6, 0x43]);
    com.extend_from_slice(&[0xB0, 0xA9, 0xE6, 0x40]);
    com.extend_from_slice(&[0xB0, 0x04, 0xE6, 0x40]);
    com.extend_from_slice(&[0xFB]); // STI
                                    // Idle HLT loop
    com.extend_from_slice(&[0xF4, 0xEB, 0xFD]);

    let isr_off = (0x0100 + com.len()) as u16;
    com[isr_patch..isr_patch + 2].copy_from_slice(&isr_off.to_le_bytes());
    // ISR: INC WORD CS:[0x0400]; MOV AL, 0x20; OUT 0x20, AL; IRET
    com.extend_from_slice(&[0x50]); // PUSH AX
    com.extend_from_slice(&[0x2E, 0xFF, 0x06, 0x00, 0x04]); // INC WORD CS:[0x0400]
    com.extend_from_slice(&[0xB0, 0x20, 0xE6, 0x20, 0x58, 0xCF]);

    let (m, _) = run_com(DosConfig::pc386dx(), com, 2);
    let psp = u32::from(m.bus().dos.psp_seg) << 4;
    let total_2f = m.bus().peek_conv_ram16(psp + 0x0400);
    // 2 frames @ 70.086 Hz = 28.54 ms -> ~28..31 IRQs (~14..16/frame)
    assert!(
        (26..=34).contains(&total_2f),
        "expected ~28-30 PIT 1000Hz IRQs over 2 VGA frames (~14-15/frame), got {total_2f}"
    );
}

#[test]
fn dos02_port61_bit4_refresh_toggle_all_profiles() {
    // Poll port $61 bit 4 in a tight guest loop and count 0->1 and 1->0 transitions over 1 frame.
    let mut com = Vec::new();
    com.extend_from_slice(&[0xFA]); // CLI
    com.extend_from_slice(&[0xE4, 0x61, 0x24, 0x10, 0x88, 0xC4]); // IN AL,61h; AND AL,10h; MOV AH,AL
    com.extend_from_slice(&[0x31, 0xDB]); // XOR BX, BX (transition counter)
    com.extend_from_slice(&[0xB9, 0x00, 0x08]); // MOV CX, 2048 polls
    let poll = com.len();
    com.extend_from_slice(&[0xE4, 0x61, 0x24, 0x10]); // IN AL, 61h; AND AL, 10h
    com.extend_from_slice(&[0x38, 0xE0, 0x74, 0x03]); // CMP AL, AH; JE +3
    com.extend_from_slice(&[0x43, 0x88, 0xC4]); // INC BX; MOV AH, AL
    let rel = (poll as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0xE2, rel as u8]); // LOOP poll
    com.extend_from_slice(&[0x89, 0x1E, 0x00, 0x04]); // MOV [0x0400], BX
    com.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);

    for profile in [
        DosProfile::PcXt8086,
        DosProfile::PcAt286,
        DosProfile::Pc386Dx,
    ] {
        let (m, _) = run_com(DosConfig::for_profile(profile), com.clone(), 2);
        let psp = u32::from(m.bus().dos.psp_seg) << 4;
        let toggles = m.bus().peek_conv_ram16(psp + 0x0400);
        assert!(
            toggles >= 4,
            "profile {profile:?}: expected Port $61 bit 4 to toggle repeatedly in polling loop, got {toggles}"
        );
    }
}

#[test]
fn dos02_gameport_rc_timer_linear_in_guest_poll_loop() {
    // Classic DOS gameport polling loop: OUT 201h, AL; count loop iterations while bit 0 == 1.
    let mut com = Vec::new();
    com.extend_from_slice(&[0xFA]); // CLI
    com.extend_from_slice(&[0xBA, 0x01, 0x02, 0xEE]); // MOV DX, 0x201; OUT DX, AL
    com.extend_from_slice(&[0x31, 0xC9]); // XOR CX, CX
    let poll = com.len();
    com.extend_from_slice(&[0x41]); // INC CX
    com.extend_from_slice(&[0xEC]); // IN AL, DX
    com.extend_from_slice(&[0xA8, 0x01]); // TEST AL, 1
    let rel = (poll as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0x75, rel as u8]); // JNZ poll
    com.extend_from_slice(&[0x89, 0x0E, 0x00, 0x04]); // MOV [0x0400], CX
    com.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);

    let mut counts = Vec::new();
    for axis in [-24_000i16, 0i16, 24_000i16] {
        let mut m = DosMachine::with_config(DosConfig::pc386dx());
        m.mount_media(
            media_slots::EXEC,
            Box::new(MemoryBlockStorage::new_read_only(com.clone())),
        )
        .unwrap();
        let mut inp = InputFrame::neutral();
        inp.set_axis(0, 0, axis);
        step_frames(&mut m, 2, &inp);
        let psp = u32::from(m.bus().dos.psp_seg) << 4;
        counts.push(m.bus().peek_conv_ram16(psp + 0x0400));
    }
    assert!(
        counts[0] > 5 && counts[0] < counts[1] && counts[1] < counts[2],
        "expected strictly increasing linear gameport RC counts, got {counts:?}"
    );
    let d1 = (counts[1] - counts[0]) as f64;
    let d2 = (counts[2] - counts[1]) as f64;
    let ratio = d1 / d2;
    assert!(
        (0.7..=1.3).contains(&ratio),
        "expected roughly linear gameport deltas, got counts={counts:?} ratio={ratio:.2}"
    );
}

#[test]
fn dos02_adlib_timer1_80us_detection_and_sb16_f2_immediate_irq() {
    // 1. Standard AdLib OPL2 80us Timer 1 probe on $388/$389 -> stores status1 in [0x0400], status2 in [0x0401].
    // 2. Hook IRQ 5 (INT 0Dh), unmask IRQ 5, trigger SB16 0xF2, and immediately check flag!
    let mut com = Vec::new();
    let opl_write = |buf: &mut Vec<u8>, reg_id: u8, val: u8| {
        buf.extend_from_slice(&[0xBA, 0x88, 0x03, 0xB0, reg_id, 0xEE]);
        buf.extend_from_slice(&[0xBA, 0x89, 0x03, 0xB0, val, 0xEE]);
    };
    opl_write(&mut com, 0x04, 0x60); // Reset Timers 1 & 2
    opl_write(&mut com, 0x04, 0x80); // Reset IRQ
    com.extend_from_slice(&[0xBA, 0x88, 0x03, 0xEC, 0x24, 0xE0, 0xA2, 0x00, 0x04]); // [0x0400] = status1 & 0xE0
    opl_write(&mut com, 0x02, 0xFF); // Timer 1 = 0xFF (1 tick = 80 us)
    opl_write(&mut com, 0x04, 0x21); // Unmask & Start Timer 1
                                     // Delay >= 100 us by polling 0x388 800 times (~300+ us on 386DX)
    com.extend_from_slice(&[0xB9, 0x20, 0x03, 0xBA, 0x88, 0x03]);
    let d_loop = com.len();
    com.extend_from_slice(&[0xEC]);
    let d_rel = (d_loop as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0xE2, d_rel as u8]);
    com.extend_from_slice(&[0x24, 0xE0, 0xA2, 0x01, 0x04]); // [0x0401] = status2 & 0xE0

    // Hook IRQ 5 (vector 0x0D -> IVT 0x0034)
    com.extend_from_slice(&[0xFA, 0x31, 0xC0, 0x8E, 0xC0]);
    let isr5_patch = com.len() + 5;
    com.extend_from_slice(&[0x26, 0xC7, 0x06, 0x34, 0x00, 0x00, 0x00]);
    com.extend_from_slice(&[0x8C, 0xC8, 0x26, 0xA3, 0x36, 0x00]);
    // Unmask IRQ 5 on Master PIC ($21 &= !0x20)
    com.extend_from_slice(&[0xE4, 0x21, 0x24, 0xDF, 0xE6, 0x21, 0xFB]);
    // Issue SB16 0xF2 (Force 8-bit IRQ) and immediately snapshot [0x0402] -> [0x0404]
    com.extend_from_slice(&[0xBA, 0x2C, 0x02, 0xB0, 0xF2, 0xEE]);
    com.extend_from_slice(&[0x90, 0x90]); // immediate!
    com.extend_from_slice(&[0xA1, 0x02, 0x04, 0xA3, 0x04, 0x04]);
    // Also issue 0xF3 (Force 16-bit IRQ) and snapshot [0x0402] -> [0x0406]
    com.extend_from_slice(&[0xBA, 0x2C, 0x02, 0xB0, 0xF3, 0xEE]);
    com.extend_from_slice(&[0x90, 0x90]);
    com.extend_from_slice(&[0xA1, 0x02, 0x04, 0xA3, 0x06, 0x04]);
    com.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);

    let isr5_off = (0x0100 + com.len()) as u16;
    com[isr5_patch..isr5_patch + 2].copy_from_slice(&isr5_off.to_le_bytes());
    // ISR5: INC CS:[0x0402]; IN AL, 0x22E; IN AL, 0x22F; MOV AL, 0x20; OUT 0x20, AL; IRET
    com.extend_from_slice(&[0x50, 0x52]);
    com.extend_from_slice(&[0x2E, 0xFF, 0x06, 0x02, 0x04]);
    com.extend_from_slice(&[0xBA, 0x2E, 0x02, 0xEC, 0xBA, 0x2F, 0x02, 0xEC]);
    com.extend_from_slice(&[0xB0, 0x20, 0xE6, 0x20, 0x5A, 0x58, 0xCF]);

    let (m, _) = run_com(DosConfig::pc386dx(), com, 2);
    let psp = u32::from(m.bus().dos.psp_seg) << 4;
    assert_eq!(m.bus().peek_conv_ram8(psp + 0x0400), 0x00, "AdLib status1");
    assert_eq!(
        m.bus().peek_conv_ram8(psp + 0x0401),
        0xC0,
        "AdLib Timer 1 must report 0xC0 after 80us"
    );
    assert_eq!(
        m.bus().peek_conv_ram16(psp + 0x0404),
        1,
        "SB16 0xF2 must deliver IRQ 5 immediately mid-slice"
    );
    assert_eq!(
        m.bus().peek_conv_ram16(psp + 0x0406),
        2,
        "SB16 0xF3 must deliver 16-bit IRQ 5 immediately mid-slice"
    );
}

// ============================================================================
// DOS-03 + DOS-04 + WH-03a/b/c: uPD765A 8MHz DMA, DOR Reset, Live Storage, CHS
// ============================================================================

#[test]
fn dos03_dos04_wh03_fdc_reset_dma_zero_overrun_live_storage_flush_and_chs_bounds() {
    let mut initial = build_synthetic_smoke_fdd_image();
    // Write known pattern to sector 0/0/2 (offset 512)
    for i in 0..512usize {
        initial[512 + i] = ((i * 7 + 0x21) & 0xFF) as u8;
    }
    let (spy, spy_state) = SpyBlockStorage::new(initial.clone());

    let mut m = DosMachine::new();
    m.mount_media(media_slots::FDD_A, Box::new(spy))
        .expect("mount spy FDD_A");
    let bus = m.bus_mut();

    // 1. DOS-03: Hold FDC in reset (DOR bit 2 = 0) -> MSR reads 0x00
    bus.io_write8(0x3F2, 0x00);
    assert_eq!(
        bus.io_read8(0x3F4),
        0x00,
        "MSR must be 0 while DOR bit 2 = 0"
    );

    // 2. Release reset (DOR = 0x1C: Motor A + DMA/IRQ + Run) -> IRQ 6 fires + 4x Sense Interrupt Status 0xC0..=0xC3
    bus.io_write8(0x3F2, 0x1C);
    assert_eq!(
        bus.chipset.pic.ack_irq(),
        Some(0x0E),
        "DOR bit 2 0->1 must raise IRQ 6 (vector 0x0E)"
    );
    bus.io_write8(0x20, 0x20);
    for expected_st0 in 0xC0u8..=0xC3u8 {
        bus.io_write8(0x3F5, 0x08); // Sense Interrupt Status
        let st0 = bus.io_read8(0x3F5);
        let pcn = bus.io_read8(0x3F5);
        assert_eq!(st0, expected_st0);
        assert_eq!(pcn, 0);
    }

    // 3. Hardware DMA1 Ch2 Read Sector (`0x46`, CHS 0/0/2) -> phys 0x0002_0000 with ZERO ST1::OR overruns!
    bus.io_write8(0x0A, 0x06);
    bus.io_write8(0x0C, 0x00);
    bus.io_write8(0x0B, 0x46); // Single-cycle write-to-mem Ch2
    bus.io_write8(0x04, 0x00);
    bus.io_write8(0x04, 0x00);
    bus.io_write8(0x81, 0x02); // phys 0x0002_0000
    bus.io_write8(0x05, 0xFF);
    bus.io_write8(0x05, 0x01); // 512 bytes
    bus.io_write8(0x0A, 0x02);
    for b in [0x46u8, 0x00, 0x00, 0x00, 0x02, 0x02, 0x12, 0x1B, 0xFF] {
        bus.io_write8(0x3F5, b);
    }
    bus.step_devices(2_000_000);
    let mut res = [0u8; 7];
    for r in &mut res {
        *r = bus.io_read8(0x3F5);
    }
    assert_eq!(
        res[1], 0x00,
        "ST1 must be 0 (no ST1::OR overrun), got {res:02X?}"
    );
    assert_eq!(res[2], 0x00, "ST2 must be 0, got {res:02X?}");
    for i in 0..512usize {
        assert_eq!(bus.peek_conv_ram8(0x0002_0000 + i as u32), initial[512 + i]);
    }

    // 4. Hardware DMA1 Ch2 Write Sector (`0x45`, CHS 0/0/3) from phys 0x0002_1000
    for i in 0..512usize {
        bus.write_conv_ram8(0x0002_1000 + i as u32, (0xA5u8).wrapping_add(i as u8));
    }
    bus.io_write8(0x0A, 0x06);
    bus.io_write8(0x0C, 0x00);
    bus.io_write8(0x0B, 0x4A); // Single-cycle read-from-mem Ch2
    bus.io_write8(0x04, 0x00);
    bus.io_write8(0x04, 0x10);
    bus.io_write8(0x81, 0x02); // phys 0x0002_1000
    bus.io_write8(0x05, 0xFF);
    bus.io_write8(0x05, 0x01); // 512 bytes
    bus.io_write8(0x0A, 0x02);
    for b in [0x45u8, 0x00, 0x00, 0x00, 0x03, 0x02, 0x12, 0x1B, 0xFF] {
        bus.io_write8(0x3F5, b);
    }
    bus.step_devices(2_000_000);
    let mut wres = [0u8; 7];
    for r in &mut wres {
        *r = bus.io_read8(0x3F5);
    }
    assert_eq!(wres[1], 0x00, "write ST1 must be 0, got {wres:02X?}");

    // 5. DOS-04 + WH-03a: INT 13h (`fdd_read_chs`) AND `export_media_bytes` observe the HW DMA write!
    let mut chs_buf = [0u8; 512];
    bus.storage
        .fdd_read_chs(0, 0, 0, 3, 1, &mut chs_buf)
        .unwrap();
    assert_eq!(chs_buf[0], 0xA5);
    assert_eq!(chs_buf[17], 0xA5u8.wrapping_add(17));
    assert!(m.media_slot_dirty(media_slots::FDD_A));
    let exported = m.export_media_bytes(media_slots::FDD_A);
    assert_eq!(&exported[1024..1024 + 512], &chs_buf);

    // 6. WH-03b: `flush_persistent_storage()` flushes backing BlockStorage & clears dirty flag!
    m.flush_persistent_storage().unwrap();
    assert!(!m.media_slot_dirty(media_slots::FDD_A));
    let guard = spy_state.lock().unwrap();
    assert!(
        guard.1 >= 1,
        "expected SpyBlockStorage::flush() to be called"
    );
    assert_eq!(&guard.0[1024..1024 + 512], &chs_buf);
    drop(guard);

    // 7. WH-03c: CHS bounds check rejects sec == 0 and sec > spt (18)
    assert_eq!(
        m.bus_mut()
            .storage
            .fdd_read_chs(0, 0, 0, 0, 1, &mut chs_buf),
        Err(0x04)
    );
    assert_eq!(
        m.bus_mut()
            .storage
            .fdd_read_chs(0, 0, 0, 19, 1, &mut chs_buf),
        Err(0x04)
    );
    assert_eq!(
        m.bus_mut().storage.fdd_write_chs(0, 0, 0, 19, 1, &chs_buf),
        Err(0x04)
    );
}

// ============================================================================
// DOS-05: Multi-byte IRQ 1 / IRQ 12 / IRQ 4 re-raise on $60 / $3F8 reads
// ============================================================================

#[test]
fn dos05_irq1_irq12_irq4_reraise_for_multibyte_packets() {
    let mut m = DosMachine::new();
    let bus = m.bus_mut();

    // 1. Extended keyboard key ArrowUp (matrix slot 0x60 -> 0xE0, 0x48) -> 2x IRQ 1
    let mut kbd_in = InputFrame::neutral();
    kbd_in.keyboard_matrix[0x60 / 8] |= 1u8 << (0x60 % 8);
    if bus
        .chipset
        .kbd
        .apply_keyboard_matrix(kbd_in.keyboard_matrix)
    {
        bus.chipset.pic.raise_irq(irq::KEYBOARD);
    }
    assert_eq!(bus.chipset.pic.ack_irq(), Some(0x09));
    bus.io_write8(0x20, 0x20);
    assert_eq!(bus.io_read8(0x60), 0xE0);
    assert_eq!(
        bus.chipset.pic.ack_irq(),
        Some(0x09),
        "IRQ 1 must re-raise for second byte 0x48 after reading $60"
    );
    bus.io_write8(0x20, 0x20);
    assert_eq!(bus.io_read8(0x60), 0x48);
    assert_eq!(bus.chipset.pic.ack_irq(), None);

    // 2. PS/2 mouse motion (3-byte packet) -> 3x IRQ 12 (vector 0x74)
    bus.chipset.kbd.ps2_mouse_enabled = true;
    bus.chipset.kbd.ps2_mouse_reporting = true;
    bus.chipset.kbd.cmd_byte |= 0x02;
    let mut mouse_in = InputFrame::neutral();
    mouse_in.pointer_x = 4;
    mouse_in.pointer_y = -2;
    mouse_in.pointer_buttons = 0x01;
    if bus.chipset.kbd.apply_mouse_input(&mouse_in) {
        bus.chipset.pic.raise_irq(irq::PS2_MOUSE);
    }
    for idx in 0..3 {
        assert_eq!(
            bus.chipset.pic.ack_irq(),
            Some(0x74),
            "expected PS/2 IRQ 12 for byte {idx}"
        );
        bus.io_write8(0xA0, 0x20);
        bus.io_write8(0x20, 0x20);
        let _ = bus.io_read8(0x60);
    }
    assert_eq!(bus.chipset.pic.ack_irq(), None);

    // 3. COM1 serial mouse motion (3-byte packet) -> 3x IRQ 4 (vector 0x0C)
    bus.io_write8(0x3FC, 0x03); // Enable DTR + RTS -> emits 'M'
    let _ = bus.io_read8(0x3F8); // drain 'M'
    bus.io_write8(0x3F9, 0x01); // Enable RDA IRQ
    let mut com_in = InputFrame::neutral();
    com_in.pointer_x = 3;
    com_in.pointer_y = 5;
    com_in.pointer_buttons = 0x01;
    if bus.chipset.com1.apply_mouse_input(&com_in) {
        bus.chipset.pic.raise_irq(irq::COM1);
    }
    for idx in 0..3 {
        assert_eq!(
            bus.chipset.pic.ack_irq(),
            Some(0x0C),
            "expected COM1 IRQ 4 for byte {idx}"
        );
        bus.io_write8(0x20, 0x20);
        let _ = bus.io_read8(0x3F8);
    }
    assert_eq!(bus.chipset.pic.ack_irq(), None);
}

// ============================================================================
// DOS-06: DPMI 0205h / PM AH=25h IDT gates & 0300h IVT safety + multi-int dispatch
// ============================================================================

#[test]
fn dos06_dpmi_idt_hooks_and_0300_rm_sim_ivt_safe() {
    // 32-bit PM test code:
    // 1. Write 0xDEAD_BEEF into IVT [0000:0004] via flat/low-mem? We'll pre-populate [0000:0004] from host!
    // 2. Call INT 31h AX=0300h with BL=21h (open missing file -> CF=1 in rm_struct.flags!),
    //    BL=13h (AH=08h), BL=15h (AH=88h), BL=1Ah (AH=00h), BL=2Fh (AX=1500h), BL=67h (AH=40h).
    // 3. Hook PM INT 60h via PM INT 21h AH=25h -> invoke INT 60h -> client ISR increments [0x0410]!
    // 4. Hook PM INT 21h via INT 31h AX=0205h -> invoke INT 21h (AH=30h) -> client ISR increments [0x0412]
    //    (skipping HLE interception!), then unhook isn't needed since we just HLT cleanly after recording results!
    let mut code32 = Vec::new();
    // Helper: zero 50-byte RM call struct at DS:0x0500
    code32.extend_from_slice(&[0xBF, 0x00, 0x05, 0x00, 0x00]); // MOV EDI, 0x0500
    code32.extend_from_slice(&[0xB9, 0x32, 0x00, 0x00, 0x00]); // MOV ECX, 50
    code32.extend_from_slice(&[0x30, 0xC0, 0xFC, 0xF3, 0xAA]); // XOR AL,AL; CLD; REP STOSB

    // 0300h BL=21h: AX=3D00h, DS=0x1000, DX=0x04F0 (empty/missing path -> CF=1!)
    code32.extend_from_slice(&[0xC7, 0x05, 0x1C, 0x05, 0x00, 0x00, 0x00, 0x3D, 0x00, 0x00]); // EAX=3D00h
    code32.extend_from_slice(&[0xC7, 0x05, 0x14, 0x05, 0x00, 0x00, 0xF0, 0x04, 0x00, 0x00]); // EDX=04F0h
    code32.extend_from_slice(&[0x66, 0xC7, 0x05, 0x24, 0x05, 0x00, 0x00, 0x00, 0x10]); // DS=0x1000
    code32.extend_from_slice(&[0xBF, 0x00, 0x05, 0x00, 0x00]); // EDI=0x0500
    code32.extend_from_slice(&[0xB8, 0x00, 0x03, 0x00, 0x00]); // EAX=0300h
    code32.extend_from_slice(&[0xBB, 0x21, 0x00, 0x00, 0x00]); // EBX=0021h
    code32.extend_from_slice(&[0x31, 0xC9, 0xCD, 0x31]); // XOR ECX,ECX; INT 31h
                                                         // Store rm_struct.flags ([0x0520]) into [0x0400]
    code32.extend_from_slice(&[0x66, 0xA1, 0x20, 0x05, 0x00, 0x00]);
    code32.extend_from_slice(&[0x66, 0xA3, 0x00, 0x04, 0x00, 0x00]);

    // 0300h BL=15h: AX=8800h (extended memory size in KiB) -> store AX into [0x0402]
    code32.extend_from_slice(&[0xC7, 0x05, 0x1C, 0x05, 0x00, 0x00, 0x00, 0x88, 0x00, 0x00]);
    code32.extend_from_slice(&[
        0xB8, 0x00, 0x03, 0x00, 0x00, 0xBB, 0x15, 0x00, 0x00, 0x00, 0xCD, 0x31,
    ]);
    code32.extend_from_slice(&[0x66, 0xA1, 0x1C, 0x05, 0x00, 0x00]);
    code32.extend_from_slice(&[0x66, 0xA3, 0x02, 0x04, 0x00, 0x00]);

    // 0300h BL=67h: AX=4000h (EMS status -> AH=0) -> store AX into [0x0404]
    code32.extend_from_slice(&[0xC7, 0x05, 0x1C, 0x05, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00]);
    code32.extend_from_slice(&[
        0xB8, 0x00, 0x03, 0x00, 0x00, 0xBB, 0x67, 0x00, 0x00, 0x00, 0xCD, 0x31,
    ]);
    code32.extend_from_slice(&[0x66, 0xA1, 0x1C, 0x05, 0x00, 0x00]);
    code32.extend_from_slice(&[0x66, 0xA3, 0x04, 0x04, 0x00, 0x00]);

    // 0300h BL=13h: AX=0800h DX=0080h -> store flags into [0x0406]
    code32.extend_from_slice(&[0xC7, 0x05, 0x1C, 0x05, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00]);
    code32.extend_from_slice(&[0xC7, 0x05, 0x14, 0x05, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00]);
    code32.extend_from_slice(&[
        0xB8, 0x00, 0x03, 0x00, 0x00, 0xBB, 0x13, 0x00, 0x00, 0x00, 0xCD, 0x31,
    ]);
    code32.extend_from_slice(&[0x66, 0xA1, 0x1C, 0x05, 0x00, 0x00]);
    code32.extend_from_slice(&[0x66, 0xA3, 0x06, 0x04, 0x00, 0x00]);

    // Hook INT 60h via PM INT 21h AH=25h (DS:EDX = CS:isr60), then verify PM AH=35h (`DOS-24`!)
    // Use CS in DS temporarily for AH=25h
    code32.extend_from_slice(&[0x1E]); // PUSH DS
    code32.extend_from_slice(&[0x0E, 0x1F]); // PUSH CS; POP DS
    let edx_isr60 = code32.len() + 1;
    code32.extend_from_slice(&[0xBA, 0x00, 0x00, 0x00, 0x00]); // MOV EDX, isr60
    code32.extend_from_slice(&[0xB8, 0x60, 0x25, 0x00, 0x00, 0xCD, 0x21]); // INT 21h AX=2560h
    code32.extend_from_slice(&[0x1F]); // POP DS
                                       // Query INT 60h back via PM INT 21h AH=35h -> ES:EBX -> store EBX at [0x0414]
    code32.extend_from_slice(&[0x06]); // PUSH ES
    code32.extend_from_slice(&[0xB8, 0x60, 0x35, 0x00, 0x00, 0xCD, 0x21]);
    code32.extend_from_slice(&[0x89, 0x1D, 0x14, 0x04, 0x00, 0x00]); // MOV [0x0414], EBX
    code32.extend_from_slice(&[0x07]); // POP ES
                                       // Fire INT 60h -> client ISR60 sets [0x0410] = 0x6060
    code32.extend_from_slice(&[0xCD, 0x60]);

    // Hook INT 21h via DPMI INT 31h AX=0205h (BL=0x21, CX=CS, EDX=isr21)
    code32.extend_from_slice(&[0x8C, 0xC9]); // MOV CX, CS
    let edx_isr21 = code32.len() + 1;
    code32.extend_from_slice(&[0xBA, 0x00, 0x00, 0x00, 0x00]); // MOV EDX, isr21
    code32.extend_from_slice(&[
        0xB8, 0x05, 0x02, 0x00, 0x00, 0xBB, 0x21, 0x00, 0x00, 0x00, 0xCD, 0x31,
    ]);
    // Fire INT 21h (AH=30h) -> MUST execute client isr21 (NOT HLE!) and set [0x0412] = 0x2121
    code32.extend_from_slice(&[0xB4, 0x30, 0xCD, 0x21]);
    code32.extend_from_slice(&[0xFA, 0xF4, 0xEB, 0xFD]); // CLI; HLT; JMP $-3

    let isr60_rel = code32.len();
    code32.extend_from_slice(&[0x66, 0xC7, 0x05, 0x10, 0x04, 0x00, 0x00, 0x60, 0x60]); // MOV WORD [0x0410], 0x6060
    code32.extend_from_slice(&[0xCF]); // IRETD

    let isr21_rel = code32.len();
    code32.extend_from_slice(&[0x66, 0xC7, 0x05, 0x12, 0x04, 0x00, 0x00, 0x21, 0x21]); // MOV WORD [0x0412], 0x2121
    code32.extend_from_slice(&[0xCF]); // IRETD

    let mut com = build_dpmi_32bit_harness(&code32);
    let base_off = (0x0100 + com.len() - code32.len()) as u32;
    let isr60_addr = base_off + isr60_rel as u32;
    let isr21_addr = base_off + isr21_rel as u32;
    let harness_prefix = com.len() - code32.len();
    com[harness_prefix + edx_isr60..harness_prefix + edx_isr60 + 4]
        .copy_from_slice(&isr60_addr.to_le_bytes());
    com[harness_prefix + edx_isr21..harness_prefix + edx_isr21 + 4]
        .copy_from_slice(&isr21_addr.to_le_bytes());

    let mut m = DosMachine::with_config(DosConfig::pc386dx());
    m.mount_media(
        media_slots::EXEC,
        Box::new(MemoryBlockStorage::new_read_only(com)),
    )
    .unwrap();
    // Place sentinel in IVT [0000:0004..0008] AND nonexistent filename at PSP:0x04F0
    for (i, &b) in 0xDEAD_BEEFu32.to_le_bytes().iter().enumerate() {
        m.bus_mut().write_conv_ram8(4 + i as u32, b);
    }
    let psp = u32::from(m.bus().dos.psp_seg) << 4;
    for (i, &b) in b"NO_SUCH.FIL\0".iter().enumerate() {
        m.bus_mut().write_conv_ram8(psp + 0x04F0 + i as u32, b);
    }

    step_frames(&mut m, 3, &InputFrame::neutral());
    let ivt_sentinel = u32::from_le_bytes([
        m.bus().peek_conv_ram8(4),
        m.bus().peek_conv_ram8(5),
        m.bus().peek_conv_ram8(6),
        m.bus().peek_conv_ram8(7),
    ]);
    assert_eq!(
        ivt_sentinel, 0xDEAD_BEEF,
        "DPMI 0300h must NEVER clobber IVT [0000:0004..0008]"
    );
    assert_ne!(
        m.bus().peek_conv_ram16(psp + 0x0400) & 1,
        0,
        "0300h INT 21h failing open must return CF=1 in rm_struct.flags"
    );
    assert!(
        m.bus().peek_conv_ram16(psp + 0x0402) > 0,
        "0300h INT 15h AH=88h must return extended RAM KiB"
    );
    assert_eq!(
        m.bus().peek_conv_ram16(psp + 0x0404) >> 8,
        0x00,
        "0300h INT 67h AH=40h must return EMS status OK (AH=0)"
    );
    assert_eq!(
        m.bus().peek_conv_ram16(psp + 0x0410),
        0x6060,
        "PM INT 21h AH=25h hook for INT 60h must write IDT gate and dispatch to client ISR"
    );
    assert_eq!(
        m.bus().peek_conv_ram16(psp + 0x0412),
        0x2121,
        "DPMI 0205h hook for INT 21h must bypass HLE and dispatch to client ISR"
    );
    // Verify PM AH=35h (`DOS-24`) returned exact client offset
    let got_isr60 = u32::from_le_bytes([
        m.bus().peek_conv_ram8(psp + 0x0414),
        m.bus().peek_conv_ram8(psp + 0x0415),
        m.bus().peek_conv_ram8(psp + 0x0416),
        m.bus().peek_conv_ram8(psp + 0x0417),
    ]);
    assert_eq!(
        got_isr60, isr60_addr,
        "PM INT 21h AH=35h must return hooked PM vector"
    );

    // Verify 8-byte IDT gate was physically written at DPMI_IDT_PHYS (0x000E_1000) + 0x21*8
    let idt_entry_phys = 0x000E_1000 + 0x21 * 8;
    let gate_lo = u16::from_le_bytes([
        m.bus().peek8(idt_entry_phys),
        m.bus().peek8(idt_entry_phys + 1),
    ]);
    let gate_hi = u16::from_le_bytes([
        m.bus().peek8(idt_entry_phys + 6),
        m.bus().peek8(idt_entry_phys + 7),
    ]);
    let gate_off = u32::from(gate_lo) | (u32::from(gate_hi) << 16);
    assert_eq!(gate_off, isr21_addr);
}

// ============================================================================
// DOS-07: PcAt286 0x00FF_0000..=0x00FF_FFFF top 64 KiB BIOS ROM mirror
// ============================================================================

#[test]
fn dos07_pcat286_byo_bios_fetches_from_00ff_fff0() {
    let mut bios = vec![0x90u8; 64 * 1024];
    // Reset vector at F000:FFF0 -> JMP FAR F000:0000
    bios[0xFFF0..0xFFF5].copy_from_slice(&[0xEA, 0x00, 0x00, 0x00, 0xF0]);
    // At F000:0000 -> MOV AX, 0x2860; CLI; HLT; JMP $-2
    bios[0..7].copy_from_slice(&[0xB8, 0x60, 0x28, 0xFA, 0xF4, 0xEB, 0xFD]);

    let mut m = DosMachine::with_config(DosConfig::pcat286());
    m.mount_firmware(firmware_ids::BIOS, bios.clone())
        .expect("mount 64 KiB BYO BIOS");
    m.reset(ResetKind::Hard);
    assert_eq!(m.bus().peek8(0x00FF_FFF0), 0xEA);
    step_frames(&mut m, 1, &InputFrame::neutral());
    assert_eq!(
        m.cpu_state().reg16(reg::EAX),
        0x2860,
        "80286 cold reset must fetch from 0x00FF_FFF0 (even with A20 initially off)"
    );

    // Also verify 80386DX BYO BIOS cold reset with A20 initially off (0xFFFF_FFF0 -> A20-masked 0xFFEF_FFF0)!
    let mut m386 = DosMachine::with_config(DosConfig::pc386dx());
    m386.mount_firmware(firmware_ids::BIOS, bios)
        .expect("mount 64 KiB BYO BIOS on 386DX");
    m386.reset(ResetKind::Hard);
    step_frames(&mut m386, 1, &InputFrame::neutral());
    assert_eq!(
        m386.cpu_state().reg16(reg::EAX),
        0x2860,
        "80386DX cold reset with A20 off must also fetch BYO BIOS cleanly"
    );
}

// ============================================================================
// DOS-08: OPL3 clocked at 49,716 Hz -> fnum=580, block=4, mult=1 = 440 Hz ± 2 Hz
// ============================================================================

#[test]
fn dos08_opl3_pc_49716hz_pitch_accuracy_440hz() {
    let mut aud = DosAudio::new();
    let w = |a: &mut DosAudio, r: u8, v: u8| {
        a.write_port(0x388, r);
        a.write_port(0x389, v);
    };
    // Pure sustaining sine carrier on Ch 0: modulator muted (TL=63), carrier full (TL=0, EGT=1, SL=0, RR=0), mult=1, fnum=580 (0x244), block=4
    w(&mut aud, 0x20, 0x21); // Mod sustaining, mult=1
    w(&mut aud, 0x40, 0x3F); // Mod muted
    w(&mut aud, 0x60, 0xF0);
    w(&mut aud, 0x80, 0x00);
    w(&mut aud, 0x23, 0x21); // Carrier sustaining (EGT=1), mult=1
    w(&mut aud, 0x43, 0x00); // Carrier max volume
    w(&mut aud, 0x63, 0xF0); // Instant attack, zero decay
    w(&mut aud, 0x83, 0x00); // Full sustain (SL=0), zero release
    w(&mut aud, 0xC0, 0x31); // L+R + Additive / no feedback
    w(&mut aud, 0xA0, 0x44); // fnum lo = 0x44
    w(&mut aud, 0xB0, 0x32); // key_on(0x20) | block=4(0x10) | fnum_hi=2(0x02) -> fnum=0x244=580

    // Step 15 frames (0.25 seconds at 60 Hz) @ 33 MHz and flush through resampler into 48 kHz sink
    let mut sink = TestSink::new();
    for _ in 0..15 {
        aud.step_cpu_cycles(33_000_000 / 60, 33_000_000, |_| None, || (0.0, 0.0));
        aud.flush_audio(&mut sink, 0.5);
    }
    // Discard first 1000 stereo samples (attack transient), count positive-going zero crossings on L channel
    let mono: Vec<f32> = sink
        .samples
        .chunks_exact(2)
        .skip(1000)
        .map(|c| c[0])
        .collect();
    let mut crossings = Vec::new();
    for i in 1..mono.len() {
        if mono[i - 1] <= 0.0 && mono[i] > 0.0 {
            let frac = -mono[i - 1] / (mono[i] - mono[i - 1]);
            crossings.push((i - 1) as f64 + f64::from(frac));
        }
    }
    assert!(
        crossings.len() >= 50,
        "expected strong 440 Hz tone, got {} crossings",
        crossings.len()
    );
    let total_cycles = (crossings.len() - 1) as f64;
    let total_samples = crossings.last().unwrap() - crossings.first().unwrap();
    let freq_hz = (total_cycles / total_samples) * f64::from(CANONICAL_SAMPLE_RATE_HZ);
    assert!(
        (438.0..=442.0).contains(&freq_hz),
        "OPL3 fnum=580 block=4 mult=1 must be 440 Hz ± 2 Hz (49,716 Hz clock), measured {freq_hz:.2} Hz"
    );
}

// ============================================================================
// DOS-09: SB16 0xE2 DMA ID, SB Pro stereo TC / 2, CT1745 Mixer 0x81 DMA ch
// ============================================================================

#[test]
fn dos09_sb16_e2_dma_id_sbpro_stereo_rate_and_mixer81_routing() {
    let mut m = DosMachine::new();
    let bus = m.bus_mut();

    // 1. SB16 0xE2 DMA identification: writes 1 checksum byte to DMA1 Ch1 + fires IRQ 8!
    bus.io_write8(0x0A, 0x05);
    bus.io_write8(0x0C, 0x00);
    bus.io_write8(0x0B, 0x45); // Single-cycle write-to-mem Ch1
    bus.io_write8(0x02, 0x00);
    bus.io_write8(0x02, 0x20);
    bus.io_write8(0x83, 0x02); // phys 0x0002_2000
    bus.io_write8(0x03, 0x01);
    bus.io_write8(0x03, 0x00);
    bus.io_write8(0x0A, 0x01);
    bus.io_write8(0x22C, 0xE2);
    bus.io_write8(0x22C, 0xAA);
    assert!(bus.audio.sb16.irq8_pending, "0xE2 must raise 8-bit IRQ");
    assert_ne!(
        bus.peek_conv_ram8(0x0002_2000),
        0,
        "0xE2 must DMA-write checksum byte to RAM"
    );
    let _ = bus.io_read8(0x22E); // ack

    // 2. SB Pro stereo via 0x40 Time Constant (TC=211 -> 22,222 bytes/s = 11,111 stereo frames/s)
    // Verify 0.10 s consumes ~2,222 bytes (NOT ~4,444 bytes!).
    bus.io_write8(0x224, 0x0E);
    bus.io_write8(0x225, 0x02); // SB Pro stereo enable
    bus.io_write8(0x0A, 0x05);
    bus.io_write8(0x0C, 0x00);
    bus.io_write8(0x0B, 0x49); // Single-cycle read-from-mem Ch1
    bus.io_write8(0x02, 0x00);
    bus.io_write8(0x02, 0x00);
    bus.io_write8(0x83, 0x03);
    bus.io_write8(0x03, 0xFF);
    bus.io_write8(0x03, 0x1F); // 8192 bytes
    bus.io_write8(0x0A, 0x01);
    bus.io_write8(0x22C, 0x40);
    bus.io_write8(0x22C, 211); // 22,222 B/s total
    bus.io_write8(0x22C, 0x14);
    bus.io_write8(0x22C, 0xFF);
    bus.io_write8(0x22C, 0x1F);
    bus.step_devices(3_300_000); // 0.10 s at 33 MHz
    let consumed = 8191 - bus.chipset.dma.dma1.ch[1].cur_count;
    assert!(
        (2050..=2400).contains(&consumed),
        "SB Pro stereo via 0x40 TC must consume ~2222 bytes in 0.1s (not 4444), got {consumed}"
    );

    // 3. CT1745 Mixer 0x81 = 0x48 (bit 3 = DMA1 Ch3, bit 6 = DMA2 Ch6)
    bus.io_write8(0x224, 0x81);
    bus.io_write8(0x225, 0x48);
    assert_eq!(bus.audio.sb16.configured_dma8_channel(), 3);
    assert_eq!(bus.audio.sb16.configured_dma16_channel(), 2); // Ch6 = DMA2 index 2

    // Feed 8-bit PCM via DMA1 Ch3 (NOT Ch1!)
    bus.io_write8(0x224, 0x0E);
    bus.io_write8(0x225, 0x00); // Mono
    bus.io_write8(0x0A, 0x07); // Mask Ch3
    bus.io_write8(0x0C, 0x00);
    bus.io_write8(0x0B, 0x4B); // Single-cycle read-from-mem Ch3
    bus.io_write8(0x06, 0x00);
    bus.io_write8(0x06, 0x00);
    bus.io_write8(0x82, 0x03); // Ch3 page = 0x03
    bus.io_write8(0x07, 0x3F);
    bus.io_write8(0x07, 0x00); // 64 bytes
    bus.io_write8(0x0A, 0x03); // Unmask Ch3
    bus.io_write8(0x22C, 0x41);
    bus.io_write8(0x22C, 0x2B);
    bus.io_write8(0x22C, 0x11); // 11025 Hz
    bus.io_write8(0x22C, 0xC0); // 8-bit single-cycle
    bus.io_write8(0x22C, 0x00);
    bus.io_write8(0x22C, 0x3F);
    bus.io_write8(0x22C, 0x00);
    bus.step_devices(500_000);
    assert!(
        bus.chipset.dma.dma1.ch[3].masked,
        "DMA1 Ch3 must have serviced SB16 8-bit playback via Mixer 0x81"
    );
}

// ============================================================================
// DOS-10: i8253/8254 PIT modes, LSB stop, deferred reload, GATE, BCD, NULL COUNT
// ============================================================================

#[test]
fn dos10_pit8254_modes_wrap_step2_gate_bcd_and_null_count() {
    let mut pit = Pit8254::new();

    // 1. Read-Back NULL COUNT bit 6 + Mode 0 wrap to 0xFFFF + LSB-write stop
    pit.write_port(0x43, 0x30); // Ch0 lo/hi Mode 0 binary
    pit.write_port(0x40, 0x04); // LSB written -> stops counting
    pit.write_port(0x40, 0x00); // MSB written -> reload=4, NULL COUNT=1 until loaded
    pit.write_port(0x43, 0xC2); // Read-Back status+count Ch0
    let st_before = pit.read_port(0x40);
    assert_ne!(
        st_before & 0x40,
        0,
        "NULL COUNT bit 6 must be 1 before first clock"
    );
    let _ = pit.read_port(0x40);
    let _ = pit.read_port(0x40);
    pit.ch[0].step_ticks(1); // loads 4
    pit.write_port(0x43, 0xC2);
    let st_after = pit.read_port(0x40);
    assert_eq!(st_after & 0x40, 0, "NULL COUNT bit 6 must clear after load");
    let _ = pit.read_port(0x40);
    let _ = pit.read_port(0x40);
    // Step 4 ticks -> hits 0 (OUT=1), then 1 more tick wraps to 0xFFFF!
    pit.ch[0].step_ticks(4);
    assert!(pit.ch[0].output);
    pit.ch[0].step_ticks(1);
    assert_eq!(pit.ch[0].counter, 0xFFFF, "Mode 0 must wrap 0 -> 0xFFFF");
    // Writing LSB in Mode 0 stops counting until MSB is written
    pit.write_port(0x40, 0x20);
    let frozen = pit.ch[0].counter;
    pit.ch[0].step_ticks(10);
    assert_eq!(
        pit.ch[0].counter, frozen,
        "Mode 0 LSB write must pause counting"
    );

    // 2. Mode 3 decrements by 2 on every PIT tick
    pit.write_port(0x43, 0x36); // Ch0 lo/hi Mode 3
    pit.write_port(0x40, 0x10);
    pit.write_port(0x40, 0x00); // reload = 16
    pit.ch[0].step_ticks(1); // loads 16
    pit.ch[0].step_ticks(1); // 16 -> 14
    assert_eq!(pit.ch[0].counter, 14, "Mode 3 must decrement by 2 per tick");

    // 3. Mode 2 deferred reload: writing new reload does NOT take effect until TC
    pit.write_port(0x43, 0x34); // Ch0 lo/hi Mode 2
    pit.write_port(0x40, 0x10);
    pit.write_port(0x40, 0x00); // reload = 16
    pit.ch[0].step_ticks(2); // load 16, dec to 15
    pit.write_port(0x40, 0x04);
    pit.write_port(0x40, 0x00); // new reload = 4 (deferred!)
    pit.ch[0].step_ticks(1);
    assert_eq!(
        pit.ch[0].counter, 14,
        "Mode 2 new reload must NOT overwrite counter before TC"
    );
    pit.ch[0].step_ticks(14); // hits 1 -> reloads 4
    assert_eq!(pit.ch[0].counter, 4);

    // 4. Mode 1 GATE rising edge on Ch2 via Port $61 bit 0
    pit.ch[2].set_gate(false);
    pit.write_port(0x43, 0xB2); // Ch2 lo/hi Mode 1
    pit.write_port(0x42, 0x05);
    pit.write_port(0x42, 0x00);
    pit.ch[2].step_ticks(10);
    assert!(
        pit.ch[2].output,
        "Mode 1 must stay idle (OUT=1) until GATE rising edge"
    );
    pit.ch[2].set_gate(true);
    assert!(
        !pit.ch[2].output,
        "Mode 1 GATE rising edge must trigger OUT=0"
    );
    pit.ch[2].step_ticks(5);
    assert!(pit.ch[2].output, "Mode 1 must return OUT=1 after 5 ticks");

    // 5. BCD counting (`0x0010 -> 0x0009`)
    pit.write_port(0x43, 0x31); // Ch0 lo/hi Mode 0 BCD
    pit.write_port(0x40, 0x10);
    pit.write_port(0x40, 0x00);
    pit.ch[0].step_ticks(1); // loads 0x0010
    pit.ch[0].step_ticks(1); // 0x0010 -> 0x0009 (BCD!)
    assert_eq!(
        pit.ch[0].counter, 0x0009,
        "PIT BCD decrement 0x0010 must yield 0x0009"
    );
}

// ============================================================================
// DOS-11: IDE multi-sector IRQ 14, no phantom Slave, ATAPI 0x08 & SCSI, VHD type
// ============================================================================

#[test]
fn dos11_ide_multisector_irq14_no_phantom_slave_atapi_scsi_and_vhd_rejection() {
    let hdd = build_synthetic_smoke_hdd_image();
    let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();

    // 1. Dynamic VHD (disk_type = 3) MUST be rejected by probe_dos_hdd_geometry!
    let mut dyn_vhd = vec![0u8; 64 * 1024 + 512];
    let f = 64 * 1024;
    dyn_vhd[f..f + 8].copy_from_slice(b"conectix");
    dyn_vhd[f + 0x38..f + 0x3A].copy_from_slice(&16u16.to_be_bytes());
    dyn_vhd[f + 0x3A] = 4;
    dyn_vhd[f + 0x3B] = 2;
    dyn_vhd[f + 0x3C..f + 0x40].copy_from_slice(&3u32.to_be_bytes()); // Dynamic VHD!
    let mut dyn_store = MemoryBlockStorage::new_read_only(dyn_vhd);
    assert!(
        probe_dos_hdd_geometry(&mut dyn_store).is_err(),
        "Dynamic VHD (disk_type != 2) must be rejected"
    );

    // 2. Empty ATAPI Master must remain visible & respond to 0x08 DEVICE RESET with status=0x00 + 0x14/0xEB
    let mut m = DosMachine::new();
    m.mount_media(
        media_slots::HDD_C,
        Box::new(MemoryBlockStorage::new_read_only(hdd)),
    )
    .unwrap();
    {
        let bus = m.bus_mut();
        bus.io_write8(0x176, 0xA0); // ATAPI Master (empty tray!)
        bus.io_write8(0x177, 0x08); // ATAPI DEVICE RESET
        assert_eq!(
            bus.io_read8(0x177),
            0x00,
            "ATAPI 0x08 must set status = 0x00"
        );
        assert_eq!(bus.io_read8(0x174), 0x14);
        assert_eq!(bus.io_read8(0x175), 0xEB);

        // Slave probe (bit 4 = 1 -> 0xB0) on Primary IDE & Secondary ATAPI must return 0x00 (no phantom Slave!)
        bus.io_write8(0x1F6, 0xB0);
        assert_eq!(
            bus.io_read8(0x1F7),
            0x00,
            "Primary IDE Slave must not be phantom-present"
        );
        bus.io_write8(0x176, 0xB0);
        assert_eq!(
            bus.io_read8(0x177),
            0x00,
            "Secondary ATAPI Slave must not be phantom-present"
        );

        // Multi-sector IDE PIO Read (`0x20`, 4 sectors starting LBA 1) -> IRQ 14 once per 512 B sector!
        bus.io_write8(0x1F6, 0xE0); // Master LBA
        bus.io_write8(0x1F2, 4); // 4 sectors
        bus.io_write8(0x1F3, 1); // LBA 1
        bus.io_write8(0x1F4, 0);
        bus.io_write8(0x1F5, 0);
        bus.io_write8(0x1F7, 0x20); // READ SECTORS
        for sec in 0..4u8 {
            assert_eq!(
                bus.chipset.pic.ack_irq(),
                Some(0x76),
                "expected IDE IRQ 14 for read sector {sec}"
            );
            bus.io_write8(0xA0, 0x20);
            bus.io_write8(0x20, 0x20);
            let _ = bus.io_read8(0x1F7); // clear pending
            for _ in 0..256 {
                let _ = bus.io_read16(0x1F0);
            }
        }
        assert_eq!(
            bus.io_read8(0x1F2),
            0,
            "sector_count must reach 0 after 4-sector PIO read"
        );

        // Multi-sector IDE PIO Write (`0x30`, 3 sectors starting LBA 4) -> IRQ 14 after each 512 B sector!
        bus.io_write8(0x1F6, 0xE0);
        bus.io_write8(0x1F2, 3);
        bus.io_write8(0x1F3, 4);
        bus.io_write8(0x1F4, 0);
        bus.io_write8(0x1F5, 0);
        bus.io_write8(0x1F7, 0x30); // WRITE SECTORS
        for sec in 0..3u8 {
            for w in 0..256u16 {
                bus.io_write16(0x1F0, (u16::from(sec) << 8) | (w & 0xFF));
            }
            assert_eq!(
                bus.chipset.pic.ack_irq(),
                Some(0x76),
                "expected IDE IRQ 14 after writing sector {sec}"
            );
            bus.io_write8(0xA0, 0x20);
            bus.io_write8(0x20, 0x20);
            let _ = bus.io_read8(0x1F7);
        }
        assert_eq!(bus.io_read8(0x1F2), 0);
    }

    // 3. ATAPI SCSI 0x03 (REQUEST SENSE), 0x42 (READ SUB-CHANNEL), 0x43 (READ TOC)
    m.mount_cue_track("smoke_cd.bin", bin);
    m.load_cue_manifest(&cue).unwrap();
    let bus = m.bus_mut();
    let send_pkt = |b: &mut wasmulator_dos::DosBus, pkt: [u8; 12], resp_len: usize| -> Vec<u8> {
        b.io_write8(0x176, 0xA0);
        b.io_write8(0x177, 0xA0);
        for chunk in pkt.chunks_exact(2) {
            b.io_write16(0x170, u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        let mut out = vec![0u8; resp_len];
        for i in 0..(resp_len / 2) {
            let w = b.io_read16(0x170);
            out[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        out
    };
    let sense = send_pkt(bus, [0x03, 0, 0, 0, 18, 0, 0, 0, 0, 0, 0, 0], 18);
    assert_eq!(sense[0], 0x70, "REQUEST SENSE response code must be 0x70");
    let toc = send_pkt(bus, [0x43, 0x02, 0, 0, 0, 0, 0, 0, 28, 0, 0, 0], 28);
    assert_eq!(toc[2], 1, "READ TOC first track must be 1");
    assert!(toc[3] >= 2, "READ TOC last track must be >= 2");
    let subq = send_pkt(bus, [0x42, 0x02, 0x40, 0x01, 0, 0, 0, 0, 16, 0, 0, 0], 16);
    assert_eq!(subq[4], 0x01, "READ SUB-CHANNEL format 0x01 header");
}

// ============================================================================
// DOS-12: VGA Write Mode 3 ALU, SR03 offsets, dynamic text rows, Mode X/13h, VBE 5:5:5
// ============================================================================

#[test]
fn dos12_vga_wm3_alu_sr03_text_rows_modex_mode13h_and_vbe_15bit() {
    let mut m = DosMachine::new();
    let v = &mut m.bus_mut().video;

    // 1. Write Mode 3 applies ALU (XOR, ROR, etc.)
    v.set_bios_mode(0x12, true);
    v.write_vga_plane_byte(0, 0, 0xAA);
    let _ = v.read_vram8(0x000A_0000); // load latches = 0xAA
    v.seq_regs[0x02] = 0x01; // Plane 0 only
    v.gc_regs[0x00] = 0x01; // Set/Reset = 1 (0xFF on plane 0)
    v.gc_regs[0x03] = 0x18; // Function Select = XOR (bits 4..3 = 11)
    v.gc_regs[0x05] = 0x03; // Write Mode 3
    v.gc_regs[0x08] = 0xFF; // Bit Mask = 0xFF
    v.write_vram8(0x000A_0000, 0x0F); // mask = 0x0F; XOR(0xFF, 0xAA) = 0x55 -> (0x55 & 0x0F) | (0xAA & 0xF0) = 0xA5!
    assert_eq!(
        v.read_vga_plane_byte(0, 0),
        0xA5,
        "VGA Write Mode 3 must apply ALU before bit-mask blend"
    );

    // 2. SR03 font block offsets: block 1 -> 0x4000, block 4 -> 0x2000
    assert_eq!(vga_font_block_offset(0), 0x0000);
    assert_eq!(vga_font_block_offset(1), 0x4000);
    assert_eq!(vga_font_block_offset(4), 0x2000);
    assert_eq!(vga_font_block_offset(5), 0x6000);

    // 3. Text rows without [8..16]/[25..50] clamps: EGA 80x43 (350/8) and CGA 160x100 (200/2)
    v.set_bios_mode(0x03, true);
    // Program EGA 350 lines (VDE=349 = 0x015D), char_h=8 (CR09=7)
    v.crtc_regs[0x01] = 79;
    v.crtc_regs[0x09] = 7;
    v.crtc_regs[0x12] = 0x5D;
    v.crtc_regs[0x07] = (v.crtc_regs[0x07] & !0x42) | 0x02; // VDE bit 8 = 1 -> 349 -> 350 lines
    v.render_frame();
    assert_eq!(
        v.active_height,
        43 * 8,
        "EGA 80x43 text height must be 344 px"
    );

    // Program CGA 160x100 pseudo-text (200 lines, char_h=2 -> 100 rows!)
    v.crtc_regs[0x09] = 1; // char_h = 2
    v.crtc_regs[0x12] = 199;
    v.crtc_regs[0x07] &= !0x42; // VDE = 199 -> 200 lines
    v.render_frame();
    assert_eq!(
        v.active_height, 200,
        "CGA 160x100 (char_h=2, 100 rows) must not be clamped"
    );

    // 4. Mode X Line Compare (`line_cmp + 1`) & custom width (`360x240`, `CR01=44`, non-doubled 240 lines)
    v.set_bios_mode(0x13, true);
    v.seq_regs[0x04] &= !0x08; // Unchain -> Mode X
    v.crtc_regs[0x01] = 44; // (44+1)*8 = 360 px
    v.crtc_regs[0x09] = 0x00; // Non-doubled scanlines (240 visible lines)
    v.crtc_regs[0x12] = 239; // 240 lines
    v.crtc_regs[0x07] &= !0x42;
    v.crtc_regs[0x18] = 99; // Line Compare = 99 -> split starts at scanline 100 (99+1)!
    v.crtc_regs[0x07] &= !0x10;
    v.crtc_regs[0x09] &= !0x40;
    v.crtc_regs[0x0C] = 0x10; // start addr = 0x1000
    v.crtc_regs[0x0D] = 0x00;
    // Put color 1 at addr 0x0000 (split area) and color 2 at addr 0x1000 + 99*(360/4) (main area row 99)
    v.dac_rgba[1] = [0xFF, 0x00, 0x00, 0xFF];
    v.dac_rgba[2] = [0x00, 0xFF, 0x00, 0xFF];
    v.write_vga_plane_byte(0, 0x0000, 1);
    v.crtc_regs[0x13] = 45; // pitch = 90 bytes/plane
    v.write_vga_plane_byte(0, 0x1000 + 99 * 90, 2);
    v.render_frame();
    assert_eq!(
        v.active_width, 360,
        "Mode X width must derive from CR01 (360px)"
    );
    assert_eq!(v.active_height, 240);
    let px_row99 = &v.framebuffer[(99 * 360) * 4..(99 * 360 + 1) * 4];
    let px_row100 = &v.framebuffer[(100 * 360) * 4..(100 * 360 + 1) * 4];
    assert_eq!(
        px_row99,
        &[0x00, 0xFF, 0x00, 0xFF],
        "row 99 must still be main viewport"
    );
    assert_eq!(
        px_row100,
        &[0xFF, 0x00, 0x00, 0xFF],
        "row 100 (= line_cmp+1) must be split screen"
    );

    // 5. Mode 13h Line Compare & pel pan
    v.set_bios_mode(0x13, true);
    v.dac_rgba[3] = [0x00, 0x00, 0xFF, 0xFF];
    v.dac_rgba[4] = [0xFF, 0xFF, 0x00, 0xFF];
    v.crtc_regs[0x18] = 199; // 199/2 = 99 -> split at y=100 (or 200 doubled lines -> y=100)
    v.crtc_regs[0x07] &= !0x10;
    v.crtc_regs[0x09] &= !0x40;
    v.write_vram8(0x000A_0000, 3); // addr 0 = blue (split)
    v.crtc_regs[0x0C] = 0x20; // start = 0x2000 * 4 = 0x8000
    v.crtc_regs[0x0D] = 0x00;
    v.write_vram8(0x000A_8000, 4); // main addr = yellow
    v.render_frame();
    assert_eq!(v.resolved_mode(), VideoModeKind::VgaMode13h);
    let m13_top = &v.framebuffer[0..4];
    let m13_split = &v.framebuffer[(100 * 320) * 4..(100 * 320 + 1) * 4];
    assert_eq!(m13_top, &[0xFF, 0xFF, 0x00, 0xFF]);
    assert_eq!(m13_split, &[0x00, 0x00, 0xFF, 0xFF]);

    // 6. VBE 0x110 (640x480 15-bit 5:5:5): pixel 0x7C00 = pure red (R=31, G=0, B=0)
    assert!(v.set_vbe_mode(0x110, true));
    v.write_lfb8(0, 0x00);
    v.write_lfb8(1, 0x7C); // 0x7C00 = 0_11111_00000_00000 (pure Red in 5:5:5, NOT Green in 5:6:5!)
    v.render_frame();
    assert_eq!(
        &v.framebuffer[0..4],
        &[0xFF, 0x00, 0x00, 0xFF],
        "VBE 0x110 must decode 15-bit 5:5:5 RGB"
    );
}

// ============================================================================
// DOS-13: DPMI 0.9 16-bit initial CS (D=0) & clean PM exit (`4Ch` & `20h`)
// ============================================================================

#[test]
fn dos13_dpmi_initial_cs_16bit_and_clean_pm_exit_survives_60f_pit() {
    // Part A: Enter 32-bit DPMI -> immediately check CS descriptor D bit (`!cpu.cs_is_32()`)
    // then exit via PM INT 21h AH=4Ch and run 60 frames with PIT IRQ 0 active!
    let mut com_4c = Vec::new();
    com_4c.extend_from_slice(&[0xB8, 0x87, 0x16, 0xCD, 0x2F]);
    com_4c.extend_from_slice(&[0x89, 0x3E, 0x50, 0x00, 0x8C, 0x06, 0x52, 0x00]);
    com_4c.extend_from_slice(&[0xB8, 0x01, 0x00, 0xFF, 0x1E, 0x50, 0x00]);
    // Check DPMI 0.9 initial 16-bit CS by using 16-bit instruction encoding directly:
    // `MOV AX, 0x4C2A; INT 21h` (would decode wrong immediate size if CS were 32-bit!)
    com_4c.extend_from_slice(&[0xB8, 0x2A, 0x4C, 0xCD, 0x21]);

    let (m, _) = run_com(DosConfig::pc386dx(), com_4c, 60);
    assert!(m.bus().dos.terminated);
    assert_eq!(m.bus().dos.last_exit_code, 0x2A);
    assert!(!m.cpu_state().is_pm(), "CR0.PE must be cleared on PM exit");
    assert!(!m.bus().dos.dpmi_active);
    assert_eq!(m.cpu_state().idtr.base, 0);

    // Part B: 32-bit PM code exits via PM INT 20h -> must also cleanly exit PM and run 60 frames!
    let code32_20 = [0xCD, 0x20]; // INT 20h
    let com_20 = build_dpmi_32bit_harness(&code32_20);
    let (m2, _) = run_com(DosConfig::pc386dx(), com_20, 60);
    assert!(m2.bus().dos.terminated);
    assert!(!m2.cpu_state().is_pm());
    assert!(!m2.bus().dos.dpmi_active);

    // Part C: Verify directly that right after DPMI entry, initial CS `0x0C` has `D=0` (`!cs_is_32()`)
    let mut com_stay = Vec::new();
    com_stay.extend_from_slice(&[0xB8, 0x87, 0x16, 0xCD, 0x2F]);
    com_stay.extend_from_slice(&[0x89, 0x3E, 0x50, 0x00, 0x8C, 0x06, 0x52, 0x00]);
    com_stay.extend_from_slice(&[0xB8, 0x01, 0x00, 0xFF, 0x1E, 0x50, 0x00]);
    com_stay.extend_from_slice(&[0xFA, 0xF4, 0xEB, 0xFD]);
    let (m3, _) = run_com(DosConfig::pc386dx(), com_stay, 1);
    assert!(m3.cpu_state().is_pm());
    assert!(
        !m3.cpu_state().cs_is_32(),
        "DPMI 0.9 initial LDT CS 0x0C must be 16-bit (D=0)"
    );
}

// ============================================================================
// DOS-14: INT 08h chains INT 1Ch; VBE 4F00h 256B vs 512B + Capabilities bit 0
// ============================================================================

#[test]
fn dos14_int08_chains_int1c_and_vbe_4f00_256b_vs_512b() {
    let mut com = Vec::new();
    // 1. Hook INT 1Ch (IVT 0x0070) -> increment CS:[0x0400]
    com.extend_from_slice(&[0xFA, 0x31, 0xC0, 0x8E, 0xC0]);
    let isr1c_patch = com.len() + 5;
    com.extend_from_slice(&[0x26, 0xC7, 0x06, 0x70, 0x00, 0x00, 0x00]);
    com.extend_from_slice(&[0x8C, 0xC8, 0x26, 0xA3, 0x72, 0x00, 0xFB]);

    // 2. Call INT 10h AX=4F00h into CS:0x0500 WITHOUT "VBE2" (canary 0xA5 at +256)
    com.extend_from_slice(&[0x8C, 0xC8, 0x8E, 0xC0]); // ES = CS
    com.extend_from_slice(&[0xC6, 0x06, 0x00, 0x06, 0xA5]); // [0x0500 + 256] = 0xA5 canary
    com.extend_from_slice(&[0xB8, 0x00, 0x4F, 0xBF, 0x00, 0x05, 0xCD, 0x10]);

    // 3. Call INT 10h AX=4F00h into CS:0x0800 WITH "VBE2" (canary 0xA5 at +256 gets zeroed!)
    com.extend_from_slice(&[0xC7, 0x06, 0x00, 0x08, b'V', b'B']);
    com.extend_from_slice(&[0xC7, 0x06, 0x02, 0x08, b'E', b'2']);
    com.extend_from_slice(&[0xC6, 0x06, 0x00, 0x09, 0xA5]); // [0x0800 + 256] = 0xA5
    com.extend_from_slice(&[0xB8, 0x00, 0x4F, 0xBF, 0x00, 0x08, 0xCD, 0x10]);

    // 4. Query 4F08h BL=01h (Get DAC width) -> store BH into [0x0402]
    com.extend_from_slice(&[0xB8, 0x08, 0x4F, 0xBB, 0x01, 0x00, 0xCD, 0x10]);
    com.extend_from_slice(&[0x88, 0x3E, 0x02, 0x04]);
    // Idle HLT loop for several PIT ticks so INT 08h -> INT 1Ch fires
    com.extend_from_slice(&[0xF4, 0xEB, 0xFD]);

    let isr1c_off = (0x0100 + com.len()) as u16;
    com[isr1c_patch..isr1c_patch + 2].copy_from_slice(&isr1c_off.to_le_bytes());
    com.extend_from_slice(&[0x2E, 0xFF, 0x06, 0x00, 0x04, 0xCF]); // INC WORD CS:[0x0400]; IRET

    let (m, _) = run_com(DosConfig::pc386dx(), com, 10);
    let psp = u32::from(m.bus().dos.psp_seg) << 4;
    assert!(
        m.bus().peek_conv_ram16(psp + 0x0400) >= 2,
        "INT 08h must chain INT 1Ch on PIT IRQ 0 ticks"
    );
    assert_eq!(
        m.bus().peek_conv_ram8(psp + 0x0600),
        0xA5,
        "VBE 4F00h without 'VBE2' signature must NOT overwrite byte +256"
    );
    assert_eq!(
        m.bus().peek_conv_ram8(psp + 0x0900),
        0x00,
        "VBE 4F00h with 'VBE2' signature must write full 512 B block"
    );
    let caps = m.bus().peek_conv_ram8(psp + 0x050A);
    let dac_bits = m.bus().peek_conv_ram8(psp + 0x0402);
    assert_eq!(caps & 1, 0, "Capabilities bit 0 must match fixed 6-bit DAC");
    assert_eq!(dac_bits, 6);
}

// ============================================================================
// DOS-15: Env MCB (`PATH=C:\`, `BLASTER=A220 I5 D1 H5 T6`) & max_alloc
// ============================================================================

#[test]
fn dos15_env_mcb_blaster_and_max_alloc() {
    // 1. .COM: check PSP[0x2C] env segment and full conventional RAM allocation (`0x9000` paras)
    let com = vec![0xB8, 0x00, 0x4C, 0xCD, 0x21];
    let (m, _) = run_com(DosConfig::pc386dx(), com, 1);
    let psp_seg = m.bus().dos.psp_seg;
    let psp_phys = u32::from(psp_seg) << 4;
    let env_seg = m.bus().peek_conv_ram16(psp_phys + 0x2C);
    assert_ne!(
        env_seg, 0,
        "PSP[0x2C] must point to a valid Environment segment"
    );
    let env_phys = u32::from(env_seg) << 4;
    let mut env_bytes = vec![0u8; 256];
    for (i, b) in env_bytes.iter_mut().enumerate() {
        *b = m.bus().peek_conv_ram8(env_phys + i as u32);
    }
    let env_str = String::from_utf8_lossy(&env_bytes);
    assert!(env_str.contains("PATH=C:\\"), "env must contain PATH=C:\\");
    assert!(
        env_str.contains("BLASTER=A220 I5 D1 H5 T6"),
        "env must contain BLASTER=A220 I5 D1 H5 T6"
    );
    let com_block = m
        .bus()
        .dos
        .mem_blocks
        .iter()
        .find(|b| b.start_seg == psp_seg)
        .expect("COM MCB");
    assert!(
        com_block.paragraphs >= 0x8000,
        ".COM must receive all available conventional RAM, got 0x{:X} paras",
        com_block.paragraphs
    );

    // 2. MZ .EXE with explicit max_alloc = 0x0200 paras -> honors max_alloc instead of capping at min_alloc!
    let mut exe = vec![0u8; 512 + 16];
    exe[0..2].copy_from_slice(b"MZ");
    exe[2..4].copy_from_slice(&16u16.to_le_bytes()); // last page bytes
    exe[4..6].copy_from_slice(&2u16.to_le_bytes()); // 2 pages
    exe[8..10].copy_from_slice(&32u16.to_le_bytes()); // header = 32 paras (512 B)
    exe[10..12].copy_from_slice(&0x0010u16.to_le_bytes()); // min_alloc = 16 paras
    exe[12..14].copy_from_slice(&0x0200u16.to_le_bytes()); // max_alloc = 512 paras
    exe[14..16].copy_from_slice(&0x0010u16.to_le_bytes()); // SS
    exe[16..18].copy_from_slice(&0x0100u16.to_le_bytes()); // SP
    exe[512..517].copy_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);

    let mut m2 = DosMachine::new();
    m2.mount_media(
        media_slots::EXEC,
        Box::new(MemoryBlockStorage::new_read_only(exe)),
    )
    .unwrap();
    step_frames(&mut m2, 1, &InputFrame::neutral());
    let exe_psp = m2.bus().dos.psp_seg;
    assert_ne!(
        m2.bus().peek_conv_ram16((u32::from(exe_psp) << 4) + 0x2C),
        0
    );
    let exe_block = m2
        .bus()
        .dos
        .mem_blocks
        .iter()
        .find(|b| b.start_seg == exe_psp)
        .expect("MZ MCB");
    assert!(
        exe_block.paragraphs >= 0x0200,
        "MZ .EXE must honor max_alloc (0x200+ paras), got 0x{:X}",
        exe_block.paragraphs
    );
}

// ============================================================================
// DOS-16: EMS free-bitset (no wrap aliasing) & XMS/DPMI coalescing allocator
// ============================================================================

#[test]
fn dos16_ems_no_aliasing_and_xms_dpmi_coalescing_reclaim() {
    // Part A: EMS: allocate handle A (4 pages), mark its page 0 with 0xA5, then churn alloc/free
    // of 20 temporary handles (4 pages each = 80 > 64 total pages!) -> handle A's page 0 MUST remain 0xA5!
    let mut com = Vec::new();
    // Alloc handle A (4 pages) -> save in SI
    com.extend_from_slice(&[0xB4, 0x43, 0xBB, 0x04, 0x00, 0xCD, 0x67, 0x89, 0xD6]);
    // Map A logical 0 -> phys 0, write 0xA55A to D000:0000
    com.extend_from_slice(&[0xB8, 0x00, 0x44, 0xBB, 0x00, 0x00, 0xCD, 0x67]);
    com.extend_from_slice(&[0xB8, 0x00, 0xD0, 0x8E, 0xC0]);
    com.extend_from_slice(&[0x26, 0xC7, 0x06, 0x00, 0x00, 0x5A, 0xA5]);

    // Churn 24x: alloc 4 pages, map logical 0 -> phys 1, write 0x1111, free handle
    com.extend_from_slice(&[0xB9, 0x18, 0x00]); // CX = 24
    let ems_churn = com.len();
    com.extend_from_slice(&[0xB4, 0x43, 0xBB, 0x04, 0x00, 0xCD, 0x67]); // DX = tmp
    com.extend_from_slice(&[0xB8, 0x01, 0x44, 0xBB, 0x00, 0x00, 0xCD, 0x67]); // phys 1
    com.extend_from_slice(&[0x26, 0xC7, 0x06, 0x00, 0x40, 0x11, 0x11]); // D000:4000 = 0x1111
    com.extend_from_slice(&[0xB4, 0x45, 0xCD, 0x67]); // free DX
    let rel_ems = (ems_churn as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0xE2, rel_ems as u8]);

    // Re-read handle A page 0 at D000:0000 -> [0x0400] MUST still be 0xA55A!
    com.extend_from_slice(&[0x89, 0xF2, 0xB8, 0x00, 0x44, 0xBB, 0x00, 0x00, 0xCD, 0x67]);
    com.extend_from_slice(&[0x26, 0xA1, 0x00, 0x00, 0xA3, 0x00, 0x04]);

    // Part B: XMS: 100x alloc 256 KiB + free (25.6 MiB total churn on 16 MiB machine -> MUST never OOM!)
    com.extend_from_slice(&[0xB8, 0x10, 0x43, 0xCD, 0x2F]);
    com.extend_from_slice(&[0x89, 0x1E, 0x10, 0x04, 0x8C, 0x06, 0x12, 0x04]);
    com.extend_from_slice(&[0xB9, 0x64, 0x00]); // CX = 100
    com.extend_from_slice(&[0x31, 0xFF]); // DI = successes
    let xms_loop = com.len();
    com.extend_from_slice(&[0xB4, 0x09, 0xBA, 0x00, 0x01, 0xFF, 0x1E, 0x10, 0x04]); // Alloc 256 KiB
    com.extend_from_slice(&[0x85, 0xC0, 0x74, 0x06]); // TEST AX,AX; JZ +6
    com.extend_from_slice(&[0x47, 0xB4, 0x0A, 0xFF, 0x1E, 0x10, 0x04]); // INC DI; Free DX
    let rel_xms = (xms_loop as i32 - (com.len() as i32 + 2)) as i8;
    com.extend_from_slice(&[0xE2, rel_xms as u8]);
    com.extend_from_slice(&[0x89, 0x3E, 0x02, 0x04]); // [0x0402] = 100
    com.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);

    let (m, _) = run_com(DosConfig::pc386dx(), com, 3);
    let psp = u32::from(m.bus().dos.psp_seg) << 4;
    assert_eq!(
        m.bus().peek_conv_ram16(psp + 0x0400),
        0xA55A,
        "EMS live page must never alias freed/wrapped pages"
    );
    assert_eq!(
        m.bus().peek_conv_ram16(psp + 0x0402),
        100,
        "100x XMS 256 KiB alloc/free cycles must reclaim and coalesce without OOM"
    );

    // Part C: DPMI 0501h/0502h 100x alloc 256 KiB + free
    let mut code32 = Vec::new();
    code32.extend_from_slice(&[0xBD, 0x64, 0x00, 0x00, 0x00]); // MOV EBP, 100
    code32.extend_from_slice(&[0xC7, 0x05, 0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    let dpmi_loop = code32.len();
    // INT 31h AX=0501h BX:CX = 0x0004_0000 (256 KiB)
    code32.extend_from_slice(&[0xB8, 0x01, 0x05, 0x00, 0x00]);
    code32.extend_from_slice(&[0xBB, 0x04, 0x00, 0x00, 0x00, 0x31, 0xC9, 0xCD, 0x31]);
    code32.extend_from_slice(&[0x72, 0x0D]); // JC skip (13 bytes)
    code32.extend_from_slice(&[0xFF, 0x05, 0x04, 0x04, 0x00, 0x00]); // INC DWORD [0x0404] (6B)
    code32.extend_from_slice(&[0xB8, 0x02, 0x05, 0x00, 0x00, 0xCD, 0x31]); // Free SI:DI (7B)
    code32.extend_from_slice(&[0x4D]); // DEC EBP
    let rel_d = (dpmi_loop as i32 - (code32.len() as i32 + 2)) as i8;
    code32.extend_from_slice(&[0x75, rel_d as u8]); // JNZ dpmi_loop
    code32.extend_from_slice(&[0xB8, 0x00, 0x4C, 0x00, 0x00, 0xCD, 0x21]);

    let (m2, _) = run_com(DosConfig::pc386dx(), build_dpmi_32bit_harness(&code32), 3);
    let psp2 = u32::from(m2.bus().dos.psp_seg) << 4;
    assert_eq!(
        m2.bus().peek_conv_ram16(psp2 + 0x0404),
        100,
        "100x DPMI 0501h/0502h 256 KiB alloc/free cycles must reclaim cleanly"
    );
}

// ============================================================================
// DOS-17: CD-DA mid-sector SaveState split-run bit-exact audio determinism
// ============================================================================

#[test]
fn dos17_cdda_mid_sector_savestate_split_run_bit_exact_audio() {
    let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();
    let com = vec![0xFB, 0xF4, 0xEB, 0xFD]; // STI; HLT; JMP $-3

    let make_machine = || {
        let mut m = DosMachine::new();
        m.mount_cue_track("smoke_cd.bin", bin.clone());
        m.load_cue_manifest(&cue).unwrap();
        m.mount_media(
            media_slots::EXEC,
            Box::new(MemoryBlockStorage::new_read_only(com.clone())),
        )
        .unwrap();
        // Start CD-DA playback on Track 2 (Audio track in smoke CD-ROM)
        let start_lba = m.bus().storage.cdrom.active_disc().unwrap().toc().tracks()[1].index1_lba;
        m.bus_mut().storage.start_cdda(start_lba, start_lba + 150);
        m
    };

    // Continuous 10 frames (collect audio of frames 6..10)
    let mut m_cont = make_machine();
    step_frames(&mut m_cont, 5, &InputFrame::neutral());
    let tail_cont = step_frames(&mut m_cont, 5, &InputFrame::neutral());
    assert!(
        tail_cont.samples.iter().any(|&s| s.abs() > 0.01),
        "CD-DA audio must be actively playing"
    );

    // Split run: 5 frames -> save_state (mid-sector!) -> load_state into fresh machine -> 5 frames
    let mut m_split = make_machine();
    step_frames(&mut m_split, 5, &InputFrame::neutral());
    assert!(
        m_split.bus().storage.atapi.cdda_sample_idx > 0
            && m_split.bus().storage.atapi.cdda_sample_idx < 588,
        "expected mid-sector cdda_sample_idx at frame 5, got {}",
        m_split.bus().storage.atapi.cdda_sample_idx
    );
    let mut writer =
        SaveStateWriter::new(m_split.descriptor().id, wasmulator_dos::DOS_SCHEMA_VERSION);
    m_split.save_state(&mut writer).unwrap();
    let blob = writer.into_payload();

    let mut m_restored = make_machine();
    let mut reader = SaveStateReader::from_payload(
        m_restored.descriptor().id,
        wasmulator_dos::DOS_SCHEMA_VERSION,
        blob,
    )
    .unwrap();
    m_restored.load_state(&mut reader).unwrap();
    let tail_split = step_frames(&mut m_restored, 5, &InputFrame::neutral());

    assert_eq!(
        audio_hash(&tail_cont.samples),
        audio_hash(&tail_split.samples),
        "CD-DA mid-sector SaveState split-run audio must be 100% bit-exact"
    );
}

// ============================================================================
// DOS-18: CMOS periodic IRQ 8 (`PIE`/`IRQF|PF`), 12-hour mode, Reg B live resync
// ============================================================================

#[test]
fn dos18_cmos_periodic_irq8_12hr_and_regb_resync() {
    let mut m = DosMachine::new();
    let bus = m.bus_mut();

    // 1. Enable Periodic Interrupt (Reg B bit 6 = 0x40), default rate = 1024 Hz (Reg A = 0x26)
    bus.io_write8(0x70, 0x0B);
    let prev_b = bus.io_read8(0x71);
    bus.io_write8(0x70, 0x0B);
    bus.io_write8(0x71, prev_b | 0x40);
    // Step ~2 ms @ 33 MHz -> at 1024 Hz periodic IRQ 8 (vector 0x70) fires!
    bus.step_devices(80_000);
    assert_eq!(
        bus.chipset.pic.ack_irq(),
        Some(0x70),
        "CMOS PIE must raise Slave IRQ 8 (vector 0x70)"
    );
    bus.io_write8(0xA0, 0x20);
    bus.io_write8(0x20, 0x20);
    bus.io_write8(0x70, 0x0C);
    let reg_c = bus.io_read8(0x71);
    assert_eq!(reg_c & 0xC0, 0xC0, "CMOS Reg C must report IRQF|PF (0xC0)");
    bus.io_write8(0x70, 0x0C);
    assert_eq!(
        bus.io_read8(0x71),
        0x00,
        "reading CMOS Reg C must clear flags"
    );

    // 2. Live Reg B mode switch: binary + 12-hour mode
    bus.chipset.cmos.hour = 15; // 3 PM
    bus.io_write8(0x70, 0x0B);
    bus.io_write8(0x71, 0x04); // Binary (bit 2 = 1), 12-hour (bit 1 = 0)
    bus.io_write8(0x70, 0x04);
    assert_eq!(
        bus.io_read8(0x71),
        0x83,
        "15:00 in binary 12-hour mode must be 0x83 (PM bit 7 | 3)"
    );
    // Switch to 24-hour BCD (bit 2 = 0, bit 1 = 1) -> live resync updates RAM[0x04] to 0x15
    bus.io_write8(0x70, 0x0B);
    bus.io_write8(0x71, 0x02);
    bus.io_write8(0x70, 0x04);
    assert_eq!(
        bus.io_read8(0x71),
        0x15,
        "Reg B write must live-resync hours to BCD 0x15"
    );
}

// ============================================================================
// DOS-19: CMOS 0x0F (0x05/0x0A) warm-return 0040:0067, port_92 bit 0, A20 boot=false
// ============================================================================

#[test]
fn dos19_cmos_shutdown_warm_return_port92_and_a20_boot_false() {
    // 1. A20 boots false on non-DPMI real-mode boots
    let m_boot = DosMachine::with_config(DosConfig::pcat286());
    assert!(
        !m_boot.bus().a20_enabled(),
        "A20 must boot false on real-mode boot"
    );

    // 2. Write warm-return CS:IP into BDA [0040:0067], set CMOS 0x0F = 0x0A, trigger reset via
    //    Port $92 bit 0 -> lands at [0040:0067] in Real Mode with port_92 bit 0 cleared!
    let mut com = Vec::new();
    // Place warm-return target at 0000:0520: `MOV WORD CS:[0x0500], 0x286A; CLI; HLT; JMP $-2`
    com.extend_from_slice(&[0x31, 0xC0, 0x8E, 0xC0]); // ES = 0
    let target_code: [u8; 10] = [
        0x2E, 0xC7, 0x06, 0x00, 0x05, 0x6A, 0x28, // MOV WORD CS:[0x0500], 0x286A
        0xFA, 0xF4, 0xEB,
    ];
    for (i, &b) in target_code.iter().enumerate() {
        com.extend_from_slice(&[0x26, 0xC6, 0x06]);
        com.extend_from_slice(&(0x0520u16 + i as u16).to_le_bytes());
        com.push(b);
    }
    com.extend_from_slice(&[0x26, 0xC6, 0x06, 0x2A, 0x05, 0xFD]); // JMP $-2 disp
                                                                  // Set BDA [0040:0067] = 0000:0520
    com.extend_from_slice(&[0x26, 0xC7, 0x06, 0x67, 0x04, 0x20, 0x05]);
    com.extend_from_slice(&[0x26, 0xC7, 0x06, 0x69, 0x04, 0x00, 0x00]);
    // Set CMOS 0x0F = 0x0A
    com.extend_from_slice(&[0xB0, 0x0F, 0xE6, 0x70, 0xB0, 0x0A, 0xE6, 0x71]);
    // Pulse Port $92 bit 0 (fast reset!)
    com.extend_from_slice(&[0xB0, 0x01, 0xE6, 0x92, 0xEB, 0xFE]);

    let (m, _) = run_com(DosConfig::pcat286(), com, 2);
    assert_eq!(
        m.bus().peek_conv_ram16(0x0500),
        0x286A,
        "CMOS 0x0F=0x0A warm-return must jump to BDA 0040:0067"
    );
    assert_eq!(
        m.bus().chipset.read_port_92() & 0x01,
        0,
        "Port $92 bit 0 must clear after reset so guest does not loop-reset"
    );
    assert_eq!(m.bus().chipset.cmos.ram[0x0F], 0x00);
}

// ============================================================================
// DOS-20: i8237A non-auto-init TC auto-masks channel + Command bit 2 gate
// ============================================================================

#[test]
fn dos20_dma_single_cycle_automask_and_command_bit2_gate() {
    let mut m = DosMachine::new();
    let bus = m.bus_mut();
    // Single-cycle 4-byte transfer on DMA1 Ch1
    bus.io_write8(0x0A, 0x05);
    bus.io_write8(0x0C, 0x00);
    bus.io_write8(0x0B, 0x49); // Single-cycle (bit 4 = 0)
    bus.io_write8(0x03, 0x03); // count = 3 (4 bytes)
    bus.io_write8(0x03, 0x00);
    bus.io_write8(0x0A, 0x01); // unmask
    assert!(!bus.chipset.dma.dma1.ch[1].masked);
    for i in 0..3 {
        assert!(!bus.chipset.dma.dma1.ch[1].advance_one(), "byte {i}");
    }
    assert!(bus.chipset.dma.dma1.ch[1].advance_one(), "4th byte hits TC");
    assert!(
        bus.chipset.dma.dma1.ch[1].masked,
        "non-auto-init TC must auto-mask channel"
    );

    // Command register bit 2 disables controller
    assert!(bus.chipset.dma.dma1.is_enabled());
    bus.io_write8(0x08, 0x04);
    assert!(!bus.chipset.dma.dma1.is_enabled());
    bus.io_write8(0x08, 0x00);
    assert!(bus.chipset.dma.dma1.is_enabled());
}

// ============================================================================
// DOS-21: CapsLock/Alt/NumLock in set1_to_ascii_full; COM1 DTR 'M' & THRE IRQ
// ============================================================================

#[test]
fn dos21_kbd_modifiers_and_com1_dtr_and_thre_irq() {
    // 1. Keyboard modifiers: CapsLock, Alt, NumLock
    assert_eq!(
        set1_to_ascii_full(0x1E, false, false, false, true, false, false),
        b'A'
    ); // Caps + 'a' -> 'A'
    assert_eq!(
        set1_to_ascii_full(0x1E, true, false, false, true, false, false),
        b'a'
    ); // Shift + Caps + 'a' -> 'a'
    assert_eq!(
        set1_to_ascii_full(0x02, false, false, false, true, false, false),
        b'1'
    ); // Caps does NOT shift digits
    assert_eq!(
        set1_to_ascii_full(0x2D, false, false, true, false, false, false),
        0x00
    ); // Alt+X -> ASCII 0x00
    assert_eq!(
        set1_to_ascii_full(0x47, false, false, false, false, true, false),
        b'7'
    ); // NumLock + KP7 -> '7'
    assert_eq!(
        set1_to_ascii_full(0x47, true, false, false, false, true, false),
        0x00
    ); // Shift+NumLock+KP7 -> nav (0)

    // 2. COM1 DTR rising edge (RTS=1 first, then DTR 0->1) emits 'M'
    let mut m = DosMachine::new();
    let bus = m.bus_mut();
    bus.io_write8(0x3FC, 0x02); // RTS=1, DTR=0
    assert_eq!(bus.io_read8(0x3FD) & 0x01, 0, "no 'M' while DTR=0");
    bus.io_write8(0x3FC, 0x03); // RTS=1, DTR=1 (rising edge!)
    assert_ne!(
        bus.io_read8(0x3FD) & 0x01,
        0,
        "DTR rising edge must emit 'M'"
    );
    assert_eq!(bus.io_read8(0x3F8), b'M');

    // 3. COM1 THRE IRQ when IER bit 1 enabled
    bus.io_write8(0x3F9, 0x02); // Enable THRE IRQ
    assert_eq!(
        bus.chipset.pic.ack_irq(),
        Some(0x0C),
        "enabling IER bit 1 must raise COM1 THRE IRQ"
    );
    bus.io_write8(0x20, 0x20);
    assert_eq!(
        bus.io_read8(0x3FA) & 0x0F,
        0x02,
        "IIR must identify THRE (0x02)"
    );
    assert_eq!(
        bus.io_read8(0x3FA) & 0x01,
        0x01,
        "reading IIR clears THRE pending"
    );
    bus.io_write8(0x3F8, b'X'); // Writing THR re-arms THRE IRQ
    assert_eq!(bus.chipset.pic.ack_irq(), Some(0x0C));
}

// ============================================================================
// DOS-22: Drop out-of-aperture VRAM writes, CGA $3D8 & start_addr, VGA AR14/P54S
// ============================================================================

#[test]
fn dos22_gr06_aperture_drop_cga_3d8_start_addr_and_vga_ar14_p54s() {
    let mut m = DosMachine::new();
    let v = &mut m.bus_mut().video;

    // 1. Mode 13h uses A0000..AFFFF (GR06 map=1); writing $B8000 must be dropped cleanly!
    v.set_bios_mode(0x13, true);
    v.write_vram8(0x000A_0000, 0x42);
    v.write_vram8(0x000B_8000, 0x99); // outside A0000..AFFFF -> must NOT corrupt plane 0!
    assert_eq!(v.read_vram8(0x000A_0000), 0x42);
    assert_eq!(v.read_vram8(0x000B_8000), 0xFF);

    // 2. CGA $3D8 video disable -> black screen; crtc_start_addr shifts visible pixels
    v.set_bios_mode(0x04, true);
    v.write_vram8(0x000B_8000, 0xFF); // pixel color 3 at addr 0
    v.write_vram8(0x000B_8002, 0x00); // color 0 at addr 2 (word offset 1)
    v.crtc_regs[0x0C] = 0x00;
    v.crtc_regs[0x0D] = 0x01; // start_addr = 1 word -> byte 2 (color 0!)
    v.render_frame();
    assert_eq!(
        &v.framebuffer[0..4],
        &[0, 0, 0, 0xFF],
        "CGA crtc_start_addr must offset VRAM"
    );
    v.crtc_regs[0x0D] = 0x00;
    v.cga_mode_ctrl &= !0x08; // disable video output
    v.render_frame();
    assert_eq!(
        &v.framebuffer[0..4],
        &[0, 0, 0, 0xFF],
        "CGA $3D8 bit 3=0 must blank video"
    );

    // 3. VGA AR14 (`C76`/`C54`) and AR10 bit 7 (`P54S`) DAC palette banking in 16-color planar mode
    v.set_bios_mode(0x12, true);
    v.write_vga_plane_byte(0, 0, 0x80); // pixel 0 -> color index 1 -> attr_palette[1] = 1
                                        // Program AR14 = 0x05 -> C76 = 1 (bits 7..6 = 0x40), C54 = 1 (bits 5..4 = 0x10)
                                        // With P54S = 1 (AR10 |= 0x80), DAC index = (1<<6) | (1<<4) | (1 & 0x0F) = 0x51!
    v.dac_rgba[0x51] = [0x12, 0xAB, 0xCD, 0xFF];
    v.attr_regs[0x10] |= 0x80; // P54S = 1
    v.attr_regs[0x14] = 0x05; // C76=1, C54=1
    v.render_frame();
    assert_eq!(
        &v.framebuffer[0..4],
        &[0x12, 0xAB, 0xCD, 0xFF],
        "VGA AR14 + P54S must index banked DAC entry 0x51"
    );
}

// ============================================================================
// DOS-23: SB16 0x80 silence countdown, Mixer 0x00 reset, dsp_soft_reset speaker_on
// ============================================================================

#[test]
fn dos23_sb16_silence_countdown_mixer_reset_and_speaker_on() {
    let mut aud = DosAudio::new();

    // 1. SB16 0x80 silence block: count = 999 (1000 samples @ 11025 Hz = ~90.7 ms) -> MUST NOT fire immediately!
    aud.write_port(0x22C, 0x41);
    aud.write_port(0x22C, (11_025u16 >> 8) as u8);
    aud.write_port(0x22C, (11_025u16 & 0xFF) as u8);
    aud.write_port(0x22C, 0x80);
    aud.write_port(0x22C, 0xE7); // 999 lo
    aud.write_port(0x22C, 0x03); // 999 hi
    assert!(
        !aud.sb16.irq8_pending,
        "0x80 must NOT fire IRQ8 immediately"
    );
    aud.step_cpu_cycles(1_000_000, 33_000_000, |_| None, || (0.0, 0.0)); // ~30 ms
    assert!(
        !aud.sb16.irq8_pending,
        "0x80 must wait until full silence duration elapses"
    );
    aud.step_cpu_cycles(3_000_000, 33_000_000, |_| None, || (0.0, 0.0)); // +91 ms -> elapsed!
    assert!(
        aud.sb16.irq8_pending,
        "0x80 must fire IRQ8 once silence count expires"
    );

    // 2. Mixer 0x00 reset restores 0x0E and legacy registers
    aud.write_port(0x224, 0x0E);
    aud.write_port(0x225, 0x02);
    aud.write_port(0x224, 0x00);
    aud.write_port(0x225, 0x00);
    aud.write_port(0x224, 0x0E);
    assert_eq!(aud.read_port(0x225), 0x00, "Mixer 0x00 must reset 0x0E");

    // 3. DSP soft reset restores speaker_on = true
    aud.write_port(0x22C, 0xD3); // Speaker OFF
    assert!(!aud.sb16.speaker_on);
    aud.write_port(0x226, 0x01);
    aud.write_port(0x226, 0x00);
    assert!(
        aud.sb16.speaker_on,
        "DSP reset must restore speaker_on = true"
    );
}

// ============================================================================
// DOS-24: BDA key ring + blocking INT 16h/21h, cwd, DPMI 0100h BX=0, CF=1, MSCDEX IOCTL, INT 10h/13h
// ============================================================================

#[test]
fn dos24_bda_kbd_blocking_cwd_dpmi_cf_mscdex_ioctl_and_bios_fixes() {
    // 1. Blocking INT 16h AH=00h waits (HLT) when empty, then wakes and returns key from BDA ring!
    let com_wait = vec![
        0xB4, 0x00, 0xCD, 0x16, // INT 16h AH=00h (wait for key!)
        0xA3, 0x00, 0x04, // MOV [0x0400], AX
        0xB8, 0x00, 0x4C, 0xCD, 0x21,
    ];
    let mut m = DosMachine::new();
    m.mount_media(
        media_slots::EXEC,
        Box::new(MemoryBlockStorage::new_read_only(com_wait)),
    )
    .unwrap();
    // Run 2 frames with NO key pressed -> program must STILL be blocked (not terminated!)
    step_frames(&mut m, 2, &InputFrame::neutral());
    assert!(
        !m.bus().dos.terminated,
        "INT 16h AH=00h must block/HLT until a key arrives"
    );
    // Press 'A' (Set 1 scan code 0x1E = matrix slot 0x1E) -> wakes up, populates BDA ring, returns 0x1E61!
    let mut key_in = InputFrame::neutral();
    key_in.keyboard_matrix[0x1E / 8] |= 1u8 << (0x1E % 8);
    step_frames(&mut m, 2, &key_in);
    let psp = u32::from(m.bus().dos.psp_seg) << 4;
    assert!(m.bus().dos.terminated);
    assert_eq!(m.bus().peek_conv_ram16(psp + 0x0400), 0x1E61);

    // 2. CHDIR (`3Bh`) + relative file open (`3Ch`/`3Dh`) honors `cwd`; unimplemented `4Bh` returns CF=1;
    //    MSCDEX IOCTL `0x0A`/`0x0B`/`0x0C`; INT 10h 05h/0Ch/0Dh; INT 13h 08h floppy drive type `0x04` (1.44M).
    let mut com2 = Vec::new();
    // CHDIR "SUB"
    com2.extend_from_slice(&[0xB4, 0x3B]);
    let dx_sub = com2.len() + 1;
    com2.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21]);
    // Create relative "DATA.TXT" -> should resolve to "SUB\\DATA.TXT"!
    com2.extend_from_slice(&[0xB4, 0x3C, 0x31, 0xC9]);
    let dx_file = com2.len() + 1;
    com2.extend_from_slice(&[0xBA, 0x00, 0x00, 0xCD, 0x21, 0x89, 0xC3]);
    com2.extend_from_slice(&[0xB4, 0x3E, 0xCD, 0x21]);
    // Call unimplemented INT 21h AH=4Bh -> MUST set CF=1 -> store 1 in [0x0400]
    com2.extend_from_slice(&[0xB4, 0x4B, 0xCD, 0x21, 0x73, 0x05]); // JNC +5
    com2.extend_from_slice(&[0xC6, 0x06, 0x00, 0x04, 0x01]);
    // INT 13h AH=08h DL=00h -> store BL (drive type, expect 0x04 for 1.44M) in [0x0401]
    com2.extend_from_slice(&[0xB4, 0x08, 0xB2, 0x00, 0xCD, 0x13, 0x88, 0x1E, 0x01, 0x04]);
    // INT 10h AH=05h AL=01h (select display page 1 -> updates BDA 0040:004E)
    com2.extend_from_slice(&[0xB8, 0x01, 0x05, 0xCD, 0x10]);
    // INT 10h CGA mode 0x04 + AH=0Ch put pixel (10,5)=color 2 + AH=0Dh read pixel -> [0x0402]
    com2.extend_from_slice(&[0xB8, 0x04, 0x00, 0xCD, 0x10]);
    com2.extend_from_slice(&[
        0xB8, 0x02, 0x0C, 0xB9, 0x0A, 0x00, 0xBA, 0x05, 0x00, 0xCD, 0x10,
    ]);
    com2.extend_from_slice(&[0xB4, 0x0D, 0xCD, 0x10, 0xA2, 0x02, 0x04]);

    // MSCDEX IOCTL 0x03 subfunction 0x0A (Audio Disk Info) via INT 2Fh AX=1510h
    com2.extend_from_slice(&[0x8C, 0xC8, 0x8E, 0xC0]); // ES = CS
                                                       // Device request header at CS:0x0500: +2=cmd(3), +14..18=transfer ptr(CS:0x0540)
    com2.extend_from_slice(&[0xC6, 0x06, 0x02, 0x05, 0x03]);
    com2.extend_from_slice(&[0xC7, 0x06, 0x0E, 0x05, 0x40, 0x05]);
    com2.extend_from_slice(&[0x8C, 0x0E, 0x10, 0x05]);
    com2.extend_from_slice(&[0xC6, 0x06, 0x40, 0x05, 0x0A]); // subfn 0x0A
    com2.extend_from_slice(&[
        0xB8, 0x10, 0x15, 0xBB, 0x00, 0x05, 0xB9, 0x03, 0x00, 0xCD, 0x2F,
    ]);
    // Subfn 0x0B (Track 1 Info) into CS:0x0560
    com2.extend_from_slice(&[0xC7, 0x06, 0x0E, 0x05, 0x60, 0x05]);
    com2.extend_from_slice(&[0xC6, 0x06, 0x60, 0x05, 0x0B, 0xC6, 0x06, 0x61, 0x05, 0x01]);
    com2.extend_from_slice(&[
        0xB8, 0x10, 0x15, 0xBB, 0x00, 0x05, 0xB9, 0x03, 0x00, 0xCD, 0x2F,
    ]);
    // Subfn 0x0C (Q-Channel) into CS:0x0580
    com2.extend_from_slice(&[0xC7, 0x06, 0x0E, 0x05, 0x80, 0x05]);
    com2.extend_from_slice(&[0xC6, 0x06, 0x80, 0x05, 0x0C]);
    com2.extend_from_slice(&[
        0xB8, 0x10, 0x15, 0xBB, 0x00, 0x05, 0xB9, 0x03, 0x00, 0xCD, 0x2F,
    ]);
    com2.extend_from_slice(&[0xB8, 0x00, 0x4C, 0xCD, 0x21]);

    let sub_off = (0x0100 + com2.len()) as u16;
    com2.extend_from_slice(b"SUB\0");
    let file_off = (0x0100 + com2.len()) as u16;
    com2.extend_from_slice(b"DATA.TXT\0");
    com2[dx_sub..dx_sub + 2].copy_from_slice(&sub_off.to_le_bytes());
    com2[dx_file..dx_file + 2].copy_from_slice(&file_off.to_le_bytes());

    let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();
    let mut m2 = DosMachine::new();
    m2.mount_media(
        media_slots::FDD_A,
        Box::new(MemoryBlockStorage::new_read_only(
            build_synthetic_smoke_fdd_image(),
        )),
    )
    .unwrap();
    m2.mount_cue_track("smoke_cd.bin", bin);
    m2.load_cue_manifest(&cue).unwrap();
    m2.mount_media(
        media_slots::EXEC,
        Box::new(MemoryBlockStorage::new_read_only(com2)),
    )
    .unwrap();
    step_frames(&mut m2, 2, &InputFrame::neutral());
    let psp2 = u32::from(m2.bus().dos.psp_seg) << 4;
    assert!(
        m2.bus().dos.vfs_files.contains_key("SUB\\DATA.TXT"),
        "CHDIR + relative create must store SUB\\DATA.TXT, got keys: {:?}",
        m2.bus().dos.vfs_files.keys().collect::<Vec<_>>()
    );
    assert_eq!(
        m2.bus().peek_conv_ram8(psp2 + 0x0400),
        1,
        "unimpl INT 21h 4Bh must set CF=1"
    );
    assert_eq!(
        m2.bus().peek_conv_ram8(psp2 + 0x0401),
        0x04,
        "1.44M floppy must report BL=0x04"
    );
    assert_eq!(
        m2.bus().peek_conv_ram8(psp2 + 0x0402),
        2,
        "CGA INT 10h 0Ch/0Dh pixel roundtrip"
    );
    // MSCDEX IOCTL 0x0A: first_track=1, last_track>=2
    assert_eq!(m2.bus().peek_conv_ram8(psp2 + 0x0541), 1);
    assert!(m2.bus().peek_conv_ram8(psp2 + 0x0542) >= 2);
    // MSCDEX IOCTL 0x0B: Track 1 control = 0x40 (data)
    assert_eq!(m2.bus().peek_conv_ram8(psp2 + 0x0566), 0x40);
    // MSCDEX IOCTL 0x0C: Index = 1
    assert_eq!(m2.bus().peek_conv_ram8(psp2 + 0x0583), 1);

    // 3. DPMI 0100h BX=0 & unimplemented DPMI call return CF=1 without panicking!
    let mut code32 = Vec::new();
    // INT 31h AX=0100h BX=0 -> CF=1 -> store 1 in [0x0400]
    code32.extend_from_slice(&[0xB8, 0x00, 0x01, 0x00, 0x00, 0x31, 0xDB, 0xCD, 0x31]);
    code32.extend_from_slice(&[0x73, 0x07]);
    code32.extend_from_slice(&[0xC6, 0x05, 0x00, 0x04, 0x00, 0x00, 0x01]);
    // Unimplemented INT 31h AX=0999h -> CF=1 -> store 1 in [0x0401]
    code32.extend_from_slice(&[0xB8, 0x99, 0x09, 0x00, 0x00, 0xCD, 0x31]);
    code32.extend_from_slice(&[0x73, 0x07]);
    code32.extend_from_slice(&[0xC6, 0x05, 0x01, 0x04, 0x00, 0x00, 0x01]);
    code32.extend_from_slice(&[0xB8, 0x00, 0x4C, 0x00, 0x00, 0xCD, 0x21]);
    let (m3, _) = run_com(DosConfig::pc386dx(), build_dpmi_32bit_harness(&code32), 2);
    let psp3 = u32::from(m3.bus().dos.psp_seg) << 4;
    assert_eq!(
        m3.bus().peek_conv_ram8(psp3 + 0x0400),
        1,
        "DPMI 0100h BX=0 must set CF=1"
    );
    assert_eq!(
        m3.bus().peek_conv_ram8(psp3 + 0x0401),
        1,
        "unimpl DPMI INT 31h must set CF=1"
    );
}

// ============================================================================
// DOS-27: Inclusive trailing dirty 4 KiB page & dpmi_scratch dirty tracking
// ============================================================================

#[test]
fn dos27_dirty_pages_trailing_boundary_and_dpmi_scratch() {
    let mut m = DosMachine::new();
    let mut bitmap = [0u64; wasmulator_dos::DIRTY_PAGE_WORDS];
    m.take_dirty_pages(&mut bitmap); // clear initial

    // Write 2 bytes spanning page 0 (0x0FFF) and page 1 (0x1000) via DebugInspector::write_memory
    assert_eq!(m.write_memory(2, 0x0FFF, &[0x11, 0x22]), 2);
    // Write 1 byte into dpmi_scratch at 0x000E_1000 (page 0xE1) via write_phys_raw8
    m.bus_mut().write_phys_raw8(0x000E_1000, 0xAA);

    bitmap.fill(0);
    m.take_dirty_pages(&mut bitmap);
    assert_ne!(bitmap[0] & (1u64 << 0), 0, "page 0 must be marked dirty");
    assert_ne!(
        bitmap[0] & (1u64 << 1),
        0,
        "trailing page 1 must be marked dirty"
    );
    let dpmi_page = 0xE1usize;
    assert_ne!(
        bitmap[dpmi_page / 64] & (1u64 << (dpmi_page % 64)),
        0,
        "dpmi_scratch page 0xE1 must be marked dirty"
    );
}

// ============================================================================
// WH-04b, WH-05, WH-12, WH-13a, WH-14b: Web/Host ABI & CD-ROM guards
// ============================================================================

#[test]
fn wh05_wh12_wh14b_swap_cue_preserves_ram_drains_staging_and_rejects_cue_text() {
    let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();

    // WH-14b: standalone .cue text padded to 2048 B must be rejected by mount_cdrom & swap_disc
    let mut padded_cue = cue.as_bytes().to_vec();
    padded_cue.resize(2048, b' ');
    let mut m = DosMachine::new();
    assert!(
        m.mount_media(
            media_slots::CDROM,
            Box::new(MemoryBlockStorage::new_read_only(padded_cue.clone())),
        )
        .is_err(),
        "mount_media(CDROM) must reject standalone .cue text"
    );
    assert!(
        m.swap_disc(Box::new(MemoryBlockStorage::new_read_only(padded_cue)))
            .is_err(),
        "swap_disc must reject standalone .cue text"
    );

    // WH-12: load_cue_manifest drains staged_cue_tracks via core::mem::take
    m.mount_cue_track("smoke_cd.bin", bin.clone());
    assert!(!m.bus().storage.staged_cue_tracks.is_empty());
    m.load_cue_manifest(&cue).unwrap();
    assert!(
        m.bus().storage.staged_cue_tracks.is_empty(),
        "load_cue_manifest must drain staged_cue_tracks"
    );

    // WH-05: swap_cue_manifest hot-swaps disc WITHOUT resetting guest RAM, and drains staged tracks!
    m.bus_mut().write_conv_ram8(0x0555, 0x5A);
    m.bus_mut().write_conv_ram8(0x0556, 0xA5);
    m.mount_cue_track("smoke_cd.bin", bin);
    m.swap_cue_manifest(&cue).expect("swap_cue_manifest");
    assert!(m.bus().storage.staged_cue_tracks.is_empty());
    assert_eq!(
        m.bus().peek_conv_ram8(0x0555),
        0x5A,
        "swap_cue_manifest must preserve RAM"
    );
    assert_eq!(m.bus().peek_conv_ram8(0x0556), 0xA5);
}

#[test]
fn wh13a_set_use_wasm_jit_never_disables_native_jit_when_feature_absent() {
    let mut m = DosMachine::new();
    #[cfg(all(feature = "native-jit", not(feature = "jit-wasm")))]
    {
        m.set_native_jit_enabled(true);
        assert!(m.native_jit_enabled());
        m.set_use_wasm_jit(true);
        assert!(
            m.native_jit_enabled(),
            "set_use_wasm_jit(true) must NOT disable native JIT when jit-wasm is not compiled"
        );
        assert!(m.jit_stats_json().contains("\"enabled\":true"));
        m.set_native_jit_enabled(false);
        assert!(m.jit_stats_json().contains("\"enabled\":false"));
    }
    #[cfg(not(feature = "jit-wasm"))]
    {
        m.set_use_wasm_jit(true);
        assert!(
            !m.config().use_wasm_jit,
            "config.use_wasm_jit must stay false when jit-wasm is not compiled"
        );
    }
    #[cfg(feature = "jit-wasm")]
    {
        m.set_use_wasm_jit(true);
        assert!(m.jit_stats_json().contains("\"enabled\":true"));
        m.set_use_wasm_jit(false);
        assert!(m.jit_stats_json().contains("\"enabled\":false"));
    }
}

#[cfg(feature = "wasm")]
#[test]
fn wh04b_wh05_wasmulator_dos_clear_rewind_and_swap_cue_manifest() {
    use wasmulator_dos::{CowBlockStorage, WasmulatorDos};

    let (cue, bin) = build_synthetic_smoke_cdrom_cue_and_bin();
    let hdd = build_synthetic_smoke_hdd_image();
    let mut w = WasmulatorDos::new();
    w.set_rewind_config(true, 16, 1);

    // 1. load_cue_manifest clears stale rewind snapshots
    for _ in 0..4 {
        w.run_frame(0.5, false).unwrap();
    }
    assert!(w.bridge().rewind_stats().total_frames_rewindable > 0);
    w.mount_cue_track("smoke_cd.bin", &bin);
    w.load_cue_manifest(&cue).expect("load_cue_manifest");
    assert_eq!(
        w.bridge().rewind_stats().total_frames_rewindable,
        0,
        "load_cue_manifest must clear rewind history"
    );

    // 2. import_cow_overlay clears stale rewind snapshots
    w.mount_media(media_slots::HDD_C, &hdd, true).unwrap();
    for _ in 0..4 {
        w.run_frame(0.5, false).unwrap();
    }
    assert!(w.bridge().rewind_stats().total_frames_rewindable > 0);
    let mut cow = CowBlockStorage::new(Box::new(MemoryBlockStorage::new_read_only(hdd)));
    cow.write_at(0, b"TEST").unwrap();
    let ov = cow.export_overlay_bytes();
    w.import_cow_overlay(media_slots::HDD_C, &ov)
        .expect("import_cow_overlay");
    assert_eq!(
        w.bridge().rewind_stats().total_frames_rewindable,
        0,
        "import_cow_overlay must clear rewind history"
    );

    // 3. clear_firmware clears stale rewind snapshots
    let bios = vec![0x90u8; 64 * 1024];
    w.mount_firmware(firmware_ids::BIOS, &bios)
        .expect("mount BYO BIOS");
    for _ in 0..4 {
        w.run_frame(0.5, false).unwrap();
    }
    assert!(w.bridge().rewind_stats().total_frames_rewindable > 0);
    w.clear_firmware(firmware_ids::BIOS)
        .expect("clear_firmware");
    assert_eq!(
        w.bridge().rewind_stats().total_frames_rewindable,
        0,
        "clear_firmware must clear rewind history"
    );

    // 4. WH-05: WasmulatorDos::swap_cue_manifest preserves guest RAM!
    w.debug_write_memory(2, 0x0580, &[0xDE, 0xAD]);
    w.mount_cue_track("smoke_cd.bin", &bin);
    w.swap_cue_manifest(&cue).expect("swap_cue_manifest");
    assert_eq!(w.debug_read_memory(2, 0x0580, 2), vec![0xDE, 0xAD]);
}
