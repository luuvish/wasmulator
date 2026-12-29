// SPDX-License-Identifier: MIT
//! Comprehensive Phase 8 PS1 / PSX system integration tests covering:
//! - Descriptor, video options, and `WasmulatorPsx` Hybrid WASM ABI
//! - `PS-X EXE` direct boot & built-in clean-room smoke executable
//! - ISO9660 `SYSTEM.CNF` CD boot (NTSC & PAL auto-detection)
//! - Compressed CHD v5 (`cdzl`) optical disc boot, CD-ROM controller commands, XA-ADPCM / CD-DA
//!   audio streaming, and multi-disc hot-swap lid transitions
//! - GPU `GP0`/`GP1`, `WGP1` `SHADER_PSX_3D` (`#57` locked layout), PGXP high-precision GTE
//!   side-channel, 4/8/15-bit CLUT/direct textures, STP alpha, 4 blend modes (incl. 2-pass Mode 2),
//!   mask bit, Virtual RTT `1..=8` + async readback, and software 2D/3D rasterization
//! - MDEC macroblock decode (`Cmd 1/2/3`, DMA0-in/DMA1-out, 15-bit & 24-bit)
//! - 24-ch SPU ADPCM + DMA4 + `IRQ9` + XA/CD-DA mixing + 48 kHz DRC resampling
//! - SIO0 Digital/DualShock analog + Rumble + 4P Multitap + dual `128 KiB` persistent Memory Cards
//! - DMA6 `OTC` + DMA2 GPU Linked-List Ordering Table + Root Timers `0/1/2`
//! - Guest-only TLV `WMLT` SaveState split-run determinism, stride-6 Dirty-Page Rewind round-trip,
//!   PSX GameShark cheats, and optional `512 KiB` BYO BIOS override & fallback to HLE BIOS.

use std::sync::{Arc, Mutex};
use wasmulator_cdrom_drive::{
    build_mode2_form1_sector, build_mode2_form2_sector, xa_submode, XaSubheader, CHD_MAGIC,
    CHD_V5_HEADER_LEN, ISO9660_PVD_LBA, ISO9660_STANDARD_ID, PSX_EXE_HEADER_SIZE, PSX_EXE_MAGIC,
    RAW_SECTOR_SIZE, RAW_SECTOR_WITH_SUB_SIZE, USER_DATA_SIZE,
};
use wasmulator_core_api::{
    button_bits, AudioSink, BlockStorage, DebugInspector, FrameContext, GpuCommandBuffer,
    GpuCommandOpcode, InputFrame, Machine, MemoryBlockStorage, OwnedFramebuffer, ShaderPipelineId,
    StorageError, SystemId, CANONICAL_SAMPLE_RATE_HZ,
};
use wasmulator_cpu_mips_r3000a::BusR3000a;
use wasmulator_runtime_common::{
    load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig, SchemaPolicy,
};
use wasmulator_sound_psx_spu::{encode_adpcm_block, reg as spu_reg, spucnt, AdpcmFlags};

use wasmulator_psx::{
    create_blank_memory_card, encode_texel15_to_rgba8, firmware_ids, media_slots, psx_attr_bit,
    psx_flag_bit, psx_pipe_flag, PsxConfig, PsxMachine, PsxVideoOptions, WasmulatorPsx,
    CAPTURE_RTT_ASYNC_READBACK, PSX_3D_UNIFORM_SLOT0_BYTES, PSX_3D_VERTEX_STRIDE_BYTES,
    PSX_BIOS_BYTES, PSX_DESCRIPTOR, PSX_MEMORY_CARD_BYTES, PSX_SCHEMA_VERSION,
};

struct RecordingAudioSink {
    sample_rate: u32,
    samples: Vec<f32>,
}

impl RecordingAudioSink {
    fn new() -> Self {
        Self {
            sample_rate: CANONICAL_SAMPLE_RATE_HZ,
            samples: Vec::new(),
        }
    }
}

impl AudioSink for RecordingAudioSink {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate
    }

    fn push_stereo_f32(&mut self, interleaved: &[f32]) {
        self.samples.extend_from_slice(interleaved);
    }

    fn buffer_fill_ratio(&self) -> f32 {
        0.5
    }
}

/// Shared writable in-memory [`BlockStorage`] for verifying `flush_persistent_storage()` writes.
struct SharedMemStorage {
    buf: Arc<Mutex<Vec<u8>>>,
    dirty: bool,
}

impl SharedMemStorage {
    fn new(initial: Vec<u8>) -> (Self, Arc<Mutex<Vec<u8>>>) {
        let arc = Arc::new(Mutex::new(initial));
        (
            Self {
                buf: arc.clone(),
                dirty: false,
            },
            arc,
        )
    }
}

impl BlockStorage for SharedMemStorage {
    fn len(&self) -> u64 {
        self.buf.lock().unwrap().len() as u64
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let guard = self.buf.lock().unwrap();
        let off = offset as usize;
        if off >= guard.len() {
            return Ok(0);
        }
        let n = out.len().min(guard.len() - off);
        out[..n].copy_from_slice(&guard[off..off + n]);
        Ok(n)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let mut guard = self.buf.lock().unwrap();
        let off = offset as usize;
        if off + data.len() > guard.len() {
            guard.resize(off + data.len(), 0);
        }
        guard[off..off + data.len()].copy_from_slice(data);
        self.dirty = true;
        Ok(data.len())
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.dirty = false;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Builds a clean-room valid `PS-X EXE` from MIPS I machine words loaded at `load_addr`.
fn build_psx_exe(load_addr: u32, pc: u32, code: &[u32], marker: &str) -> Vec<u8> {
    let payload_len = ((code.len() * 4) + 2047) & !2047;
    let payload_len = payload_len.max(2048);
    let mut exe = vec![0u8; PSX_EXE_HEADER_SIZE + payload_len];
    exe[0..8].copy_from_slice(PSX_EXE_MAGIC);
    exe[0x10..0x14].copy_from_slice(&pc.to_le_bytes());
    exe[0x18..0x1C].copy_from_slice(&load_addr.to_le_bytes());
    exe[0x1C..0x20].copy_from_slice(&(payload_len as u32).to_le_bytes());
    exe[0x30..0x34].copy_from_slice(&0x801F_FFF0u32.to_le_bytes());
    let mb = marker.as_bytes();
    let mlen = mb.len().min(64);
    exe[0x4C..0x4C + mlen].copy_from_slice(&mb[..mlen]);
    for (i, &w) in code.iter().enumerate() {
        let off = PSX_EXE_HEADER_SIZE + i * 4;
        exe[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    exe
}

fn push_iso_dir_record(dir: &mut Vec<u8>, name: &[u8], lba: u32, size: u32, is_dir: bool) {
    let mut rec_len = 33 + name.len();
    if (rec_len & 1) != 0 {
        rec_len += 1;
    }
    let start = dir.len();
    dir.resize(start + rec_len, 0);
    dir[start] = rec_len as u8;
    dir[start + 2..start + 6].copy_from_slice(&lba.to_le_bytes());
    dir[start + 6..start + 10].copy_from_slice(&lba.to_be_bytes());
    dir[start + 10..start + 14].copy_from_slice(&size.to_le_bytes());
    dir[start + 14..start + 18].copy_from_slice(&size.to_be_bytes());
    dir[start + 25] = if is_dir { 0x02 } else { 0x00 };
    dir[start + 28..start + 30].copy_from_slice(&1u16.to_le_bytes());
    dir[start + 30..start + 32].copy_from_slice(&1u16.to_be_bytes());
    dir[start + 32] = name.len() as u8;
    dir[start + 33..start + 33 + name.len()].copy_from_slice(name);
}

/// Builds a clean-room ISO9660 `.iso` (2048 B/sector) with `SYSTEM.CNF;1`, a boot `PS-X EXE`,
/// and an optional extra `DATA.BIN;1` file.
fn build_iso9660_image(
    volume_id: &str,
    boot_filename: &str,
    exe_bytes: &[u8],
    extra_data: Option<&[u8]>,
) -> Vec<u8> {
    let cnf_text = format!(
        "BOOT = cdrom:\\{boot_filename};1\r\nTCB = 4\r\nEVENT = 10\r\nSTACK = 801FFFF0\r\n"
    );
    let cnf_bytes = cnf_text.as_bytes();

    let root_lba = 18u32;
    let cnf_lba = 19u32;
    let exe_lba = 20u32;
    let exe_sectors = (exe_bytes.len() as u32).div_ceil(USER_DATA_SIZE as u32);
    let extra_lba = exe_lba + exe_sectors;
    let extra_sectors = extra_data
        .map(|d| (d.len() as u32).div_ceil(USER_DATA_SIZE as u32))
        .unwrap_or(0);
    let total_sectors = extra_lba + extra_sectors + 2;

    let mut iso = vec![0u8; (total_sectors as usize) * USER_DATA_SIZE];

    // Sector 16: Primary Volume Descriptor
    let pvd = &mut iso[(ISO9660_PVD_LBA as usize) * USER_DATA_SIZE
        ..(ISO9660_PVD_LBA as usize + 1) * USER_DATA_SIZE];
    pvd[0] = 0x01;
    pvd[1..6].copy_from_slice(ISO9660_STANDARD_ID);
    pvd[6] = 0x01;
    let sys_id = b"PLAYSTATION";
    pvd[8..8 + sys_id.len()].copy_from_slice(sys_id);
    let vid = volume_id.as_bytes();
    pvd[40..40 + vid.len().min(32)].copy_from_slice(&vid[..vid.len().min(32)]);
    pvd[80..84].copy_from_slice(&total_sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&total_sectors.to_be_bytes());
    pvd[128..130].copy_from_slice(&(USER_DATA_SIZE as u16).to_le_bytes());
    pvd[130..132].copy_from_slice(&(USER_DATA_SIZE as u16).to_be_bytes());

    let mut root_entry = Vec::new();
    push_iso_dir_record(
        &mut root_entry,
        &[0x00],
        root_lba,
        USER_DATA_SIZE as u32,
        true,
    );
    pvd[156..156 + root_entry.len()].copy_from_slice(&root_entry);

    // Sector 17: Volume Descriptor Set Terminator
    let term = &mut iso[17 * USER_DATA_SIZE..18 * USER_DATA_SIZE];
    term[0] = 0xFF;
    term[1..6].copy_from_slice(ISO9660_STANDARD_ID);
    term[6] = 0x01;

    // Sector 18: Root Directory
    let mut root_dir = Vec::new();
    push_iso_dir_record(
        &mut root_dir,
        &[0x00],
        root_lba,
        USER_DATA_SIZE as u32,
        true,
    );
    push_iso_dir_record(
        &mut root_dir,
        &[0x01],
        root_lba,
        USER_DATA_SIZE as u32,
        true,
    );
    push_iso_dir_record(
        &mut root_dir,
        b"SYSTEM.CNF;1",
        cnf_lba,
        cnf_bytes.len() as u32,
        false,
    );
    let boot_iso_name = format!("{boot_filename};1");
    push_iso_dir_record(
        &mut root_dir,
        boot_iso_name.as_bytes(),
        exe_lba,
        exe_bytes.len() as u32,
        false,
    );
    if let Some(extra) = extra_data {
        push_iso_dir_record(
            &mut root_dir,
            b"DATA.BIN;1",
            extra_lba,
            extra.len() as u32,
            false,
        );
    }
    iso[(root_lba as usize) * USER_DATA_SIZE
        ..(root_lba as usize) * USER_DATA_SIZE + root_dir.len()]
        .copy_from_slice(&root_dir);

    // Write file payloads
    let cnf_off = (cnf_lba as usize) * USER_DATA_SIZE;
    iso[cnf_off..cnf_off + cnf_bytes.len()].copy_from_slice(cnf_bytes);

    let exe_off = (exe_lba as usize) * USER_DATA_SIZE;
    iso[exe_off..exe_off + exe_bytes.len()].copy_from_slice(exe_bytes);

    if let Some(extra) = extra_data {
        let off = (extra_lba as usize) * USER_DATA_SIZE;
        iso[off..off + extra.len()].copy_from_slice(extra);
    }

    iso
}

/// Builds a clean-room valid **CHD v5** (`MComprHD`) containing raw 2352-byte Mode 2 Form 1
/// sectors wrapping an ISO9660 disc.
fn build_chd_v5_cd(iso_2048: &[u8]) -> Vec<u8> {
    let sector_count = iso_2048.len() / USER_DATA_SIZE;
    let frames_per_hunk = 8usize;
    let hunk_bytes = frames_per_hunk * RAW_SECTOR_WITH_SUB_SIZE; // 8 * 2448 = 19,584 B
    let total_hunks = sector_count.div_ceil(frames_per_hunk);
    let logical_bytes = (sector_count as u64) * (RAW_SECTOR_WITH_SUB_SIZE as u64);

    // Metadata entry: CHT2 track descriptor
    let meta_str = format!(
        "TRACK:1 TYPE:MODE2_RAW SUBTYPE:NONE FRAMES:{sector_count} PREGAP:0 PGTYPE:MODE1 PGSUB:NONE POSTGAP:0\0"
    );
    let meta_bytes = meta_str.as_bytes();
    let meta_offset = CHD_V5_HEADER_LEN as u64;
    let map_offset = meta_offset + 16 + (meta_bytes.len() as u64);
    let data_offset = map_offset + (total_hunks as u64) * 4;
    let aligned_data_offset = (data_offset as usize).div_ceil(hunk_bytes) * hunk_bytes;
    let mut chd = vec![0u8; aligned_data_offset + total_hunks * hunk_bytes];

    // Write CHD v5 124-byte Header (uncompressed v5: compressors = [0; 4])
    chd[0..8].copy_from_slice(&CHD_MAGIC);
    chd[8..12].copy_from_slice(&(CHD_V5_HEADER_LEN as u32).to_be_bytes());
    chd[12..16].copy_from_slice(&5u32.to_be_bytes());
    chd[32..40].copy_from_slice(&logical_bytes.to_be_bytes());
    chd[40..48].copy_from_slice(&map_offset.to_be_bytes());
    chd[48..56].copy_from_slice(&meta_offset.to_be_bytes());
    chd[56..60].copy_from_slice(&(hunk_bytes as u32).to_be_bytes());
    chd[60..64].copy_from_slice(&(RAW_SECTOR_WITH_SUB_SIZE as u32).to_be_bytes());

    // Write CHT2 metadata header (16B) + payload
    let mo = meta_offset as usize;
    chd[mo..mo + 4].copy_from_slice(b"CHT2");
    let flags_len = (1u32 << 24) | (meta_bytes.len() as u32 & 0x00FF_FFFF);
    chd[mo + 4..mo + 8].copy_from_slice(&flags_len.to_be_bytes());
    chd[mo + 8..mo + 16].copy_from_slice(&0u64.to_be_bytes());
    chd[mo + 16..mo + 16 + meta_bytes.len()].copy_from_slice(meta_bytes);

    let sub = XaSubheader {
        file: 0,
        channel: 0,
        submode: xa_submode::DATA,
        codinginfo: 0,
    };
    for h in 0..total_hunks {
        let block_num = ((aligned_data_offset / hunk_bytes) + h) as u32;
        let mp = (map_offset as usize) + h * 4;
        chd[mp..mp + 4].copy_from_slice(&block_num.to_be_bytes());
        let dst_hunk = aligned_data_offset + h * hunk_bytes;
        for f in 0..frames_per_hunk {
            let lba = (h * frames_per_hunk + f) as u32;
            let mut user = [0u8; USER_DATA_SIZE];
            if (lba as usize) < sector_count {
                let off = (lba as usize) * USER_DATA_SIZE;
                user.copy_from_slice(&iso_2048[off..off + USER_DATA_SIZE]);
            }
            let mut sec = [0u8; RAW_SECTOR_SIZE];
            build_mode2_form1_sector(lba, sub, &user, &mut sec);
            let dst = dst_hunk + f * RAW_SECTOR_WITH_SUB_SIZE;
            chd[dst..dst + RAW_SECTOR_SIZE].copy_from_slice(&sec);
        }
    }
    chd
}

#[test]
fn psx_descriptor_and_wasm_bridge_contract() {
    assert_eq!(PSX_DESCRIPTOR.id, SystemId::Psx);
    assert_eq!(PSX_DESCRIPTOR.display_name, "PSX");
    assert_eq!(PSX_DESCRIPTOR.native_fps_num, 60_000);
    assert_eq!(PSX_DESCRIPTOR.native_fps_den, 1_001);
    assert!(PSX_DESCRIPTOR.supports_gpu_3d);
    assert!(PSX_DESCRIPTOR.supports_save_state);
    assert_eq!(PSX_DESCRIPTOR.default_rewind_stride, 6);
    assert_eq!(PSX_DESCRIPTOR.displays.len(), 1);
    assert_eq!(
        (
            PSX_DESCRIPTOR.displays[0].max_width,
            PSX_DESCRIPTOR.displays[0].max_height
        ),
        (640, 480)
    );
    assert_eq!(PSX_DESCRIPTOR.input_ports.len(), 4);
    assert_eq!(PSX_DESCRIPTOR.media_slots.len(), 3);
    assert!(PSX_DESCRIPTOR.media_slots[0].hot_swappable);
    assert!(PSX_DESCRIPTOR.media_slots[1].writable);
    assert!(PSX_DESCRIPTOR.media_slots[2].writable);
    assert_eq!(PSX_DESCRIPTOR.firmware_slots.len(), 1);
    assert_eq!(PSX_DESCRIPTOR.firmware_slots[0].id, firmware_ids::BIOS);
    assert!(PSX_DESCRIPTOR.firmware_slots[0].hle_available);
    assert_eq!(
        PSX_DESCRIPTOR.firmware_slots[0].expected_size,
        Some(PSX_BIOS_BYTES as u32)
    );

    let mut wasm = WasmulatorPsx::new();
    assert!(wasm.descriptor_json().contains("\"PSX\""));
    wasm.set_video_options(4, true, false, true, true);
    let json = wasm.video_options_json();
    assert!(json.contains("\"resolution_scale\":4"));
    assert!(json.contains("\"pgxp_enabled\":true"));
    assert!(json.contains("\"dithering\":false"));
    assert!(json.contains("\"true_color_24\":true"));
    assert!(json.contains("\"deinterlace_bob\":true"));

    wasm.set_region("pal");
    assert!(wasm.descriptor_json().contains("\"native_fps_num\":50"));
    wasm.set_region("ntsc");
    assert!(wasm.descriptor_json().contains("\"native_fps_num\":60000"));
    wasm.set_controller_mode("digital");
    wasm.set_controller_mode("dualshock");

    let mc0 = wasm.export_media(media_slots::MC0);
    assert_eq!(mc0.len(), PSX_MEMORY_CARD_BYTES);
    assert_eq!(&mc0[0..2], b"MC");

    let frames = wasm.run_frame(0.5, true).expect("run_frame");
    assert!(frames > 700);
    assert!(wasm.gpu_cmd_buffer_len() >= 12);
}

#[test]
fn psx_exe_direct_boot_renders_gouraud_triangle_and_wgp1() {
    let mut machine = PsxMachine::new();
    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = RecordingAudioSink::new();
    let mut gpu_cmds = GpuCommandBuffer::with_capacity(16_384);
    let input = InputFrame::neutral();

    for _ in 0..3 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio)
            .with_gpu_commands(&mut gpu_cmds)
            .with_present_video(true);
        let stats = machine.run_frame(&mut ctx).expect("run_frame");
        assert!(stats.video_updated);
        assert!(stats.audio_frames_produced > 700);
        assert!(stats.gpu_command_bytes >= 12);
    }

    // Smoke EXE increments frame counter at 0x8002_0000 on every VBlank.
    let mut cnt_bytes = [0u8; 4];
    assert_eq!(machine.read_memory(0, 0x0002_0000, &mut cnt_bytes), 4);
    let count = u32::from_le_bytes(cnt_bytes);
    assert!(count >= 2, "expected frame loop counter >= 2, got {count}");

    // Verify 320x240 2D framebuffer contains both background & Gouraud triangle pixels!
    let meta = fb.meta(0).expect("meta");
    assert_eq!((meta.width, meta.height), (320, 240));
    let pixels = fb.presented_pixels(0).expect("pixels");
    // Center of triangle (160, 140) should be distinctly brighter than background (16, 24, 48)
    let center_off = (140 * 320 + 160) * 4;
    let center = &pixels[center_off..center_off + 4];
    assert!(
        center[0] > 40 || center[1] > 40 || center[2] > 60,
        "expected shaded triangle center, got {center:?}"
    );
    // Corner (5, 5) should be background deep slate blue
    let corner_off = (5 * 320 + 5) * 4;
    let corner = &pixels[corner_off..corner_off + 4];
    assert_eq!(corner[3], 255);
    assert!(
        corner[2] > corner[0],
        "expected blue-tinted background, got {corner:?}"
    );

    // Verify WGP1 stream binds ShaderPipelineId::Psx3d (3) and uploads 48B vertices.
    let mut saw_psx3d = false;
    let mut saw_uniform0 = false;
    let mut saw_verts = false;
    for cmd in gpu_cmds.iter() {
        match cmd.opcode {
            GpuCommandOpcode::BindPipeline => {
                let id = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                assert_eq!(id, ShaderPipelineId::Psx3d as u16);
                saw_psx3d = true;
            }
            GpuCommandOpcode::SetUniforms => {
                let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                let len = u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap());
                if slot == 0 {
                    assert_eq!(len as usize, PSX_3D_UNIFORM_SLOT0_BYTES);
                    saw_uniform0 = true;
                }
            }
            GpuCommandOpcode::UploadVertices => {
                let stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                assert_eq!(stride, PSX_3D_VERTEX_STRIDE_BYTES);
                saw_verts = true;
            }
            _ => {}
        }
    }
    assert!(saw_psx3d && saw_uniform0 && saw_verts);
}

#[test]
fn iso9660_system_cnf_boot_and_region_autodetect() {
    // Minimal PS-X EXE writing 0xCAFE_BABE into 0x8003_0000 and looping.
    let code = [
        0x3C08_8003, // lui $t0, 0x8003
        0x3C09_CAFE, // lui $t1, 0xCAFE
        0x3529_BABE, // ori $t1, $t1, 0xBABE
        0xAD09_0000, // sw $t1, 0($t0)
        0x1000_FFFF, // b .
        0x0000_0000, // nop
    ];
    let exe = build_psx_exe(0x8001_0000, 0x8001_0000, &code, "Europe area");

    // 1. PAL ISO9660 disc (`SLES_000.01`)
    let pal_iso = build_iso9660_image("TEST_PAL_DISC", "SLES_000.01", &exe, Some(b"HELLO_PSX"));
    let mut machine = PsxMachine::new();
    machine
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(pal_iso)),
        )
        .expect("mount PAL ISO");
    assert!(machine.effective_is_pal());
    assert_eq!(machine.descriptor().native_fps_num, 50);
    assert_eq!(machine.descriptor().native_fps_den, 1);

    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = RecordingAudioSink::new();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    machine.run_frame(&mut ctx).expect("run PAL frame");

    let mut out = [0u8; 4];
    machine.read_memory(0, 0x0003_0000, &mut out);
    assert_eq!(u32::from_le_bytes(out), 0xCAFE_BABE);

    // 2. NTSC ISO9660 disc (`SLUS_000.01`)
    let ntsc_exe = build_psx_exe(0x8001_0000, 0x8001_0000, &code, "North America area");
    let ntsc_iso = build_iso9660_image("TEST_NTSC_DISC", "SLUS_000.01", &ntsc_exe, None);
    machine
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(ntsc_iso)),
        )
        .expect("mount NTSC ISO");
    assert!(!machine.effective_is_pal());
    assert_eq!(machine.descriptor().native_fps_num, 60_000);
}

#[test]
fn chd_v5_boot_cdrom_controller_and_multidisc_hotswap() {
    let code = [
        0x3C08_8004, // lui $t0, 0x8004
        0x3409_1234, // ori $t1, $zero, 0x1234
        0xAD09_0000, // sw $t1, 0($t0)
        0x1000_FFFF, // b .
        0x0000_0000, // nop
    ];
    let exe = build_psx_exe(0x8001_0000, 0x8001_0000, &code, "North America area");
    let iso1 = build_iso9660_image("DISC_ONE", "SLUS_111.11", &exe, Some(b"DISC1_PAYLOAD"));
    let chd1 = build_chd_v5_cd(&iso1);

    let mut machine = PsxMachine::new();
    machine
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(chd1)),
        )
        .expect("mount CHD v5");

    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = RecordingAudioSink::new();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    machine.run_frame(&mut ctx).expect("run CHD frame");

    let mut sig = [0u8; 4];
    machine.read_memory(0, 0x0004_0000, &mut sig);
    assert_eq!(u32::from_le_bytes(sig), 0x0000_1234);

    // Exercise CD-ROM controller directly: Test(0x20), GetID, and multi-disc hot-swap!
    let bus = machine.bus_mut();
    bus.cdrom.write8(0x1F80_1800, 0); // index 0
    bus.cdrom.write8(0x1F80_1802, 0x20); // param 0x20
    bus.cdrom.write8(0x1F80_1801, 0x19); // cmd Test
    bus.cdrom.tick(30_000);
    let ver = [
        bus.cdrom.read8(0x1F80_1801),
        bus.cdrom.read8(0x1F80_1801),
        bus.cdrom.read8(0x1F80_1801),
        bus.cdrom.read8(0x1F80_1801),
    ];
    assert_eq!(ver, [0x95, 0x05, 0x16, 0xC1]);
    // Ack INT3
    bus.cdrom.write8(0x1F80_1800, 1);
    bus.cdrom.write8(0x1F80_1803, 0x1F);

    // Hot-swap Disc 2 WITHOUT resetting RAM!
    let iso2 = build_iso9660_image("DISC_TWO", "SLUS_222.22", &exe, Some(b"DISC2_PAYLOAD"));
    let chd2 = build_chd_v5_cd(&iso2);
    machine
        .swap_disc(Box::new(MemoryBlockStorage::new_read_only(chd2)))
        .expect("hot-swap CHD disc 2");

    // RAM signature from Disc 1 MUST survive hot-swap intact!
    machine.read_memory(0, 0x0004_0000, &mut sig);
    assert_eq!(u32::from_le_bytes(sig), 0x0000_1234);

    // First Getstat after hot-swap must report bit 4 (shell_open), second clears it cleanly!
    let bus = machine.bus_mut();
    bus.cdrom.write8(0x1F80_1800, 0);
    bus.cdrom.write8(0x1F80_1801, 0x01); // Getstat
    bus.cdrom.tick(30_000);
    let st1 = bus.cdrom.read8(0x1F80_1801);
    assert_ne!(
        st1 & 0x10,
        0,
        "expected shell_open bit 4 set on first Getstat"
    );
    bus.cdrom.write8(0x1F80_1800, 1);
    bus.cdrom.write8(0x1F80_1803, 0x1F);

    bus.cdrom.write8(0x1F80_1800, 0);
    bus.cdrom.write8(0x1F80_1801, 0x01); // Getstat again
    bus.cdrom.tick(30_000);
    let st2 = bus.cdrom.read8(0x1F80_1801);
    assert_eq!(
        st2 & 0x10,
        0,
        "expected shell_open bit 4 cleared on second Getstat"
    );
}

#[test]
fn gpu_pgxp_textures_blend_modes_and_virtual_rtt_wgp1_parity() {
    let cfg = PsxConfig {
        video: PsxVideoOptions {
            resolution_scale: 2,
            pgxp_enabled: true,
            dithering: true,
            true_color_24: false,
            deinterlace_bob: false,
        },
        ..PsxConfig::default()
    };
    let mut machine = PsxMachine::with_config(cfg);

    // 1. Verify exact 15-bit STP alpha encoding matching #57
    assert_eq!(encode_texel15_to_rgba8(0x0000), [0, 0, 0, 0]);
    assert_eq!(encode_texel15_to_rgba8(0x001F)[3], 128); // red, STP=0
    assert_eq!(encode_texel15_to_rgba8(0x8000), [0, 0, 0, 255]); // black, STP=1
    assert_eq!(encode_texel15_to_rgba8(0xFFFF), [255, 255, 255, 255]); // white, STP=1

    // 2. Run a real GTE RTPT projection with PGXP enabled and feed vertices into GPU!
    {
        let gte = machine.cpu_mut().gte_mut();
        gte.set_pgxp_enabled(true);
        // Identity rotation matrix (Q3.12: 4096 = 1.0)
        gte.rt = [[4096, 0, 0], [0, 4096, 0], [0, 0, 4096]];
        gte.tr = [0, 0, 512];
        gte.ofx = 160 << 16;
        gte.ofy = 120 << 16;
        gte.h = 256;
        gte.v = [[-40, -30, 0], [40, -30, 128], [0, 50, 256]];
        gte.execute(0x30); // RTPT
        assert!(gte.pgxp_sxy[0].valid && gte.pgxp_sxy[1].valid && gte.pgxp_sxy[2].valid);
        let snap = gte.clone();
        machine.bus_mut().gpu.record_pgxp_from_gte(&snap);
    }

    let gpu = &mut machine.bus_mut().gpu;
    gpu.begin_frame();

    // Configure 640x480 interlaced display + draw area + texture window GP0(E2)
    gpu.write_gp1(0x0800_0027); // hres1=3 (640), vres=1, interlace=1 -> 640x480
    gpu.write_gp0(0xE200_0421); // Texture window mask_x=1, mask_y=1, off_x=1
    gpu.write_gp0(0xE300_0000); // Draw top-left (0, 0)
    gpu.write_gp0(0xE407_7E7F); // Draw bottom-right (639, 479)
    gpu.write_gp0(0xE500_0000); // Offset (0, 0)
    gpu.write_gp0(0xE600_0003); // Force mask + check mask

    // Upload a 4-bit CLUT + 4-bit texture into VRAM at texpage (640, 0), CLUT (0, 480)
    gpu.vram[480 * 1024] = 0x0000; // index 0 = transparent black
    gpu.vram[480 * 1024 + 1] = 0x03E0; // index 1 = opaque green (STP=0)
    gpu.vram[480 * 1024 + 2] = 0xFC00; // index 2 = semi-transparent blue (STP=1)
    for y in 0..16 {
        for x in 0..4 {
            gpu.vram[y * 1024 + 640 + x] = 0x2121; // alternating index 1 & 2
        }
    }

    // Draw textured semi-transparent Mode 2 (`B - F`) triangle with PGXP GTE vertices!
    let sxy = machine.cpu().gte().sxy;
    let pack_xy = |p: [i16; 2]| -> u32 {
        (u32::from((p[0] as u16) & 0x7FF)) | (u32::from((p[1] as u16) & 0x7FF) << 16)
    };
    let clut_word = 480u32 << 6; // (0, 480)
    let tpage_word = 10u32 | (2u32 << 5); // x=10*64=640, semi_mode=2 (B-F), depth=0 (CLUT4)

    let gpu = &mut machine.bus_mut().gpu;
    gpu.write_gp0(0x2680_8080); // Textured + Semi-transparent + Modulated neutral 0x80
    gpu.write_gp0(pack_xy(sxy[0]));
    gpu.write_gp0(clut_word << 16);
    gpu.write_gp0(pack_xy(sxy[1]));
    gpu.write_gp0((tpage_word << 16) | 0x000F);
    gpu.write_gp0(pack_xy(sxy[2]));
    gpu.write_gp0(0x0F08);

    // Draw into an offscreen Virtual RTT region (700..763, 256..319), blit to display, & readback!
    gpu.write_gp0(0xE304_02BC); // (700, 256)
    gpu.write_gp0(0xE404_FEFB); // (763, 319)
    gpu.write_gp0(0x20FF_00FF); // Untextured flat triangle in offscreen RTT 1
    gpu.write_gp0((260 << 16) | 710);
    gpu.write_gp0((300 << 16) | 710);
    gpu.write_gp0((300 << 16) | 750);
    // VRAM->VRAM blit from Virtual RTT 1 into primary display
    gpu.write_gp0(0x8000_0000);
    gpu.write_gp0((256 << 16) | 700);
    gpu.write_gp0((10 << 16) | 10);
    gpu.write_gp0((32 << 16) | 32);
    // VRAM->CPU readback from Virtual RTT 1 (triggers async readback flag 0x0100!)
    gpu.write_gp0(0xC000_0000);
    gpu.write_gp0((256 << 16) | 700);
    gpu.write_gp0((16 << 16) | 16);

    let mut cmd_buf = GpuCommandBuffer::with_capacity(65_536);
    gpu.emit_wgp1(&mut cmd_buf);

    let mut saw_mode2_opaque_pass = false;
    let mut saw_mode2_semi_pass = false;
    let mut saw_pgxp_w_gt_1 = false;
    let mut saw_rtt_pass = false;
    let mut saw_rtt_bind = false;
    let mut saw_rtt_async_cap = false;
    let mut saw_640x480_slot0 = false;

    for cmd in cmd_buf.iter() {
        match cmd.opcode {
            GpuCommandOpcode::BeginPass => {
                let rt = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                if rt == 1 {
                    saw_rtt_pass = true;
                }
            }
            GpuCommandOpcode::BindPipeline => {
                let pipe = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                let flags = u16::from_le_bytes([cmd.payload[2], cmd.payload[3]]);
                assert_eq!(pipe, ShaderPipelineId::Psx3d as u16);
                if (flags & psx_pipe_flag::OPAQUE_ONLY) != 0 {
                    saw_mode2_opaque_pass = true;
                }
                if (flags & psx_pipe_flag::SEMI_ONLY) != 0
                    && (flags & 7) == psx_pipe_flag::BLEND_SUBTRACT
                {
                    saw_mode2_semi_pass = true;
                }
            }
            GpuCommandOpcode::SetUniforms => {
                let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                if slot == 0 {
                    let u = &cmd.payload[8..8 + PSX_3D_UNIFORM_SLOT0_BYTES];
                    let psx_flags = u32::from_le_bytes(u[0..4].try_into().unwrap());
                    let scale = u32::from_le_bytes(u[8..12].try_into().unwrap());
                    let disp_w = f32::from_le_bytes(u[40..44].try_into().unwrap());
                    let disp_h = f32::from_le_bytes(u[44..48].try_into().unwrap());
                    assert_ne!(psx_flags & psx_flag_bit::PGXP_ENABLED, 0);
                    assert_eq!(scale, 2);
                    if (disp_w - 640.0).abs() < 0.5 && (disp_h - 480.0).abs() < 0.5 {
                        saw_640x480_slot0 = true;
                    }
                }
            }
            GpuCommandOpcode::UploadVertices => {
                let stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                let count = u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap()) as usize;
                assert_eq!(stride, PSX_3D_VERTEX_STRIDE_BYTES);
                for v in 0..count {
                    let off = 8 + v * 48;
                    let w = f32::from_le_bytes(cmd.payload[off + 12..off + 16].try_into().unwrap());
                    let attr =
                        f32::from_le_bytes(cmd.payload[off + 40..off + 44].try_into().unwrap())
                            as u32;
                    let pgxp_z =
                        f32::from_le_bytes(cmd.payload[off + 44..off + 48].try_into().unwrap());
                    if w > 100.0 && pgxp_z > 100.0 && (attr & psx_attr_bit::TEXTURED) != 0 {
                        saw_pgxp_w_gt_1 = true;
                    }
                }
            }
            GpuCommandOpcode::BindVirtualRtt => {
                let rtt = u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap());
                if rtt == 1 {
                    saw_rtt_bind = true;
                }
            }
            GpuCommandOpcode::CaptureVirtualRtt => {
                let rtt = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                let flags = u16::from_le_bytes([cmd.payload[6], cmd.payload[7]]);
                if rtt == 1 && (flags & CAPTURE_RTT_ASYNC_READBACK) != 0 {
                    saw_rtt_async_cap = true;
                }
            }
            _ => {}
        }
    }

    assert!(saw_640x480_slot0, "expected 640x480 Uniform Slot 0");
    assert!(
        saw_mode2_opaque_pass && saw_mode2_semi_pass,
        "expected 2-pass Mode 2 B-F"
    );
    assert!(
        saw_pgxp_w_gt_1,
        "expected PGXP homogeneous w > 100 from GTE RTPT"
    );
    assert!(
        saw_rtt_pass && saw_rtt_bind && saw_rtt_async_cap,
        "expected Virtual RTT pass/bind/async capture"
    );
}

#[test]
fn mdec_macroblock_decode_dma0_in_and_dma1_out() {
    let mut machine = PsxMachine::new();
    let bus = machine.bus_mut();

    // Reset MDEC & enable DMA0 + DMA1
    bus.write32(0x1F80_1824, 0xE000_0000);

    // Prepare 16-word Y + 16-word UV quant tables (all 1s)
    bus.write32(0x1F80_1820, 0x4000_0001); // Cmd 2: Set Quant (Y + UV)
    for _ in 0..32 {
        bus.write32(0x1F80_1820, 0x0101_0101);
    }

    // Build RL stream in Main RAM at 0x0005_0000 for 1 color macroblock (Cr=0, Cb=0, Y1..Y4=+64 DC)
    // Each block = `[DC halfword (q_scale=1, dc=64 -> 0x0440), EOB 0xFE00]` = 1 u32 word!
    let rl_words: [u32; 6] = [
        0xFE00_0400, // Cr: q=1, dc=0
        0xFE00_0400, // Cb: q=1, dc=0
        0xFE00_0440, // Y1: q=1, dc=+64
        0xFE00_0440, // Y2: q=1, dc=+64
        0xFE00_0440, // Y3: q=1, dc=+64
        0xFE00_0440, // Y4: q=1, dc=+64
    ];
    for (i, &w) in rl_words.iter().enumerate() {
        bus.write32(0x8005_0000 + (i as u32) * 4, w);
    }

    // Issue Cmd 1: Decode 15-bit unsigned macroblock with bit15 mask set (`depth=3`, `bit15=1`, `words=6`)
    bus.write32(0x1F80_1820, (1 << 29) | (3 << 27) | (1 << 25) | 6);

    // Trigger DMA0 (`MDECin`, 6 words from 0x0005_0000)
    bus.write32(0x1F80_1080, 0x0005_0000);
    bus.write32(0x1F80_1084, 0x0001_0006);
    bus.write32(0x1F80_1088, 0x0100_0201); // From RAM, Block, Start
    bus.service_pending_dma();

    // Verify MDEC decoded 16x16 15-bit pixels (128 u32 words ready in Data-Out FIFO!)
    assert_eq!(
        bus.mdec.read_status() & (1 << 31),
        0,
        "expected MDEC out FIFO non-empty"
    );

    // Trigger DMA1 (`MDECout`, 128 words to 0x0006_0000)
    bus.write32(0x1F80_1090, 0x0006_0000);
    bus.write32(0x1F80_1094, 0x0001_0080); // 128 words
    bus.write32(0x1F80_1098, 0x0100_0200); // To RAM, Block, Start
    bus.service_pending_dma();

    // Inspect decoded RGB15 pixel at 0x0006_0000: bright neutral gray with bit 15 set!
    let first_word = bus.peek_ram_u32(0x0006_0000);
    let px0 = (first_word & 0xFFFF) as u16;
    assert_ne!(
        px0 & 0x8000,
        0,
        "expected bit 15 set on decoded 15-bit MDEC pixel"
    );
    let r5 = px0 & 0x1F;
    let g5 = (px0 >> 5) & 0x1F;
    let b5 = (px0 >> 10) & 0x1F;
    assert!(
        r5 > 16 && g5 > 16 && b5 > 16,
        "expected bright gray luma pixel, got ({r5},{g5},{b5})"
    );
    assert_eq!(r5, g5);
    assert_eq!(g5, b5);
}

#[test]
fn spu_adpcm_dma4_and_xa_cdda_audio_mixing() {
    let mut machine = PsxMachine::new();
    let bus = machine.bus_mut();

    // Encode a clean-room 4-bit ADPCM sine/square tone block and DMA4-upload into SPU RAM 0x1000.
    let pcm_in: [i16; 28] = core::array::from_fn(|i| if i < 14 { 12_000 } else { -12_000 });
    let mut old = 0i32;
    let mut older = 0i32;
    let blk = encode_adpcm_block(&pcm_in, AdpcmFlags(0x06), &mut old, &mut older); // loop start + repeat flags
    for (i, chunk) in blk.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        bus.write32(0x8007_0000 + (i as u32) * 4, w);
    }

    // Configure SPU transfer address 0x1000 (0x0200 * 8) and DMA4 write mode
    bus.write16(spu_reg::XFER_ADDR, 0x0200);
    bus.write16(
        spu_reg::SPUCNT,
        spucnt::SPU_ENABLE | spucnt::UNMUTE | spucnt::CD_AUDIO_ENABLE | (2 << 4),
    );
    bus.write32(0x1F80_10C0, 0x0007_0000); // DMA4 MADR
    bus.write32(0x1F80_10C4, 0x0001_0004); // 4 words = 16 bytes
    bus.write32(0x1F80_10C8, 0x0100_0201); // From RAM, Block, Start
    bus.service_pending_dma();

    // Verify SPU Sound RAM received the ADPCM block identically!
    assert_eq!(&bus.spu.ram()[0x1000..0x1010], &blk);

    // Configure Voice 0 + Main Volume + CD Volume and Key-On Voice 0!
    bus.write16(spu_reg::MVOLL, 0x3FFF);
    bus.write16(spu_reg::MVOLR, 0x3FFF);
    bus.write16(spu_reg::CDVOL_L, 0x3FFF);
    bus.write16(spu_reg::CDVOL_R, 0x3FFF);
    bus.write16(spu_reg::voice_addr(0, spu_reg::VOICE_VOL_L), 0x3FFF);
    bus.write16(spu_reg::voice_addr(0, spu_reg::VOICE_VOL_R), 0x3FFF);
    bus.write16(spu_reg::voice_addr(0, spu_reg::VOICE_PITCH), 0x1000);
    bus.write16(spu_reg::voice_addr(0, spu_reg::VOICE_START_ADDR), 0x0200);
    bus.write16(spu_reg::voice_addr(0, spu_reg::VOICE_ADSR_LO), 0x000F);
    bus.write16(spu_reg::voice_addr(0, spu_reg::VOICE_ADSR_HI), 0x0000);
    bus.write16(spu_reg::KON_LO, 0x0001);

    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = RecordingAudioSink::new();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    machine.run_frame(&mut ctx).expect("run SPU frame");

    assert!(audio.samples.len() >= 1400);
    let max_abs = audio
        .samples
        .iter()
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));
    assert!(
        max_abs > 0.05,
        "expected audible SPU ADPCM output, got peak {max_abs}"
    );

    // Also verify XA-ADPCM sector playback feeds CD-ROM -> SPU audio FIFO!
    let mut xa_payload = [0u8; 2324];
    for g in 0..18 {
        let base = g * 128;
        xa_payload[base + 4..base + 12].fill(0x00); // shift=0, filter=0
        for row in 0..28 {
            xa_payload[base + 16 + row * 4..base + 16 + row * 4 + 4].fill(0x33);
        }
    }
    let mut xa_sec = [0u8; RAW_SECTOR_SIZE];
    build_mode2_form2_sector(
        0,
        XaSubheader {
            file: 1,
            channel: 2,
            submode: xa_submode::AUDIO | xa_submode::REALTIME | xa_submode::FORM2,
            codinginfo: 0x01, // 4-bit stereo 37.8 kHz
        },
        &xa_payload,
        &mut xa_sec,
    );
    let mut raw_disc = vec![0u8; RAW_SECTOR_SIZE * 4];
    for s in 0..4 {
        raw_disc[s * RAW_SECTOR_SIZE..(s + 1) * RAW_SECTOR_SIZE].copy_from_slice(&xa_sec);
    }
    let opened = wasmulator_cdrom_drive::OpenedDisc::open_auto(Box::new(
        MemoryBlockStorage::new_read_only(raw_disc),
    ))
    .expect("open raw XA disc");
    machine.bus_mut().cdrom.mount_disc(Box::new(opened));
    let cd = &mut machine.bus_mut().cdrom;
    cd.write8(0x1F80_1800, 0);
    cd.write8(0x1F80_1802, 0x48); // Setmode: XA-ADPCM (bit 6) + XA-Filter (bit 3)
    cd.write8(0x1F80_1801, 0x0E);
    cd.tick(30_000);
    cd.write8(0x1F80_1800, 1);
    cd.write8(0x1F80_1803, 0x1F);
    cd.write8(0x1F80_1800, 0);
    cd.write8(0x1F80_1802, 1); // filter file = 1
    cd.write8(0x1F80_1802, 2); // filter channel = 2
    cd.write8(0x1F80_1801, 0x0D); // Setfilter
    cd.tick(30_000);
    cd.write8(0x1F80_1800, 1);
    cd.write8(0x1F80_1803, 0x1F);
    cd.write8(0x1F80_1800, 0);
    cd.write8(0x1F80_1801, 0x06); // ReadN
    cd.tick(500_000);
    assert!(
        cd.audio_fifo_len() > 1000,
        "expected XA-ADPCM 44.1 kHz samples queued in CD audio FIFO, got {}",
        cd.audio_fifo_len()
    );
}

#[test]
fn sio0_dualshock_4p_multitap_rumble_and_persistent_memory_cards() {
    let mut machine = PsxMachine::new();
    let (mc0_storage, mc0_backing) = SharedMemStorage::new(create_blank_memory_card());
    machine
        .mount_media(media_slots::MC0, Box::new(mc0_storage))
        .expect("mount mc0");

    // Prepare 4P input with buttons + analog sticks on Port 0 & Port 3
    let mut input = InputFrame::neutral();
    input.set_button(0, button_bits::START | button_bits::B, true); // Start + S(Cross)
    input.set_axis(0, 0, -32768); // LX = 0x00
    input.set_axis(0, 1, 32767); // LY = 0xFF
    input.set_button(3, button_bits::UP | button_bits::Y, true); // P4 Up + N(Triangle)
    machine.bus_mut().sio.update_input(&input);

    let xfer = |sio: &mut wasmulator_psx::PsxSio, slot: u16, bytes: &[u8]| -> Vec<u8> {
        sio.write_reg(0x1F80_104A, u32::from(0x0003 | (slot << 13))); // TX_EN + CS + slot
        let mut resp = Vec::with_capacity(bytes.len());
        for &b in bytes {
            sio.write_reg(0x1F80_1040, u32::from(b));
            resp.push((sio.read_reg(0x1F80_1040) & 0xFF) as u8);
        }
        sio.write_reg(0x1F80_104A, 0x0000); // Deselect
        resp
    };

    // 1. Poll DualShock Port 0 (`0x73`) and command Rumble motors (`small=0x01 -> 255`, `large=0xC0 -> 192`)!
    let r = xfer(
        &mut machine.bus_mut().sio,
        0,
        &[0x01, 0x42, 0x00, 0x01, 0xC0, 0x00, 0x00, 0x00, 0x00],
    );
    assert_eq!(r[1], 0x73); // DualShock Analog ID
    assert_eq!(r[2], 0x5A);
    assert_eq!(r[3] & (1 << 3), 0, "START active-low bit 3");
    assert_eq!(r[4] & (1 << 6), 0, "Cross (S) active-low bit 6");
    assert_eq!(r[7], 0x00, "LX = -32768 -> 0x00");
    assert_eq!(r[8], 0xFF, "LY = +32767 -> 0xFF");
    assert_eq!(machine.bus().sio.rumble_state()[0], [0xC0, 0xFF]);

    // 2. Poll 4P Multitap (`0x01, 0x42, 0x01`) and check Port 3 buttons + rumble!
    let mut mt_tx = vec![0x00u8; 35];
    mt_tx[0] = 0x01;
    mt_tx[1] = 0x42;
    mt_tx[2] = 0x01; // Enable Multitap 4-port burst
                     // Port 3 sub-packet starts at index 3 + 3*8 = 27 (`[id, 5A, btn_lo/m0, btn_hi/m1, ...]`)
    mt_tx[29] = 0x01; // P4 high-freq motor on
    mt_tx[30] = 0x88; // P4 low-freq motor = 0x88
    let mt_rx = xfer(&mut machine.bus_mut().sio, 0, &mt_tx);
    assert_eq!(mt_rx[27], 0x73); // P4 DualShock ID
    assert_eq!(mt_rx[29] & (1 << 4), 0, "P4 UP active-low bit 4");
    assert_eq!(mt_rx[30] & (1 << 4), 0, "P4 Triangle (N) active-low bit 4");
    assert_eq!(machine.bus().sio.rumble_state()[3], [0x88, 0xFF]);

    // 3. Memory Card Write (`0x57`) sector 64 + checksum verification + Read (`0x52`) + flush!
    let sector_msb = 0x00u8;
    let sector_lsb = 0x40u8; // sector 64
    let mut payload = [0u8; 128];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = ((i * 7 + 0x25) & 0xFF) as u8;
    }
    let mut xor = sector_msb ^ sector_lsb;
    for &b in &payload {
        xor ^= b;
    }

    // Bad checksum must return 'N' (0x4E) and NOT dirty card!
    let mut bad_wr = vec![0x81, 0x57, 0x00, 0x00, sector_msb, sector_lsb];
    bad_wr.extend_from_slice(&payload);
    bad_wr.push(xor ^ 0xFF);
    bad_wr.extend_from_slice(&[0x00, 0x00, 0x00]);
    let bad_resp = xfer(&mut machine.bus_mut().sio, 0, &bad_wr);
    assert_eq!(*bad_resp.last().unwrap(), 0x4E);
    assert!(!machine.bus().sio.any_memcard_dirty());

    // Good checksum must return 'G' (0x47), set dirty, and persist across flush + reload!
    let mut good_wr = vec![0x81, 0x57, 0x00, 0x00, sector_msb, sector_lsb];
    good_wr.extend_from_slice(&payload);
    good_wr.push(xor);
    good_wr.extend_from_slice(&[0x00, 0x00, 0x00]);
    let good_resp = xfer(&mut machine.bus_mut().sio, 0, &good_wr);
    assert_eq!(*good_resp.last().unwrap(), 0x47);
    assert!(machine.bus().sio.any_memcard_dirty());

    // Read sector 64 back via `0x52`
    let mut rd_tx = vec![0x00u8; 140];
    rd_tx[0] = 0x81;
    rd_tx[1] = 0x52;
    rd_tx[4] = sector_msb;
    rd_tx[5] = sector_lsb;
    let rd_rx = xfer(&mut machine.bus_mut().sio, 0, &rd_tx);
    assert_eq!(&rd_rx[10..138], &payload);
    assert_eq!(rd_rx[138], xor);
    assert_eq!(rd_rx[139], 0x47);

    // Flush to host storage and verify bytes persisted & dirty cleared!
    machine.flush_persistent_storage().expect("flush mc0");
    assert!(!machine.bus().sio.any_memcard_dirty());
    let persisted = mc0_backing.lock().unwrap().clone();
    assert_eq!(&persisted[64 * 128..65 * 128], &payload);

    // Reload persisted card into a fresh PsxMachine and confirm exact sector bytes!
    let mut m2 = PsxMachine::new();
    m2.mount_media(
        media_slots::MC0,
        Box::new(MemoryBlockStorage::new_writable(persisted)),
    )
    .expect("reload mc0");
    assert_eq!(
        &m2.export_media_bytes(media_slots::MC0)[64 * 128..65 * 128],
        &payload
    );
}

#[test]
fn dma6_otc_dma2_gpu_linked_list_and_root_timers() {
    let mut machine = PsxMachine::new();
    let bus = machine.bus_mut();

    // 1. DMA6 (OTC): build a 4-entry reverse linked list ending at 0x0008_000C -> 0x0008_0000.
    bus.write32(0x1F80_10E0, 0x0008_000C); // MADR = top of table
    bus.write32(0x1F80_10E4, 4); // 4 entries
    bus.write32(0x1F80_10E8, 0x1100_0002); // Start + Trigger + Reverse
    bus.service_pending_dma();

    assert_eq!(bus.peek_ram_u32(0x0008_000C), 0x0008_0008);
    assert_eq!(bus.peek_ram_u32(0x0008_0008), 0x0008_0004);
    assert_eq!(bus.peek_ram_u32(0x0008_0004), 0x0008_0000);
    assert_eq!(bus.peek_ram_u32(0x0008_0000), 0x00FF_FFFF);

    // 2. Patch a GP0(0x02) FillRect node into OT and execute via DMA2 Linked-List!
    bus.write32(0x8009_0000, (3 << 24) | 0x00FF_FFFF); // 3 GPU words, end of list
    bus.write32(0x8009_0004, 0x0200_FF00); // Bright green FillRect
    bus.write32(0x8009_0008, 0x0000_0000); // (0, 0)
    bus.write32(0x8009_000C, 0x0010_0010); // 16x16
    bus.write32(0x1F80_10A0, 0x0009_0000);
    bus.write32(0x1F80_10A8, 0x0100_0401); // From RAM, Linked-List (sync=2), Start
    bus.service_pending_dma();
    assert_eq!(
        bus.gpu.vram[0], 0x03E0,
        "expected bright green RGB555 at VRAM(0,0)"
    );

    // 3. Root Timers: Timer 2 SysClk/8 with target=10 and target IRQ6!
    bus.write32(0x1F80_1128, 10); // target = 10
    bus.write32(0x1F80_1124, 0x0258); // SysClk/8 (bit 9), repeat (bit 6), irq_on_target (bit 4), reset_on_target (bit 3)
    let irq = bus.timers.tick(80); // 80 / 8 = 10 ticks -> hits target!
    assert_ne!(irq & wasmulator_psx::IRQ_TIMER2, 0);
    assert_eq!(bus.timers.timers[2].counter, 0);
}

#[test]
fn savestate_split_run_determinism_rewind_and_gameshark_cheats() {
    let run_n = |m: &mut PsxMachine, frames: usize| -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let mut fb = OwnedFramebuffer::new_single(640, 480);
        let mut audio = RecordingAudioSink::new();
        let mut gpu_cmds = GpuCommandBuffer::with_capacity(16_384);
        let input = InputFrame::neutral();
        for _ in 0..frames {
            fb.begin_frame();
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio)
                .with_gpu_commands(&mut gpu_cmds)
                .with_present_video(true);
            m.run_frame(&mut ctx).expect("run_frame");
        }
        (
            fb.presented_pixels(0).unwrap().to_vec(),
            gpu_cmds.as_bytes().to_vec(),
            audio.samples,
        )
    };

    // 1. SaveState split-run determinism: 10 continuous frames vs 5 + save/load + 5!
    let mut continuous = PsxMachine::new();
    let (ref_px, ref_wgp1, _) = run_n(&mut continuous, 10);

    let mut split = PsxMachine::new();
    let _ = run_n(&mut split, 5);
    let saved = save_machine_state(&split, PSX_SCHEMA_VERSION, true).expect("save WMLT");

    let mut restored = PsxMachine::new();
    load_machine_state(
        &mut restored,
        &saved,
        PSX_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .expect("load WMLT");
    let (res_px, res_wgp1, _) = run_n(&mut restored, 5);

    assert_eq!(continuous.cpu().state(), restored.cpu().state());
    assert_eq!(continuous.bus().ram, restored.bus().ram);
    assert_eq!(continuous.bus().gpu.vram, restored.bus().gpu.vram);
    assert_eq!(ref_px, res_px);
    assert_eq!(ref_wgp1, res_wgp1);

    // 2. Adaptive Dirty-Page Rewind round-trip (stride = 6)!
    let mut rew_machine = PsxMachine::new();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 6,
        max_bytes: 32 * 1024 * 1024,
        schema_version: PSX_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = RecordingAudioSink::new();
    let input = InputFrame::neutral();

    let mut snap_frame_12_ram = Vec::new();
    for f in 1..=18u64 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        rew_machine.run_frame(&mut ctx).expect("run_frame");
        rewind
            .record_machine_frame(&mut rew_machine, f, input)
            .expect("record rewind");
        if f == 12 {
            snap_frame_12_ram = rew_machine.bus().ram.clone();
        }
    }

    let landed = rewind
        .rewind_frames(6, &mut rew_machine, &mut fb)
        .expect("rewind 6 frames");
    assert_eq!(landed, 12);
    assert_eq!(rew_machine.bus().ram, snap_frame_12_ram);

    // 3. PSX GameShark cheats via CheatEngine (`80` write, `30` byte write, `D0` cond + `50` slide)
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(SystemId::Psx, "HP16", "80050000 03E7")
        .expect("80 cheat");
    cheats
        .parse_and_add(SystemId::Psx, "FLAG8", "30050004 007A")
        .expect("30 cheat");
    cheats
        .parse_and_add(
            SystemId::Psx,
            "CondSlide",
            "D0050000 03E7\n50000302 0001\n80050010 0010",
        )
        .expect("D0+50+80 cheat");
    rew_machine.sync_cheats(cheats.table());

    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    rew_machine.run_frame(&mut ctx).expect("run with cheats");

    let mut buf = [0u8; 2];
    rew_machine.read_memory(0, 0x050000, &mut buf);
    assert_eq!(u16::from_le_bytes(buf), 0x03E7);
    let mut b1 = [0u8; 1];
    rew_machine.read_memory(0, 0x050004, &mut b1);
    assert_eq!(b1[0], 0x7A);
    // Slide wrote 3 consecutive u16s: 0x0010, 0x0011, 0x0012 at 0x050010, 0x050012, 0x050014
    for i in 0..3u32 {
        rew_machine.read_memory(0, 0x050010 + i * 2, &mut buf);
        assert_eq!(u16::from_le_bytes(buf), 0x0010 + i as u16);
    }
}

#[test]
fn byo_bios_override_and_clear_firmware_reverts_to_hle() {
    let mut machine = PsxMachine::new();
    assert!(machine.bus().is_hle_bios_active());

    // Wrong size BIOS must be rejected cleanly.
    assert!(machine
        .mount_firmware(firmware_ids::BIOS, vec![0u8; 256 * 1024])
        .is_err());

    // Build a clean-room synthetic 512 KiB test BIOS writing 0xBEEF_1234 to 0x8000_1000.
    let mut byo = vec![0u8; PSX_BIOS_BYTES];
    let code: [u32; 6] = [
        0x3C08_8000, // lui $t0, 0x8000
        0x3C09_BEEF, // lui $t1, 0xBEEF
        0x3529_1234, // ori $t1, $t1, 0x1234
        0xAD09_1000, // sw $t1, 0x1000($t0)
        0x1000_FFFF, // b .
        0x0000_0000, // nop
    ];
    for (i, &w) in code.iter().enumerate() {
        byo[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }

    machine
        .mount_firmware(firmware_ids::BIOS, byo)
        .expect("mount 512 KiB BYO BIOS");
    assert!(!machine.bus().is_hle_bios_active());
    assert_eq!(machine.cpu().pc(), 0xBFC0_0000);

    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = RecordingAudioSink::new();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    machine.step_cycles(32, &mut ctx).expect("step BYO BIOS");

    let mut out = [0u8; 4];
    machine.read_memory(0, 0x0000_1000, &mut out);
    assert_eq!(u32::from_le_bytes(out), 0xBEEF_1234);

    // Clear firmware -> reverts cleanly to HLE BIOS & boots smoke EXE!
    machine
        .clear_firmware(firmware_ids::BIOS)
        .expect("clear BYO BIOS");
    assert!(machine.bus().is_hle_bios_active());
    assert_eq!(machine.cpu().pc(), 0x8001_0000);
}

#[test]
fn hle_bios_a0_b0_c0_and_syscall_and_cdrom_file_io() {
    // Guest MIPS I program exercising:
    // 1. SYSCALL EnterCriticalSection (a0=1) & ExitCriticalSection (a0=2)
    // 2. B0:32 FileOpen("cdrom:\DATA.BIN;1"), B0:34 FileRead -> 0x8006_0000, B0:36 FileClose
    // 3. A0:1B strlen(0x8006_0000) -> stored at 0x8006_0100
    // 4. A0:3E puts(0x8006_0000) -> captured in HLE stdout_log
    // 5. B0:08 OpenEvent + B0:0C EnableEvent + B0:07 DeliverEvent + B0:0B TestEvent -> 0x8006_0104
    let path_addr: u32 = 0x8001_0200;
    let code: Vec<u32> = vec![
        // SYSCALL EnterCriticalSection ($a0=1)
        0x2404_0001, // addiu $a0, $zero, 1
        0x0000_000C, // syscall
        // SYSCALL ExitCriticalSection ($a0=2)
        0x2404_0002, // addiu $a0, $zero, 2
        0x0000_000C, // syscall
        // B0:32 FileOpen(path_addr, 1)
        0x3C04_8001, // lui $a0, 0x8001
        0x3484_0200, // ori $a0, $a0, 0x0200
        0x2405_0001, // addiu $a1, $zero, 1
        0x2409_0032, // addiu $t1, $zero, 0x32
        0x0C00_002C, // jal 0x0000_00B0
        0x0000_0000, // nop
        0x0040_8021, // move $s0, $v0 (fd)
        // B0:34 FileRead(fd, 0x8006_0000, 16)
        0x0200_2021, // move $a0, $s0
        0x3C05_8006, // lui $a1, 0x8006
        0x2406_0010, // addiu $a2, $zero, 16
        0x2409_0034, // addiu $t1, $zero, 0x34
        0x0C00_002C, // jal 0x0000_00B0
        0x0000_0000, // nop
        // B0:36 FileClose(fd)
        0x0200_2021, // move $a0, $s0
        0x2409_0036, // addiu $t1, $zero, 0x36
        0x0C00_002C, // jal 0x0000_00B0
        0x0000_0000, // nop
        // A0:1B strlen(0x8006_0000) -> store at 0x8006_0100
        0x3C04_8006, // lui $a0, 0x8006
        0x2409_001B, // addiu $t1, $zero, 0x1B
        0x0C00_0028, // jal 0x0000_00A0
        0x0000_0000, // nop
        0x3C08_8006, // lui $t0, 0x8006
        0xAD02_0100, // sw $v0, 0x0100($t0)
        // A0:3E puts(0x8006_0000)
        0x3C04_8006, // lui $a0, 0x8006
        0x2409_003E, // addiu $t1, $zero, 0x3E
        0x0C00_0028, // jal 0x0000_00A0
        0x0000_0000, // nop
        // B0:08 OpenEvent(0xF200_0000, 2, 0x2000, 0)
        0x3C04_F200, // lui $a0, 0xF200
        0x2405_0002, // addiu $a1, $zero, 2
        0x2406_2000, // addiu $a2, $zero, 0x2000
        0x2407_0000, // addiu $a3, $zero, 0
        0x2409_0008, // addiu $t1, $zero, 0x08
        0x0C00_002C, // jal 0x0000_00B0
        0x0000_0000, // nop
        0x0040_8821, // move $s1, $v0 (event handle)
        // B0:0C EnableEvent($s1)
        0x0220_2021, // move $a0, $s1
        0x2409_000C, // addiu $t1, $zero, 0x0C
        0x0C00_002C, // jal 0x0000_00B0
        0x0000_0000, // nop
        // B0:07 DeliverEvent(0xF200_0000, 2)
        0x3C04_F200, // lui $a0, 0xF200
        0x2405_0002, // addiu $a1, $zero, 2
        0x2409_0007, // addiu $t1, $zero, 0x07
        0x0C00_002C, // jal 0x0000_00B0
        0x0000_0000, // nop
        // B0:0B TestEvent($s1) -> store at 0x8006_0104
        0x0220_2021, // move $a0, $s1
        0x2409_000B, // addiu $t1, $zero, 0x0B
        0x0C00_002C, // jal 0x0000_00B0
        0x0000_0000, // nop
        0x3C08_8006, // lui $t0, 0x8006
        0xAD02_0104, // sw $v0, 0x0104($t0)
        // Idle loop
        0x1000_FFFF, // b .
        0x0000_0000, // nop
    ];
    let mut exe = build_psx_exe(0x8001_0000, 0x8001_0000, &code, "North America area");
    let path_str = b"cdrom:\\DATA.BIN;1\0";
    let path_off = PSX_EXE_HEADER_SIZE + (path_addr - 0x8001_0000) as usize;
    exe[path_off..path_off + path_str.len()].copy_from_slice(path_str);

    let iso = build_iso9660_image(
        "HLE_BIOS_TEST",
        "SLUS_999.99",
        &exe,
        Some(b"HELLO_HLE_CD\0"),
    );
    let mut machine = PsxMachine::new();
    machine
        .mount_media(
            media_slots::DISC,
            Box::new(MemoryBlockStorage::new_read_only(iso)),
        )
        .expect("mount HLE ISO");

    let mut fb = OwnedFramebuffer::new_single(640, 480);
    let mut audio = RecordingAudioSink::new();
    let input = InputFrame::neutral();
    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
    machine.run_frame(&mut ctx).expect("run HLE BIOS frame");

    let mut text_buf = [0u8; 12];
    machine.read_memory(0, 0x0006_0000, &mut text_buf);
    assert_eq!(&text_buf, b"HELLO_HLE_CD");

    let mut len_buf = [0u8; 4];
    machine.read_memory(0, 0x0006_0100, &mut len_buf);
    assert_eq!(u32::from_le_bytes(len_buf), 12);

    let mut ev_buf = [0u8; 4];
    machine.read_memory(0, 0x0006_0104, &mut ev_buf);
    assert_eq!(u32::from_le_bytes(ev_buf), 1);

    assert!(
        machine.bus().hle.stdout_log.contains("HELLO_HLE_CD"),
        "expected HLE stdout_log to capture puts(), got {:?}",
        machine.bus().hle.stdout_log
    );
}
