// SPDX-License-Identifier: MIT
//! Comprehensive Tier 1 unit & integration tests for `.d88`/`.d77` container support (`d88`)
//! and the standalone NEC uPD765A / Intel 8272A controller (`upd765`).

use std::sync::{Arc, Mutex};

use wasmulator_core_api::{BlockStorage, MemoryBlockStorage, StorageError};
use wasmulator_fdc_disk::d88::{
    sector_status, D88Disk, D88Error, D88Image, D88MediaType, D88Sector, D88_DENSITY_FM,
    D88_DENSITY_MFM, D88_HEADER_SIZE, D88_LEGACY_HEADER_SIZE, D88_SECTOR_HEADER_SIZE,
    D88_WRITE_PROTECT_FLAG,
};
use wasmulator_fdc_disk::upd765::{
    msr, st0, st1, st2, st3, Upd765, Upd765Error, Upd765MediaKind, Upd765Snapshot,
    GEOM_PC88_2D_320K, GEOM_XDF_2HD_1250K, UPD765_DEFAULT_CLOCK_HZ,
};
use wasmulator_fdc_disk::{DiskGeometry, MotorState};

// ---- Shared Test Helpers ----

struct TrackingBlockStorage {
    staging: Vec<u8>,
    persisted: Arc<Mutex<Vec<u8>>>,
    flush_count: Arc<Mutex<u32>>,
    writable: bool,
    dirty: bool,
}

type TrackingPair = (TrackingBlockStorage, Arc<Mutex<Vec<u8>>>, Arc<Mutex<u32>>);

impl TrackingBlockStorage {
    fn new(initial: Vec<u8>, writable: bool) -> TrackingPair {
        let persisted = Arc::new(Mutex::new(initial.clone()));
        let flush_count = Arc::new(Mutex::new(0));
        let storage = Self {
            staging: initial,
            persisted: Arc::clone(&persisted),
            flush_count: Arc::clone(&flush_count),
            writable,
            dirty: false,
        };
        (storage, persisted, flush_count)
    }
}

impl BlockStorage for TrackingBlockStorage {
    fn len(&self) -> u64 {
        self.staging.len() as u64
    }

    fn is_writable(&self) -> bool {
        self.writable
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let start = offset as usize;
        if start > self.staging.len() {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.staging.len() as u64,
            });
        }
        let n = out.len().min(self.staging.len() - start);
        out[..n].copy_from_slice(&self.staging[start..start + n]);
        Ok(n)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        if !self.writable {
            return Err(StorageError::ReadOnly);
        }
        let start = offset as usize;
        let end = start + data.len();
        if end > self.staging.len() {
            return Err(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.staging.len() as u64,
            });
        }
        self.staging[start..end].copy_from_slice(data);
        if !data.is_empty() {
            self.dirty = true;
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        if self.dirty {
            let mut p = self.persisted.lock().unwrap();
            p.copy_from_slice(&self.staging);
            *self.flush_count.lock().unwrap() += 1;
            self.dirty = false;
        }
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Builds a synthetic patterned `.d88` disk so every `(C, H, R, byte)` is uniquely verifiable.
fn make_patterned_d88(media_type: D88MediaType, name: &str) -> D88Image {
    let mut img = D88Image::new_blank(media_type, name);
    let (cyls, sides, spt, n) = media_type.default_format_params();
    let sec_len = D88Sector::nominal_size_for_code(n);
    let mut buf = vec![0u8; sec_len];
    for c in 0..cyls {
        for h in 0..sides {
            let tidx = D88Disk::track_index(c, h);
            for r in 1..=spt {
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = c
                        .wrapping_mul(31)
                        .wrapping_add(h.wrapping_mul(17))
                        .wrapping_add(r.wrapping_mul(13))
                        .wrapping_add((i & 0xFF) as u8)
                        .wrapping_add((i >> 8) as u8);
                }
                img.write_sector_data(tidx, c, h, r, n, &buf, false)
                    .unwrap();
            }
        }
    }
    img.mark_clean();
    img
}

/// Builds a raw `.xdf` / `.dsk` image with deterministic per-sector data.
fn make_patterned_raw(geom: DiskGeometry) -> Vec<u8> {
    let mut img = vec![0u8; geom.byte_len() as usize];
    let sz = usize::from(geom.sector_size);
    for c in 0..geom.tracks {
        for h in 0..geom.sides {
            for r in 1..=geom.sectors_per_track {
                let off = geom.chs_to_offset(c, h, r).unwrap() as usize;
                for i in 0..sz {
                    img[off + i] = c
                        .wrapping_mul(29)
                        .wrapping_add(h.wrapping_mul(19))
                        .wrapping_add(r.wrapping_mul(7))
                        .wrapping_add((i & 0xFF) as u8)
                        .wrapping_add((i >> 8) as u8);
                }
            }
        }
    }
    img
}

fn send_cmd(fdc: &mut Upd765, bytes: &[u8]) {
    for &b in bytes {
        let m = fdc.read_msr();
        assert_eq!(m & (msr::RQM | msr::DIO), msr::RQM, "MSR=0x{m:02X}");
        fdc.write_data(b);
    }
}

fn read_result(fdc: &mut Upd765, count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let m = fdc.read_msr();
        assert_eq!(
            m & (msr::RQM | msr::DIO | msr::CB),
            msr::RQM | msr::DIO | msr::CB,
            "expected Result phase, MSR=0x{m:02X}"
        );
        out.push(fdc.read_data());
    }
    out
}

fn wait_irq(fdc: &mut Upd765) {
    for _ in 0..100_000 {
        if fdc.irq_pending() {
            return;
        }
        fdc.step_cycles(2000);
    }
    panic!(
        "uPD765A timed out waiting for IRQ (MSR=0x{:02X})",
        fdc.read_msr()
    );
}

fn seek_and_sense(fdc: &mut Upd765, unit: u8, head: u8, cyl: u8) {
    send_cmd(fdc, &[0x0F, (head << 2) | (unit & 3), cyl]);
    wait_irq(fdc);
    send_cmd(fdc, &[0x08]);
    let res = read_result(fdc, 2);
    // Per NEC uPD765A spec, Seek completion ST0 reports HD = 0.
    assert_eq!(res, vec![st0::SE | (unit & 3), cyl]);
}

/// Executes a Non-DMA (`ND=1`) read transfer, verifying per-byte `EXM` and `IRQ`!
fn non_dma_read(fdc: &mut Upd765, tc_after_bytes: Option<usize>) -> (Vec<u8>, Vec<u8>, usize) {
    let mut data = Vec::new();
    let mut byte_irqs = 0usize;
    for _ in 0..500_000 {
        let m = fdc.read_msr();
        if (m & msr::RQM) == 0 {
            fdc.step_cycles(40);
            continue;
        }
        if (m & msr::EXM) != 0 {
            assert_ne!(m & msr::DIO, 0, "expected DIO=1 during Non-DMA read");
            assert!(!fdc.drq_pending(), "DRQ must stay false in Non-DMA mode");
            assert!(
                fdc.irq_pending(),
                "Non-DMA mode (ND=1) must assert IRQ on every RQM byte!"
            );
            byte_irqs += 1;
            data.push(fdc.read_data());
            assert!(
                !fdc.irq_pending() || (fdc.read_msr() & msr::EXM) == 0,
                "reading DATA must clear per-byte IRQ"
            );
            if tc_after_bytes == Some(data.len()) {
                fdc.terminal_count();
            }
        } else if (m & (msr::CB | msr::DIO)) == (msr::CB | msr::DIO) {
            assert!(fdc.irq_pending(), "Result phase entry must assert IRQ");
            let res = read_result(fdc, 7);
            assert!(!fdc.irq_pending(), "reading result must clear result IRQ");
            return (data, res, byte_irqs);
        } else {
            panic!("unexpected MSR=0x{m:02X} during Non-DMA read");
        }
    }
    panic!("Non-DMA read timed out after {} bytes", data.len());
}

/// Executes a Non-DMA (`ND=1`) write / format / scan transfer, verifying per-byte `EXM` and `IRQ`!
fn non_dma_write(
    fdc: &mut Upd765,
    payload: &[u8],
    tc_after_bytes: Option<usize>,
) -> (Vec<u8>, usize) {
    let mut idx = 0usize;
    let mut byte_irqs = 0usize;
    for _ in 0..500_000 {
        let m = fdc.read_msr();
        if (m & msr::RQM) == 0 {
            fdc.step_cycles(40);
            continue;
        }
        if (m & msr::EXM) != 0 {
            assert_eq!(m & msr::DIO, 0, "expected DIO=0 during Non-DMA write");
            assert!(!fdc.drq_pending(), "DRQ must stay false in Non-DMA mode");
            assert!(
                fdc.irq_pending(),
                "Non-DMA mode (ND=1) must assert IRQ on every RQM byte!"
            );
            byte_irqs += 1;
            fdc.write_data(payload[idx]);
            idx += 1;
            if tc_after_bytes == Some(idx) {
                fdc.terminal_count();
            }
        } else if (m & (msr::CB | msr::DIO)) == (msr::CB | msr::DIO) {
            assert!(fdc.irq_pending(), "Result phase entry must assert IRQ");
            let res = read_result(fdc, 7);
            assert!(!fdc.irq_pending(), "reading result must clear result IRQ");
            return (res, byte_irqs);
        } else {
            panic!("unexpected MSR=0x{m:02X} during Non-DMA write");
        }
    }
    panic!("Non-DMA write timed out after {idx} bytes");
}

/// Executes a DMA (`ND=0`) read transfer, verifying `DRQ`, `EXM=0`, `RQM=0`, and single final `IRQ`!
fn dma_read(fdc: &mut Upd765, tc_after_bytes: Option<usize>) -> (Vec<u8>, Vec<u8>) {
    let mut data = Vec::new();
    for _ in 0..500_000 {
        if fdc.drq_pending() {
            let m = fdc.read_msr();
            assert_eq!(
                m & (msr::RQM | msr::EXM),
                0,
                "DMA exec must have RQM=0, EXM=0"
            );
            assert_ne!(m & msr::CB, 0, "DMA exec must have CB=1");
            assert!(
                !fdc.irq_pending(),
                "DMA mode must NOT raise per-byte IRQ during execution"
            );
            let b = fdc.dma_read_byte().expect("DRQ asserted => byte ready");
            data.push(b);
            if tc_after_bytes == Some(data.len()) {
                fdc.terminal_count();
            }
            continue;
        }
        let m = fdc.read_msr();
        if (m & (msr::RQM | msr::DIO | msr::CB)) == (msr::RQM | msr::DIO | msr::CB) {
            assert!(fdc.irq_pending(), "DMA Result phase must assert IRQ");
            let res = read_result(fdc, 7);
            assert!(!fdc.irq_pending());
            return (data, res);
        }
        fdc.step_cycles(40);
    }
    panic!("DMA read timed out after {} bytes", data.len());
}

/// Executes a DMA (`ND=0`) write / format / scan transfer.
fn dma_write(fdc: &mut Upd765, payload: &[u8], tc_after_bytes: Option<usize>) -> Vec<u8> {
    let mut idx = 0usize;
    for _ in 0..500_000 {
        if fdc.drq_pending() {
            let m = fdc.read_msr();
            assert_eq!(
                m & (msr::RQM | msr::EXM),
                0,
                "DMA exec must have RQM=0, EXM=0"
            );
            assert!(
                !fdc.irq_pending(),
                "DMA mode must NOT raise per-byte IRQ during execution"
            );
            assert!(fdc.dma_write_byte(payload[idx]));
            idx += 1;
            if tc_after_bytes == Some(idx) {
                fdc.terminal_count();
            }
            continue;
        }
        let m = fdc.read_msr();
        if (m & (msr::RQM | msr::DIO | msr::CB)) == (msr::RQM | msr::DIO | msr::CB) {
            assert!(fdc.irq_pending(), "DMA Result phase must assert IRQ");
            let res = read_result(fdc, 7);
            assert!(!fdc.irq_pending());
            return res;
        }
        fdc.step_cycles(40);
    }
    panic!("DMA write timed out after {idx} bytes");
}

// ============================================================================
// 1. `.d88` / `.d77` Container Format, Blank Media, Multi-Disk & Persistence
// ============================================================================

#[test]
fn d88_blank_media_2d_2dd_2hd_1d_1dd_header_and_roundtrip() {
    // 2D: 40 × 2 × 16 × 256 (320 KiB data, PC-8801 standard)
    let img_2d = D88Image::new_blank(D88MediaType::TwoD, "PC88-2D-DISK");
    let bytes_2d = img_2d.to_bytes();
    let expected_2d = D88_HEADER_SIZE + 80 * 16 * (D88_SECTOR_HEADER_SIZE + 256);
    assert_eq!(bytes_2d.len(), expected_2d);
    assert_eq!(img_2d.serialized_size(), expected_2d);
    assert_eq!(&bytes_2d[0..12], b"PC88-2D-DISK");
    assert_eq!(bytes_2d[0x1A], 0x00); // writable
    assert_eq!(bytes_2d[0x1B], 0x00); // 2D
    assert_eq!(
        u32::from_le_bytes(bytes_2d[0x1C..0x20].try_into().unwrap()) as usize,
        expected_2d
    );
    // Track 0 starts right after 688-byte header; track 80 is unformatted (0)
    assert_eq!(
        u32::from_le_bytes(bytes_2d[0x20..0x24].try_into().unwrap()) as usize,
        D88_HEADER_SIZE
    );
    assert_eq!(
        u32::from_le_bytes(bytes_2d[0x20 + 80 * 4..0x24 + 80 * 4].try_into().unwrap()),
        0
    );
    // Sector 0 header fields
    let sh = &bytes_2d[D88_HEADER_SIZE..D88_HEADER_SIZE + D88_SECTOR_HEADER_SIZE];
    assert_eq!(&sh[0..4], &[0, 0, 1, 1]); // C=0, H=0, R=1, N=1 (256B)
    assert_eq!(u16::from_le_bytes([sh[4], sh[5]]), 16);
    assert_eq!(sh[6], D88_DENSITY_MFM);
    assert_eq!(sh[7], 0x00);
    assert_eq!(sh[8], sector_status::OK);
    assert_eq!(u16::from_le_bytes([sh[14], sh[15]]), 256);

    assert!(D88Image::looks_like_d88(&bytes_2d));
    let parsed_2d = D88Image::parse(&bytes_2d).unwrap();
    assert_eq!(parsed_2d, img_2d);
    assert_eq!(parsed_2d.to_bytes(), bytes_2d);

    // 2DD: 80 × 2 × 16 × 256 (640 KiB data)
    let img_2dd = D88Image::new_blank(D88MediaType::TwoDd, "DISK-2DD");
    let bytes_2dd = img_2dd.to_bytes();
    assert_eq!(bytes_2dd[0x1B], 0x10);
    assert_eq!(
        bytes_2dd.len(),
        D88_HEADER_SIZE + 160 * 16 * (D88_SECTOR_HEADER_SIZE + 256)
    );
    assert_eq!(D88Image::parse(&bytes_2dd).unwrap(), img_2dd);

    // 2HD (8 × 1024): 77 × 2 × 8 × 1024 (1.25 MiB data)
    let img_2hd = D88Image::new_blank(D88MediaType::TwoHd, "DISK-2HD-1024");
    let bytes_2hd = img_2hd.to_bytes();
    assert_eq!(bytes_2hd[0x1B], 0x20);
    assert_eq!(
        bytes_2hd.len(),
        D88_HEADER_SIZE + 154 * 8 * (D88_SECTOR_HEADER_SIZE + 1024)
    );
    assert_eq!(D88Image::parse(&bytes_2hd).unwrap(), img_2hd);

    // 2HD (15 × 512): 77 × 2 × 15 × 512 (1.2 MiB data)
    let img_2hd_15 = D88Image::new_blank_2hd_15sec("DISK-2HD-512");
    let bytes_2hd_15 = img_2hd_15.to_bytes();
    assert_eq!(bytes_2hd_15[0x1B], 0x20);
    assert_eq!(
        bytes_2hd_15.len(),
        D88_HEADER_SIZE + 154 * 15 * (D88_SECTOR_HEADER_SIZE + 512)
    );
    assert_eq!(D88Image::parse(&bytes_2hd_15).unwrap(), img_2hd_15);

    // 1D (40 × 1 × 16 × 256) & 1DD (80 × 1 × 16 × 256)
    let img_1d = D88Image::new_blank(D88MediaType::OneD, "DISK-1D");
    assert_eq!(img_1d.to_bytes()[0x1B], 0x30);
    assert!(img_1d.active_disk().track(0).unwrap().len() == 16);
    assert!(img_1d.active_disk().track(1).unwrap().is_empty()); // single-sided: odd tracks empty
    assert_eq!(D88Image::parse(&img_1d.to_bytes()).unwrap(), img_1d);

    let img_1dd = D88Image::new_blank(D88MediaType::OneDd, "DISK-1DD");
    assert_eq!(img_1dd.to_bytes()[0x1B], 0x40);
    assert_eq!(D88Image::parse(&img_1dd.to_bytes()).unwrap(), img_1dd);

    // Raw .dsk/.xdf images (including all-zero blank images) MUST NOT be misclassified as .d88!
    assert!(!D88Image::looks_like_d88(&make_patterned_raw(
        GEOM_PC88_2D_320K
    )));
    assert!(!D88Image::looks_like_d88(&vec![0u8; 327_680]));
    assert!(!D88Image::looks_like_d88(&vec![0u8; 1_261_568]));
    assert!(!D88Image::looks_like_d88(&make_patterned_raw(
        DiskGeometry::MSX_720K
    )));
    assert!(!D88Image::looks_like_d88(&make_patterned_raw(
        GEOM_XDF_2HD_1250K
    )));

    // Write-protect flag $1A == 0x10 serialization check
    let mut wp_disk = D88Image::new_blank(D88MediaType::TwoD, "WP-CHECK");
    wp_disk.set_write_protected(true);
    let wp_bytes = wp_disk.to_bytes();
    assert_eq!(wp_bytes[0x1A], D88_WRITE_PROTECT_FLAG);
    assert!(D88Image::parse(&wp_bytes).unwrap().is_write_protected());
}

#[test]
fn d88_multidisk_archive_legacy_header_and_flush_persistence() {
    // Build a 3-disk concatenated .d88 archive (2D + 2DD + 2HD).
    let d0 = D88Disk::new_blank(D88MediaType::TwoD, "GAME-DISK-A");
    let mut d1 = D88Disk::new_blank(D88MediaType::TwoDd, "GAME-DISK-B");
    d1.write_sector_data(0, 0, 0, 1, 1, &[0x42u8; 256], false)
        .unwrap();
    let mut d2 = D88Disk::new_blank(D88MediaType::TwoHd, "SAVE-DISK-C");
    d2.set_write_protected(true);

    let archive = D88Image::from_disks(vec![d0, d1, d2]).unwrap();
    let raw_archive = archive.to_bytes();
    assert!(D88Image::looks_like_d88(&raw_archive));

    let (mut storage, persisted, flush_count) =
        TrackingBlockStorage::new(raw_archive.clone(), true);
    let mut loaded = D88Image::from_storage(&mut storage).unwrap();
    assert_eq!(loaded.disk_count(), 3);
    assert_eq!(loaded.name_str(), "GAME-DISK-A");
    assert_eq!(loaded.media_type(), D88MediaType::TwoD);

    // Select Disk 1, verify payload, mutate a sector, and flush to storage!
    loaded.select_disk(1).unwrap();
    assert_eq!(loaded.name_str(), "GAME-DISK-B");
    let (_, sec) = loaded.find_sector(0, 0, 0, 1, 1).unwrap();
    assert!(sec.data.iter().all(|&b| b == 0x42));

    let new_data = [0x99u8; 256];
    loaded
        .write_sector_data(D88Disk::track_index(2, 1), 2, 1, 5, 1, &new_data, true)
        .unwrap();
    assert!(loaded.is_dirty());
    loaded.flush_to_storage(&mut storage).unwrap();
    assert!(!loaded.is_dirty());
    assert_eq!(*flush_count.lock().unwrap(), 1);

    // Reload from persisted backing and confirm all 3 disks & mutations survived identically!
    let persisted_bytes = persisted.lock().unwrap().clone();
    let mut reloaded = D88Image::parse(&persisted_bytes).unwrap();
    assert_eq!(reloaded.disk_count(), 3);
    reloaded.select_disk(1).unwrap();
    let (_, sec_mod) = reloaded
        .find_sector(D88Disk::track_index(2, 1), 2, 1, 5, 1)
        .unwrap();
    assert_eq!(sec_mod.data.as_slice(), &new_data);
    assert!(sec_mod.is_deleted());

    // Disk 2 is write-protected ($1A == 0x10)
    reloaded.select_disk(2).unwrap();
    assert!(reloaded.is_write_protected());
    assert_eq!(
        reloaded.write_sector_data(0, 0, 0, 1, 3, &[0u8; 1024], false),
        Err(D88Error::WriteProtected)
    );
    assert_eq!(
        reloaded.select_disk(3),
        Err(D88Error::InvalidDiskIndex { index: 3, count: 3 })
    );

    // Legacy 672-byte (160-track) .d88 header parsing test
    let mut legacy = vec![0u8; D88_LEGACY_HEADER_SIZE + D88_SECTOR_HEADER_SIZE + 128];
    legacy[0..6].copy_from_slice(b"LEGACY");
    legacy[0x1B] = D88MediaType::TwoD.to_byte();
    let total = legacy.len() as u32;
    legacy[0x1C..0x20].copy_from_slice(&total.to_le_bytes());
    legacy[0x20..0x24].copy_from_slice(&(D88_LEGACY_HEADER_SIZE as u32).to_le_bytes());
    let s = D88_LEGACY_HEADER_SIZE;
    legacy[s..s + 4].copy_from_slice(&[0, 0, 1, 0]); // C=0, H=0, R=1, N=0 (128B)
    legacy[s + 4..s + 6].copy_from_slice(&1u16.to_le_bytes());
    legacy[s + 14..s + 16].copy_from_slice(&128u16.to_le_bytes());
    legacy[s + 16..s + 16 + 128].fill(0xAB);

    assert!(D88Image::looks_like_d88(&legacy));
    let parsed_legacy = D88Image::parse(&legacy).unwrap();
    assert_eq!(parsed_legacy.name_str(), "LEGACY");
    let (_, lsec) = parsed_legacy.find_sector(0, 0, 0, 1, 0).unwrap();
    assert!(lsec.data.iter().all(|&b| b == 0xAB));

    // Legacy 672-byte 2D `.d88` whose unused trailing track slots 80..159 contain stale
    // extrapolated offsets `>= disk_size` must parse cleanly and expose tracks 0..79.
    let mut legacy_2d = D88Image::new_blank(D88MediaType::TwoD, "LEGACY-2D-OOB").to_bytes();
    // Convert 688-byte header -> 672-byte header by dropping bytes 0x2A0..0x2B0 and shifting offsets -16.
    let mut legacy_672 = Vec::with_capacity(legacy_2d.len() - 16);
    legacy_672.extend_from_slice(&legacy_2d[..D88_LEGACY_HEADER_SIZE]);
    legacy_672.extend_from_slice(&legacy_2d[D88_HEADER_SIZE..]);
    let new_total = legacy_672.len() as u32;
    legacy_672[0x1C..0x20].copy_from_slice(&new_total.to_le_bytes());
    let track_bytes = 16 * (D88_SECTOR_HEADER_SIZE + 256);
    for t in 0..80usize {
        let off = (D88_LEGACY_HEADER_SIZE + t * track_bytes) as u32;
        legacy_672[0x20 + t * 4..0x24 + t * 4].copy_from_slice(&off.to_le_bytes());
    }
    for t in 80..160usize {
        let stale_off = (D88_LEGACY_HEADER_SIZE + t * track_bytes) as u32;
        assert!(stale_off as usize >= legacy_672.len());
        legacy_672[0x20 + t * 4..0x24 + t * 4].copy_from_slice(&stale_off.to_le_bytes());
    }
    assert!(D88Image::looks_like_d88(&legacy_672));
    let parsed_legacy_2d = D88Image::parse(&legacy_672).unwrap();
    assert_eq!(parsed_legacy_2d.name_str(), "LEGACY-2D-OOB");
    assert!(parsed_legacy_2d.find_sector(0, 0, 0, 1, 1).is_some());
    assert!(parsed_legacy_2d.find_sector(79, 39, 1, 16, 1).is_some());
    assert!(parsed_legacy_2d.active_disk().track(80).unwrap().is_empty());

    // Conversely, a corrupt mid-table out-of-range offset followed by valid tracks, or a header
    // with ZERO valid tracks and only out-of-range offsets, must still be rejected.
    let mut mid_oob = legacy_672.clone();
    mid_oob[0x20 + 5 * 4..0x24 + 5 * 4].copy_from_slice(&(new_total + 1024).to_le_bytes());
    assert!(!D88Image::looks_like_d88(&mid_oob));
    assert!(matches!(
        D88Image::parse(&mid_oob),
        Err(D88Error::InvalidTrackOffset { .. })
    ));

    let mut all_oob = vec![0u8; D88_HEADER_SIZE + 256];
    all_oob[0x1B] = D88MediaType::TwoD.to_byte();
    let all_oob_sz = all_oob.len() as u32;
    all_oob[0x1C..0x20].copy_from_slice(&all_oob_sz.to_le_bytes());
    all_oob[0x20..0x24].copy_from_slice(&(all_oob_sz + 64).to_le_bytes());
    assert!(!D88Image::looks_like_d88(&all_oob));
    assert!(matches!(
        D88Image::parse(&all_oob),
        Err(D88Error::InvalidTrackOffset { track: 0, .. })
    ));
    let _ = &mut legacy_2d;

    // Malformed .d88 error cases
    assert!(matches!(
        D88Image::parse(&[0u8; 100]),
        Err(D88Error::TruncatedHeader { .. })
    ));
    let mut bad_media = vec![0u8; D88_HEADER_SIZE];
    bad_media[0x1B] = 0x77;
    bad_media[0x1C..0x20].copy_from_slice(&(D88_HEADER_SIZE as u32).to_le_bytes());
    assert_eq!(
        D88Image::parse(&bad_media),
        Err(D88Error::InvalidMediaType(0x77))
    );
}

#[test]
fn d88_format_track_shrink_zero_pads_fixed_storage_cleanly() {
    let img = D88Image::new_blank(D88MediaType::TwoD, "SHRINK-TEST");
    let initial = img.to_bytes();
    let (mut storage, persisted, _) = TrackingBlockStorage::new(initial, true);

    let mut loaded = D88Image::from_storage(&mut storage).unwrap();
    // Reformat Track 0 from 16×256B down to 4×256B (shrinks serialized .d88 size!)
    let ids = [(0, 0, 1, 1), (0, 0, 2, 1), (0, 0, 3, 1), (0, 0, 4, 1)];
    loaded
        .format_track_from_ids(0, &ids, D88_DENSITY_MFM, 0xCC)
        .unwrap();
    loaded.flush_to_storage(&mut storage).unwrap();

    // Reloading from fixed-capacity storage must cleanly ignore zero-padded tail!
    let persisted_buf = persisted.lock().unwrap().clone();
    assert!(D88Image::looks_like_d88(&persisted_buf));
    let reloaded = D88Image::parse(&persisted_buf).unwrap();
    assert_eq!(reloaded.disk_count(), 1);
    assert_eq!(reloaded.active_disk().track(0).unwrap().len(), 4);
    let (_, s4) = reloaded.find_sector(0, 0, 0, 4, 1).unwrap();
    assert!(s4.data.iter().all(|&b| b == 0xCC));
}

// ============================================================================
// 2. NEC uPD765A Drive Auto-Detect, Reset, Sense, Overlapping Seeks & Recalibrate
// ============================================================================

#[test]
fn upd765_4drive_autodetect_reset_specify_sense_seek_and_77step_recalibrate() {
    let d88_2d = make_patterned_d88(D88MediaType::TwoD, "DRV0-2D");
    let mut d88_2dd = make_patterned_d88(D88MediaType::TwoDd, "DRV1-2DD");
    d88_2dd.set_write_protected(true);
    let raw_xdf = make_patterned_raw(GEOM_XDF_2HD_1250K);
    let raw_pc88 = make_patterned_raw(GEOM_PC88_2D_320K);

    let mut fdc = Upd765::new();
    assert_eq!(
        fdc.mount_disk(
            0,
            Box::new(MemoryBlockStorage::new_writable(d88_2d.to_bytes()))
        )
        .unwrap(),
        Upd765MediaKind::D88(D88MediaType::TwoD)
    );
    assert_eq!(
        fdc.mount_disk(
            1,
            Box::new(MemoryBlockStorage::new_writable(d88_2dd.to_bytes()))
        )
        .unwrap(),
        Upd765MediaKind::D88(D88MediaType::TwoDd)
    );
    assert_eq!(
        fdc.mount_disk(2, Box::new(MemoryBlockStorage::new_writable(raw_xdf)))
            .unwrap(),
        Upd765MediaKind::Raw(GEOM_XDF_2HD_1250K)
    );
    assert_eq!(
        fdc.mount_disk(3, Box::new(MemoryBlockStorage::new_read_only(raw_pc88)))
            .unwrap(),
        Upd765MediaKind::Raw(GEOM_PC88_2D_320K)
    );
    assert_eq!(
        fdc.mount_disk(4, Box::new(MemoryBlockStorage::new_zeroed(512, false))),
        Err(Upd765Error::InvalidDrive(4))
    );

    // Hardware reset queues 4 ready-change interrupts (0xC0..=0xC3)
    fdc.hardware_reset();
    assert!(fdc.irq_pending());
    for u in 0u8..4 {
        send_cmd(&mut fdc, &[0x08]);
        assert_eq!(read_result(&mut fdc, 2), vec![st0::IC_READY_CHANGE | u, 0]);
    }
    assert!(!fdc.irq_pending());

    // 5th Sense Interrupt Status and unknown command both yield [0x80] with no IRQ
    send_cmd(&mut fdc, &[0x08]);
    assert_eq!(read_result(&mut fdc, 1), vec![st0::IC_INVALID]);
    assert!(!fdc.irq_pending());
    send_cmd(&mut fdc, &[0x1F]);
    assert_eq!(read_result(&mut fdc, 1), vec![st0::IC_INVALID]);
    assert!(!fdc.irq_pending());

    // Turn on motors 0..3 via bitmask and verify spin-up
    fdc.set_motors(0x0F);
    assert!(matches!(
        fdc.motor_state(0),
        Some(MotorState::SpinningUp(_))
    ));
    fdc.step_us(10_000);
    assert!(matches!(fdc.motor_state(0), Some(MotorState::Running(_))));

    // Sense Drive Status (0x04) across all 4 drives
    send_cmd(&mut fdc, &[0x04, 0x00]); // Drive 0 (2D writable)
    assert_eq!(read_result(&mut fdc, 1)[0], st3::RY | st3::T0 | st3::TS);
    send_cmd(&mut fdc, &[0x04, 0x05]); // Drive 1, Head 1 (.d88 WP flag $1A=0x10!)
    assert_eq!(
        read_result(&mut fdc, 1)[0],
        st3::WP | st3::RY | st3::T0 | st3::TS | st3::HD | 1
    );
    send_cmd(&mut fdc, &[0x04, 0x02]); // Drive 2 (raw XDF writable)
    assert_eq!(read_result(&mut fdc, 1)[0], st3::RY | st3::T0 | st3::TS | 2);
    send_cmd(&mut fdc, &[0x04, 0x03]); // Drive 3 (raw read-only)
    assert_eq!(
        read_result(&mut fdc, 1)[0],
        st3::WP | st3::RY | st3::T0 | st3::TS | 3
    );

    // Specify SRT=15 (fastest), HUT=15, HLT=1, ND=1 (Non-DMA)
    send_cmd(&mut fdc, &[0x03, 0xFF, 0x03]);
    assert!(fdc.is_non_dma());

    // Overlapping Seeks on Drive 0 (track 5), Drive 1 (track 79), Drive 2 (track 12)
    send_cmd(&mut fdc, &[0x0F, 0x00, 5]);
    send_cmd(&mut fdc, &[0x0F, 0x01, 79]);
    send_cmd(&mut fdc, &[0x0F, 0x02, 12]);
    assert_eq!(
        fdc.read_msr() & (msr::D0_BUSY | msr::D1_BUSY | msr::D2_BUSY),
        msr::D0_BUSY | msr::D1_BUSY | msr::D2_BUSY
    );

    // Collect all 3 seek completions via Sense Interrupt Status
    let mut completed = Vec::new();
    for _ in 0..3 {
        wait_irq(&mut fdc);
        send_cmd(&mut fdc, &[0x08]);
        let r = read_result(&mut fdc, 2);
        completed.push((r[0], r[1]));
    }
    assert!(completed.contains(&(st0::SE, 5)));
    assert!(completed.contains(&(st0::SE | 1, 79)));
    assert!(completed.contains(&(st0::SE | 2, 12)));
    assert_eq!(fdc.physical_track(0), Some(5));
    assert_eq!(fdc.physical_track(1), Some(79));
    assert_eq!(fdc.physical_track(2), Some(12));

    // Authentic 77-step Recalibrate limit on Drive 1 from Track 79:
    // 1st Recalibrate stops at Track 2 with EC (Equipment Check); 2nd reaches Track 00!
    send_cmd(&mut fdc, &[0x07, 0x01]);
    wait_irq(&mut fdc);
    send_cmd(&mut fdc, &[0x08]);
    assert_eq!(
        read_result(&mut fdc, 2),
        vec![st0::IC_ABNORMAL | st0::SE | st0::EC | 1, 0]
    );
    assert_eq!(fdc.physical_track(1), Some(2));

    send_cmd(&mut fdc, &[0x07, 0x01]);
    wait_irq(&mut fdc);
    send_cmd(&mut fdc, &[0x08]);
    assert_eq!(read_result(&mut fdc, 2), vec![st0::SE | 1, 0]);
    assert_eq!(fdc.physical_track(1), Some(0));

    // PC-8801 2-drive configuration: Drives 2 & 3 physically absent -> NR + EC on Recalibrate
    let mut pc88_fdc = Upd765::with_config(UPD765_DEFAULT_CLOCK_HZ, 2);
    send_cmd(&mut pc88_fdc, &[0x07, 0x02]);
    wait_irq(&mut pc88_fdc);
    send_cmd(&mut pc88_fdc, &[0x08]);
    assert_eq!(
        read_result(&mut pc88_fdc, 2),
        vec![st0::IC_ABNORMAL | st0::SE | st0::EC | st0::NR | 2, 0]
    );
}

// ============================================================================
// 3. Non-DMA Mode (PC-8801 Sub-CPU Style: EXM + Per-Byte IRQ) & .d88 R/W/Flush
// ============================================================================

#[test]
fn upd765_non_dma_d88_read_write_multitrack_deleted_tc_and_flush() {
    let img = make_patterned_d88(D88MediaType::TwoD, "PC88-RW");
    let expected_s3 = img
        .find_sector(D88Disk::track_index(4, 0), 4, 0, 3, 1)
        .unwrap()
        .1
        .data
        .clone();
    let expected_s16 = img
        .find_sector(D88Disk::track_index(4, 0), 4, 0, 16, 1)
        .unwrap()
        .1
        .data
        .clone();
    let expected_h1_s1 = img
        .find_sector(D88Disk::track_index(4, 1), 4, 1, 1, 1)
        .unwrap()
        .1
        .data
        .clone();

    let (storage, persisted, flush_count) = TrackingBlockStorage::new(img.to_bytes(), true);
    let mut fdc = Upd765::with_config(UPD765_DEFAULT_CLOCK_HZ, 2);
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_disk(0, Box::new(storage)).unwrap();
    fdc.set_motor(0, true);

    // Specify ND=1 (Non-DMA mode)
    send_cmd(&mut fdc, &[0x03, 0xDF, 0x03]);
    seek_and_sense(&mut fdc, 0, 0, 4);

    // 1. Single-sector Read Data (0x46: MFM) of (C=4, H=0, R=3, N=1, EOT=16) with TC after 256B
    send_cmd(&mut fdc, &[0x46, 0x00, 4, 0, 3, 1, 16, 0x0E, 0xFF]);
    let (sec3, res, byte_irqs) = non_dma_read(&mut fdc, Some(256));
    assert_eq!(byte_irqs, 256, "ND=1 must fire 1 IRQ per transferred byte");
    assert_eq!(sec3, expected_s3);
    assert_eq!(res, vec![st0::IC_NORMAL, 0x00, 0x00, 4, 0, 4, 1]);

    // 2. Multi-Track Read Data (0xC6: MT=1, MFM=1) from (C=4, H=0, R=16, EOT=16) with TC after 2 sectors:
    //    reads Side 0 Sector 16, switches to Side 1 Sector 1, terminates cleanly!
    send_cmd(&mut fdc, &[0xC6, 0x00, 4, 0, 16, 1, 16, 0x0E, 0xFF]);
    let (mt_data, res, byte_irqs) = non_dma_read(&mut fdc, Some(512));
    assert_eq!(byte_irqs, 512);
    assert_eq!(&mt_data[..256], expected_s16.as_slice());
    assert_eq!(&mt_data[256..512], expected_h1_s1.as_slice());
    assert_eq!(res, vec![st0::IC_NORMAL | st0::HD, 0x00, 0x00, 4, 1, 2, 1]);

    // 3. End of Cylinder (EN) when no TC is pulsed past EOT
    send_cmd(&mut fdc, &[0x46, 0x00, 4, 0, 16, 1, 16, 0x0E, 0xFF]);
    let (sec16, res, _) = non_dma_read(&mut fdc, None);
    assert_eq!(sec16, expected_s16);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::EN);

    // 4. Write Data (0x45) with mid-sector TC after 100 bytes -> pads remaining 156 bytes with 0x00!
    let partial_write: Vec<u8> = (0u8..100).map(|i| i.wrapping_mul(3) ^ 0x5A).collect();
    send_cmd(&mut fdc, &[0x45, 0x00, 4, 0, 5, 1, 16, 0x0E, 0xFF]);
    let (res, byte_irqs) = non_dma_write(&mut fdc, &partial_write, Some(100));
    assert_eq!(byte_irqs, 100);
    assert_eq!(res, vec![st0::IC_NORMAL, 0x00, 0x00, 4, 0, 6, 1]);
    assert!(fdc.is_dirty());
    assert!(fdc.is_drive_dirty(0));

    // Read back Sector 5: bytes 0..100 match, bytes 100..256 are 0x00!
    send_cmd(&mut fdc, &[0x46, 0x00, 4, 0, 5, 1, 16, 0x0E, 0xFF]);
    let (rb, res, _) = non_dma_read(&mut fdc, Some(256));
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(&rb[..100], partial_write.as_slice());
    assert!(rb[100..256].iter().all(|&b| b == 0x00));

    // 5. Write Deleted Data (0x49) to Sector 6, test Read Data SK=0 (CM+stop), SK=1 (skip), Read Deleted (0x4C)
    let del_bytes = vec![0xD5u8; 256];
    send_cmd(&mut fdc, &[0x49, 0x00, 4, 0, 6, 1, 16, 0x0E, 0xFF]);
    let (res, _) = non_dma_write(&mut fdc, &del_bytes, Some(256));
    assert_eq!(res[0], st0::IC_NORMAL);

    // Read Data SK=0 hits Deleted DAM -> reads Sector 6, sets ST2.CM, stops automatically!
    send_cmd(&mut fdc, &[0x46, 0x00, 4, 0, 6, 1, 16, 0x0E, 0xFF]);
    let (got_del, res, _) = non_dma_read(&mut fdc, None);
    assert_eq!(got_del, del_bytes);
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(res[2], st2::CM);

    // Read Data SK=1 (0x66) skips Deleted Sector 6 and reads normal Sector 7!
    let expected_s7 = fdc
        .d88_image(0)
        .unwrap()
        .find_sector(D88Disk::track_index(4, 0), 4, 0, 7, 1)
        .unwrap()
        .1
        .data
        .clone();
    send_cmd(&mut fdc, &[0x66, 0x00, 4, 0, 6, 1, 16, 0x0E, 0xFF]);
    let (got_s7, res, _) = non_dma_read(&mut fdc, Some(256));
    assert_eq!(got_s7, expected_s7);
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(res[2], st2::CM);

    // Read Deleted Data (0x4C) reads Sector 6 cleanly with ST2 == 0!
    send_cmd(&mut fdc, &[0x4C, 0x00, 4, 0, 6, 1, 16, 0x0E, 0xFF]);
    let (got_del2, res, _) = non_dma_read(&mut fdc, Some(256));
    assert_eq!(got_del2, del_bytes);
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(res[2], 0x00);

    // 6. Flush persists exact modified .d88 binary back to BlockStorage!
    assert_eq!(*flush_count.lock().unwrap(), 0);
    fdc.flush().unwrap();
    assert!(!fdc.is_dirty());
    assert_eq!(*flush_count.lock().unwrap(), 1);
    let reparsed = D88Image::parse(&persisted.lock().unwrap()).unwrap();
    let (_, p5) = reparsed
        .find_sector(D88Disk::track_index(4, 0), 4, 0, 5, 1)
        .unwrap();
    assert_eq!(&p5.data[..100], partial_write.as_slice());
    let (_, p6) = reparsed
        .find_sector(D88Disk::track_index(4, 0), 4, 0, 6, 1)
        .unwrap();
    assert!(p6.is_deleted());
    assert_eq!(p6.data, del_bytes);

    // 7. Write-protect check -> ST1.NW
    fdc.set_write_protected(0, true);
    send_cmd(&mut fdc, &[0x45, 0x00, 4, 0, 1, 1, 16, 0x0E, 0xFF]);
    let res = read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::NW);
}

// ============================================================================
// 4. DMA Mode (X68000 / PC-9801 Style: DRQ + dma_read/write + Format + Overrun)
// ============================================================================

#[test]
fn upd765_dma_mode_xdf_2hd_and_d88_format_track_and_overrun() {
    let raw_xdf = make_patterned_raw(GEOM_XDF_2HD_1250K);
    let (xdf_storage, xdf_persisted, xdf_flushes) =
        TrackingBlockStorage::new(raw_xdf.clone(), true);

    let d88_2hd = D88Image::new_blank(D88MediaType::TwoHd, "X68K-2HD");
    let (d88_storage, d88_persisted, _) = TrackingBlockStorage::new(d88_2hd.to_bytes(), true);

    let mut fdc = Upd765::new();
    fdc.set_motor_spinup_cycles(0);
    assert_eq!(
        fdc.mount_disk(0, Box::new(xdf_storage)).unwrap(),
        Upd765MediaKind::Raw(GEOM_XDF_2HD_1250K)
    );
    assert_eq!(
        fdc.mount_disk(1, Box::new(d88_storage)).unwrap(),
        Upd765MediaKind::D88(D88MediaType::TwoHd)
    );
    fdc.set_motors(0x03);

    // Specify ND=0 (DMA mode)
    send_cmd(&mut fdc, &[0x03, 0xDF, 0x02]);
    assert!(!fdc.is_non_dma());

    // Seek Drive 0 (raw 2HD .xdf) to Cylinder 10
    seek_and_sense(&mut fdc, 0, 1, 10);

    // DMA Read 2×1024-byte sectors (C=10, H=1, R=3..=4, N=3) with TC after 2048 bytes
    send_cmd(&mut fdc, &[0x46, 0x04, 10, 1, 3, 3, 8, 0x35, 0xFF]);
    let (data, res) = dma_read(&mut fdc, Some(2048));
    assert_eq!(res, vec![st0::IC_NORMAL | st0::HD, 0, 0, 10, 1, 5, 3]);
    let off3 = GEOM_XDF_2HD_1250K.chs_to_offset(10, 1, 3).unwrap() as usize;
    assert_eq!(data.as_slice(), &raw_xdf[off3..off3 + 2048]);

    // DMA Write 1024-byte sector (C=10, H=1, R=6, N=3) to raw .xdf and verify flush persistence
    let write_1k: Vec<u8> = (0usize..1024)
        .map(|i| ((i * 13) ^ (i >> 2) ^ 0x7E) as u8)
        .collect();
    send_cmd(&mut fdc, &[0x45, 0x04, 10, 1, 6, 3, 8, 0x35, 0xFF]);
    let res = dma_write(&mut fdc, &write_1k, Some(1024));
    assert_eq!(res[0], st0::IC_NORMAL | st0::HD);
    assert!(fdc.is_drive_dirty(0));
    fdc.flush_drive(0).unwrap();
    assert_eq!(*xdf_flushes.lock().unwrap(), 1);
    let off6 = GEOM_XDF_2HD_1250K.chs_to_offset(10, 1, 6).unwrap() as usize;
    assert_eq!(
        &xdf_persisted.lock().unwrap()[off6..off6 + 1024],
        write_1k.as_slice()
    );

    // DMA Format Track (0x4D) on Drive 1 (.d88 2HD), Cylinder 3, Side 0:
    // Format with 4×512B sectors (N=2) in interleaved order R=[1, 3, 2, 4] filled with 0xA5!
    seek_and_sense(&mut fdc, 1, 0, 3);
    send_cmd(&mut fdc, &[0x4D, 0x01, 2, 4, 0x54, 0xA5]);
    let fmt_ids = [
        3, 0, 1, 2, // sector 0: R=1, N=2
        3, 0, 3, 2, // sector 1: R=3, N=2
        3, 0, 2, 2, // sector 2: R=2, N=2
        3, 0, 4, 2, // sector 3: R=4, N=2
    ];
    let res = dma_write(&mut fdc, &fmt_ids, None);
    assert_eq!(res[0], st0::IC_NORMAL | 1);
    assert_eq!(res[1], 0x00);

    // Read ID (0x4A) cycles through the exact interleaved order [1, 3, 2, 4, 1]!
    let mut seen_r = Vec::new();
    for _ in 0..5 {
        send_cmd(&mut fdc, &[0x4A, 0x01]);
        let r = read_result(&mut fdc, 7);
        assert_eq!(r[0], st0::IC_NORMAL | 1);
        assert_eq!((r[3], r[4], r[6]), (3, 0, 2));
        seen_r.push(r[5]);
    }
    assert_eq!(seen_r, vec![1, 3, 2, 4, 1]);

    // DMA Read back formatted Sector 3 (512 bytes of 0xA5)
    send_cmd(&mut fdc, &[0x46, 0x01, 3, 0, 3, 2, 4, 0x1B, 0xFF]);
    let (fmt_sec, res) = dma_read(&mut fdc, Some(512));
    assert_eq!(res[0], st0::IC_NORMAL | 1);
    assert_eq!(fmt_sec.len(), 512);
    assert!(fmt_sec.iter().all(|&b| b == 0xA5));

    // Flush Drive 1 .d88 and verify persisted format
    fdc.flush_drive(1).unwrap();
    let p_d88 = D88Image::parse(&d88_persisted.lock().unwrap()).unwrap();
    assert_eq!(
        p_d88
            .active_disk()
            .track(D88Disk::track_index(3, 0))
            .unwrap()
            .len(),
        4
    );

    // DMA Overrun test: start DMA read and stall without calling dma_read_byte()
    send_cmd(&mut fdc, &[0x46, 0x04, 10, 1, 1, 3, 8, 0x35, 0xFF]);
    assert!(fdc.drq_pending());
    fdc.step_cycles(10_000);
    assert!(!fdc.drq_pending());
    let res = read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL | st0::HD);
    assert_eq!(res[1], st1::OR);
}

// ============================================================================
// 5. Copy-Protected `.d88` Features, Read ID, Read Diagnostic & Scan Commands
// ============================================================================

#[test]
fn upd765_copy_protection_mixed_sizes_fm_mfm_crc_and_read_diagnostic() {
    let mut disk = D88Disk::new_unformatted(D88MediaType::TwoD, "COPY-PROT");
    let t0 = D88Disk::track_index(0, 0);

    // Track 0 has:
    //  0: Normal MFM sector (C=0, H=0, R=10, N=1, 256B)
    //  1: Copy-protected non-standard C=99 sector (C=99, H=0, R=2, N=0, 128B)
    //  2: FM single-density sector (C=0, H=0, R=1, N=0, 128B, density=0x40)
    //  3: MFM sector with Data CRC error (C=0, H=0, R=3, N=1, status=0xB0)
    //  4: MFM sector with Missing DAM (C=0, H=0, R=4, N=1, status=0xF0)
    let mut s0 = D88Sector::new_formatted(0, 0, 10, 1, D88_DENSITY_MFM, 0x11);
    s0.data[0] = 0xAA;
    let mut s1 = D88Sector::new_formatted(99, 0, 2, 0, D88_DENSITY_MFM, 0x22);
    s1.data[0] = 0xBB;
    let mut s2 = D88Sector::new_formatted(0, 0, 1, 0, D88_DENSITY_FM, 0x33);
    s2.data[0] = 0xCC;
    let mut s3 = D88Sector::new_formatted(0, 0, 3, 1, D88_DENSITY_MFM, 0x44);
    s3.status = sector_status::DATA_CRC_ERROR;
    let mut s4 = D88Sector::new_formatted(0, 0, 4, 1, D88_DENSITY_MFM, 0x55);
    s4.status = sector_status::MISSING_DAM;

    disk.format_track(t0, vec![s0, s1, s2, s3, s4]).unwrap();

    // Track 2 (Cyl 1, Head 0) has Bad Cylinder ID 0xFF for ST2.BC test
    let t2 = D88Disk::track_index(1, 0);
    disk.format_track(
        t2,
        vec![D88Sector::new_formatted(
            0xFF,
            0,
            1,
            1,
            D88_DENSITY_MFM,
            0x00,
        )],
    )
    .unwrap();

    let img = D88Image::from_disks(vec![disk]).unwrap();
    let mut fdc = Upd765::new();
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_d88(0, img, None).unwrap();
    fdc.set_motor(0, true);
    send_cmd(&mut fdc, &[0x03, 0xFF, 0x03]); // Non-DMA

    // Read ID with MF=1 (MFM) skips the FM sector and cycles MFM IDs: R=10, R=2(C=99), R=3, R=4!
    let mut mfm_ids = Vec::new();
    for _ in 0..4 {
        send_cmd(&mut fdc, &[0x4A, 0x00]);
        let r = read_result(&mut fdc, 7);
        assert_eq!(r[0], st0::IC_NORMAL);
        mfm_ids.push((r[3], r[5], r[6]));
    }
    assert_eq!(mfm_ids, vec![(0, 10, 1), (99, 2, 0), (0, 3, 1), (0, 4, 1)]);

    // Read ID with MF=0 (FM) finds ONLY the FM sector (C=0, R=1, N=0)!
    send_cmd(&mut fdc, &[0x0A, 0x00]);
    let fm_id = read_result(&mut fdc, 7);
    assert_eq!(fm_id, vec![st0::IC_NORMAL, 0, 0, 0, 0, 1, 0]);

    // Read FM sector with MF=0 (0x06) and N=0, DTL=64 -> transfers exactly 64 bytes!
    send_cmd(&mut fdc, &[0x06, 0x00, 0, 0, 1, 0, 1, 0x07, 64]);
    let (fm_data, res, _) = non_dma_read(&mut fdc, Some(64));
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(fm_data.len(), 64);
    assert_eq!(fm_data[0], 0xCC);
    assert_eq!(fm_data[63], 0x33);

    // Read copy-protected non-standard C=99 sector on physical Track 0!
    send_cmd(&mut fdc, &[0x46, 0x00, 99, 0, 2, 0, 2, 0x0E, 128]);
    let (cp_data, res, _) = non_dma_read(&mut fdc, Some(128));
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(cp_data[0], 0xBB);

    // Read sector with Data CRC error (0xB0): transfers all 256 bytes, then reports DE + DD!
    send_cmd(&mut fdc, &[0x46, 0x00, 0, 0, 3, 1, 16, 0x0E, 0xFF]);
    let (crc_data, res, _) = non_dma_read(&mut fdc, None);
    assert_eq!(crc_data.len(), 256);
    assert!(crc_data.iter().all(|&b| b == 0x44));
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::DE);
    assert_eq!(res[2], st2::DD);

    // Read sector with Missing DAM (0xF0): fails immediately with MA + MD!
    send_cmd(&mut fdc, &[0x46, 0x00, 0, 0, 4, 1, 16, 0x0E, 0xFF]);
    let res = read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::MA);
    assert_eq!(res[2], st2::MD);

    // Read Diagnostic (0x42: MFM) reads physical sectors 0 and 1 in order (s0 then s1)
    // Specifying (C=99, H=0, R=2, N=0, EOT=2): s1 matches -> ND cleared!
    send_cmd(&mut fdc, &[0x42, 0x00, 99, 0, 2, 0, 2, 0x0E, 128]);
    let (diag_bytes, res, _) = non_dma_read(&mut fdc, None);
    assert_eq!(diag_bytes.len(), 256); // 2 sectors × 128B (cmd N=0, DTL=128)
    assert_eq!(diag_bytes[0], 0xAA); // from physical sector 0
    assert_eq!(diag_bytes[128], 0xBB); // from physical sector 1
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(
        res[1] & st1::ND,
        0,
        "matching ID during Read Diagnostic clears ND"
    );

    // Read Diagnostic with non-existent ID sets ST1.ND while still reading all EOT sectors!
    send_cmd(&mut fdc, &[0x42, 0x00, 77, 0, 77, 1, 1, 0x0E, 0xFF]);
    let (diag2, res, _) = non_dma_read(&mut fdc, None);
    assert_eq!(diag2.len(), 256);
    assert_eq!(diag2[0], 0xAA);
    assert_ne!(res[1] & st1::ND, 0, "unmatched ID leaves ST1.ND set");

    // Seek to Cylinder 1 (which has C=0xFF) and request C=1 -> ST1.ND + ST2.WC + ST2.BC!
    seek_and_sense(&mut fdc, 0, 0, 1);
    send_cmd(&mut fdc, &[0x46, 0x00, 1, 0, 1, 1, 1, 0x0E, 0xFF]);
    let res = read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::ND);
    assert_eq!(res[2], st2::WC | st2::BC);

    // Unformatted Track (Cyl 2) -> ST1.MA on Read ID
    seek_and_sense(&mut fdc, 0, 0, 2);
    send_cmd(&mut fdc, &[0x4A, 0x00]);
    let res = read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::MA);

    // Physical Head 1 sector carrying spoofed ID field H=0 (common PC-88 copy protection)
    // and motor OFF -> NR, motor SpinningUp -> transparently waits and succeeds!
    let mut hd_disk = D88Disk::new_unformatted(D88MediaType::TwoD, "SPOOF-HD");
    let t0_s1 = D88Disk::track_index(0, 1);
    hd_disk
        .format_track(
            t0_s1,
            vec![D88Sector::new_formatted(0, 0, 7, 1, D88_DENSITY_MFM, 0x6E)],
        )
        .unwrap();
    let mut fdc2 = Upd765::with_config(UPD765_DEFAULT_CLOCK_HZ, 2);
    fdc2.mount_d88(0, D88Image::from_disks(vec![hd_disk]).unwrap(), None)
        .unwrap();
    send_cmd(&mut fdc2, &[0x03, 0xFF, 0x03]); // Non-DMA

    // Motor OFF -> immediate Not Ready (NR)
    send_cmd(&mut fdc2, &[0x46, 0x04, 0, 0, 7, 1, 7, 0x0E, 0xFF]);
    let res = read_result(&mut fdc2, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL | st0::NR | st0::HD);

    // Motor ON (still spinning up!) -> Read Data waits for spin-up and reads spoofed H=0 on Side 1!
    fdc2.set_motor(0, true);
    assert!(matches!(
        fdc2.motor_state(0),
        Some(MotorState::SpinningUp(_))
    ));
    send_cmd(&mut fdc2, &[0x46, 0x04, 0, 0, 7, 1, 7, 0x0E, 0xFF]);
    let (spoof_data, res, _) = non_dma_read(&mut fdc2, Some(256));
    assert_eq!(res[0], st0::IC_NORMAL | st0::HD);
    assert!(spoof_data.iter().all(|&b| b == 0x6E));
    assert!(matches!(fdc2.motor_state(0), Some(MotorState::Running(_))));
}

#[test]
fn upd765_scan_equal_low_or_equal_high_or_equal_with_wildcards_and_stp() {
    let mut img = D88Image::new_blank(D88MediaType::TwoD, "SCAN-TEST");
    let t0 = D88Disk::track_index(0, 0);
    // Populate Sectors 1..=6 with values 0x10, 0x20, 0x30, 0x40, 0x50, 0x60
    for r in 1u8..=6 {
        let mut data = vec![r * 0x10; 256];
        data[255] = r; // distinct last byte to verify wildcard 0xFF
        img.write_sector_data(t0, 0, 0, r, 1, &data, false).unwrap();
    }

    let mut fdc = Upd765::new();
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_d88(0, img, None).unwrap();
    fdc.set_motor(0, true);
    send_cmd(&mut fdc, &[0x03, 0xFF, 0x02]); // DMA mode

    // 1. Scan Equal (0x51: MFM) starting at R=1, EOT=6, STP=2 (checks R=1, 3, 5)
    //    Target matches Sector 5 (0x50 repeated, byte 255 = wildcard 0xFF)!
    let mut pat_s5 = vec![0x50u8; 256];
    pat_s5[255] = 0xFF; // wildcard matches any byte!
    let mut stream = Vec::new();
    for _ in 0..3 {
        stream.extend_from_slice(&pat_s5);
    }
    send_cmd(&mut fdc, &[0x51, 0x00, 0, 0, 1, 1, 6, 0x0E, 2]);
    let res = dma_write(&mut fdc, &stream, None);
    assert_eq!(res, vec![st0::IC_NORMAL, 0x00, st2::SH, 0, 0, 5, 1]);

    // 2. Scan Low or Equal (0x59: Disk <= Host) starting at R=3 (0x30) with Host=0x40:
    //    Sector 3 (0x30 < 0x40) satisfies immediately -> SH=0, SN=0, R=3!
    let pat_40 = vec![0x40u8; 256];
    send_cmd(&mut fdc, &[0x59, 0x00, 0, 0, 3, 1, 6, 0x0E, 1]);
    let res = dma_write(&mut fdc, &pat_40, None);
    assert_eq!(res, vec![st0::IC_NORMAL, 0x00, 0x00, 0, 0, 3, 1]);

    // 3. Scan High or Equal (0x5D: Disk >= Host) starting at R=1 (0x10) with Host=0x35:
    //    R=1 (0x10), R=2 (0x20), R=3 (0x30) fail; R=4 (0x40 > 0x35) satisfies -> SH=0, SN=0, R=4!
    let pat_35 = vec![0x35u8; 256];
    let mut stream4 = Vec::new();
    for _ in 0..4 {
        stream4.extend_from_slice(&pat_35);
    }
    send_cmd(&mut fdc, &[0x5D, 0x00, 0, 0, 1, 1, 6, 0x0E, 1]);
    let res = dma_write(&mut fdc, &stream4, None);
    assert_eq!(res, vec![st0::IC_NORMAL, 0x00, 0x00, 0, 0, 4, 1]);

    // 4. Scan Equal with NO match across R=1..=2 -> ST0=IC_ABNORMAL, ST1=EN, ST2=SN!
    let pat_nomatch = vec![0x99u8; 512];
    send_cmd(&mut fdc, &[0x51, 0x00, 0, 0, 1, 1, 2, 0x0E, 1]);
    let res = dma_write(&mut fdc, &pat_nomatch, None);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::EN);
    assert_eq!(res[2], st2::SN);
}

// ============================================================================
// 6. SaveState Round-Trip Determinism & Multi-Disk Hot-Swap Tests
// ============================================================================

#[test]
fn upd765_savestate_mid_transfer_determinism_and_compactness() {
    // Build a 2-disk .d88 archive, select Disk 1, seek to Cyl 6, start Non-DMA Read Data,
    // pause mid-sector after 111 bytes, snapshot via postcard, restore, and verify bit-exact match!
    let d0 = D88Disk::new_blank(D88MediaType::TwoD, "ARCHIVE-D0");
    let d1 = make_patterned_d88(D88MediaType::TwoD, "ARCHIVE-D1")
        .active_disk()
        .clone();
    let expected_s4 = d1
        .find_sector(D88Disk::track_index(6, 1), 6, 1, 4, 1)
        .unwrap()
        .1
        .data
        .clone();
    let archive_bytes = D88Image::from_disks(vec![d0, d1]).unwrap().to_bytes();

    let mut fdc_a = Upd765::with_config(UPD765_DEFAULT_CLOCK_HZ, 2);
    fdc_a.set_motor_spinup_cycles(0);
    fdc_a
        .mount_disk(
            0,
            Box::new(MemoryBlockStorage::new_writable(archive_bytes.clone())),
        )
        .unwrap();
    assert_eq!(fdc_a.d88_disk_count(0), Some(2));
    fdc_a.select_d88_disk(0, 1).unwrap();
    fdc_a.set_motor(0, true);
    send_cmd(&mut fdc_a, &[0x03, 0xFF, 0x03]); // Non-DMA
    seek_and_sense(&mut fdc_a, 0, 1, 6);

    // Start Read Data (C=6, H=1, R=4, N=1, EOT=16) and read first 111 bytes only
    send_cmd(&mut fdc_a, &[0x46, 0x04, 6, 1, 4, 1, 16, 0x0E, 0xFF]);
    let mut first_111 = Vec::with_capacity(111);
    while first_111.len() < 111 {
        let m = fdc_a.read_msr();
        if (m & (msr::RQM | msr::EXM)) == (msr::RQM | msr::EXM) {
            first_111.push(fdc_a.read_data());
        } else {
            fdc_a.step_cycles(40);
        }
    }

    let snap = fdc_a.save_snapshot();
    let encoded = postcard::to_allocvec(&snap).unwrap();
    assert!(
        encoded.len() < 2048,
        "Upd765Snapshot must NOT embed raw disk image bytes (got {} bytes)",
        encoded.len()
    );
    let decoded: Upd765Snapshot = postcard::from_bytes(&encoded).unwrap();
    assert_eq!(snap, decoded);

    // Restore into a fresh controller mounting the same multi-disk archive (initially at Disk 0!)
    let mut fdc_b = Upd765::new();
    fdc_b
        .mount_disk(0, Box::new(MemoryBlockStorage::new_writable(archive_bytes)))
        .unwrap();
    fdc_b.load_snapshot(&decoded).unwrap();
    assert_eq!(
        fdc_b.d88_image(0).unwrap().selected_disk_index(),
        1,
        "snapshot must restore active multi-disk selection"
    );

    // Finish reading remaining 145 bytes with TC on BOTH controllers and compare bit-for-bit!
    let (rem_a, res_a, _) = non_dma_read(&mut fdc_a, Some(145));
    let (rem_b, res_b, _) = non_dma_read(&mut fdc_b, Some(145));
    assert_eq!(rem_a, rem_b);
    assert_eq!(res_a, res_b);
    assert_eq!(res_b, vec![st0::IC_NORMAL | st0::HD, 0, 0, 6, 1, 5, 1]);
    assert_eq!(fdc_a.save_snapshot(), fdc_b.save_snapshot());

    let mut full = first_111;
    full.extend_from_slice(&rem_b);
    assert_eq!(full, expected_s4);

    // Hot-swap eject test: mutate, eject -> automatically flushes backing storage!
    let d88_bytes = make_patterned_d88(D88MediaType::TwoD, "EJECT-FLUSH").to_bytes();
    let (storage, persisted, flushes) = TrackingBlockStorage::new(d88_bytes, true);
    fdc_b.mount_disk(1, Box::new(storage)).unwrap();
    fdc_b.set_motor(1, true);
    send_cmd(&mut fdc_b, &[0x45, 0x01, 0, 0, 1, 1, 1, 0x0E, 0xFF]);
    let (wres, _) = non_dma_write(&mut fdc_b, &[0x7Au8; 256], Some(256));
    assert_eq!(wres[0], st0::IC_NORMAL | 1);
    assert!(fdc_b.is_drive_dirty(1));
    assert!(fdc_b.eject_disk(1).is_some());
    assert!(!fdc_b.is_disk_mounted(1));
    assert_eq!(
        *flushes.lock().unwrap(),
        1,
        "eject_disk must flush dirty media"
    );
    let after_eject = D88Image::parse(&persisted.lock().unwrap()).unwrap();
    let (_, s1) = after_eject.find_sector(0, 0, 0, 1, 1).unwrap();
    assert!(s1.data.iter().all(|&b| b == 0x7A));
}
