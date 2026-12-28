// SPDX-License-Identifier: MIT
//! Comprehensive unit & integration tests for `wasmulator-fdc-disk` (WD2793 & TC8566AF).

use std::sync::{Arc, Mutex};

use wasmulator_core_api::{BlockStorage, MemoryBlockStorage, StorageError};
use wasmulator_fdc_disk::crc::crc16_mfm_field;
use wasmulator_fdc_disk::tc8566::{cr1, dor, msr, st0, st1, st2, st3};
use wasmulator_fdc_disk::wd2793::{status as wd_status, TRACK_BYTES};
use wasmulator_fdc_disk::{
    DiskError, DiskGeometry, FdcController, FdcSnapshot, MotorState, SnapshotError, Tc8566,
    Tc8566BusLayout, Wd2793, Wd2793BusLayout, DEFAULT_CLOCK_HZ,
};

// ---- Test Fixtures ----

/// Creates a synthetic MSX `.dsk` image with a valid DOS/MSX-DOS BPB in sector 0 and
/// unique deterministic per-sector data patterns so every (track, side, sector) is verifiable.
fn make_dsk_image(geom: DiskGeometry, media_desc: u8) -> Vec<u8> {
    let total_bytes = geom.byte_len() as usize;
    let mut img = vec![0u8; total_bytes];
    let sec_size = usize::from(geom.sector_size);

    for track in 0..geom.tracks {
        for side in 0..geom.sides {
            for sector in 1..=geom.sectors_per_track {
                let off = geom.chs_to_offset(track, side, sector).unwrap() as usize;
                for i in 0..sec_size {
                    img[off + i] = track
                        .wrapping_mul(37)
                        .wrapping_add(side.wrapping_mul(17))
                        .wrapping_add(sector.wrapping_mul(13))
                        .wrapping_add((i & 0xFF) as u8)
                        .wrapping_add((i >> 8) as u8);
                }
            }
        }
    }

    // Write valid FAT12 / MSX-DOS BPB into Sector 0 (Track 0, Side 0, Sector 1).
    img[0x00] = 0xEB;
    img[0x01] = 0xFE;
    img[0x02] = 0x90;
    img[0x0B..0x0D].copy_from_slice(&geom.sector_size.to_le_bytes());
    let total_secs = geom.total_sectors() as u16;
    img[0x13..0x15].copy_from_slice(&total_secs.to_le_bytes());
    img[0x15] = media_desc;
    img[0x18..0x1A].copy_from_slice(&u16::from(geom.sectors_per_track).to_le_bytes());
    img[0x1A..0x1C].copy_from_slice(&u16::from(geom.sides).to_le_bytes());
    // FAT sector 1 media byte as well.
    if img.len() > sec_size {
        img[sec_size] = media_desc;
    }

    img
}

/// Persistent mock `BlockStorage` simulating OPFS / CLI file backing:
/// `write_at` modifies RAM staging buffer and sets dirty; `flush()` copies staging -> persisted.
struct TrackingBlockStorage {
    staging: Vec<u8>,
    persisted: Arc<Mutex<Vec<u8>>>,
    flush_count: Arc<Mutex<u32>>,
    writable: bool,
    dirty: bool,
}

type TrackingResult = (TrackingBlockStorage, Arc<Mutex<Vec<u8>>>, Arc<Mutex<u32>>);

impl TrackingBlockStorage {
    fn new(initial: Vec<u8>, writable: bool) -> TrackingResult {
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

// ---- WD2793 Helpers ----

fn wd_wait_intrq(fdc: &mut Wd2793, max_steps: usize) -> u8 {
    for _ in 0..max_steps {
        let port = fdc.read_mem(0x7FFF);
        if (port & 0x40) == 0 {
            // !INTRQ active low
            return fdc.read_mem(0x7FF8);
        }
        fdc.step_cycles(2000);
    }
    panic!(
        "WD2793 timed out waiting for INTRQ (status=0x{:02X})",
        fdc.peek_status()
    );
}

fn wd_read_bytes_until_intrq(fdc: &mut Wd2793, max_bytes: usize) -> (Vec<u8>, u8) {
    let mut out = Vec::new();
    for _ in 0..(max_bytes * 20 + 200_000) {
        let port = fdc.read_mem(0x7FFF);
        if (port & 0x80) == 0 {
            // !DRQ active low
            out.push(fdc.read_mem(0x7FFB));
            if out.len() > max_bytes {
                panic!("WD2793 produced more bytes than expected ({})", out.len());
            }
        } else if (port & 0x40) == 0 {
            // !INTRQ active low
            return (out, fdc.read_mem(0x7FF8));
        } else {
            fdc.step_cycles(40);
        }
    }
    panic!(
        "WD2793 read transfer timed out after {} bytes (status=0x{:02X})",
        out.len(),
        fdc.peek_status()
    );
}

fn wd_write_bytes_until_intrq(fdc: &mut Wd2793, payload: &[u8]) -> u8 {
    let mut idx = 0usize;
    for _ in 0..(payload.len() * 20 + 200_000) {
        let port = fdc.read_mem(0x7FFF);
        if (port & 0x80) == 0 {
            // !DRQ active low
            let byte = payload.get(idx).copied().unwrap_or(0x4E);
            fdc.write_mem(0x7FFB, byte);
            idx += 1;
        } else if (port & 0x40) == 0 {
            // !INTRQ active low
            return fdc.read_mem(0x7FF8);
        } else {
            fdc.step_cycles(40);
        }
    }
    panic!(
        "WD2793 write transfer timed out after {idx}/{} bytes (status=0x{:02X})",
        payload.len(),
        fdc.peek_status()
    );
}

// ---- TC8566 Helpers ----

fn tc_send_cmd(fdc: &mut Tc8566, bytes: &[u8]) {
    for &b in bytes {
        let m = fdc.read_mem(0x7FF4);
        assert_eq!(m & (msr::RQM | msr::DIO), msr::RQM, "MSR=0x{m:02X}");
        fdc.write_mem(0x7FF5, b);
    }
}

fn tc_read_result(fdc: &mut Tc8566, count: usize) -> Vec<u8> {
    let mut res = Vec::with_capacity(count);
    for _ in 0..count {
        let m = fdc.read_mem(0x7FF4);
        assert_eq!(
            m & (msr::RQM | msr::DIO | msr::CB),
            msr::RQM | msr::DIO | msr::CB,
            "expected Result phase, MSR=0x{m:02X}"
        );
        res.push(fdc.read_mem(0x7FF5));
    }
    res
}

fn tc_wait_irq(fdc: &mut Tc8566) {
    for _ in 0..50_000 {
        if fdc.irq() {
            return;
        }
        fdc.step_cycles(2000);
    }
    panic!(
        "TC8566 timed out waiting for IRQ (MSR=0x{:02X})",
        fdc.read_msr()
    );
}

fn tc_read_execution_bytes(fdc: &mut Tc8566, pulse_tc_after: Option<usize>) -> (Vec<u8>, Vec<u8>) {
    let mut data = Vec::new();
    for _ in 0..500_000 {
        let m = fdc.read_mem(0x7FF4);
        if (m & msr::RQM) == 0 {
            fdc.step_cycles(40);
            continue;
        }
        if (m & msr::EXM) != 0 {
            assert_ne!(m & msr::DIO, 0, "expected DIO=1 during read execution");
            data.push(fdc.read_mem(0x7FF5));
            if pulse_tc_after == Some(data.len()) {
                fdc.write_mem(0x7FF3, cr1::TC);
                fdc.write_mem(0x7FF3, 0x00);
            }
        } else if (m & msr::CB) != 0 && (m & msr::DIO) != 0 {
            let res = tc_read_result(fdc, 7);
            return (data, res);
        } else {
            panic!("unexpected MSR=0x{m:02X} during TC8566 read execution");
        }
    }
    panic!("TC8566 read execution timed out after {} bytes", data.len());
}

fn tc_write_execution_bytes(
    fdc: &mut Tc8566,
    payload: &[u8],
    pulse_tc_after: Option<usize>,
) -> Vec<u8> {
    let mut idx = 0usize;
    for _ in 0..500_000 {
        let m = fdc.read_mem(0x7FF4);
        if (m & msr::RQM) == 0 {
            fdc.step_cycles(40);
            continue;
        }
        if (m & msr::EXM) != 0 {
            assert_eq!(m & msr::DIO, 0, "expected DIO=0 during write execution");
            fdc.write_mem(0x7FF5, payload[idx]);
            idx += 1;
            if pulse_tc_after == Some(idx) {
                fdc.write_mem(0x7FF3, cr1::TC);
                fdc.write_mem(0x7FF3, 0x00);
            }
        } else if (m & msr::CB) != 0 && (m & msr::DIO) != 0 {
            return tc_read_result(fdc, 7);
        } else {
            panic!("unexpected MSR=0x{m:02X} during TC8566 write execution");
        }
    }
    panic!("TC8566 write execution timed out after {idx} bytes");
}

// ============================================================================
// 1. Geometry Detection & Drive Management Tests
// ============================================================================

#[test]
fn geometry_detection_720k_and_360k_variants() {
    // 720 KiB 2DD via BPB
    let img_720 = make_dsk_image(DiskGeometry::MSX_720K, 0xF9);
    assert_eq!(img_720.len(), 737_280);
    assert_eq!(
        DiskGeometry::detect(&img_720[..512], Some(img_720[512]), img_720.len() as u64),
        Some(DiskGeometry::MSX_720K)
    );

    // 360 KiB 1DD (80 tracks, 1 side, 9 sectors) via BPB
    let img_360_ss80 = make_dsk_image(DiskGeometry::MSX_360K_SS80, 0xF8);
    assert_eq!(img_360_ss80.len(), 368_640);
    assert_eq!(
        DiskGeometry::detect(
            &img_360_ss80[..512],
            Some(img_360_ss80[512]),
            img_360_ss80.len() as u64
        ),
        Some(DiskGeometry::MSX_360K_SS80)
    );

    // 360 KiB 2D (40 tracks, 2 sides, 9 sectors) via BPB — same file size, disambiguated by BPB!
    let img_360_ds40 = make_dsk_image(DiskGeometry::MSX_360K_DS40, 0xFD);
    assert_eq!(img_360_ds40.len(), 368_640);
    assert_eq!(
        DiskGeometry::detect(
            &img_360_ds40[..512],
            Some(img_360_ds40[512]),
            img_360_ds40.len() as u64
        ),
        Some(DiskGeometry::MSX_360K_DS40)
    );

    // MSX-DOS 1 style: blank boot BPB, FAT sector 1 byte 0 holds 0xFD (2D 40x2x9)
    let blank_sec0 = [0u8; 512];
    assert_eq!(
        DiskGeometry::detect(&blank_sec0, Some(0xFD), 368_640),
        Some(DiskGeometry::MSX_360K_DS40)
    );
    assert_eq!(
        DiskGeometry::detect(&blank_sec0, Some(0xF8), 368_640),
        Some(DiskGeometry::MSX_360K_SS80)
    );

    // Safe fallback from raw image length with zeroed boot sector & FAT
    assert_eq!(
        DiskGeometry::detect(&blank_sec0, Some(0x00), 737_280),
        Some(DiskGeometry::MSX_720K)
    );
    assert_eq!(
        DiskGeometry::detect(&blank_sec0, Some(0x00), 368_640),
        Some(DiskGeometry::MSX_360K_SS80)
    );
    assert_eq!(
        DiskGeometry::detect(&blank_sec0, None, 184_320),
        Some(DiskGeometry::MSX_180K_SS40)
    );
    assert_eq!(
        DiskGeometry::detect(&blank_sec0, None, 655_360),
        Some(DiskGeometry::MSX_640K)
    );
    assert_eq!(
        DiskGeometry::detect(&blank_sec0, None, 1_474_560),
        Some(DiskGeometry::MSX_1440K)
    );

    // Garbage BPB values safely fall back to image length
    let mut garbage_sec0 = [0xFFu8; 512];
    garbage_sec0[0x15] = 0xAA;
    assert_eq!(
        DiskGeometry::detect(&garbage_sec0, Some(0xAA), 737_280),
        Some(DiskGeometry::MSX_720K)
    );

    // Too-small image rejected cleanly
    let mut fdc = Wd2793::new();
    assert_eq!(
        fdc.mount_disk(
            0,
            Box::new(MemoryBlockStorage::new_read_only(vec![0u8; 64]))
        ),
        Err(DiskError::InvalidImageSize(64))
    );
    assert_eq!(
        fdc.mount_disk(2, Box::new(MemoryBlockStorage::new_read_only(img_720))),
        Err(DiskError::InvalidDrive(2))
    );
}

// ============================================================================
// 2. WD2793 Comprehensive Tests
// ============================================================================

#[test]
fn wd2793_type1_restore_seek_step_and_verify() {
    let mut fdc = Wd2793::new();
    let img = make_dsk_image(DiskGeometry::MSX_720K, 0xF9);
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img)))
        .unwrap();

    // Select Drive A + Motor ON via $7FFD, wait for spin-up
    fdc.write_mem(0x7FFD, 0x80);
    assert!(matches!(fdc.motor_state(), MotorState::SpinningUp(_)));
    fdc.step_us(60_000);
    assert!(fdc.is_motor_ready());

    // Seek to Track 15 with verify (h=1, V=1, r=00 -> 0x1C)
    fdc.write_mem(0x7FFB, 15);
    fdc.write_mem(0x7FF8, 0x1C);
    assert!(fdc.is_busy());
    let st = wd_wait_intrq(&mut fdc, 5000);
    assert_eq!(
        st & (wd_status::BUSY | wd_status::SEEK_ERROR | wd_status::NOT_READY),
        0
    );
    assert_ne!(st & wd_status::HEAD_LOADED, 0);
    assert_eq!(st & wd_status::TRACK0, 0);
    assert_eq!(fdc.read_mem(0x7FF9), 15);
    assert_eq!(fdc.physical_track(0), Some(15));

    // Step-In with track update (u=1 -> 0x58) -> Track 16
    fdc.write_mem(0x7FF8, 0x58);
    let st = wd_wait_intrq(&mut fdc, 1000);
    assert_eq!(st & wd_status::SEEK_ERROR, 0);
    assert_eq!(fdc.read_mem(0x7FF9), 16);
    assert_eq!(fdc.physical_track(0), Some(16));

    // Step (repeats last direction = In) WITHOUT track update (u=0 -> 0x28)
    // Physical head moves 16 -> 17, but Track Register stays 16!
    fdc.write_mem(0x7FF8, 0x28);
    let _ = wd_wait_intrq(&mut fdc, 1000);
    assert_eq!(fdc.read_mem(0x7FF9), 16);
    assert_eq!(fdc.physical_track(0), Some(17));

    // Step-In WITH verify (u=1, V=1 -> 0x5C): Track Reg becomes 17, physical head becomes 18 -> SEEK_ERROR!
    fdc.write_mem(0x7FF8, 0x5C);
    let st = wd_wait_intrq(&mut fdc, 1000);
    assert_ne!(st & wd_status::SEEK_ERROR, 0);
    assert_eq!(fdc.read_mem(0x7FF9), 17);
    assert_eq!(fdc.physical_track(0), Some(18));

    // Step-Out with track update (u=1 -> 0x78) -> physical 17, track_reg 16
    fdc.write_mem(0x7FF8, 0x78);
    let _ = wd_wait_intrq(&mut fdc, 1000);
    assert_eq!(fdc.physical_track(0), Some(17));
    assert_eq!(fdc.read_mem(0x7FF9), 16);

    // Restore (0x0C with verify) -> returns to Track 00, clears SEEK_ERROR, sets TRACK0
    fdc.write_mem(0x7FF8, 0x0C);
    let st = wd_wait_intrq(&mut fdc, 5000);
    assert_eq!(st & wd_status::SEEK_ERROR, 0);
    assert_ne!(st & wd_status::TRACK0, 0);
    assert_eq!(fdc.read_mem(0x7FF9), 0);
    assert_eq!(fdc.physical_track(0), Some(0));
}

#[test]
fn wd2793_read_write_single_and_multi_sector_and_flush_persistence() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);
    let (storage, persisted, flush_count) = TrackingBlockStorage::new(img.clone(), true);

    let mut fdc = Wd2793::new();
    assert_eq!(fdc.mount_disk(0, Box::new(storage)).unwrap(), geom);

    // Motor ON, Drive A, wait for spin-up
    fdc.write_mem(0x7FFD, 0x80);
    fdc.step_us(60_000);

    // Seek to Track 12
    fdc.write_mem(0x7FFB, 12);
    fdc.write_mem(0x7FF8, 0x18);
    let _ = wd_wait_intrq(&mut fdc, 5000);

    // Select Side 1 via $7FFC, Sector 4 via $7FFA
    fdc.write_mem(0x7FFC, 0x01);
    assert_eq!(fdc.read_mem(0x7FFC) & 0x01, 1);
    fdc.write_mem(0x7FFA, 4);

    // Single-sector Read with side compare matching Side 1 (s=1, C=1 -> 0x8A)
    fdc.write_mem(0x7FF8, 0x8A);
    let (sec_data, st) = wd_read_bytes_until_intrq(&mut fdc, 512);
    assert_eq!(st, 0x00);
    assert_eq!(sec_data.len(), 512);
    let off = geom.chs_to_offset(12, 1, 4).unwrap() as usize;
    assert_eq!(sec_data.as_slice(), &img[off..off + 512]);

    // Single-sector Read with side compare MISMATCH (s=0, C=1 -> 0x82 on Side 1) -> RNF
    fdc.write_mem(0x7FF8, 0x82);
    let (empty, st) = wd_read_bytes_until_intrq(&mut fdc, 512);
    assert!(empty.is_empty());
    assert_ne!(st & wd_status::RNF, 0);

    // Write Sector 4 & Sector 5 on Track 12, Side 1 using Multi-Sector Write (m=1 -> 0xB0)
    let mut two_sectors = vec![0u8; 1024];
    for (i, b) in two_sectors.iter_mut().enumerate() {
        *b = ((i * 7) ^ 0xA5) as u8;
    }
    assert!(!fdc.is_dirty());
    fdc.write_mem(0x7FFA, 4);
    fdc.write_mem(0x7FF8, 0xB0);

    // Stream exactly 1024 bytes (sectors 4 and 5), then abort with Force Interrupt ($D0)
    // once sector_reg advances to 6!
    let mut written = 0usize;
    while written < 1024 {
        let port = fdc.read_mem(0x7FFF);
        if (port & 0x80) == 0 {
            fdc.write_mem(0x7FFB, two_sectors[written]);
            written += 1;
        } else {
            fdc.step_cycles(40);
        }
    }
    // Wait until sector 5 CRC finishes and sector_reg increments to 6
    for _ in 0..500 {
        if fdc.read_mem(0x7FFA) == 6 {
            break;
        }
        fdc.step_cycles(40);
    }
    assert_eq!(fdc.read_mem(0x7FFA), 6);
    fdc.write_mem(0x7FF8, 0xD0); // Force Interrupt cleanly terminates multi-sector write
    assert!(!fdc.is_busy());
    assert!(!fdc.intrq());

    // Dirty flag must propagate before flush, persisted backing not yet updated!
    assert!(fdc.is_dirty());
    assert!(fdc.is_drive_dirty(0));
    assert!(!fdc.is_drive_dirty(1));
    assert_eq!(*flush_count.lock().unwrap(), 0);
    assert_ne!(
        &persisted.lock().unwrap()[off..off + 512],
        &two_sectors[..512]
    );

    // Flush persists modified sectors back to BlockStorage!
    fdc.flush().unwrap();
    assert!(!fdc.is_dirty());
    assert_eq!(*flush_count.lock().unwrap(), 1);
    let off5 = geom.chs_to_offset(12, 1, 5).unwrap() as usize;
    {
        let p = persisted.lock().unwrap();
        assert_eq!(&p[off..off + 512], &two_sectors[..512]);
        assert_eq!(&p[off5..off5 + 512], &two_sectors[512..1024]);
    }

    // Multi-sector Read starting at Sector 4 runs to Sector 9 and terminates with RNF on Sector 10
    fdc.write_mem(0x7FFA, 4);
    fdc.write_mem(0x7FF8, 0x90);
    let (multi_data, st) = wd_read_bytes_until_intrq(&mut fdc, 6 * 512);
    assert_eq!(multi_data.len(), 6 * 512); // Sectors 4,5,6,7,8,9
    assert_ne!(st & wd_status::RNF, 0);
    assert_eq!(fdc.read_mem(0x7FFA), 10);
    assert_eq!(&multi_data[..1024], &two_sectors[..]);
}

#[test]
fn wd2793_write_protect_hotswap_motor_timeout_and_lost_data() {
    let geom = DiskGeometry::MSX_360K_SS80;
    let img_ro = make_dsk_image(geom, 0xF8);

    let mut fdc = Wd2793::new();
    fdc.mount_disk(
        0,
        Box::new(MemoryBlockStorage::new_read_only(img_ro.clone())),
    )
    .unwrap();
    assert!(fdc.is_write_protected(0));

    // Motor OFF -> Read Sector fails immediately with NOT_READY
    fdc.write_mem(0x7FFA, 1);
    fdc.write_mem(0x7FF8, 0x80);
    let st = fdc.read_mem(0x7FF8);
    assert_ne!(st & wd_status::NOT_READY, 0);
    assert!(!fdc.is_busy());

    // Turn Motor ON, issue Read Sector immediately during spin-up -> transparently waits for spin-up!
    fdc.write_mem(0x7FFD, 0x80);
    assert!(matches!(fdc.motor_state(), MotorState::SpinningUp(_)));
    fdc.write_mem(0x7FFA, 1);
    fdc.write_mem(0x7FF8, 0x80);
    let (data, st) = wd_read_bytes_until_intrq(&mut fdc, 512);
    assert_eq!(st, 0x00);
    assert_eq!(data.as_slice(), &img_ro[..512]);
    assert!(fdc.is_motor_ready());

    // Single-sided 360K disk: selecting Side 1 fails with RNF
    fdc.write_mem(0x7FFC, 1);
    fdc.write_mem(0x7FFA, 1);
    fdc.write_mem(0x7FF8, 0x80);
    let (empty, st) = wd_read_bytes_until_intrq(&mut fdc, 512);
    assert!(empty.is_empty());
    assert_ne!(st & wd_status::RNF, 0);
    fdc.write_mem(0x7FFC, 0);

    // Write Sector on read-only disk immediately aborts with WRITE_PROTECT
    fdc.write_mem(0x7FFA, 1);
    fdc.write_mem(0x7FF8, 0xA0);
    let st = fdc.read_mem(0x7FF8);
    assert_ne!(st & wd_status::WRITE_PROTECT, 0);
    assert!(!fdc.is_dirty());

    // Type I status via idle Force Interrupt ($D0) exposes WRITE_PROTECT and TRACK0
    fdc.write_mem(0x7FF8, 0xD0);
    let st = fdc.read_mem(0x7FF8);
    assert_ne!(st & wd_status::WRITE_PROTECT, 0);
    assert_ne!(st & wd_status::TRACK0, 0);

    // Test LOST_DATA by ignoring DRQ for several byte intervals
    fdc.write_mem(0x7FFA, 1);
    fdc.write_mem(0x7FF8, 0x80);
    fdc.step_cycles(100_000); // skips many bytes without reading $7FFB
    let st = fdc.read_mem(0x7FF8);
    assert_ne!(st & wd_status::LOST_DATA, 0);

    // Hot-swap: eject Drive A and mount a different disk in Drive B
    let ejected = fdc.eject_disk(0);
    assert!(ejected.is_some());
    assert!(!fdc.is_disk_mounted(0));

    let img_b = make_dsk_image(DiskGeometry::MSX_720K, 0xF9);
    fdc.mount_disk(1, Box::new(MemoryBlockStorage::new_writable(img_b.clone())))
        .unwrap();
    // Select Drive B + Motor ON ($7FFD = 0x81)
    fdc.write_mem(0x7FFD, 0x81);
    fdc.write_mem(0x7FFA, 2);
    fdc.write_mem(0x7FF8, 0x80);
    let (sec2_b, st) = wd_read_bytes_until_intrq(&mut fdc, 512);
    assert_eq!(st, 0x00);
    assert_eq!(sec2_b.as_slice(), &img_b[512..1024]);

    // Motor idle auto-timeout turns motor off after >3 seconds of inactivity
    fdc.step_cycles(DEFAULT_CLOCK_HZ * 4);
    assert_eq!(fdc.motor_state(), MotorState::Off);
    assert_ne!(fdc.peek_status() & wd_status::NOT_READY, 0);
}

#[test]
fn wd2793_type3_read_address_read_track_write_track_and_force_int_index() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);
    let mut fdc = Wd2793::new();
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img)))
        .unwrap();
    fdc.set_motor_spinup_cycles(0);
    fdc.write_mem(0x7FFD, 0x80);

    // Seek to Track 3, Side 1
    fdc.write_mem(0x7FFB, 3);
    fdc.write_mem(0x7FF8, 0x18);
    let _ = wd_wait_intrq(&mut fdc, 2000);
    fdc.write_mem(0x7FFC, 1);

    // Read Address ($C0) -> 6 bytes [C, H, R, N, crc_hi, crc_lo] & sector_reg == C
    fdc.write_mem(0x7FF8, 0xC0);
    let (id1, st) = wd_read_bytes_until_intrq(&mut fdc, 6);
    assert_eq!(st, 0x00);
    assert_eq!(id1.len(), 6);
    assert_eq!(id1[0], 3); // Track
    assert_eq!(id1[1], 1); // Side
    assert_eq!(id1[2], 1); // Sector 1
    assert_eq!(id1[3], 2); // N = 2 (512B)
    let expected_crc = crc16_mfm_field(0xFE, &id1[0..4]);
    assert_eq!(u16::from_be_bytes([id1[4], id1[5]]), expected_crc);
    assert_eq!(fdc.read_mem(0x7FFA), 3); // WD2793 quirk: Track copied to Sector Register

    // Second Read Address advances to Sector 2
    fdc.write_mem(0x7FF8, 0xC0);
    let (id2, _) = wd_read_bytes_until_intrq(&mut fdc, 6);
    assert_eq!(id2[2], 2);

    // Read Track ($E0) -> returns 6250-byte MFM stream containing sector IDs & DAMs
    fdc.write_mem(0x7FF8, 0xE0);
    let (raw_track, st) = wd_read_bytes_until_intrq(&mut fdc, TRACK_BYTES);
    assert_eq!(st, 0x00);
    assert_eq!(raw_track.len(), TRACK_BYTES);
    // Verify IAM (C2 C2 C2 FC) is present at standard offset 92
    assert_eq!(&raw_track[92..96], &[0xC2, 0xC2, 0xC2, 0xFC]);

    // Write Track / Format ($F0): format Sector 1..=9 on Track 3, Side 1 with byte pattern 0x5A + sec
    let mut fmt_stream = Vec::with_capacity(TRACK_BYTES);
    fmt_stream.extend(std::iter::repeat_n(0x4E, 80));
    fmt_stream.extend(std::iter::repeat_n(0x00, 12));
    fmt_stream.extend([0xF6, 0xF6, 0xF6, 0xFC]);
    fmt_stream.extend(std::iter::repeat_n(0x4E, 50));
    for sec in 1u8..=9 {
        fmt_stream.extend(std::iter::repeat_n(0x00, 12));
        fmt_stream.extend([0xF5, 0xF5, 0xF5, 0xFE]); // IDAM
        fmt_stream.extend([3, 1, sec, 2]); // C, H, R, N
        fmt_stream.push(0xF7); // 2 CRC bytes
        fmt_stream.extend(std::iter::repeat_n(0x4E, 22));
        fmt_stream.extend(std::iter::repeat_n(0x00, 12));
        fmt_stream.extend([0xF5, 0xF5, 0xF5, 0xFB]); // DAM
        fmt_stream.extend(std::iter::repeat_n(0x5A + sec, 512));
        fmt_stream.push(0xF7); // 2 CRC bytes
        fmt_stream.extend(std::iter::repeat_n(0x4E, 54));
    }
    while fmt_stream.len() < TRACK_BYTES {
        fmt_stream.push(0x4E);
    }

    fdc.write_mem(0x7FF8, 0xF0);
    let st = wd_write_bytes_until_intrq(&mut fdc, &fmt_stream);
    assert_eq!(st, 0x00);
    assert!(fdc.is_dirty());

    // Read back Sector 7 on Track 3, Side 1 to verify formatted contents!
    fdc.write_mem(0x7FFA, 7);
    fdc.write_mem(0x7FF8, 0x80);
    let (sec7, st) = wd_read_bytes_until_intrq(&mut fdc, 512);
    assert_eq!(st, 0x00);
    assert!(sec7.iter().all(|&b| b == 0x5A + 7));

    // Force Interrupt on Index Pulse ($D4) fires INTRQ within 1 revolution (200 ms)
    fdc.write_mem(0x7FF8, 0xD4);
    assert!(!fdc.intrq());
    let mut fired = false;
    for _ in 0..250 {
        fdc.step_us(1000);
        if fdc.intrq() {
            fired = true;
            break;
        }
    }
    assert!(fired, "Force Interrupt I2 should fire on Index pulse");

    // Force Interrupt Immediate ($D8) sets INTRQ immediately
    let _ = fdc.read_status();
    assert!(!fdc.intrq());
    fdc.write_mem(0x7FF8, 0xD8);
    assert!(fdc.intrq());
}

#[test]
fn wd2793_national_7fb8_bus_layout() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);
    let mut fdc = Wd2793::with_layout(Wd2793BusLayout::National7FB8, DEFAULT_CLOCK_HZ);
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_read_only(img.clone())))
        .unwrap();

    // $7FBC write: Drive A (bit 0) + Side 0 (bit 2=0) + Motor ON (bit 3) = 0x09
    fdc.write_mem(0x7FBC, 0x09);
    assert_eq!(fdc.selected_drive(), Some(0));
    assert_eq!(fdc.side(), 0);
    assert!(fdc.is_motor_ready());

    // Read Sector 1 via $7FB8..$7FBC (National layout: bit 7 = INTRQ active high, bit 6 = !DRQ active low)
    fdc.write_mem(0x7FBA, 1);
    fdc.write_mem(0x7FB8, 0x80);
    let mut out = Vec::new();
    for _ in 0..50_000 {
        let p = fdc.read_mem(0x7FBC);
        if (p & 0x40) == 0 {
            out.push(fdc.read_mem(0x7FBB));
        } else if (p & 0x80) != 0 {
            break;
        } else {
            fdc.step_cycles(40);
        }
    }
    assert_eq!(out.as_slice(), &img[..512]);
}

// ============================================================================
// 3. TC8566AF (NEC uPD765A-compatible) Comprehensive Tests
// ============================================================================

#[test]
fn tc8566_reset_specify_sense_drive_seek_and_77step_recalibrate() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);
    let mut fdc = Tc8566::new();
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img.clone())))
        .unwrap();
    fdc.mount_disk(1, Box::new(MemoryBlockStorage::new_read_only(img)))
        .unwrap();

    // Assert hardware reset via DOR bit 2 = 0
    fdc.write_mem(0x7FF2, 0x00);
    assert_eq!(fdc.read_mem(0x7FF4), 0x00);

    // Release reset (bit 2 = 1) + Motor 0 & Motor 1 ON (0x34)
    fdc.write_mem(0x7FF2, dor::NOT_RESET | dor::MOTOR_0 | dor::MOTOR_1);
    assert!(fdc.irq());
    assert_eq!(fdc.read_mem(0x7FF4), msr::RQM);

    // Drain all 4 reset polling interrupts via Sense Interrupt Status (0x08)
    for unit in 0u8..4 {
        tc_send_cmd(&mut fdc, &[0x08]);
        let r = tc_read_result(&mut fdc, 2);
        assert_eq!(r, vec![st0::IC_READY_CHANGE | unit, 0]);
    }
    assert!(!fdc.irq());

    // 5th Sense Interrupt Status with empty queue returns 1-byte Invalid Command [0x80]
    tc_send_cmd(&mut fdc, &[0x08]);
    assert_eq!(tc_read_result(&mut fdc, 1), vec![st0::IC_INVALID]);

    // Invalid command (0x1F) returns [0x80]
    tc_send_cmd(&mut fdc, &[0x1F]);
    assert_eq!(tc_read_result(&mut fdc, 1), vec![st0::IC_INVALID]);

    // Specify (SRT=14 -> 2ms, HUT=15, HLT=1, ND=1 Non-DMA)
    tc_send_cmd(&mut fdc, &[0x03, 0xEF, 0x03]);
    assert_eq!(fdc.read_mem(0x7FF4), msr::RQM);

    // Wait for motor spin-up, then Sense Drive Status on Drive 0 (writable) and Drive 1 (read-only)
    fdc.step_us(10_000);
    tc_send_cmd(&mut fdc, &[0x04, 0x00]);
    let s3_a = tc_read_result(&mut fdc, 1)[0];
    assert_eq!(s3_a, st3::RY | st3::T0 | st3::TS);

    tc_send_cmd(&mut fdc, &[0x04, 0x05]); // Unit 1, Head 1
    let s3_b = tc_read_result(&mut fdc, 1)[0];
    assert_eq!(s3_b, st3::WP | st3::RY | st3::T0 | st3::TS | st3::HD | 1);

    // Overlapping Seeks on Drive 0 (to Track 79) and Drive 1 (to Track 10)
    tc_send_cmd(&mut fdc, &[0x0F, 0x00, 79]);
    tc_send_cmd(&mut fdc, &[0x0F, 0x01, 10]);
    assert_eq!(
        fdc.read_mem(0x7FF4) & (msr::D0_BUSY | msr::D1_BUSY),
        msr::D0_BUSY | msr::D1_BUSY
    );

    // Drive 1 (10 tracks) finishes first!
    tc_wait_irq(&mut fdc);
    tc_send_cmd(&mut fdc, &[0x08]);
    assert_eq!(tc_read_result(&mut fdc, 2), vec![st0::SE | 1, 10]);
    assert_eq!(fdc.physical_track(1), Some(10));

    // Drive 0 (79 tracks) finishes next!
    tc_wait_irq(&mut fdc);
    tc_send_cmd(&mut fdc, &[0x08]);
    assert_eq!(tc_read_result(&mut fdc, 2), vec![st0::SE, 79]);
    assert_eq!(fdc.physical_track(0), Some(79));

    // Authentic uPD765A 77-step Recalibrate limit from Track 79:
    // 1st Recalibrate steps 77 tracks (79 -> 2) and reports Equipment Check (EC)
    tc_send_cmd(&mut fdc, &[0x07, 0x00]);
    tc_wait_irq(&mut fdc);
    tc_send_cmd(&mut fdc, &[0x08]);
    assert_eq!(
        tc_read_result(&mut fdc, 2),
        vec![st0::IC_ABNORMAL | st0::SE | st0::EC, 0]
    );
    assert_eq!(fdc.physical_track(0), Some(2));

    // 2nd Recalibrate steps remaining 2 tracks (2 -> 0) and succeeds!
    tc_send_cmd(&mut fdc, &[0x07, 0x00]);
    tc_wait_irq(&mut fdc);
    tc_send_cmd(&mut fdc, &[0x08]);
    assert_eq!(tc_read_result(&mut fdc, 2), vec![st0::SE, 0]);
    assert_eq!(fdc.physical_track(0), Some(0));
}

#[test]
fn tc8566_read_write_multitrack_deleted_read_id_and_format() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);
    let (storage, persisted, flush_count) = TrackingBlockStorage::new(img.clone(), true);

    let mut fdc = Tc8566::new();
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_disk(0, Box::new(storage)).unwrap();
    fdc.write_mem(0x7FF2, dor::NOT_RESET | dor::MOTOR_0);

    // Seek Drive 0 to Track 5
    tc_send_cmd(&mut fdc, &[0x0F, 0x00, 5]);
    tc_wait_irq(&mut fdc);
    tc_send_cmd(&mut fdc, &[0x08]);
    let _ = tc_read_result(&mut fdc, 2);

    // Read ID (0x4A) on Track 5, Side 0
    tc_send_cmd(&mut fdc, &[0x4A, 0x00]);
    let rid = tc_read_result(&mut fdc, 7);
    assert_eq!(rid, vec![0x00, 0x00, 0x00, 5, 0, 1, 2]);

    // Single-sector Read Data (0x46) of (C=5, H=0, R=3, N=2, EOT=9) with TC pulsed after 512 bytes
    tc_send_cmd(&mut fdc, &[0x46, 0x00, 5, 0, 3, 2, 9, 0x1B, 0xFF]);
    let (data, res) = tc_read_execution_bytes(&mut fdc, Some(512));
    assert_eq!(res, vec![0x00, 0x00, 0x00, 5, 0, 4, 2]);
    let off = geom.chs_to_offset(5, 0, 3).unwrap() as usize;
    assert_eq!(data.as_slice(), &img[off..off + 512]);

    // Multi-Track Read Data (MT=1 -> 0xC6) from (C=5, H=0, R=9, EOT=9) without TC:
    // Reads Side 0 Sector 9, then crosses to Side 1 Sectors 1..=9 (10 sectors total), ends with EN!
    tc_send_cmd(&mut fdc, &[0xC6, 0x00, 5, 0, 9, 2, 9, 0x1B, 0xFF]);
    let (mt_data, res) = tc_read_execution_bytes(&mut fdc, None);
    assert_eq!(mt_data.len(), 10 * 512);
    assert_eq!(res[0], st0::IC_ABNORMAL | st0::HD);
    assert_eq!(res[1], st1::EN);
    let off_s0_9 = geom.chs_to_offset(5, 0, 9).unwrap() as usize;
    let off_s1_1 = geom.chs_to_offset(5, 1, 1).unwrap() as usize;
    assert_eq!(&mt_data[..512], &img[off_s0_9..off_s0_9 + 512]);
    assert_eq!(&mt_data[512..1024], &img[off_s1_1..off_s1_1 + 512]);

    // Write Data (0x45) to (C=5, H=0, R=2, N=2, EOT=2) with TC
    let custom_sector: Vec<u8> = (0usize..512)
        .map(|i| (i.wrapping_mul(11) ^ 0x3C) as u8)
        .collect();
    tc_send_cmd(&mut fdc, &[0x45, 0x00, 5, 0, 2, 2, 2, 0x1B, 0xFF]);
    let res = tc_write_execution_bytes(&mut fdc, &custom_sector, Some(512));
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(res[1], 0x00);
    assert!(fdc.is_dirty());
    fdc.flush().unwrap();
    assert!(!fdc.is_dirty());
    assert_eq!(*flush_count.lock().unwrap(), 1);
    let off_5_0_2 = geom.chs_to_offset(5, 0, 2).unwrap() as usize;
    assert_eq!(
        &persisted.lock().unwrap()[off_5_0_2..off_5_0_2 + 512],
        custom_sector.as_slice()
    );

    // Write Deleted Data (0x49) to (C=5, H=0, R=6), then read with Read Data (SK=0 -> CM set!)
    // and Read Deleted Data (0x4C -> CM clear!).
    let del_payload = vec![0xDDu8; 512];
    tc_send_cmd(&mut fdc, &[0x49, 0x00, 5, 0, 6, 2, 6, 0x1B, 0xFF]);
    let res = tc_write_execution_bytes(&mut fdc, &del_payload, Some(512));
    assert_eq!(res[0], st0::IC_NORMAL);

    // Normal Read Data (0x46, SK=0) hits Deleted Mark -> reads sector, sets ST2.CM, stops!
    tc_send_cmd(&mut fdc, &[0x46, 0x00, 5, 0, 6, 2, 9, 0x1B, 0xFF]);
    let (read_del, res) = tc_read_execution_bytes(&mut fdc, None);
    assert_eq!(read_del, del_payload);
    assert_eq!(res[2], st2::CM);

    // Read Deleted Data (0x4C) reads Deleted Mark cleanly with ST2 == 0!
    tc_send_cmd(&mut fdc, &[0x4C, 0x00, 5, 0, 6, 2, 6, 0x1B, 0xFF]);
    let (read_del2, res) = tc_read_execution_bytes(&mut fdc, Some(512));
    assert_eq!(read_del2, del_payload);
    assert_eq!(res[2], 0x00);

    // Read Deleted Data on normal sector (R=2, SK=0) sets ST2.CM
    tc_send_cmd(&mut fdc, &[0x4C, 0x00, 5, 0, 2, 2, 2, 0x1B, 0xFF]);
    let (read_norm, res) = tc_read_execution_bytes(&mut fdc, None);
    assert_eq!(read_norm, custom_sector);
    assert_eq!(res[2], st2::CM);

    // Wrong Cylinder test: head is at Track 5, requesting C=6 -> ST1.ND + ST2.WC
    tc_send_cmd(&mut fdc, &[0x46, 0x00, 6, 0, 1, 2, 1, 0x1B, 0xFF]);
    let res = tc_read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_ne!(res[1] & st1::ND, 0);
    assert_ne!(res[2] & st2::WC, 0);

    // Format Track (0x4D) on Track 5, Side 1 with 9 sectors filled with 0xE5
    tc_send_cmd(&mut fdc, &[0x4D, 0x04, 2, 9, 0x54, 0xE5]); // HD=1, US=0, N=2, SC=9, GPL, D=0xE5
    let mut format_ids = Vec::with_capacity(9 * 4);
    for sec in 1u8..=9 {
        format_ids.extend_from_slice(&[5, 1, sec, 2]);
    }
    let res = tc_write_execution_bytes(&mut fdc, &format_ids, None);
    assert_eq!(res[0], st0::IC_NORMAL | st0::HD);
    assert_eq!(res[1], 0x00);
    assert!(fdc.is_dirty());

    // Read back formatted Sector 8 on Track 5, Side 1 -> all 0xE5
    tc_send_cmd(&mut fdc, &[0x46, 0x04, 5, 1, 8, 2, 8, 0x1B, 0xFF]);
    let (fmt_sec, res) = tc_read_execution_bytes(&mut fdc, Some(512));
    assert_eq!(res[0], st0::IC_NORMAL | st0::HD);
    assert!(fmt_sec.iter().all(|&b| b == 0xE5));

    // Write-protect check on TC8566AF (virtual write-protect tab)
    fdc.set_write_protected(0, true);
    tc_send_cmd(&mut fdc, &[0x45, 0x00, 5, 0, 1, 2, 1, 0x1B, 0xFF]);
    let res = tc_read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::NW);
}

#[test]
fn tc8566_alternate_7ff8_bus_layout() {
    let img = make_dsk_image(DiskGeometry::MSX_720K, 0xF9);
    let mut fdc = Tc8566::with_layout(Tc8566BusLayout::Msx7FF8, DEFAULT_CLOCK_HZ);
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_read_only(img)))
        .unwrap();

    // $7FF8=DOR, $7FF9=CR1, $7FFA=MSR, $7FFB=DATA
    fdc.write_mem(0x7FF8, dor::NOT_RESET | dor::MOTOR_0);
    assert_eq!(fdc.read_mem(0x7FFA), msr::RQM);
    // Sense Drive Status (0x04, 0x00)
    fdc.write_mem(0x7FFB, 0x04);
    fdc.write_mem(0x7FFB, 0x00);
    assert_eq!(fdc.read_mem(0x7FFB), st3::WP | st3::RY | st3::T0 | st3::TS);
}

// ============================================================================
// 4. SaveState Round-Trip Determinism & Compactness Tests
// ============================================================================

#[test]
fn wd2793_savestate_round_trip_mid_transfer_determinism() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);

    let mut fdc_a = Wd2793::new();
    fdc_a.set_motor_spinup_cycles(0);
    fdc_a
        .mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img.clone())))
        .unwrap();
    fdc_a.write_mem(0x7FFD, 0x80);

    // Seek to Track 7, Side 1, start Read Sector 6
    fdc_a.write_mem(0x7FFB, 7);
    fdc_a.write_mem(0x7FF8, 0x18);
    let _ = wd_wait_intrq(&mut fdc_a, 2000);
    fdc_a.write_mem(0x7FFC, 1);
    fdc_a.write_mem(0x7FFA, 6);
    fdc_a.write_mem(0x7FF8, 0x80);

    // Read first 200 bytes only, leaving transfer active mid-sector!
    let mut first_200 = Vec::with_capacity(200);
    while first_200.len() < 200 {
        let port = fdc_a.read_mem(0x7FFF);
        if (port & 0x80) == 0 {
            first_200.push(fdc_a.read_mem(0x7FFB));
        } else {
            fdc_a.step_cycles(40);
        }
    }

    // Serialize snapshot with postcard and verify it does NOT embed the 720 KiB disk image
    let snap = fdc_a.save_snapshot();
    let encoded = postcard::to_allocvec(&snap).unwrap();
    assert!(
        encoded.len() < 2048,
        "WD2793 snapshot should be compact (got {} bytes)",
        encoded.len()
    );
    let decoded = postcard::from_bytes(&encoded).unwrap();
    assert_eq!(snap, decoded);

    // Restore into a fresh controller mounting the same disk image
    let mut fdc_b = Wd2793::new();
    fdc_b
        .mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img.clone())))
        .unwrap();
    fdc_b.load_snapshot(&decoded).unwrap();

    // Finish reading remaining 312 bytes on BOTH controllers identically
    let (rem_a, st_a) = wd_read_bytes_until_intrq(&mut fdc_a, 312);
    let (rem_b, st_b) = wd_read_bytes_until_intrq(&mut fdc_b, 312);
    assert_eq!(st_a, 0x00);
    assert_eq!(st_b, 0x00);
    assert_eq!(rem_a, rem_b);
    assert_eq!(fdc_a.save_snapshot(), fdc_b.save_snapshot());

    let mut full = first_200;
    full.extend_from_slice(&rem_b);
    let off = geom.chs_to_offset(7, 1, 6).unwrap() as usize;
    assert_eq!(full.as_slice(), &img[off..off + 512]);
}

#[test]
fn tc8566_savestate_round_trip_mid_transfer_and_unified_wrapper() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);

    let mut fdc_a = FdcController::new_tc8566();
    fdc_a
        .mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img.clone())))
        .unwrap();
    fdc_a.write_mem(0x7FF2, dor::NOT_RESET | dor::MOTOR_0);
    fdc_a.step_us(10_000);

    // Seek to Track 10
    for &b in &[0x0F, 0x00, 10] {
        fdc_a.write_mem(0x7FF5, b);
    }
    fdc_a.step_us(50_000);
    fdc_a.write_mem(0x7FF5, 0x08); // Sense Interrupt Status
    let _ = (fdc_a.read_mem(0x7FF5), fdc_a.read_mem(0x7FF5));

    // Start Read Data of (C=10, H=1, R=5, N=2, EOT=5)
    for &b in &[0x46, 0x04, 10, 1, 5, 2, 5, 0x1B, 0xFF] {
        fdc_a.write_mem(0x7FF5, b);
    }

    // Read first 150 bytes mid-sector
    let mut first_150 = Vec::with_capacity(150);
    while first_150.len() < 150 {
        let m = fdc_a.read_mem(0x7FF4);
        if (m & msr::RQM) != 0 && (m & msr::EXM) != 0 {
            first_150.push(fdc_a.read_mem(0x7FF5));
        } else {
            fdc_a.step_cycles(40);
        }
    }

    let snap = fdc_a.save_snapshot();
    let encoded = postcard::to_allocvec(&snap).unwrap();
    assert!(
        encoded.len() < 2048,
        "TC8566 snapshot should be compact (got {} bytes)",
        encoded.len()
    );
    let decoded: FdcSnapshot = postcard::from_bytes(&encoded).unwrap();
    assert_eq!(snap, decoded);

    // Mismatched controller variant is rejected cleanly
    let mut wrong = FdcController::new_wd2793();
    assert_eq!(
        wrong.load_snapshot(&decoded),
        Err(SnapshotError::ControllerMismatch)
    );

    // Restore into matching TC8566 wrapper and finish transfer deterministically
    let mut fdc_b = FdcController::new_tc8566();
    fdc_b
        .mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img.clone())))
        .unwrap();
    fdc_b.load_snapshot(&decoded).unwrap();

    let finish = |ctrl: &mut FdcController| -> (Vec<u8>, Vec<u8>) {
        let mut rem = Vec::new();
        loop {
            let m = ctrl.read_mem(0x7FF4);
            if (m & msr::RQM) == 0 {
                ctrl.step_cycles(40);
                continue;
            }
            if (m & msr::EXM) != 0 {
                rem.push(ctrl.read_mem(0x7FF5));
            } else {
                let mut res = Vec::with_capacity(7);
                for _ in 0..7 {
                    res.push(ctrl.read_mem(0x7FF5));
                }
                return (rem, res);
            }
        }
    };

    let (rem_a, res_a) = finish(&mut fdc_a);
    let (rem_b, res_b) = finish(&mut fdc_b);
    assert_eq!(rem_a, rem_b);
    assert_eq!(res_a, res_b);
    assert_eq!(fdc_a.save_snapshot(), fdc_b.save_snapshot());

    let mut full = first_150;
    full.extend_from_slice(&rem_b);
    let off = geom.chs_to_offset(10, 1, 5).unwrap() as usize;
    assert_eq!(full.as_slice(), &img[off..off + 512]);
}

#[test]
fn wd2793_deleted_dam_ready_transition_irq_and_mid_read_eject() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);
    let mut fdc = Wd2793::new();
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img)))
        .unwrap();
    fdc.write_mem(0x7FFD, 0x80);

    // Write Sector 3 with Deleted Data Address Mark (a0=1 -> 0xA1)
    let payload = vec![0x77u8; 512];
    fdc.write_mem(0x7FFA, 3);
    fdc.write_mem(0x7FF8, 0xA1);
    let st = wd_write_bytes_until_intrq(&mut fdc, &payload);
    assert_eq!(st, 0x00);

    // Reading back Sector 3 sets RECORD_TYPE (bit 5) in Type II status
    fdc.write_mem(0x7FFA, 3);
    fdc.write_mem(0x7FF8, 0x80);
    let (read_back, st) = wd_read_bytes_until_intrq(&mut fdc, 512);
    assert_eq!(read_back, payload);
    assert_ne!(st & wd_status::RECORD_TYPE, 0);

    // Force Interrupt on Ready -> Not Ready transition (I1 -> 0xD2)
    fdc.write_mem(0x7FF8, 0xD2);
    assert!(!fdc.intrq());
    let disk = fdc.eject_disk(0).unwrap();
    assert!(fdc.intrq(), "I1 should fire INTRQ on Ready -> Not Ready");
    let _ = fdc.read_status();

    // Force Interrupt on Not Ready -> Ready transition (I0 -> 0xD1)
    fdc.write_mem(0x7FF8, 0xD1);
    assert!(!fdc.intrq());
    fdc.mount_disk(0, disk).unwrap();
    assert!(fdc.intrq(), "I0 should fire INTRQ on Not Ready -> Ready");
    let _ = fdc.read_status();

    // Hot-swap eject mid-sector-read cleanly aborts with NOT_READY + INTRQ
    fdc.write_mem(0x7FFA, 1);
    fdc.write_mem(0x7FF8, 0x80);
    // Wait until DRQ asserts for first byte (past IBM MFM Gap 2 + DAM preamble)
    for _ in 0..200 {
        if fdc.drq() {
            break;
        }
        fdc.step_cycles(40);
    }
    assert!(fdc.drq());
    let _ = fdc.eject_disk(0);
    fdc.step_cycles(200);
    assert!(!fdc.is_busy());
    assert!(fdc.intrq());
    assert_ne!(fdc.read_status() & wd_status::NOT_READY, 0);
}

#[test]
fn tc8566_overrun_sk_skip_and_not_ready() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);
    let mut fdc = Tc8566::new();
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img.clone())))
        .unwrap();

    // Motor OFF -> Read Data fails immediately with NR (Not Ready)
    tc_send_cmd(&mut fdc, &[0x46, 0x00, 0, 0, 1, 2, 1, 0x1B, 0xFF]);
    let res = tc_read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL | st0::NR);

    // Turn Motor ON
    fdc.write_mem(0x7FF2, dor::NOT_RESET | dor::MOTOR_0);

    // Mark Sector 2 as Deleted via Write Deleted Data (0x49)
    let del_sec = vec![0xEEu8; 512];
    tc_send_cmd(&mut fdc, &[0x49, 0x00, 0, 0, 2, 2, 2, 0x1B, 0xFF]);
    let res = tc_write_execution_bytes(&mut fdc, &del_sec, Some(512));
    assert_eq!(res[0], st0::IC_NORMAL);

    // Read Data with SK=1 (0x66) starting at R=2, EOT=3: skips Deleted Sector 2 and reads Sector 3!
    tc_send_cmd(&mut fdc, &[0x66, 0x00, 0, 0, 2, 2, 3, 0x1B, 0xFF]);
    let (data, res) = tc_read_execution_bytes(&mut fdc, Some(512));
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(res[2], st2::CM);
    let off3 = geom.chs_to_offset(0, 0, 3).unwrap() as usize;
    assert_eq!(data.as_slice(), &img[off3..off3 + 512]);

    // Overrun test: start Read Data and stall > overrun timeout without reading DATA
    tc_send_cmd(&mut fdc, &[0x46, 0x00, 0, 0, 1, 2, 1, 0x1B, 0xFF]);
    fdc.step_cycles(10_000);
    let res = tc_read_result(&mut fdc, 7);
    assert_eq!(res[0], st0::IC_ABNORMAL);
    assert_eq!(res[1], st1::OR);
}

#[test]
fn wd2793_microsol_io_d0_d4_bus_layout_and_savestate() {
    let geom = DiskGeometry::MSX_720K;
    let img_a = make_dsk_image(geom, 0xF9);
    let mut img_b = make_dsk_image(geom, 0xF9);
    // Distinct marker on Drive B Side 1 Sector 2
    let off_b = geom.chs_to_offset(0, 1, 2).unwrap() as usize;
    img_b[off_b..off_b + 4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

    let mut fdc = Wd2793::with_layout(Wd2793BusLayout::MicrosolIoD0, DEFAULT_CLOCK_HZ);
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_writable(img_a.clone())))
        .unwrap();
    fdc.mount_disk(
        1,
        Box::new(MemoryBlockStorage::new_read_only(img_b.clone())),
    )
    .unwrap();

    // Port $D4 write: Drive A (bit 0) + Side 0 (bit 4=0) + Motor ON (bit 5) = 0x21
    fdc.write_mem(0x00D4, 0x21);
    assert_eq!(fdc.selected_drive(), Some(0));
    assert_eq!(fdc.side(), 0);
    assert!(fdc.is_motor_ready());

    // Read Sector 1 via Microsol I/O ports $D0..=$D4 (bit 7 = INTRQ high, bit 6 = DRQ high)
    fdc.write_mem(0x00D2, 1);
    fdc.write_mem(0x00D0, 0x80);
    let mut out_a = Vec::new();
    for _ in 0..50_000 {
        let p = fdc.read_mem(0x00D4);
        if (p & 0x40) != 0 {
            out_a.push(fdc.read_mem(0x00D3));
        } else if (p & 0x80) != 0 {
            break;
        } else {
            fdc.step_cycles(40);
        }
    }
    assert_eq!(out_a.as_slice(), &img_a[..512]);
    let _ = fdc.read_mem(0x00D0); // clear INTRQ

    // Select Drive B (bit 1) + Side 1 (bit 4) + Motor ON (bit 5) = 0x32 and read Sector 2
    fdc.write_mem(0x00D4, 0x32);
    assert_eq!(fdc.selected_drive(), Some(1));
    assert_eq!(fdc.side(), 1);
    fdc.write_mem(0x00D2, 2);
    fdc.write_mem(0x00D0, 0x80);
    let mut out_b = Vec::new();
    for _ in 0..50_000 {
        let p = fdc.read_mem(0x00D4);
        if (p & 0x40) != 0 {
            out_b.push(fdc.read_mem(0x00D3));
        } else if (p & 0x80) != 0 {
            break;
        } else {
            fdc.step_cycles(40);
        }
    }
    assert_eq!(&out_b[..4], &[0xDE, 0xAD, 0xBE, 0xEF]);
    assert_eq!(out_b.as_slice(), &img_b[off_b..off_b + 512]);

    // SaveState round-trip preserves MicrosolIoD0 layout cleanly
    let snap = fdc.save_snapshot();
    assert_eq!(snap.bus_layout, Wd2793BusLayout::MicrosolIoD0);
    let mut restored = Wd2793::new();
    restored.load_snapshot(&snap).unwrap();
    assert_eq!(restored.bus_layout(), Wd2793BusLayout::MicrosolIoD0);
    assert_eq!(restored.selected_drive(), Some(1));
    assert_eq!(restored.side(), 1);
}

#[test]
fn wd2793_gap2_preamble_prevents_lost_data_on_national_7fb8_setup_latency() {
    let geom = DiskGeometry::MSX_720K;
    let img = make_dsk_image(geom, 0xF9);
    let mut fdc = Wd2793::with_layout(Wd2793BusLayout::National7FB8, DEFAULT_CLOCK_HZ);
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_disk(0, Box::new(MemoryBlockStorage::new_read_only(img.clone())))
        .unwrap();

    // Drive A + Side 0 + Motor ON (already spun up, simulating post-Sector-0 reads)
    fdc.write_mem(0x7FBC, 0x09);
    fdc.write_mem(0x7FBA, 2); // Sector 2
    fdc.write_mem(0x7FB8, 0x80); // Read Sector with settle=false

    // Simulate ~500 Z80 T-states of Disk BIOS setup between command write and first DRQ poll
    // (exceeding the old 228-cycle window that caused cbios_disk.rom LOST_DATA).
    fdc.step_cycles(500);
    assert!(
        !fdc.drq(),
        "DRQ must not assert during Gap 2 + DAM preamble before BIOS enters poll loop"
    );
    assert_eq!(fdc.peek_status() & wd_status::LOST_DATA, 0);

    let mut out = Vec::with_capacity(512);
    for _ in 0..50_000 {
        let p = fdc.read_mem(0x7FBC);
        if (p & 0x40) == 0 {
            out.push(fdc.read_mem(0x7FBB));
        } else if (p & 0x80) != 0 {
            break;
        } else {
            fdc.step_cycles(40);
        }
    }
    let st = fdc.read_mem(0x7FB8);
    assert_eq!(st, 0x00, "expected clean sector read with zero LOST_DATA");
    assert_eq!(out.as_slice(), &img[512..1024]);
}
