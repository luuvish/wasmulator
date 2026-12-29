// SPDX-License-Identifier: MIT
//! Integration tests for Sharp X68000 `.xdf` and `.dim` floppy disk containers
//! through both [`FloppyDisk`] and [`Upd765Fdc`] (NEC uPD765A DMA mode).

use std::sync::{Arc, Mutex};

use wasmulator_core_api::{BlockStorage, MemoryBlockStorage, StorageError};
use wasmulator_fdc_disk::upd765::{msr, st0, st1};
use wasmulator_fdc_disk::{
    D88Image, D88MediaType, DimImage, DimMediaType, FloppyDisk, Upd765Fdc, Upd765MediaKind,
    XdfImage, DIM_HEADER_SIZE, XDF_IMAGE_SIZE,
};

struct TrackingStorage {
    data: Arc<Mutex<Vec<u8>>>,
    flushes: Arc<Mutex<u32>>,
    writable: bool,
    dirty: bool,
}

type TrackingHandle = (TrackingStorage, Arc<Mutex<Vec<u8>>>, Arc<Mutex<u32>>);

impl TrackingStorage {
    fn new(initial: Vec<u8>, writable: bool) -> TrackingHandle {
        let data = Arc::new(Mutex::new(initial));
        let flushes = Arc::new(Mutex::new(0));
        (
            Self {
                data: Arc::clone(&data),
                flushes: Arc::clone(&flushes),
                writable,
                dirty: false,
            },
            data,
            flushes,
        )
    }
}

impl BlockStorage for TrackingStorage {
    fn len(&self) -> u64 {
        self.data.lock().unwrap().len() as u64
    }

    fn is_writable(&self) -> bool {
        self.writable
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let guard = self.data.lock().unwrap();
        let off = offset as usize;
        if off > guard.len() {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: guard.len() as u64,
            });
        }
        let n = out.len().min(guard.len() - off);
        out[..n].copy_from_slice(&guard[off..off + n]);
        Ok(n)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        if !self.writable {
            return Err(StorageError::ReadOnly);
        }
        let mut guard = self.data.lock().unwrap();
        let off = offset as usize;
        if off + data.len() > guard.len() {
            guard.resize(off + data.len(), 0);
        }
        guard[off..off + data.len()].copy_from_slice(data);
        self.dirty = true;
        Ok(data.len())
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

fn send_cmd(fdc: &mut Upd765Fdc, bytes: &[u8]) {
    for &b in bytes {
        assert_eq!(fdc.read_msr() & (msr::RQM | msr::DIO), msr::RQM);
        fdc.write_data(b);
    }
}

fn read_result(fdc: &mut Upd765Fdc, count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        assert_eq!(
            fdc.read_msr() & (msr::RQM | msr::DIO | msr::CB),
            msr::RQM | msr::DIO | msr::CB
        );
        out.push(fdc.read_data());
    }
    out
}

fn seek_and_sense(fdc: &mut Upd765Fdc, unit: u8, head: u8, track: u8) {
    send_cmd(fdc, &[0x0F, (head << 2) | unit, track]);
    for _ in 0..500 {
        if fdc.irq_pending() {
            break;
        }
        fdc.step_us(1000);
    }
    assert!(fdc.irq_pending());
    send_cmd(fdc, &[0x08]);
    let res = read_result(fdc, 2);
    assert_eq!(res[0] & 0xE3, st0::IC_NORMAL | st0::SE | unit);
    assert_eq!(res[1], track);
}

fn dma_read(fdc: &mut Upd765Fdc, tc_after: Option<usize>) -> (Vec<u8>, Vec<u8>) {
    let mut data = Vec::new();
    for _ in 0..500_000 {
        if (fdc.read_msr() & (msr::RQM | msr::DIO | msr::CB)) == (msr::RQM | msr::DIO | msr::CB) {
            return (data, read_result(fdc, 7));
        }
        if fdc.drq_pending() {
            if let Some(b) = fdc.dma_read_byte() {
                data.push(b);
                if tc_after == Some(data.len()) {
                    fdc.terminal_count();
                }
            }
        } else {
            fdc.step_us(8);
        }
    }
    panic!("DMA read timed out after {} bytes", data.len());
}

fn dma_write(fdc: &mut Upd765Fdc, payload: &[u8], tc_after: Option<usize>) -> Vec<u8> {
    let mut idx = 0usize;
    for _ in 0..500_000 {
        if (fdc.read_msr() & (msr::RQM | msr::DIO | msr::CB)) == (msr::RQM | msr::DIO | msr::CB) {
            return read_result(fdc, 7);
        }
        if fdc.drq_pending() && idx < payload.len() {
            assert!(fdc.dma_write_byte(payload[idx]));
            idx += 1;
            if tc_after == Some(idx) {
                fdc.terminal_count();
            }
        } else {
            fdc.step_us(8);
        }
    }
    panic!("DMA write timed out after {idx} bytes");
}

#[test]
fn upd765_auto_detects_dim_and_supports_dma_rw_format_and_flush() {
    // Prepare a 2HD .dim with patterned sector (C=5, H=1, R=3) and a sparse 2HS .dim.
    let mut dim_2hd = DimImage::new_blank(DimMediaType::TwoHd, 0xE5);
    let sec_pattern: Vec<u8> = (0..1024).map(|i| ((i * 11 + 5) & 0xFF) as u8).collect();
    dim_2hd.write_sector(5, 1, 3, &sec_pattern).unwrap();
    dim_2hd.mark_clean();
    let raw_2hd = dim_2hd.to_bytes();
    assert_eq!(raw_2hd.len(), DIM_HEADER_SIZE + XDF_IMAGE_SIZE);

    let (store_2hd, persisted_2hd, flushes_2hd) = TrackingStorage::new(raw_2hd, true);

    let mut dim_2hs = DimImage::new_sparse(DimMediaType::TwoHs);
    dim_2hs.format_track(0, 0, 0x11).unwrap();
    dim_2hs.format_track(1, 0, 0x22).unwrap();
    dim_2hs.mark_clean();
    let (store_2hs, persisted_2hs, flushes_2hs) = TrackingStorage::new(dim_2hs.to_bytes(), true);

    let mut fdc = Upd765Fdc::new();
    fdc.set_motor_spinup_cycles(0);
    assert_eq!(
        fdc.mount_disk(0, Box::new(store_2hd)).unwrap(),
        Upd765MediaKind::Dim(DimMediaType::TwoHd)
    );
    assert_eq!(
        fdc.mount_disk(1, Box::new(store_2hs)).unwrap(),
        Upd765MediaKind::Dim(DimMediaType::TwoHs)
    );
    fdc.set_motors(0x03);
    // Specify ND=0 (DMA mode)
    send_cmd(&mut fdc, &[0x03, 0xDF, 0x02]);

    // 1. DMA Read 1024B sector (C=5, H=1, R=3, N=3) from Drive 0 (.dim 2HD)
    seek_and_sense(&mut fdc, 0, 1, 5);
    send_cmd(&mut fdc, &[0x46, 0x04, 5, 1, 3, 3, 8, 0x35, 0xFF]);
    let (data, res) = dma_read(&mut fdc, Some(1024));
    assert_eq!(res, vec![st0::IC_NORMAL | st0::HD, 0, 0, 5, 1, 4, 3]);
    assert_eq!(data, sec_pattern);

    // 2. DMA Write 1024B sector (C=5, H=1, R=6, N=3) and verify flush persistence
    let written_sec: Vec<u8> = (0..1024)
        .map(|i| (((i * 29) ^ 0x5A) & 0xFF) as u8)
        .collect();
    send_cmd(&mut fdc, &[0x45, 0x04, 5, 1, 6, 3, 8, 0x35, 0xFF]);
    let res = dma_write(&mut fdc, &written_sec, Some(1024));
    assert_eq!(res[0], st0::IC_NORMAL | st0::HD);
    assert!(fdc.is_drive_dirty(0));
    fdc.flush_drive(0).unwrap();
    assert!(!fdc.is_drive_dirty(0));
    assert_eq!(*flushes_2hd.lock().unwrap(), 1);

    let reloaded_2hd = DimImage::parse(&persisted_2hd.lock().unwrap()).unwrap();
    assert_eq!(reloaded_2hd.read_sector(5, 1, 6).unwrap(), &written_sec[..]);

    // 3. Drive 1 (sparse 2HS .dim): Read ID on Track 0 yields R=[1, 10, 11, ...]
    seek_and_sense(&mut fdc, 1, 0, 0);
    let mut ids = Vec::new();
    for _ in 0..3 {
        send_cmd(&mut fdc, &[0x4A, 0x01]);
        let r = read_result(&mut fdc, 7);
        assert_eq!(r[0], st0::IC_NORMAL | 1);
        ids.push(r[5]);
    }
    assert_eq!(ids, vec![1, 10, 11]);

    // Reading an absent track (C=0, H=1) on sparse .dim fails cleanly with ST1.MA
    send_cmd(&mut fdc, &[0x4A, 0x05]); // head=1, unit=1
    let r_miss = read_result(&mut fdc, 7);
    assert_eq!(r_miss[0] & 0xC0, st0::IC_ABNORMAL);
    assert_ne!(r_miss[1] & st1::MA, 0);

    // Format absent track (C=0, H=1) via FDC Format Track (0x4D), then read it back & flush!
    send_cmd(&mut fdc, &[0x4D, 0x05, 3, 9, 0x35, 0x77]);
    let mut fmt_ids = Vec::new();
    for r in 10u8..=18 {
        fmt_ids.extend_from_slice(&[0, 1, r, 3]);
    }
    let fmt_res = dma_write(&mut fdc, &fmt_ids, None);
    assert_eq!(fmt_res[0], st0::IC_NORMAL | st0::HD | 1);
    assert!(fdc.dim_image(1).unwrap().is_track_present(0, 1));
    assert!(fdc.is_drive_dirty(1));
    fdc.flush_drive(1).unwrap();
    assert_eq!(*flushes_2hs.lock().unwrap(), 1);
    let reloaded_2hs = DimImage::parse(&persisted_2hs.lock().unwrap()).unwrap();
    assert!(reloaded_2hs.is_track_present(0, 1));
    assert!(reloaded_2hs
        .read_sector(0, 1, 15)
        .unwrap()
        .iter()
        .all(|&b| b == 0x77));
}

#[test]
fn upd765_mount_xdf_container_and_floppy_disk_trait_polymorphism() {
    let mut xdf = XdfImage::new_blank(0xE5);
    let boot: Vec<u8> = (0..1024).map(|i| ((i ^ 0xA5) & 0xFF) as u8).collect();
    xdf.write_sector(0, 0, 1, &boot).unwrap();
    xdf.mark_clean();
    let (store, persisted, flushes) = TrackingStorage::new(xdf.to_bytes(), true);

    let mut fdc = Upd765Fdc::new();
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_xdf(0, xdf, Some(Box::new(store))).unwrap();
    assert_eq!(fdc.media_kind(0), Some(Upd765MediaKind::Xdf));
    fdc.set_motors(0x01);
    send_cmd(&mut fdc, &[0x03, 0xDF, 0x02]);

    // DMA Read boot sector (C=0, H=0, R=1, N=3)
    send_cmd(&mut fdc, &[0x46, 0x00, 0, 0, 1, 3, 8, 0x35, 0xFF]);
    let (data, res) = dma_read(&mut fdc, Some(1024));
    assert_eq!(res[0], st0::IC_NORMAL);
    assert_eq!(data, boot);

    // DMA Write sector (C=0, H=0, R=2, N=3) and flush
    let updated = vec![0x68u8; 1024];
    send_cmd(&mut fdc, &[0x45, 0x00, 0, 0, 2, 3, 8, 0x35, 0xFF]);
    let wres = dma_write(&mut fdc, &updated, Some(1024));
    assert_eq!(wres[0], st0::IC_NORMAL);
    assert!(fdc.is_drive_dirty(0));
    fdc.flush_drive(0).unwrap();
    assert_eq!(*flushes.lock().unwrap(), 1);
    let reloaded = XdfImage::parse(&persisted.lock().unwrap()).unwrap();
    assert_eq!(reloaded.read_sector(0, 0, 2).unwrap(), &updated[..]);

    // Verify FloppyDisk trait polymorphism across XdfImage, DimImage, and D88Image.
    let mut disks: Vec<Box<dyn FloppyDisk>> = vec![
        Box::new(XdfImage::new_blank(0x00)),
        Box::new(DimImage::new_blank(DimMediaType::TwoHd, 0x00)),
        Box::new(DimImage::new_blank(DimMediaType::TwoHq, 0x00)),
        Box::new(D88Image::new_blank(D88MediaType::TwoHd, "TRAIT-2HD")),
    ];
    for disk in &mut disks {
        let sec_len = usize::from(disk.geometry().sector_size);
        let payload = vec![0x5Au8; sec_len];
        disk.write_sector(1, 0, 1, &payload).unwrap();
        assert!(disk.is_dirty());
        let mut out = vec![0u8; sec_len];
        assert_eq!(disk.read_sector(1, 0, 1, &mut out).unwrap(), sec_len);
        assert_eq!(out, payload);

        let mut mem = MemoryBlockStorage::new_writable(disk.to_bytes());
        disk.flush_to_storage(&mut mem).unwrap();
        assert!(!disk.is_dirty());
    }
}
