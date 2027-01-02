// SPDX-License-Identifier: MIT
//! Phase 19 unit & integration tests verifying IBM PC / MS-DOS (`.img`/`.ima` 160K..2.88M) and
//! Fujitsu FM Towns (`.bin` 1.23M 77×2×8×1024 / 1.44M / `.d88` / `.fdi`) support in `Upd765`,
//! while preserving 100% compatibility with MSX, PC-88, X68k, and PC-98.

use std::sync::{Arc, Mutex};
use wasmulator_core_api::{BlockStorage, MemoryBlockStorage, StorageError};
use wasmulator_fdc_disk::upd765::{msr, st0, st1, st2};
use wasmulator_fdc_disk::{
    D88Disk, D88Image, D88MediaType, D88Sector, DiskError, DiskGeometry, FdiImage, Upd765,
    Upd765Error, Upd765MediaKind, Wd2793, FDI_HEADER_SIZE, FDI_TYPE_2HD_1230K, FDI_TYPE_2HD_1440K,
    GEOM_2HD_77X15, GEOM_2HD_80X15, GEOM_DOS_1200K, GEOM_DOS_1440K, GEOM_DOS_160K, GEOM_DOS_180K,
    GEOM_DOS_2880K, GEOM_DOS_320K, GEOM_DOS_360K, GEOM_DOS_720K, GEOM_FMTOWNS_1180K,
    GEOM_FMTOWNS_1230K, GEOM_FMTOWNS_1440K, GEOM_PC88_2DD_640K, GEOM_PC88_2D_320K,
    GEOM_XDF_2HD_1250K,
};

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
    panic!("uPD765A timed out waiting for IRQ");
}

fn seek_and_sense(fdc: &mut Upd765, unit: u8, head: u8, cyl: u8) {
    send_cmd(fdc, &[0x0F, (head << 2) | (unit & 3), cyl]);
    wait_irq(fdc);
    send_cmd(fdc, &[0x08]);
    let res = read_result(fdc, 2);
    assert_eq!(res, vec![st0::SE | (unit & 3), cyl]);
}

fn dma_read(fdc: &mut Upd765, tc_after: Option<usize>) -> (Vec<u8>, Vec<u8>) {
    let mut data = Vec::new();
    for _ in 0..500_000 {
        if fdc.drq_pending() {
            let b = fdc.dma_read_byte().expect("DRQ pending");
            data.push(b);
            if tc_after == Some(data.len()) {
                fdc.terminal_count();
            }
            continue;
        }
        let m = fdc.read_msr();
        if (m & (msr::RQM | msr::DIO | msr::CB)) == (msr::RQM | msr::DIO | msr::CB) {
            let res = read_result(fdc, 7);
            return (data, res);
        }
        fdc.step_cycles(32);
    }
    panic!("DMA read timed out after {} bytes", data.len());
}

fn dma_write(fdc: &mut Upd765, payload: &[u8], tc_after: Option<usize>) -> Vec<u8> {
    let mut pos = 0usize;
    for _ in 0..500_000 {
        if fdc.drq_pending() {
            assert!(fdc.dma_write_byte(payload[pos]));
            pos += 1;
            if tc_after == Some(pos) {
                fdc.terminal_count();
            }
            continue;
        }
        let m = fdc.read_msr();
        if (m & (msr::RQM | msr::DIO | msr::CB)) == (msr::RQM | msr::DIO | msr::CB) {
            return read_result(fdc, 7);
        }
        fdc.step_cycles(32);
    }
    panic!("DMA write timed out at byte {pos}");
}

/// Builds a patterned flat raw floppy image with an optional DOS FAT12 BPB in Sector 0.
fn build_raw_floppy(geom: DiskGeometry, media_desc: u8, write_bpb: bool) -> Vec<u8> {
    let mut img = vec![0u8; geom.byte_len() as usize];
    let sec_sz = usize::from(geom.sector_size);
    for c in 0..geom.tracks {
        for h in 0..geom.sides {
            for r in 1..=geom.sectors_per_track {
                let off = geom.chs_to_offset(c, h, r).unwrap() as usize;
                for i in 0..sec_sz {
                    img[off + i] = c
                        .wrapping_mul(37)
                        .wrapping_add(h.wrapping_mul(17))
                        .wrapping_add(r.wrapping_mul(11))
                        .wrapping_add((i & 0xFF) as u8);
                }
            }
        }
    }
    if write_bpb && img.len() >= 512 {
        img[0] = 0xEB;
        img[1] = 0x3C;
        img[2] = 0x90;
        img[0x0B..0x0D].copy_from_slice(&geom.sector_size.to_le_bytes());
        img[0x13..0x15].copy_from_slice(&(geom.total_sectors() as u16).to_le_bytes());
        img[0x15] = media_desc;
        img[0x18..0x1A].copy_from_slice(&u16::from(geom.sectors_per_track).to_le_bytes());
        img[0x1A..0x1C].copy_from_slice(&u16::from(geom.sides).to_le_bytes());
        img[510] = 0x55;
        img[511] = 0xAA;
    }
    img
}

#[test]
fn upd765_supports_all_eight_pc_msdos_raw_geometries_bpb_and_headerless() {
    let pc_geoms: &[(DiskGeometry, u8, u64)] = &[
        (GEOM_DOS_160K, 0xFE, 163_840),
        (GEOM_DOS_180K, 0xFC, 184_320),
        (GEOM_DOS_320K, 0xFF, 327_680),
        (GEOM_DOS_360K, 0xFD, 368_640),
        (GEOM_DOS_720K, 0xF9, 737_280),
        (GEOM_DOS_1200K, 0xF9, 1_228_800),
        (GEOM_DOS_1440K, 0xF0, 1_474_560),
        (GEOM_DOS_2880K, 0xF0, 2_949_120),
    ];

    for &(geom, media_desc, expected_bytes) in pc_geoms {
        assert_eq!(geom.byte_len(), expected_bytes);

        // A. BPB-formatted `.img`/`.ima` auto-detected identically by both `mount_disk` & `mount_pc_disk`.
        let bpb_img = build_raw_floppy(geom, media_desc, true);
        let mut fdc = Upd765::with_config(8_000_000, 2);
        fdc.set_motor_spinup_cycles(0);
        let kind = fdc
            .mount_disk(
                0,
                Box::new(MemoryBlockStorage::new_writable(bpb_img.clone())),
            )
            .unwrap();
        assert_eq!(kind, Upd765MediaKind::Raw(geom));
        assert_eq!(fdc.drive_geometry(0), Some(geom));
        assert!(fdc.disk_changed(0));
        fdc.set_motor(0, true);

        // Configure DMA mode (ND=0).
        send_cmd(&mut fdc, &[0x03, 0xDF, 0x02]);

        // Seek to final cylinder and verify `disk_changed` clears on head step.
        let last_c = geom.tracks - 1;
        let last_h = geom.sides - 1;
        let last_r = geom.sectors_per_track;
        seek_and_sense(&mut fdc, 0, last_h, last_c);
        assert!(!fdc.disk_changed(0));

        // Read final sector via DMA Read Data (0x46 = MFM).
        send_cmd(
            &mut fdc,
            &[
                0x46,
                last_h << 2,
                last_c,
                last_h,
                last_r,
                geom.sector_size_code(),
                last_r,
                0x1B,
                0xFF,
            ],
        );
        let (read_bytes, res) = dma_read(&mut fdc, Some(usize::from(geom.sector_size)));
        assert_eq!(res[0] & 0xC0, st0::IC_NORMAL);
        let expected_off = geom.chs_to_offset(last_c, last_h, last_r).unwrap() as usize;
        assert_eq!(
            &read_bytes[..],
            &bpb_img[expected_off..expected_off + usize::from(geom.sector_size)]
        );

        // Write Deleted Data to final sector (exercises deleted-DAM bitset up to sector 5759 on 2.88M!).
        let patch = vec![0xA5u8; usize::from(geom.sector_size)];
        send_cmd(
            &mut fdc,
            &[
                0x49, // Write Deleted Data (MFM)
                last_h << 2,
                last_c,
                last_h,
                last_r,
                geom.sector_size_code(),
                last_r,
                0x1B,
                0xFF,
            ],
        );
        let wres = dma_write(&mut fdc, &patch, Some(patch.len()));
        assert_eq!(wres[0] & 0xC0, st0::IC_NORMAL);
        assert!(fdc.is_dirty());

        // Read back with Read Deleted Data (0x4C) and confirm normal Read Data sets ST2.CM.
        send_cmd(
            &mut fdc,
            &[
                0x4C,
                last_h << 2,
                last_c,
                last_h,
                last_r,
                geom.sector_size_code(),
                last_r,
                0x1B,
                0xFF,
            ],
        );
        let (del_bytes, dres) = dma_read(&mut fdc, Some(patch.len()));
        assert_eq!(dres[0] & 0xC0, st0::IC_NORMAL);
        assert_eq!(dres[2] & st2::CM, 0);
        assert_eq!(del_bytes, patch);

        send_cmd(
            &mut fdc,
            &[
                0x46,
                last_h << 2,
                last_c,
                last_h,
                last_r,
                geom.sector_size_code(),
                last_r,
                0x1B,
                0xFF,
            ],
        );
        let (_norm_bytes, nres) = dma_read(&mut fdc, Some(patch.len()));
        assert_ne!(
            nres[2] & st2::CM,
            0,
            "normal Read Data must flag ST2.CM on deleted sector (geom={geom:?})"
        );

        // SaveState round-trip preserves deleted-DAM mark even on 2.88M sector 5759.
        let snap = fdc.save_snapshot();
        let encoded = postcard::to_allocvec(&snap).unwrap();
        let decoded = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(snap, decoded);
        fdc.flush().unwrap();
        assert!(!fdc.is_dirty());

        // B. Headerless PC booter `.img`/`.ima` (no BPB, no FAT media byte) via `mount_pc_disk`.
        let headerless = vec![0x90u8; expected_bytes as usize];
        let mut pc_fdc = Upd765::with_config(8_000_000, 2);
        let pc_kind = pc_fdc
            .mount_pc_disk(0, Box::new(MemoryBlockStorage::new_writable(headerless)))
            .unwrap();
        assert_eq!(
            pc_kind,
            Upd765MediaKind::Raw(geom),
            "headerless PC image of {expected_bytes} bytes must resolve to {geom:?}"
        );
    }
}

#[test]
fn upd765_supports_fmtowns_1230k_1440k_d88_and_fdi_losslessly() {
    // 1. FM Towns `.bin` 1.23M (77 x 2 x 8 x 1024 = 1,261,568 B)
    let raw_1230 = build_raw_floppy(GEOM_FMTOWNS_1230K, 0xFE, false);
    assert_eq!(raw_1230.len(), 1_261_568);
    let mut fdc = Upd765::with_config(8_000_000, 2);
    fdc.set_motor_spinup_cycles(0);
    assert_eq!(
        fdc.mount_disk(
            0,
            Box::new(MemoryBlockStorage::new_writable(raw_1230.clone()))
        )
        .unwrap(),
        Upd765MediaKind::Raw(GEOM_FMTOWNS_1230K)
    );
    assert_eq!(fdc.raw_data_offset(0), 0);
    assert_eq!(fdc.fdi_header(0), None);
    fdc.set_motor(0, true);
    send_cmd(&mut fdc, &[0x03, 0xDF, 0x02]);
    seek_and_sense(&mut fdc, 0, 1, 76);
    send_cmd(&mut fdc, &[0x46, 0x04, 76, 1, 8, 3, 8, 0x74, 0xFF]);
    let (sec1230, res1230) = dma_read(&mut fdc, Some(1024));
    assert_eq!(res1230[0] & 0xC0, st0::IC_NORMAL);
    assert_eq!(&sec1230[..], &raw_1230[raw_1230.len() - 1024..]);

    // 2. FM Towns `.bin` 1.44M (80 x 2 x 18 x 512 = 1,474,560 B)
    let raw_1440 = build_raw_floppy(GEOM_FMTOWNS_1440K, 0xF0, false);
    assert_eq!(raw_1440.len(), 1_474_560);
    assert_eq!(
        fdc.mount_disk(
            1,
            Box::new(MemoryBlockStorage::new_writable(raw_1440.clone()))
        )
        .unwrap(),
        Upd765MediaKind::Raw(GEOM_FMTOWNS_1440K)
    );
    fdc.set_motor(1, true);
    seek_and_sense(&mut fdc, 1, 1, 79);
    send_cmd(&mut fdc, &[0x46, 0x05, 79, 1, 18, 2, 18, 0x1B, 0xFF]);
    let (sec1440, res1440) = dma_read(&mut fdc, Some(512));
    assert_eq!(res1440[0] & 0xC0, st0::IC_NORMAL);
    assert_eq!(&sec1440[..], &raw_1440[raw_1440.len() - 512..]);

    // 3. FM Towns `.fdi` (Anex86 4096-byte header) — both 1.23M (77x2x8x1024) and 1.44M (80x2x18x512).
    for (geom, fdd_type) in [
        (GEOM_FMTOWNS_1230K, FDI_TYPE_2HD_1230K),
        (GEOM_FMTOWNS_1440K, FDI_TYPE_2HD_1440K),
    ] {
        let mut fdi = FdiImage::new_blank(geom, fdd_type, 0xE5).unwrap();
        let sec_sz = usize::from(geom.sector_size);
        let orig_sec0: Vec<u8> = (0..sec_sz).map(|i| ((i * 5 + 1) & 0xFF) as u8).collect();
        fdi.write_sector(0, 0, 1, &orig_sec0).unwrap();

        let mut fdi_bytes = fdi.to_bytes();
        // Embed custom header metadata bytes inside 0x20..0x1000 to verify lossless preservation.
        fdi_bytes[0x100..0x10C].copy_from_slice(b"TOWNS-FDI-OK");

        let mut fdi_fdc = Upd765::with_config(8_000_000, 2);
        fdi_fdc.set_motor_spinup_cycles(0);
        let kind = fdi_fdc
            .mount_disk(0, Box::new(MemoryBlockStorage::new_writable(fdi_bytes)))
            .unwrap();
        assert_eq!(kind, Upd765MediaKind::Raw(geom));
        assert_eq!(fdi_fdc.raw_data_offset(0), FDI_HEADER_SIZE as u64);
        let hdr = fdi_fdc
            .fdi_header(0)
            .expect("FDI header must be exposed by Upd765");
        assert_eq!(hdr.fdd_type, fdd_type);
        assert_eq!(hdr.geometry, geom);

        fdi_fdc.set_motor(0, true);
        send_cmd(&mut fdi_fdc, &[0x03, 0xDF, 0x02]);

        // Read Sector (C=0, H=0, R=1) through Upd765 -> must skip 4096-byte FDI header!
        send_cmd(
            &mut fdi_fdc,
            &[0x46, 0x00, 0, 0, 1, geom.sector_size_code(), 1, 0x1B, 0xFF],
        );
        let (got_sec0, rres) = dma_read(&mut fdi_fdc, Some(sec_sz));
        assert_eq!(rres[0] & 0xC0, st0::IC_NORMAL);
        assert_eq!(got_sec0, orig_sec0);

        // Write Sector (C=0, H=0, R=2) and verify 4096-byte header stays 100% intact after flush!
        let new_sec2: Vec<u8> = (0..sec_sz).map(|i| ((i * 9 + 0x33) & 0xFF) as u8).collect();
        send_cmd(
            &mut fdi_fdc,
            &[0x45, 0x00, 0, 0, 2, geom.sector_size_code(), 2, 0x1B, 0xFF],
        );
        let wres = dma_write(&mut fdi_fdc, &new_sec2, Some(sec_sz));
        assert_eq!(wres[0] & 0xC0, st0::IC_NORMAL);
        assert_eq!(wres[1] & st1::NW, 0);
        fdi_fdc.flush().unwrap();

        let mut backed = fdi_fdc.eject_disk(0).unwrap();
        let all = backed.read_all().unwrap();
        assert_eq!(&all[0x100..0x10C], b"TOWNS-FDI-OK");
        let reparsed = FdiImage::parse(&all).unwrap();
        assert_eq!(reparsed.read_sector(0, 0, 1).unwrap(), &orig_sec0[..]);
        assert_eq!(reparsed.read_sector(0, 0, 2).unwrap(), &new_sec2[..]);
    }

    // 4. FM Towns `.d88` 2HD (77 x 2 x 8 x 1024)
    let mut d88 = D88Image::new_blank(D88MediaType::TwoHd, "FMTOWNS2HD");
    let tidx = D88Disk::track_index(2, 1);
    let sec_payload = vec![0x7Au8; D88Sector::nominal_size_for_code(3)];
    d88.write_sector_data(tidx, 2, 1, 4, 3, &sec_payload, false)
        .unwrap();
    let d88_bytes = d88.to_bytes();

    let mut d88_fdc = Upd765::with_config(8_000_000, 2);
    d88_fdc.set_motor_spinup_cycles(0);
    assert_eq!(
        d88_fdc
            .mount_disk(0, Box::new(MemoryBlockStorage::new_writable(d88_bytes)))
            .unwrap(),
        Upd765MediaKind::D88(D88MediaType::TwoHd)
    );
    d88_fdc.set_motor(0, true);
    send_cmd(&mut d88_fdc, &[0x03, 0xDF, 0x02]);
    seek_and_sense(&mut d88_fdc, 0, 1, 2);
    send_cmd(&mut d88_fdc, &[0x46, 0x04, 2, 1, 4, 3, 4, 0x74, 0xFF]);
    let (got_d88, res_d88) = dma_read(&mut d88_fdc, Some(1024));
    assert_eq!(res_d88[0] & 0xC0, st0::IC_NORMAL);
    assert_eq!(got_d88, sec_payload);
}

#[test]
fn upd765_preserves_msx_pc88_x68k_and_pc98_default_geometry_compatibility() {
    let mut fdc = Upd765::with_config(4_000_000, 4);

    // Headerless 320K raw -> PC-88 2D (40x2x16x256) preserved!
    assert_eq!(
        fdc.mount_disk(
            0,
            Box::new(MemoryBlockStorage::new_writable(vec![0; 327_680]))
        )
        .unwrap(),
        Upd765MediaKind::Raw(GEOM_PC88_2D_320K)
    );

    // Headerless 640K raw -> PC-88 2DD (80x2x16x256) preserved!
    assert_eq!(
        fdc.mount_disk(
            1,
            Box::new(MemoryBlockStorage::new_writable(vec![0; 655_360]))
        )
        .unwrap(),
        Upd765MediaKind::Raw(GEOM_PC88_2DD_640K)
    );

    // Headerless 360K raw -> MSX1 1DD SS80 (80x1x9x512) preserved!
    assert_eq!(
        fdc.mount_disk(
            2,
            Box::new(MemoryBlockStorage::new_writable(vec![0; 368_640]))
        )
        .unwrap(),
        Upd765MediaKind::Raw(DiskGeometry::MSX_360K_SS80)
    );

    // 360K raw with DOS media descriptor 0xFD -> PC 360K DS40 (40x2x9x512)!
    let mut dos_360_media = vec![0u8; 368_640];
    dos_360_media[0x15] = 0xFD;
    assert_eq!(
        fdc.mount_disk(2, Box::new(MemoryBlockStorage::new_writable(dos_360_media)))
            .unwrap(),
        Upd765MediaKind::Raw(GEOM_DOS_360K)
    );

    // X68k/PC-98 2HD sizes (1,261,568 / 1,182,720 / 1,228,800) preserved!
    assert_eq!(
        fdc.mount_disk(
            3,
            Box::new(MemoryBlockStorage::new_writable(vec![0; 1_261_568]))
        )
        .unwrap(),
        Upd765MediaKind::Raw(GEOM_XDF_2HD_1250K)
    );
    assert_eq!(
        fdc.mount_disk(
            3,
            Box::new(MemoryBlockStorage::new_writable(vec![0; 1_182_720]))
        )
        .unwrap(),
        Upd765MediaKind::Raw(GEOM_2HD_77X15)
    );
    assert_eq!(
        fdc.mount_disk(
            3,
            Box::new(MemoryBlockStorage::new_writable(vec![0; 1_228_800]))
        )
        .unwrap(),
        Upd765MediaKind::Raw(GEOM_2HD_80X15)
    );
}

#[test]
fn fmt20_mount_pc_disk_accepts_headerless_fmtowns_1230k_and_1180k_bin() {
    assert_eq!(
        DiskGeometry::from_pc_image_len(1_261_568),
        Some(DiskGeometry::FMTOWNS_1230K)
    );
    assert_eq!(
        DiskGeometry::from_pc_image_len(1_182_720),
        Some(DiskGeometry::FMTOWNS_1180K)
    );
    assert_eq!(DiskGeometry::FMTOWNS_1180K, GEOM_2HD_77X15);
    assert_eq!(DiskGeometry::PC98_2HD_1200K, GEOM_FMTOWNS_1180K);

    let mut fdc = Upd765::with_config(8_000_000, 2);
    let raw_1230 = vec![0xE5u8; 1_261_568];
    let raw_1180 = vec![0xE5u8; 1_182_720];

    assert_eq!(
        fdc.mount_pc_disk(0, Box::new(MemoryBlockStorage::new_writable(raw_1230)))
            .unwrap(),
        Upd765MediaKind::Raw(GEOM_FMTOWNS_1230K)
    );
    assert_eq!(
        fdc.mount_pc_disk(1, Box::new(MemoryBlockStorage::new_writable(raw_1180)))
            .unwrap(),
        Upd765MediaKind::Raw(GEOM_FMTOWNS_1180K)
    );

    // Wd2793::mount_pc_disk also mounts both headerless FM Towns sizes cleanly.
    let mut wd = Wd2793::new();
    assert_eq!(
        wd.mount_pc_disk(
            0,
            Box::new(MemoryBlockStorage::new_writable(vec![0xAAu8; 1_261_568]))
        )
        .unwrap(),
        GEOM_FMTOWNS_1230K
    );
    assert_eq!(
        wd.mount_pc_disk(
            1,
            Box::new(MemoryBlockStorage::new_writable(vec![0xBBu8; 1_182_720]))
        )
        .unwrap(),
        GEOM_FMTOWNS_1180K
    );
}

#[test]
fn upd765_and_wd2793_shared_live_storage_export_chs_sync_and_host_flush() {
    struct SharedHostFile {
        backing: Arc<Mutex<Vec<u8>>>,
        flushes: Arc<Mutex<usize>>,
        dirty: bool,
    }

    impl BlockStorage for SharedHostFile {
        fn len(&self) -> u64 {
            self.backing.lock().unwrap().len() as u64
        }
        fn is_writable(&self) -> bool {
            true
        }
        fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
            let buf = self.backing.lock().unwrap();
            let start = offset as usize;
            let avail = buf.len().saturating_sub(start);
            let n = out.len().min(avail);
            out[..n].copy_from_slice(&buf[start..start + n]);
            Ok(n)
        }
        fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
            let mut buf = self.backing.lock().unwrap();
            let start = offset as usize;
            buf[start..start + data.len()].copy_from_slice(data);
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

    // 1. Raw 1.44M image backed by a live host file: HW DMA write + HLE CHS write share ONE buffer!
    let backing = Arc::new(Mutex::new(build_raw_floppy(GEOM_DOS_1440K, 0xF0, true)));
    let flushes = Arc::new(Mutex::new(0usize));
    let mut fdc = Upd765::with_config(8_000_000, 2);
    fdc.set_motor_spinup_cycles(0);
    fdc.mount_pc_disk(
        0,
        Box::new(SharedHostFile {
            backing: Arc::clone(&backing),
            flushes: Arc::clone(&flushes),
            dirty: false,
        }),
    )
    .unwrap();
    assert!(!fdc.drive_dirty(0));
    assert!(fdc.drive_storage(0).is_some());
    assert!(fdc.drive_storage_mut(0).is_some());

    // Write sector (C=0, H=0, R=2) via hardware FDC DMA Write Data (0x45).
    fdc.set_motor(0, true);
    send_cmd(&mut fdc, &[0x03, 0xDF, 0x02]);
    seek_and_sense(&mut fdc, 0, 0, 0);
    let hw_payload: Vec<u8> = (0..512).map(|i| ((i ^ 0xA5) & 0xFF) as u8).collect();
    send_cmd(&mut fdc, &[0x45, 0x00, 0, 0, 2, 2, 2, 0x1B, 0xFF]);
    let wres = dma_write(&mut fdc, &hw_payload, Some(512));
    assert_eq!(wres[0] & 0xC0, st0::IC_NORMAL);
    assert!(fdc.drive_dirty(0));

    // HLE direct CHS read immediately observes the HW FDC write without desync!
    let mut chs_buf = [0u8; 512];
    assert_eq!(fdc.read_drive_chs(0, 0, 0, 2, &mut chs_buf).unwrap(), 512);
    assert_eq!(&chs_buf[..], &hw_payload[..]);

    // HLE direct CHS write to sector (C=0, H=0, R=3) updates the SAME live storage!
    let hle_payload: Vec<u8> = (0usize..512)
        .map(|i| ((i.wrapping_mul(7) + 3) & 0xFF) as u8)
        .collect();
    assert_eq!(fdc.write_drive_chs(0, 0, 0, 3, &hle_payload).unwrap(), 512);

    // Hardware FDC DMA Read Data (0x46) immediately observes the HLE CHS write!
    send_cmd(&mut fdc, &[0x46, 0x00, 0, 0, 3, 2, 3, 0x1B, 0xFF]);
    let (dma_rb, rres) = dma_read(&mut fdc, Some(512));
    assert_eq!(rres[0] & 0xC0, st0::IC_NORMAL);
    assert_eq!(&dma_rb[..], &hle_payload[..]);

    // export_drive_image returns live bytes reflecting BOTH HW DMA and HLE CHS writes!
    let exported = fdc.export_drive_image(0).expect("export mounted drive");
    assert_eq!(exported.len(), 1_474_560);
    assert_eq!(&exported[512..1024], &hw_payload[..]);
    assert_eq!(&exported[1024..1536], &hle_payload[..]);

    // Out-of-bounds sector > sectors_per_track (R=19 on 1.44M) must fail cleanly.
    assert!(matches!(
        fdc.read_drive_chs(0, 0, 0, 19, &mut chs_buf),
        Err(Upd765Error::Disk(DiskError::SectorNotFound { .. }))
    ));

    // flush_drive persists to host backing file and clears drive_dirty!
    fdc.flush_drive(0).unwrap();
    assert!(!fdc.drive_dirty(0));
    assert_eq!(*flushes.lock().unwrap(), 1);
    {
        let host = backing.lock().unwrap();
        assert_eq!(&host[512..1024], &hw_payload[..]);
        assert_eq!(&host[1024..1536], &hle_payload[..]);
    }

    // 2. Verify `.fdi` header preservation & `.d88` live readback through export_drive_image/CHS!
    let fdi = FdiImage::new_blank(GEOM_FMTOWNS_1230K, FDI_TYPE_2HD_1230K, 0xE5).unwrap();
    let mut fdi_bytes = fdi.to_bytes();
    fdi_bytes[0x200..0x208].copy_from_slice(b"FDI-LIVE");
    fdc.mount_pc_disk(1, Box::new(MemoryBlockStorage::new_writable(fdi_bytes)))
        .unwrap();
    let fdi_sec = vec![0x5Au8; 1024];
    assert_eq!(fdc.write_drive_chs(1, 0, 0, 1, &fdi_sec).unwrap(), 1024);
    let mut fdi_rb = [0u8; 1024];
    assert_eq!(fdc.read_drive_chs(1, 0, 0, 1, &mut fdi_rb).unwrap(), 1024);
    assert_eq!(&fdi_rb[..], &fdi_sec[..]);
    let fdi_exported = fdc.export_drive_image(1).unwrap();
    assert_eq!(&fdi_exported[0x200..0x208], b"FDI-LIVE");
    assert_eq!(
        &fdi_exported[FDI_HEADER_SIZE..FDI_HEADER_SIZE + 1024],
        &fdi_sec[..]
    );
    assert!(fdc.drive_dirty(1));
    fdc.clear_drive_dirty(1);
    assert!(!fdc.drive_dirty(1));

    // 3. Verify Wd2793 live CHS + export_drive_image + clear_drive_dirty parity.
    let mut wd = Wd2793::new();
    wd.mount_pc_disk(
        0,
        Box::new(MemoryBlockStorage::new_writable(vec![0u8; 1_261_568])),
    )
    .unwrap();
    let wd_sec = vec![0x3Cu8; 1024];
    assert_eq!(wd.write_drive_chs(0, 1, 0, 1, &wd_sec).unwrap(), 1024);
    assert!(wd.drive_dirty(0));
    let mut wd_rb = [0u8; 1024];
    assert_eq!(wd.read_drive_chs(0, 1, 0, 1, &mut wd_rb).unwrap(), 1024);
    assert_eq!(&wd_rb[..], &wd_sec[..]);
    let wd_exported = wd.export_drive_image(0).unwrap();
    let cyl1_off = GEOM_FMTOWNS_1230K.chs_to_offset(1, 0, 1).unwrap() as usize;
    assert_eq!(&wd_exported[cyl1_off..cyl1_off + 1024], &wd_sec[..]);
    wd.clear_drive_dirty(0);
    assert!(!wd.drive_dirty(0));
}
